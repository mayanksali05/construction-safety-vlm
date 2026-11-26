"""Runs the fine-tuned model on one image, for the Streamlit demo.

Same steps as the evaluation scripts:
  * detection = probability of "Yes" as the first answer word, with the
    'inspect' prompt (05_predict.py), compared with the tuned threshold;
  * details = the model's own written answer, started with "Yes."
    (09_generate.py --force-yes), parsed into reason / severity / action.

Base weights and thresholds
  The Kaggle thresholds were tuned on scores from 16-bit base weights.
  On a GPU with less than 8 GB (e.g. the 4 GB GTX 1650) the base weights
  are loaded in 4-bit instead, which shifts the scores a little, and the
  app shows a warning. To get thresholds that match 4-bit weights, run
  tune_4bit_thresholds.bat once (Windows), which does the following:
  score the validation hold-out in 4-bit and tune on it:

      python scripts/05_predict.py --adapter models/run3 --split val --prompt inspect \
          --load-4bit --batch-size 1 --out outputs/pyes_run3_val_4bit.jsonl
      python scripts/06_thresholds.py --val outputs/pyes_run3_val_4bit.jsonl

  then copy outputs/pyes_run3_val_4bit.thresholds.json into models/run3.
  The app uses a thresholds file with "4bit" in its name whenever it runs
  in 4-bit. Locally, set $env:HF_HOME = "$PWD\\hf_cache" first.
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# Use the project's own Hugging Face cache (it holds the login token and the
# downloaded model and dataset), even when HF_HOME is not set.
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
sys.path.insert(0, str(ROOT))

from src.prompts import build_inspect_prompt, parse_inspection  # noqa: E402
from src.rules import RULE_IDS, RULE_NAMES, RULES  # noqa: E402
from src.vlm import load_model, prompt_text, shrink, yes_no_ids  # noqa: E402

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
MAX_PIXELS = 1280 * 28 * 28  # same as training and evaluation
MIN_GB_16BIT = 8  # GPU memory needed for 16-bit base weights at MAX_PIXELS


def use_4bit():
    """True if the base weights should be loaded in 4-bit.

    The tuned thresholds from Kaggle were chosen on scores from 16-bit base
    weights (05_predict.py default), so 16-bit is used whenever the GPU has
    room for it. A small GPU (e.g. a 4 GB GTX 1650) needs 4-bit, which gives
    slightly different scores. Set CSVLM_WEIGHTS=4bit or 16bit to override.
    """
    choice = os.environ.get("CSVLM_WEIGHTS", "").lower()
    if choice in ("4bit", "16bit"):
        return choice == "4bit"
    if not torch.cuda.is_available():
        return False  # CPU runs in fp32
    return torch.cuda.get_device_properties(0).total_memory / 1024**3 < MIN_GB_16BIT


def gpu_heat():
    """{'temp', 'clock', 'max_clock', 'throttled'} from nvidia-smi, or None.
    throttled = the driver has slowed the GPU down because it is too hot."""
    import subprocess

    fields = ("temperature.gpu,clocks.sm,clocks.max.sm,"
              "clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown")
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
        temp, clock, max_clock, sw, hw = (x.strip() for x in out.split(","))
        return {"temp": float(temp), "clock": int(clock), "max_clock": int(max_clock),
                "throttled": "Active" in (sw, hw)}
    except Exception:
        return None


def find_thresholds(adapter_dir, four_bit):
    """Tuned thresholds saved by 06_thresholds.py (*thresholds.json in the
    adapter folder).

    A file with "4bit" in its name holds thresholds tuned on 4-bit scores;
    any other file holds thresholds tuned on 16-bit scores. The file that
    matches the weights in use is preferred.

    Returns (thresholds {rule_id: float}, file name, matches the weights)
    or (None, None, False) if there is no file.
    """
    files = sorted(Path(adapter_dir).glob("*thresholds.json"))
    q4 = [f for f in files if "4bit" in f.name]
    q16 = [f for f in files if "4bit" not in f.name]
    ranked = (q4 + q16) if four_bit else (q16 + q4)
    if not ranked:
        return None, None, False
    path = ranked[0]
    data = json.loads(path.read_text())
    return {k: float(data[str(k)]) for k in RULE_IDS}, path.name, (path in q4) == four_bit


class ImageCache:
    """Encode each photo once instead of once per question.

    The app asks 4 questions about the same photo (one per rule) and writes
    an answer for every violation; without this, the vision encoder (the
    slowest part on a small GPU) runs on the same pixels every time. The
    LoRA adapter only changes the language model, so the encoder's output
    is identical for every question and can be reused exactly.

    Wraps the vision encoder's forward: if the input tensors equal the last
    ones, the stored output is returned instead of computing it again.
    """

    def __init__(self, visual):
        self.encode = visual.forward
        self.inputs, self.kind, self.fields = None, None, None
        self.hits = 0
        visual.forward = self

    def clear(self):
        self.inputs, self.kind, self.fields = None, None, None

    def _same(self, tensors):
        return (self.inputs is not None and len(tensors) == len(self.inputs)
                and all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(tensors, self.inputs)))

    def __call__(self, *args, **kwargs):
        tensors = [a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a)]
        if not self._same(tensors):
            out = self.encode(*args, **kwargs)
            # Keep the fields, not the object: transformers edits the
            # returned object (splits pooler_output per image).
            self.inputs = tensors
            self.kind, self.fields = (None, out) if torch.is_tensor(out) else (type(out), dict(out.items()))
        else:
            self.hits += 1
        return self.fields if self.kind is None else self.kind(**self.fields)


def add_image_cache(model):
    """ImageCache on the model's vision encoder, or None if it cannot be
    used safely (encoder not found, or the adapter changes it)."""
    visual = next((m for _, m in model.named_modules()
                   if type(m).__name__.endswith("VisionTransformerPretrainedModel")), None)
    if visual is None or any("lora" in n.lower() for n, _ in visual.named_modules()):
        return None
    return ImageCache(visual)


class Inspector:
    def __init__(self, adapter_dir, four_bit):
        self.gpu = torch.cuda.is_available()
        self.four_bit = four_bit and self.gpu
        if self.gpu:
            # fp16 compute; base weights in 4-bit only when the GPU is small.
            model, processor = load_model(MODEL_ID, "fp16", load_4bit=self.four_bit)
        else:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

            model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
            processor = AutoProcessor.from_pretrained(MODEL_ID)

        from peft import PeftModel

        self.model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
        self.processor = processor
        self.processor.tokenizer.padding_side = "left"
        self.yes_id, self.no_id = yes_no_ids(processor.tokenizer)
        self.image_cache = add_image_cache(self.model)
        self.timings = []  # (step, seconds) of the last inspection

    def _inputs(self, image, text):
        return self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)

    @torch.inference_mode()
    def p_yes(self, image, rule_id):
        text = prompt_text(self.processor, build_inspect_prompt(rule_id))
        inputs = self._inputs(image, text)
        try:  # word scores for the last position only, not the whole prompt
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1, :]
        except TypeError:  # older transformers
            logits = self.model(**inputs).logits[0, -1, :]
        two = logits[[self.yes_id, self.no_id]].float()
        return torch.softmax(two, dim=-1)[0].item()

    @torch.inference_mode()
    def write(self, image, rule_id, max_new_tokens=128):
        text = prompt_text(self.processor, build_inspect_prompt(rule_id)) + "Yes."
        inputs = self._inputs(image, text)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return "Yes." + self.processor.batch_decode(new, skip_special_tokens=True)[0]

    def inspect(self, image, thresholds, on_step=None):
        """One result per rule: name, rule text, score, threshold, violated,
        and for violations the reason, severity, action and raw answer.

        First all four rules are scored (fast), then an answer is written for
        each violation (slower). on_step(fraction done, message) reports
        progress; self.timings holds the seconds each step took."""
        image = shrink(image.convert("RGB"), MAX_PIXELS)
        if self.image_cache:
            self.image_cache.clear()
        self.timings = []

        def step(fraction, message):
            if on_step:
                on_step(fraction, message)

        results = []
        n = len(RULE_IDS)
        for i, k in enumerate(RULE_IDS):
            step(0.6 * i / n, f"Checking {RULE_NAMES[k]} ({i + 1}/{n})...")
            t = time.time()
            score = self.p_yes(image, k)
            self.timings.append((f"score rule {k}", time.time() - t))
            results.append({"rule": k, "name": RULE_NAMES[k], "text": RULES[k], "score": score,
                            "threshold": thresholds[k], "violated": score >= thresholds[k]})

        found = [r for r in results if r["violated"]]
        for j, r in enumerate(found):
            step(0.6 + 0.4 * j / len(found),
                 f"Writing the report for {r['name']} ({j + 1}/{len(found)})...")
            t = time.time()
            raw = self.write(image, r["rule"])
            self.timings.append((f"write rule {r['rule']}", time.time() - t))
            r.update(parse_inspection(raw), raw=raw, violated=True)
        return results
