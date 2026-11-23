"""Plan step 3: let a model write its full inspection answer, for evaluation.

    # fine-tuned (structured) model, every true violation of the test split
    python scripts/09_generate.py --adapter outputs/ft_run3/final --out outputs/gen_run3_test.jsonl

    # the base model with the same prompt, for comparison
    python scripts/09_generate.py --adapter none --out outputs/gen_base_test.jsonl

For each image-rule pair that truly is a violation (436 in the test split),
the model gets the 'inspect' prompt and writes its answer ("Yes. Reason: ...
Severity: ... Action: ..."). The answer is parsed and stored next to the
reference label from src/severity.py. 10_eval_severity.py scores the file.

--also-negatives N adds N random non-violation pairs per rule, to see what
the model writes when there is nothing wrong.

--force-yes starts every answer with "Yes." and lets the model write the
rest (reason, severity, action). Use it to score severity and actions on
the true violations independently of the yes/no decision: in a real system
the yes/no decision comes from P(yes) and the tuned threshold (05/06), and
only flagged cases get a written answer. Do not combine it with
--also-negatives. The run can be interrupted and
restarted (pairs already done are skipped).
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.data import has_violation, violation_reason  # noqa: E402
from src.ft_data import is_val  # noqa: E402
from src.prompts import build_inspect_prompt, parse_inspection  # noqa: E402
from src.rules import DATASET_ID, RULE_IDS  # noqa: E402
from src.severity import label  # noqa: E402
from src.vlm import load_model, prompt_text, shrink  # noqa: E402


@torch.inference_mode()
def generate(model, processor, images, prompts, max_new_tokens, prefix=""):
    """Greedy answers. prefix (e.g. "Yes.") is put at the start of the
    model's answer and returned as part of the text."""
    texts = [prompt_text(processor, p) + prefix for p in prompts]
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[:, inputs["input_ids"].shape[1]:]
    return [prefix + t for t in processor.batch_decode(new, skip_special_tokens=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--adapter", required=True, help="LoRA folder, or 'none' for the base model")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--also-negatives", type=int, default=0, help="random non-violation pairs per rule")
    ap.add_argument("--batch-size", type=int, default=4, help="image-rule pairs per batch")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force-yes", action="store_true",
                    help='start every answer with "Yes." (score severity / action given a detection)')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.force_yes and args.also_negatives:
        ap.error("--force-yes scores true violations only; leave out --also-negatives")

    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train" if args.split == "val" else "test")
    meta = ds.remove_columns("image").to_list()
    keep = [i for i, m in enumerate(meta) if args.split == "test" or is_val(str(m["image_id"]), args.val_frac)]

    rng = random.Random(args.seed)
    pairs = []
    for k in RULE_IDS:
        pos = [i for i in keep if has_violation(meta[i].get(f"rule_{k}_violation"))]
        pairs += [(i, k) for i in pos]
        if args.also_negatives:
            neg = [i for i in keep if not has_violation(meta[i].get(f"rule_{k}_violation"))]
            pairs += [(i, k) for i in rng.sample(neg, min(len(neg), args.also_negatives))]
    pairs.sort()
    if args.limit:
        pairs = pairs[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            done = {(r["image_id"], r["rule"]) for r in map(json.loads, filter(str.strip, f))}
    todo = [(i, k) for i, k in pairs if (str(meta[i]["image_id"]), k) not in done]
    print(f"{args.split}: {len(pairs)} image-rule pairs ({sum(1 for i, k in pairs if has_violation(meta[i].get(f'rule_{k}_violation')))} "
          f"violations), {len(todo)} to do")

    model, processor = load_model(args.model, args.dtype, load_4bit=False)
    if args.adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor.tokenizer.padding_side = "left"

    with open(out_path, "a", encoding="utf-8") as f:
        for s in tqdm(range(0, len(todo), args.batch_size)):
            chunk = todo[s : s + args.batch_size]
            images = [shrink(ds[i]["image"].convert("RGB"), args.max_pixels) for i, _ in chunk]
            texts = generate(model, processor, images, [build_inspect_prompt(k) for _, k in chunk],
                             args.max_new_tokens, prefix="Yes." if args.force_yes else "")
            for (i, k), text in zip(chunk, texts):
                v = meta[i].get(f"rule_{k}_violation")
                gt = has_violation(v)
                ref = label(k, violation_reason(v)) if gt else None
                f.write(json.dumps({
                    "image_id": str(meta[i]["image_id"]), "rule": k, "adapter": args.adapter,
                    "forced_yes": args.force_yes,
                    "gt_violation": gt,
                    "gt_reason": violation_reason(v) if gt else "",
                    "gt_types": ref["types"] if ref else [],
                    "gt_severity": ref["severity"] if ref else None,
                    "gt_action": ref["action"] if ref else "",
                    "text": text, "pred": parse_inspection(text),
                }) + "\n")
            f.flush()
    print(f"Done. Answers in {out_path}")


if __name__ == "__main__":
    main()
