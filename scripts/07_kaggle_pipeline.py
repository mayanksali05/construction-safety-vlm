"""One command for a whole fine-tuning run on Kaggle (GPU T4 x2).

    python scripts/07_kaggle_pipeline.py --name run2 \
        --train-args "--zoom-crops --hard-negatives --preview 8"

    # plan step 3: structured answers (reason, severity, corrective action)
    python scripts/07_kaggle_pipeline.py --name run3 --structured \
        --train-args "--preview 8"

What it does, in order:
  1. Trains on GPU 0 (04_finetune.py), adapter in <work>/ft_<name>.
  2. Scores the fine-tuned model with both GPUs at once (05_predict.py):
     GPU 0 takes half of the test images, GPU 1 the validation images and
     then the other half of the test images.
  3. Joins the two test halves, picks thresholds on validation
     (06_thresholds.py) and prints the result tables (03_evaluate.py).
  4. With --structured: trains with --structured, scores with the
     'inspect' prompt, then lets the fine-tuned model (GPU 0) and the base
     model (GPU 1) write full answers for every true test violation
     (09_generate.py) and scores severity and actions (10_eval_severity.py).

Made to be left running ("Save & Run All"): every step writes a log file in
<work>/logs, a progress line is printed every 15 minutes, and every step is
stopped before Kaggle's 12-hour limit so that whatever is finished is saved.
If the adapter already exists (for example copied from an earlier run), the
training step is skipped.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def last_line(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4000))
            text = f.read().decode("utf-8", "ignore")
        parts = [p.strip() for p in text.replace("\r", "\n").split("\n") if p.strip()]
        return parts[-1][:150] if parts else ""
    except FileNotFoundError:
        return ""


def count_lines(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except FileNotFoundError:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="short run name, e.g. run2")
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--train-args", default="", help="extra arguments for 04_finetune.py, in quotes")
    ap.add_argument("--hours", type=float, default=11.3, help="stop everything after this many hours")
    ap.add_argument("--progress-every", type=int, default=900, help="seconds between progress lines")
    ap.add_argument("--structured", action="store_true",
                    help="plan step 3: severity + corrective action (adds --structured to training)")
    args = ap.parse_args()

    work = Path(args.work)
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    out_dir = work / f"ft_{args.name}"
    deadline = time.time() + args.hours * 3600
    n_gpu = int(os.environ.get("CSVLM_NGPU", "0")) or subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    print(f"GPUs found: {n_gpu}", flush=True)
    active = {}  # step name -> log path, for the progress lines

    def run(step, script, script_args, gpu):
        left = int(deadline - time.time())
        if left < 300:
            print(f"[skip]  {step}: not enough time left", flush=True)
            return 1
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        log = logs / f"{args.name}_{step}.log"
        print(f"[start] {step} on GPU {gpu}  ({left / 3600:.1f} h left)", flush=True)
        t = time.time()
        active[step] = log
        with open(log, "a") as f:
            rc = subprocess.call(["timeout", str(left), sys.executable, str(ROOT / "scripts" / script)] + script_args,
                                 env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        active.pop(step, None)
        print(f"[end]   {step}: exit code {rc} after {(time.time() - t) / 3600:.2f} h", flush=True)
        if rc != 0:
            print(f"        last log line: {last_line(log)}", flush=True)
        return rc

    def in_parallel(*jobs):
        threads = [threading.Thread(target=j) for j in jobs]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=args.progress_every / len(threads))
            if any(t.is_alive() for t in threads):
                print(time.strftime("--- %H:%M progress ---"), flush=True)
                for step, log in sorted(active.items()):
                    print(f"  {step:<12} {last_line(log)}", flush=True)

    def adapter():
        for d in (out_dir / "final", out_dir / "last"):  # 'last' = newest checkpoint if time ran out
            if (d / "adapter_model.safetensors").exists():
                return d
        return None

    # ---------- 1. train ----------
    if (out_dir / "final" / "adapter_model.safetensors").exists():
        print(f"[skip]  train: adapter already in {out_dir / 'final'}", flush=True)
    else:
        train_args = shlex.split(args.train_args) + (["--structured"] if args.structured else [])
        in_parallel(lambda: run("train", "04_finetune.py", ["--out-dir", str(out_dir)] + train_args, 0))
    a = adapter()
    if a is None:
        print(f"No adapter was saved. Read {logs / (args.name + '_train.log')}", flush=True)
        sys.exit(1)
    if a.name == "last":
        print("Training did not finish; scoring the newest checkpoint instead.", flush=True)

    # ---------- 2. score ----------
    val = work / f"pyes_{args.name}_val.jsonl"
    test = work / f"pyes_{args.name}_test.jsonl"

    def score(step, split, out, gpu, shard=None):
        extra = (["--shard", shard] if shard else []) + ["--prompt", "inspect" if args.structured else "yesno"]
        return run(step, "05_predict.py", ["--adapter", str(a), "--split", split, "--out", str(out)] + extra, gpu)

    if n_gpu >= 2:
        parts = [work / f"pyes_{args.name}_test.part{i}.jsonl" for i in (0, 1)]
        in_parallel(
            lambda: score("test_a", "test", parts[0], 0, "0/2"),
            lambda: (score("val", "val", val, 1), score("test_b", "test", parts[1], 1, "1/2")),
        )
        seen = set()
        with open(test, "w", encoding="utf-8") as out:
            for part in parts:
                if part.exists():
                    for line in open(part, encoding="utf-8"):
                        if line.strip() and json.loads(line)["image_id"] not in seen:
                            seen.add(json.loads(line)["image_id"])
                            out.write(line)
    else:
        in_parallel(lambda: (score("val", "val", val, 0), score("test", "test", test, 0)))
    print(f"Scored: validation {count_lines(val)} images, test {count_lines(test)} images", flush=True)

    # ---------- 3. results ----------
    def show(script, *script_args):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, script_args)],
                           capture_output=True, text=True, cwd=ROOT)
        print(r.stdout + (r.stderr[-2000:] if r.returncode else ""), flush=True)

    print(f"\n========== {args.name}: fine-tuned model ==========", flush=True)
    if count_lines(test):
        print("--- threshold 0.5 ---", flush=True)
        show("03_evaluate.py", test)
    if count_lines(val) and count_lines(test):
        print("--- thresholds tuned on validation ---", flush=True)
        show("06_thresholds.py", "--val", val, "--test", test)
        show("03_evaluate.py", test.with_suffix(".tuned.jsonl"))
    # ---------- 4. severity and corrective action ----------
    if args.structured:
        gen_ft = work / f"gen_{args.name}_test.jsonl"
        gen_base = work / "gen_base_test.jsonl"
        jobs = [lambda: run("generate_ft", "09_generate.py",
                            ["--adapter", str(a), "--also-negatives", "25", "--out", str(gen_ft)], 0)]
        if n_gpu >= 2:
            jobs.append(lambda: run("generate_base", "09_generate.py",
                                    ["--adapter", "none", "--also-negatives", "25", "--out", str(gen_base)], 1))
        in_parallel(*jobs)
        print(f"\n========== {args.name}: severity and corrective action ==========", flush=True)
        show("10_eval_severity.py", *[g for g in (gen_ft, gen_base) if count_lines(g)])
    print("Pipeline finished.", flush=True)


if __name__ == "__main__":
    main()
