"""Check the demo app on the exported test images, against the annotators.

    # laptop (images from 11_export_test_images.py, adapter in models/run3)
    python scripts/12_app_check.py

    # Kaggle: 16 GB GPU, so 16-bit base weights and the Kaggle thresholds,
    # the same setting as the Run 3 results in the report
    python scripts/11_export_test_images.py
    python scripts/12_app_check.py --adapter <ft_run3/final folder> \
        --thresholds 0.067547,0.519521,0.136608,0.187133 --out /kaggle/working/app_check

It runs exactly what the app runs (app/inspector.py: P(yes) per rule against
the threshold, then a written answer started with "Yes." for every flagged
rule) and compares each image and rule with test_images/answers.csv.

Writes to --out:
  log.txt      readable log, one block per image
  results.json everything (scores, written answers, timings); the run can be
               stopped and restarted, images already in it are skipped
  summary.csv  one row per image and rule
  summary.md   tables for the report: per image, per rule, timing

These are 25 images (5 per rule + 5 with no violation), a demo-sized check.
The test-set metrics in the report come from all 3,004 test images (05/06/03).
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

from src.rules import RULE_IDS, RULE_NAMES  # noqa: E402
from src.severity import label  # noqa: E402

# Same "does the action cover the violation" test as 10_eval_severity.py.
_spec = importlib.util.spec_from_file_location("eval_severity", ROOT / "scripts" / "10_eval_severity.py")
_ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ev)
ACTION_KEYS = _ev.ACTION_KEYS


def parse_thresholds(value, adapter, four_bit, find_thresholds):
    """--thresholds: a JSON file, 4 numbers 'a,b,c,d', or empty = the file the app would use."""
    if not value:
        th, name, matches = find_thresholds(adapter, four_bit)
        if th is None:
            sys.exit(f"No *thresholds.json in {adapter}; pass --thresholds.")
        return th, f"{name}{'' if matches else ' (tuned for other weights)'}"
    if re.fullmatch(r"[\d.]+(,[\d.]+){3}", value):
        return dict(zip(RULE_IDS, map(float, value.split(",")))), f"given: {value}"
    data = json.loads(Path(value).read_text())
    return {k: float(data[str(k)]) for k in RULE_IDS}, Path(value).name


def verdict(gt, pred):
    return {(True, True): "Caught", (True, False): "Missed",
            (False, True): "False alarm", (False, False): "Correct"}[(gt, pred)]


def action_covers(action, types):
    hits = [bool(re.search(ACTION_KEYS[t], action or "", re.I)) for t in types]
    return sum(hits) / len(hits) if hits else 0.0


def write_summary(results, meta, out):
    rows = []
    for item in results:
        for r in item["rules"]:
            if r["gt"] and r["pred"] and r.get("action_covers") is None:  # older results file
                r["action_covers"] = action_covers(r["action"], r.get("gt_types") or
                                                   label(r["rule"], r["gt_reason"])["types"])
            rows.append({"file": item["file"], "rule": r["rule"], "name": r["name"],
                         "truth": "violation" if r["gt"] else "no violation",
                         "score": r["score"], "threshold": r["threshold"],
                         "app": "violation" if r["pred"] else "no violation",
                         "result": verdict(r["gt"], r["pred"]),
                         "ref_severity": r["gt_severity"] or "", "app_severity": r["severity"] or "",
                         "action_covers": "" if not (r["gt"] and r["pred"]) else f"{r['action_covers']:.0%}",
                         "annotator": r["gt_reason"], "app_reason": r["reason"] or "",
                         "app_action": r["action"] or ""})
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def cell(r):
        mark = {"Caught": "caught", "Missed": "**missed**", "False alarm": "**false alarm**", "Correct": "ok"}
        s = f"{mark[verdict(r['gt'], r['pred'])]} ({r['score']:.3f})"
        if r["gt"] and r["pred"]:
            s += f", {r['severity'] or 'no severity'}"
        return s

    lines = [f"# Demo app check ({len(results)} test images)", "",
             f"- Weights: {meta['weights']} on {meta['gpu']}; thresholds: {meta['thresholds_from']} "
             f"({', '.join(f'{RULE_NAMES[k]} {v:.3f}' for k, v in meta['thresholds'].items())})",
             f"- Model load {meta['load_s']:.0f} s; inspection "
             f"{sum(i['seconds'] for i in results) / len(results):.1f} s per image on average "
             f"(min {min(i['seconds'] for i in results):.0f}, max {max(i['seconds'] for i in results):.0f})",
             "- Cell = result (model score); for caught violations also the severity the app wrote.",
             "", "## Per image", "",
             "| Image | " + " | ".join(RULE_NAMES[k] for k in RULE_IDS) + " |",
             "|---" * (len(RULE_IDS) + 1) + "|"]
    for item in results:
        cells = []
        for r in item["rules"]:
            c = cell(r)
            cells.append(f"*{c}*" if r["gt"] else c)  # italics = annotated violation
        lines.append(f"| {item['file'].rsplit('.', 1)[0]} | " + " | ".join(cells) + " |")
    lines += ["", "*Italic* cells are annotated violations.", "", "## Per rule", "",
              "| Rule | Violations | Caught | Missed | False alarms | Severity right (of caught) | Action covers (of caught) |",
              "|---|---|---|---|---|---|---|"]
    for k in list(RULE_IDS) + ["all"]:
        rs = [r for i in results for r in i["rules"] if k == "all" or r["rule"] == k]
        pos = [r for r in rs if r["gt"]]
        caught = [r for r in pos if r["pred"]]
        fa = sum(1 for r in rs if r["pred"] and not r["gt"])
        sev = sum(1 for r in caught if r["severity"] == r["gt_severity"])
        act = sum(r["action_covers"] for r in caught)
        name = "All rules" if k == "all" else RULE_NAMES[k]
        lines.append(f"| {name} | {len(pos)} | {len(caught)} | {len(pos) - len(caught)} | {fa} | "
                     f"{sev}/{len(caught)} | {f'{act / len(caught):.0%}' if caught else '-'} |")
    lines += ["", "## Written answers for caught violations", ""]
    for item in results:
        for r in item["rules"]:
            if r["gt"] and r["pred"]:
                lines += [f"**{item['file']}, {RULE_NAMES[r['rule']]}**", "",
                          f"- Annotator: {r['gt_reason']} (reference severity {r['gt_severity']})",
                          f"- App: {r['reason'] or '(no reason)'} | severity {r['severity'] or '-'}",
                          f"- App action: {r['action'] or '(none)'}", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", help="image file names in --images (default: all in answers.csv)")
    ap.add_argument("--images", default=str(ROOT / "test_images"))
    ap.add_argument("--adapter", default=str(ROOT / "models" / "run3"))
    ap.add_argument("--thresholds", default="", help="JSON file or 'a,b,c,d'; default: the file the app uses")
    ap.add_argument("--weights", choices=["auto", "4bit", "16bit"], default="auto",
                    help="auto = like the app: 16-bit on GPUs with 8 GB or more, else 4-bit")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "app_check"))
    args = ap.parse_args()

    if args.weights != "auto":
        os.environ["CSVLM_WEIGHTS"] = args.weights
    import torch
    from PIL import Image

    import inspector as I

    images, out = Path(args.images), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    answers = {r["file"]: r for r in csv.DictReader(open(images / "answers.csv", encoding="utf-8"))}
    cols = list(next(iter(answers.values())).keys())[2:]
    files = args.files or list(answers)

    res_path = out / "results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else []
    done = {i["file"] for i in results}
    todo = [f for f in files if f not in done]
    log_file = open(out / "log.txt", "a", encoding="utf-8")

    def log(*a):
        text = " ".join(str(x) for x in a)
        print(text, flush=True)
        log_file.write(text + "\n")
        log_file.flush()

    four = I.use_4bit()
    th, th_from = parse_thresholds(args.thresholds, args.adapter, four, I.find_thresholds)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"\n{time.strftime('%Y-%m-%d %H:%M')} | {len(files)} images, {len(todo)} to do | GPU {gpu} | "
        f"{'4-bit' if four else '16-bit'} | thresholds {th_from} {th} | heat {I.gpu_heat()}")
    if not todo:
        log("Nothing to do.")
    else:
        log(f"{time.strftime('%H:%M:%S')}  Loading the model and adapter from {args.adapter} ...")
    t = time.time()
    insp = I.Inspector(args.adapter, four) if todo else None
    load_s = time.time() - t
    if insp:
        log(f"{time.strftime('%H:%M:%S')}  Model loaded in {load_s:.0f}s | image cache "
            f"{'on' if insp.image_cache else 'off'}")

    def step(fraction, message):
        log(f"    {time.strftime('%H:%M:%S')}  {message}")

    started = time.time()
    for n, f in enumerate(todo, 1):
        log(f"\n=== [{n}/{len(todo)}] {f} | {time.strftime('%H:%M:%S')} | heat {I.gpu_heat()}")
        t = time.time()
        res = insp.inspect(Image.open(images / f), th, on_step=step)
        took = time.time() - t
        item = {"file": f, "seconds": round(took, 1), "timings": insp.timings, "rules": []}
        for r, col in zip(res, cols):
            gt_text = answers[f][col]
            gt = gt_text != "no violation"
            ref = label(r["rule"], gt_text) if gt else None
            row = {"rule": r["rule"], "name": r["name"], "gt": gt, "gt_reason": gt_text if gt else "",
                   "gt_types": ref["types"] if ref else [], "gt_severity": ref["severity"] if ref else None,
                   "gt_action": ref["action"] if ref else "", "score": round(r["score"], 4),
                   "threshold": r["threshold"], "pred": bool(r["violated"]), "severity": r.get("severity"),
                   "reason": r.get("reason"), "action": r.get("action"), "raw": r.get("raw")}
            row["action_covers"] = action_covers(row["action"], row["gt_types"]) if gt and row["pred"] else None
            item["rules"].append(row)
            log(f"  rule {r['rule']} {r['name']:<22} score {row['score']:.3f} / {row['threshold']:.3f} -> "
                f"{'VIOLATION' if row['pred'] else 'no':<9} | truth {'VIOLATION' if gt else 'no':<9} "
                f"=> {verdict(gt, row['pred'])}")
            if gt:
                log(f"      annotator: {gt_text}  [reference {row['gt_severity']}]")
            if row["pred"]:
                log(f"      app: {row['reason']} | severity {row['severity']}\n      action: {row['action']}")
        left = (time.time() - started) / n * (len(todo) - n)
        log(f"  {took:.0f}s | " + ", ".join(f"{s} {sec:.1f}s" for s, sec in insp.timings))
        log(f"  Progress: {n}/{len(todo)} images done, about {left / 60:.1f} min left")
        results.append(item)
        res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if results:
        meta = {"weights": "4-bit" if four else "16-bit", "gpu": gpu, "thresholds": th,
                "thresholds_from": th_from, "load_s": load_s}
        write_summary(results, meta, out)
        log(f"\nSummary: {out / 'summary.md'}")


if __name__ == "__main__":
    main()
