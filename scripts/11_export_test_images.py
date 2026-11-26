"""Save some test-split images as .jpg files, for trying out the demo app.

    python scripts/11_export_test_images.py

Writes test_images/ with 5 images per rule that the annotators marked as a
violation, plus 5 images with no violation at all. The file name says what
the annotators found, and answers.csv lists their written reasons, so the
app's output can be compared with the ground truth.

Only the official test split is used: the model never saw these images in
training. The dataset is for non-commercial use only.
"""

import csv
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Use the project's own Hugging Face cache (it holds the login token and the
# downloaded model and dataset), even when HF_HOME is not set.
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
sys.path.insert(0, str(ROOT))

from src.data import ground_truth, violation_reason  # noqa: E402
from src.rules import DATASET_ID, RULE_IDS, RULE_NAMES  # noqa: E402

PER_GROUP = 5
OUT = ROOT / "test_images"


def main():
    from datasets import load_dataset

    print("Loading the test split (downloads it the first time)...", flush=True)
    ds = load_dataset(DATASET_ID, split="test")
    gts = [ground_truth(r) for r in ds.remove_columns("image")]
    print(f"Test split: {len(ds)} images. Picking {PER_GROUP} per rule and {PER_GROUP} safe ones.", flush=True)
    rng = random.Random(0)

    picks = []  # (index, label for the file name)
    for k in RULE_IDS:
        idx = [i for i, g in enumerate(gts) if g[k]]
        picks += [(i, f"rule{k}_{RULE_NAMES[k].replace(' ', '-')}") for i in rng.sample(idx, PER_GROUP)]
    safe = [i for i, g in enumerate(gts) if not any(g.values())]
    picks += [(i, "safe") for i in rng.sample(safe, PER_GROUP)]

    OUT.mkdir(exist_ok=True)
    with open(OUT / "answers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "image_id"] + [f"rule_{k}_{RULE_NAMES[k]}" for k in RULE_IDS])
        for n, (i, label) in enumerate(picks, 1):
            row = ds[i]
            name = f"{label}_{row['image_id']}.jpg"
            row["image"].convert("RGB").save(OUT / name, quality=95)
            print(f"  [{n}/{len(picks)}] saved {name}", flush=True)
            reasons = [violation_reason(row.get(f"rule_{k}_violation")) if gts[i][k] else "no violation"
                       for k in RULE_IDS]
            w.writerow([name, row["image_id"]] + reasons)
    print(f"Saved {len(picks)} images and answers.csv in {OUT}")


if __name__ == "__main__":
    main()
