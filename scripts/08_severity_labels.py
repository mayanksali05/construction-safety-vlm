"""Plan step 3: write the severity / corrective-action label of every violation.

    python scripts/08_severity_labels.py

Output (outputs/severity/):
  labels.csv      one row per violation (split, image_id, rule, reason,
                  types, severity, action, basis)
  summary.csv     number of violations per type and severity, per split
  mapping.csv     the approved mapping table (type -> severity -> action -> basis)

The labels come from src/severity.py; edit SEVERITY there to change a level.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import has_violation, violation_reason  # noqa: E402
from src.rules import DATASET_ID, RULE_IDS  # noqa: E402
from src.severity import SEVERITY, TYPES, label  # noqa: E402


def main():
    from datasets import load_dataset

    out = ROOT / "outputs" / "severity"
    out.mkdir(parents=True, exist_ok=True)
    rows, counts = [], Counter()
    for split in ("train", "test"):
        meta = load_dataset(DATASET_ID, split=split).remove_columns("image")
        for ex in meta:
            for k in RULE_IDS:
                v = ex.get(f"rule_{k}_violation")
                if not has_violation(v):
                    continue
                reason = violation_reason(v)
                lab = label(k, reason)
                rows.append([split, ex["image_id"], k, reason, "+".join(lab["types"]),
                             lab["severity"], lab["action"], lab["basis"]])
                counts[(split, "severity", lab["severity"])] += 1
                for t in lab["types"]:
                    counts[(split, "type", t)] += 1

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "image_id", "rule", "reason", "types", "severity", "action", "basis"])
        w.writerows(rows)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["what", "value", "train", "test", "total"])
        for what, keys in (("type", list(TYPES)), ("severity", ["High", "Medium", "Low"])):
            for key in keys:
                a, b = counts[("train", what, key)], counts[("test", what, key)]
                w.writerow([what, key, a, b, a + b])
    with open(out / "mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "rule", "name", "severity", "corrective_action", "basis"])
        for key, t in TYPES.items():
            w.writerow([key, t["rule"], t["name"], SEVERITY[key], t["action"], t["basis"]])

    print(f"{len(rows)} violations labelled -> {out}")
    for s in ("High", "Medium", "Low"):
        print(f"  {s:<7} train {counts[('train', 'severity', s)]:>4}  test {counts[('test', 'severity', s)]:>4}")


if __name__ == "__main__":
    main()
