"""Plan step 3: score the severity and corrective actions written by a model.

    python scripts/10_eval_severity.py outputs/gen_run3_test.jsonl [outputs/gen_base_test.jsonl ...]

Input: files from 09_generate.py. Only true violations are scored for
severity and action (the reference label exists only for them):

  says Yes         the model confirms the violation in its written answer
  severity given   it states a level (High / Medium / Low)
  severity acc.    stated level = reference level (over pairs where it says Yes)
  macro-F1         F1 per level (High, Medium, Low), averaged
  action match     the action covers the reference violation type(s): for
                   rule 1 the share of missing PPE items whose action is
                   named; for rules 2-4 whether the right action is named
  exact action     the action text is exactly the reference text

If the file also has non-violation pairs (--also-negatives), the share the
model correctly answers "No" is shown too. Writes <file>.severity.csv.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rules import RULE_IDS, RULE_NAMES  # noqa: E402
from src.severity import LEVELS  # noqa: E402

# Words that show an action addresses a violation type.
ACTION_KEYS = {
    "no_harness": r"harness|fall arrest|guardrail|safety net",
    "unprotected_edge": r"guardrail|fence|barricade|barrier",
    "blind_spot": r"swing|blind spot|signal person|out of the|stop the excavator",
    "no_hard_hat": r"hard ?hat|helmet",
    "no_hi_vis_vest": r"vest|high[- ]visibility|reflective",
    "no_eye_face": r"glasses|face shield|goggle|eye",
    "no_safety_shoes": r"footwear|shoes|boots",
    "improper_clothing": r"long pants|shirt|shoulders|clothing|clothes",
    "ppe_unspecified": r"ppe|hard hat|clothing|footwear",
}


def norm(text):
    return re.sub(r"\W+", " ", (text or "").lower()).strip()


def score(rows):
    pos = [r for r in rows if r["gt_violation"]]
    neg = [r for r in rows if not r["gt_violation"]]
    yes = [r for r in pos if r["pred"]["violated"]]
    given = [r for r in yes if r["pred"]["severity"] in LEVELS]
    correct = sum(1 for r in yes if r["pred"]["severity"] == r["gt_severity"])
    f1s = []
    for lvl in LEVELS:
        tp = sum(1 for r in yes if r["pred"]["severity"] == lvl and r["gt_severity"] == lvl)
        fp = sum(1 for r in yes if r["pred"]["severity"] == lvl and r["gt_severity"] != lvl)
        fn = sum(1 for r in yes if r["pred"]["severity"] != lvl and r["gt_severity"] == lvl)
        if tp + fn:  # level present in the reference
            p = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn)
            f1s.append(2 * p * rec / (p + rec) if p + rec else 0.0)
    cover = []
    for r in yes:
        act = r["pred"]["action"] or ""
        hits = [bool(re.search(ACTION_KEYS[t], act, re.I)) for t in r["gt_types"]]
        cover.append(sum(hits) / len(hits) if hits else 0.0)
    exact = sum(1 for r in yes if norm(r["pred"]["action"]) == norm(r["gt_action"]))
    pct = lambda a, b: 100.0 * a / b if b else float("nan")
    return {
        "pairs": len(pos),
        "says_yes_%": pct(len(yes), len(pos)),
        "severity_given_%": pct(len(given), len(yes)),
        "severity_acc_%": pct(correct, len(yes)),
        "severity_macro_f1": sum(f1s) / len(f1s) if f1s else float("nan"),
        "action_match_%": pct(sum(cover), len(yes)),
        "exact_action_%": pct(exact, len(yes)),
        "no_violation_pairs": len(neg),
        "says_no_on_negatives_%": pct(sum(1 for r in neg if r["pred"]["violated"] is False), len(neg)),
    }


def show(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    print(f"\n{path}   ({rows[0].get('adapter', '?') if rows else '?'})")
    cols = ["pairs", "says_yes_%", "severity_given_%", "severity_acc_%", "severity_macro_f1",
            "action_match_%", "exact_action_%"]
    head = ["Rule", "Pairs", "Says Yes", "Sev. given", "Sev. acc.", "Sev. F1", "Action", "Exact"]
    print(f"{head[0]:<24}" + "".join(f"{h:>11}" for h in head[1:]))
    out = []
    for k in list(RULE_IDS) + ["all"]:
        sub = rows if k == "all" else [r for r in rows if r["rule"] == k]
        s = score(sub)
        name = "All rules" if k == "all" else f"{k} {RULE_NAMES[k]}"
        cells = [f"{s['pairs']:>11}"] + [f"{s[c]:>11.1f}" if c != "severity_macro_f1" else f"{s[c]:>11.3f}"
                                         for c in cols[1:]]
        print(f"{name:<24}" + "".join(cells))
        out.append({"rule": name, **s})
    pos_yes = [r for r in rows if r["gt_violation"] and r["pred"]["violated"]]
    conf = Counter((r["gt_severity"], r["pred"]["severity"] or "none") for r in pos_yes)
    print("\nSeverity confusion (rows = reference, columns = model):")
    print(f"{'':<10}" + "".join(f"{c:>9}" for c in list(LEVELS)[::-1] + ["none"]))
    for g in list(LEVELS)[::-1]:
        print(f"{g:<10}" + "".join(f"{conf[(g, c)]:>9}" for c in list(LEVELS)[::-1] + ["none"]))
    allneg = score(rows)
    if allneg["no_violation_pairs"]:
        print(f"\nNon-violation pairs: {allneg['no_violation_pairs']}, answered 'No': "
              f"{allneg['says_no_on_negatives_%']:.1f}%")
    csv_path = Path(path).with_suffix(".severity.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"Saved {csv_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    for p in ap.parse_args().files:
        show(p)


if __name__ == "__main__":
    main()
