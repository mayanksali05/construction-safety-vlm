"""Plan step 3: severity level and corrective action for every violation.

Rule-based, approved by the guide (November 2026):
  - The violation type is read from the annotator's reason (for rule 1, which
    PPE item is missing; rules 2-4 have one type each).
  - Severity uses the OSHA severity assessment, Field Operations Manual
    (CPL 02-00-164), Chapter 6: High / Medium / Low by the most serious
    injury that could reasonably be expected.
  - The corrective action follows the OSHA construction standard (29 CFR
    1926) given in `basis`. Indian clauses are added in plan step 4.
  - If one reason names several missing items, the severity is the highest
    of them and the actions are listed from the most to the least severe.

To change a decision, edit SEVERITY below; nothing else needs to change.
"""

import re

LEVELS = ("Low", "Medium", "High")

# ---- the guide's decisions (one place) -------------------------------------
SEVERITY = {
    "no_harness": "High",
    "unprotected_edge": "High",
    "blind_spot": "High",
    "no_hard_hat": "High",       # report offered High or Medium; High chosen
    "no_hi_vis_vest": "Medium",  # report proposal for "no vest at night"
    "no_eye_face": "Medium",
    "no_safety_shoes": "Medium",
    "improper_clothing": "Low",
    "ppe_unspecified": "Medium",  # 2 reasons only; item not named
}

TYPES = {
    "no_harness": {
        "rule": 2, "name": "No safety harness when working at height",
        "action": "Stop work at height; provide guardrails or a safety net, or have the worker wear a "
                  "full-body harness tied to a secure anchorage.",
        "basis": "29 CFR 1926.501(b)(1)",
    },
    "unprotected_edge": {
        "rule": 3, "name": "Unprotected edge of a deep excavation",
        "action": "Install guardrails, fences or barricades along the excavation edge before work continues.",
        "basis": "29 CFR 1926.501(b)(7)(i)",
    },
    "blind_spot": {
        "rule": 4, "name": "Worker in the excavator's blind spot or operating radius",
        "action": "Stop the excavator; move the worker out of the swing radius and blind spot, barricade "
                  "the swing area and use a signal person when work nearby is necessary.",
        "basis": "OSHA Act Sec. 5(a)(1) (OSHA interpretation, 16 Jan 2003); 29 CFR 1926.602(a)(9)(ii)",
    },
    "no_hard_hat": {
        "rule": 1, "name": "No hard hat",
        "action": "Provide a hard hat and make the worker wear it in the work area.",
        "basis": "29 CFR 1926.100(a)",
    },
    "no_hi_vis_vest": {
        "rule": 1, "name": "No high-visibility vest (mostly at night)",
        "action": "Provide a high-visibility reflective vest and make the worker wear it at night and near "
                  "traffic or machines.",
        "basis": "29 CFR 1926.651(d); 29 CFR 1926.95(a)",
    },
    "no_eye_face": {
        "rule": 1, "name": "No eye or face protection when cutting, grinding, drilling or welding",
        "action": "Provide safety glasses or a face shield and make the worker use it while cutting, "
                  "grinding, drilling or welding.",
        "basis": "29 CFR 1926.102(a)(1)",
    },
    "no_safety_shoes": {
        "rule": 1, "name": "No toe-covering safety shoes",
        "action": "Make the worker wear closed, toe-covering safety footwear.",
        "basis": "29 CFR 1926.96",
    },
    "improper_clothing": {
        "rule": 1, "name": "Improper clothing (shorts, bare shoulders, clothes not worn properly)",
        "action": "Make the worker wear long pants and a shirt that covers the shoulders, worn properly.",
        "basis": "29 CFR 1926.95(a)",
    },
    "ppe_unspecified": {
        "rule": 1, "name": "Basic PPE missing (item not stated)",
        "action": "Make the worker wear the basic PPE required on site: hard hat, proper clothing and "
                  "safety footwear.",
        "basis": "29 CFR 1926.95(a)",
    },
}

# ---- reading the reason -----------------------------------------------------
# Annotators often mention an item to IDENTIFY a worker ("the worker with a
# red hard hat ... does not have long pants"). So an item counts as missing
# only when it is negated ("not", "no", "nor", "without" ... within the same
# sentence part) or when a wrong item is named (shorts, slippers, straw hat).
_NEG = r"(?:\bnot\b|n't\b|\bcannot\b|\bno\b|\bnone\b|\bnor\b|\bwithout\b|\bneither\b|\bmissing\b|\blacks?\b)"
_GAP = r"[^.;]{0,60}?"


def _neg(items):
    return re.compile(_NEG + _GAP + r"\b(?:" + items + r")", re.I)


_RULE1 = [
    ("no_hard_hat", [_neg(r"hard ?hats?|helmets?|head protection"), re.compile(r"\bstraw hats?\b", re.I)]),
    ("no_hi_vis_vest", [_neg(r"(?:high[- ]?visibility |reflective |retroreflective |safety )*vests?|"
                             r"high[- ]?visibility|reflective clothing")]),
    ("no_eye_face", [re.compile(r"face ?shields?|safety glasses|goggles?|(?:face|eye)s? (?:or (?:face|eye)s? )?"
                                r"protections?", re.I)]),
    ("no_safety_shoes", [re.compile(r"\bslippers?\b|\bsandals?\b|\bbarefoot\b|\bflip[- ]?flops?\b", re.I),
                         _neg(r"(?:safety |proper )?(?:shoes?|footwear|boots?)|cover(?:s|ing)? (?:the |their |his )?toes")]),
    ("improper_clothing", [re.compile(r"\bshorts\b|short pants|sleeveless|shirtless|topless|bare[- ]?(?:chest|"
                                      r"back|shoulders?)", re.I),
                           _neg(r"(?:a pair of )?long pants|trousers|clothes|cloth(?:ing)?|shirts?|jackets?|"
                                r"uniform|cover(?:s|ing)? (?:the |their |his )?(?:shoulders?|legs?|ankles?)"),
                           re.compile(r"(?:pants|trousers|shirt|clothes|jacket)[^.;]{0,45}?(?:not|n't|cannot) "
                                      r"(?:cover|protect)", re.I),
                           re.compile(r"(?:shirt|clothes|jacket|uniform)[^.;]{0,25}?properly", re.I)]),
]


def violation_types(rule_id, reason):
    """Violation type keys for one rule violation, most severe first."""
    if rule_id == 2:
        return ["no_harness"]
    if rule_id == 3:
        return ["unprotected_edge"]
    if rule_id == 4:
        return ["blind_spot"]
    text = reason or ""
    found = [key for key, patterns in _RULE1 if any(p.search(text) for p in patterns)]
    if not found:
        found = ["ppe_unspecified"]
    return sorted(found, key=lambda k: -LEVELS.index(SEVERITY[k]))


def label(rule_id, reason):
    """{'types', 'severity', 'action', 'basis'} for one rule violation."""
    types = violation_types(rule_id, reason)
    severity = max((SEVERITY[t] for t in types), key=LEVELS.index)
    action = " ".join(TYPES[t]["action"] for t in types)
    basis = "; ".join(dict.fromkeys(TYPES[t]["basis"] for t in types))
    return {"types": types, "severity": severity, "action": action, "basis": basis}
