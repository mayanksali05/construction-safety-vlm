"""Dataset helpers shared by the scripts."""

import json

from .rules import RULE_IDS


def has_violation(value):
    """True if a rule_k_violation field records a violation.

    The dataset card says the field is null when there is no violation and
    an object with `bounding_box` and `reason` when there is one. Depending
    on how the `datasets` library decodes it, "no violation" can also arrive
    as a dict whose values are all empty, or as a string. All are handled.
    """
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in {"null", "none", "nan"}:
            return False
        try:
            return has_violation(json.loads(text))
        except (ValueError, TypeError):
            return True  # non-empty free text
    if isinstance(value, dict):
        return any(_non_empty(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_non_empty(v) for v in value)
    return bool(value)


def _non_empty(v):
    if v is None:
        return False
    if isinstance(v, str):
        return v.strip() != ""
    if isinstance(v, (list, tuple, dict)):
        return len(v) > 0
    return True


def violation_reason(value):
    """The annotator's reason text, or '' if absent."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return value
    if isinstance(value, dict):
        return value.get("reason") or ""
    return ""


def ground_truth(example):
    """{rule_id: bool} for one dataset row."""
    return {k: has_violation(example.get(f"rule_{k}_violation")) for k in RULE_IDS}


def boxes_of(value):
    """List of [x1, y1, x2, y2] boxes (coordinates 0-1) from any form the
    dataset uses: None, a dict with 'bounding_box', a list of boxes, one flat
    box, or a JSON string of any of these. Boxes with no area are dropped."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            return boxes_of(json.loads(value))
        except (ValueError, TypeError):
            return []
    if isinstance(value, dict):
        return boxes_of(value.get("bounding_box"))
    if isinstance(value, (list, tuple)):
        if len(value) == 4 and all(isinstance(x, (int, float)) for x in value):
            x1, y1, x2, y2 = (min(1.0, max(0.0, float(x))) for x in value)
            return [[x1, y1, x2, y2]] if (x2 > x1 and y2 > y1) else []
        out = []
        for b in value:
            out.extend(boxes_of(b))
        return out
    return []
