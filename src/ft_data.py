"""Training data for fine-tuning: validation hold-out and balanced sampling.

Run 1 used build_examples() with its defaults.
Run 2 adds two options, both only for the rare rules (2, 3, 4):

  zoom_crops      The repeated copies of a violation image are no longer
                  identical. Copy 1 is the full image, copy 2 is the full
                  image mirrored, the others are zoomed-in crops around the
                  annotated violation box. No-violation examples get the same
                  share of mirrored images and crops, so "this is a crop"
                  can never be a hint for the answer.
  hard_negatives  Most of the no-violation examples are look-alike images
                  (for example an excavator with workers near it, but no
                  blind-spot violation) instead of random images.

The number of training examples is the same as in run 1, so the two runs
cost the same and differ only in what the examples look like.
"""

import hashlib
import math
import random
import re

from .data import boxes_of, has_violation, violation_reason
from .rules import RULE_IDS
from .severity import label as severity_label


def is_val(image_id, val_frac=0.1):
    """True if this train image belongs to the validation hold-out.

    Decided from a hash of the image id, so the split is the same on every
    machine and every run, with no file to keep in sync.
    """
    h = int(hashlib.md5(str(image_id).encode()).hexdigest(), 16)
    return (h % 1000) < int(round(val_frac * 1000))


def split_indices(image_ids, val_frac=0.1):
    """Row indices of the train split -> (fit, val)."""
    fit, val = [], []
    for i, image_id in enumerate(image_ids):
        (val if is_val(image_id, val_frac) else fit).append(i)
    return fit, val


def make_answer(violated, reason="", with_reasons=True, max_words=60, structured=None):
    """The text the model is trained to produce.

    The verdict comes first ("Yes" / "No"), so evaluation can read the first
    word and score its probability. For violations the annotator's reason
    follows, which teaches the model to explain itself.

    structured: a severity label (src/severity.py) for plan step 3. Then the
    answer is "Yes. Reason: <reason> Severity: <level>. Action: <action>".
    """
    if not violated:
        return "No."
    reason = " ".join((reason or "").split()[:max_words])
    if structured is not None:
        parts = ["Yes."]
        if with_reasons and reason:
            parts.append(f"Reason: {reason.rstrip('.')}.")
        parts.append(f"Severity: {structured['severity']}.")
        parts.append(f"Action: {structured['action']}")
        return " ".join(parts)
    return f"Yes. {reason}" if (with_reasons and reason) else "Yes."


# ---------------------------------------------------------------- run 2 ----

# Look-alike "no violation" images, found from the caption and the object
# boxes. Why these: on the validation hold-out, run 1's false alarms were
# almost all look-alikes by this definition (harness 18 of 22, edge 21 of
# 26, blind spot 4 of 5), although look-alikes are only 17-38% of the
# no-violation images.
_PEOPLE = re.compile(r"\b(worker|workers|person|people|man|men|operator)\b", re.I)
_HEIGHT = re.compile(
    r"\b(scaffold\w*|roof\w*|ladder\w*|height|elevated|platform\w*|beam\w*|column\w*|"
    r"formwork|structure\w*|level|ceiling|upper|top|climb\w*|edge)\b", re.I)
_EXCAVATION = re.compile(
    r"\b(excavat(?:ion|ions|ed)|pit\w*|trench\w*|hole\w*|retaining|slope\w*|underground|"
    r"deep|foundation\w*|shoring|edge|bottom|vertical|wall\w*)\b", re.I)


def is_hard_negative(row, rule_id):
    """True if a no-violation image looks like it could violate the rule."""
    caption = row.get("image_caption") or ""
    if rule_id == 2:   # people + something to stand on at height
        return bool(_PEOPLE.search(caption) and _HEIGHT.search(caption))
    if rule_id == 3:   # an excavation, trench, pit ...
        return bool(_EXCAVATION.search(caption))
    if rule_id == 4:   # an excavator and people
        return bool(boxes_of(row.get("excavator")) and _PEOPLE.search(caption))
    return False


HARD_NEGATIVE_RULES = (2, 3, 4)

# Boxes a no-violation crop is placed around, so it shows something relevant.
_NEG_ANCHORS = {
    2: ["worker_with_white_hard_hat", "rule_1_violation"],
    3: ["excavator"],
    4: ["excavator"],
}

_POSITION = re.compile(
    r"\b(left|right|middle|center|centre|top|bottom|background|foreground|corner|front|"
    r"behind|back|rear|upper|lower|far|near|side)\b", re.I)


def swap_left_right(text):
    """'on the left' <-> 'on the right', for mirrored images."""
    def repl(m):
        w = m.group(0)
        new = "right" if w.lower() == "left" else "left"
        return new.capitalize() if w[0].isupper() else new
    return re.sub(r"\b(left|right)\b", repl, text, flags=re.I)


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _nearest(box, others):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return min(others, key=lambda o: ((o[0] + o[2]) / 2 - cx) ** 2 + ((o[1] + o[3]) / 2 - cy) ** 2)


def crop_window(box, rng, lo=0.35, hi=0.7, margin=0.04):
    """A crop [x1, y1, x2, y2] (0-1) whose sides are `lo`-`hi` of the image,
    placed at random but always containing `box` (plus a margin). If the box
    is larger than that, the crop grows to fit it. box=None: anywhere."""
    s = rng.uniform(lo, hi)
    if box is None:
        x0, y0 = rng.uniform(0, 1 - s), rng.uniform(0, 1 - s)
        return [round(x0, 4), round(y0, 4), round(x0 + s, 4), round(y0 + s, 4)]
    out = []
    for a, b in ((box[0], box[2]), (box[1], box[3])):
        size = min(1.0, max(s, (b - a) + 2 * margin))
        low, high = max(0.0, b + margin - size), min(a - margin, 1.0 - size)
        if low <= high:
            start = rng.uniform(low, high)
        else:  # box touches the border: centre on it as well as possible
            start = min(max((a + b - size) / 2, 0.0), 1.0 - size)
        out.append((start, start + size))
    (x0, x1), (y0, y1) = out
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def apply_aug(image, aug, max_pixels, zoom_max=1.5):
    """Apply an example's crop / mirror to a PIL image.

    A crop is enlarged by up to `zoom_max` (never beyond max_pixels), so the
    small detail that matters (a harness, a person next to a machine) is
    shown bigger than in the full image.
    """
    if not aug:
        return image
    from PIL import Image, ImageOps

    crop = aug.get("crop")
    if crop:
        w, h = image.size
        left, top = int(crop[0] * w), int(crop[1] * h)
        right, bottom = max(int(round(crop[2] * w)), left + 28), max(int(round(crop[3] * h)), top + 28)
        image = image.crop((left, top, min(right, w), min(bottom, h)))
        w, h = image.size
        zoom = min(zoom_max, (max_pixels / (w * h)) ** 0.5)
        if zoom > 1.01:
            image = image.resize((int(w * zoom), int(h * zoom)), Image.BICUBIC)
    if aug.get("flip"):
        image = ImageOps.mirror(image)
    return image


def _aug_plan(n, repeat, rng):
    """Image treatment for n examples, in the same proportions as the copies
    of a violation image: 1 plain, 1 mirrored, (repeat - 2) crops."""
    kinds = ["plain", "flip"] + ["crop"] * (repeat - 2)
    plan = [kinds[j % repeat] for j in range(n)]
    rng.shuffle(plan)
    return plan


def build_examples(meta, indices, neg_ratio=2, min_pos=200, max_repeat=5,
                   with_reasons=True, seed=0, zoom_crops=False, hard_negatives=False,
                   hard_frac=0.7, structured=False):
    """Build (row index, rule id, answer, aug) training examples.

    The raw data is very unbalanced (about 3% of image-rule pairs are
    violations). For each rule we therefore:
      - keep every violation image, repeated so that rare rules reach about
        `min_pos` examples (at most `max_repeat` copies each), and
      - sample `neg_ratio` non-violation images per violation example.

    aug is None (the image as it is) or {"crop": [x1, y1, x2, y2] or None,
    "flip": bool}. See the module docstring for zoom_crops / hard_negatives;
    hard_frac is the share of no-violation examples taken from look-alikes.
    structured=True adds severity and corrective action to every "Yes"
    answer (plan step 3), from the annotator's original reason.

    meta: list of dataset rows without the image column, indexed by row.
    Returns (examples, stats).
    """
    rng = random.Random(seed)
    examples, stats = [], {}
    for k in RULE_IDS:
        field = f"rule_{k}_violation"
        pos = [i for i in indices if has_violation(meta[i].get(field))]
        pos_set = set(pos)
        neg = [i for i in indices if i not in pos_set]
        repeat = min(max_repeat, max(1, math.ceil(min_pos / len(pos)))) if pos else 0
        n_neg = min(len(neg), neg_ratio * len(pos) * repeat)
        counts = {"plain": 0, "flip": 0, "crop": 0}
        zoom = zoom_crops and repeat >= 2

        # ----- violation examples -----
        if not zoom:
            for i in pos * repeat:
                reason = violation_reason(meta[i].get(field))
                sl = severity_label(k, reason) if structured else None
                examples.append((i, k, make_answer(True, reason, with_reasons, structured=sl), None))
            counts["plain"] += len(pos) * repeat
        else:
            for i in pos:
                reason = violation_reason(meta[i].get(field))
                sl = severity_label(k, reason) if structured else None
                boxes = boxes_of(meta[i].get(field))
                for kind in ["plain", "flip"] + ["crop"] * (repeat - 2):
                    if kind == "crop" and not boxes:  # nothing to zoom in on
                        kind = "flip" if rng.random() < 0.5 else "plain"
                    if kind == "plain":
                        examples.append((i, k, make_answer(True, reason, with_reasons, structured=sl), None))
                    elif kind == "flip":
                        examples.append((i, k, make_answer(True, swap_left_right(reason), with_reasons, structured=sl),
                                         {"crop": None, "flip": True}))
                    else:
                        target = _union(boxes)
                        if k == 4:  # keep the excavator in view, or the crop makes no sense
                            exc = boxes_of(meta[i].get("excavator"))
                            if exc:
                                target = _union([target, _nearest(target, exc)])
                        flip = rng.random() < 0.5
                        # A crop changes where things are, so a reason that
                        # names a position ("on the left") is left out.
                        text = "" if _POSITION.search(reason) else reason
                        examples.append((i, k, make_answer(True, text, with_reasons, structured=sl),
                                         {"crop": crop_window(target, rng), "flip": flip}))
                    counts[kind] += 1

        # ----- no-violation examples -----
        n_hard = 0
        if hard_negatives and k in HARD_NEGATIVE_RULES:
            pool = [i for i in neg if is_hard_negative(meta[i], k)]
            hard = rng.sample(pool, min(len(pool), int(round(hard_frac * n_neg))))
            n_hard = len(hard)
            hard_set = set(hard)
            rest = [i for i in neg if i not in hard_set]
            chosen = hard + rng.sample(rest, n_neg - n_hard)
        else:
            chosen = rng.sample(neg, n_neg)
        if not zoom:
            examples += [(i, k, make_answer(False), None) for i in chosen]
        else:
            for i, kind in zip(chosen, _aug_plan(len(chosen), repeat, rng)):
                if kind == "plain":
                    aug = None
                elif kind == "flip":
                    aug = {"crop": None, "flip": True}
                else:
                    anchors = [b for f in _NEG_ANCHORS.get(k, []) for b in boxes_of(meta[i].get(f))]
                    anchor = rng.choice(anchors) if anchors else None
                    aug = {"crop": crop_window(anchor, rng), "flip": rng.random() < 0.5}
                examples.append((i, k, make_answer(False), aug))

        stats[k] = {"violation_images": len(pos), "copies_each": repeat,
                    "violation_examples": len(pos) * repeat, "no_violation_examples": n_neg,
                    "violation_plain_flip_crop": [counts["plain"], counts["flip"], counts["crop"]],
                    "lookalike_no_violation_examples": n_hard}
    return examples, stats
