from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

SAM_WEIGHTS = Path(__file__).resolve().parent / "models" / "sam2.1_t.pt"
TYPE_A, TYPE_B, TYPE_C = 0, 1, 2

MAX_SIDE = 1024          # SAM works at 1024 px; smaller copy = same result, far less memory
DARK_RATIO = 0.48        # brightness / brightest screws below this -> black screw
LONG_RATIO = 2.85        # length / head diameter at or above this -> long screw
REFERENCE_PERCENTILE = 90

# Mask-merging rule parameters, as fractions of the image or of the head diameter.
MIN_AREA_FRAC = 0.0003   # rule 1: ignore specks ...
MAX_AREA_FRAC = 0.05     # ... and big background regions
MIN_FILL = 0.22          # rule 2: an "X" of two crossing screws fills its rotated box poorly
CONTAIN_FRAC = 0.75      # rule 3: drop a mask that lies mostly inside a larger one
COMPACT_ASPECT = 1.8     # below this aspect ratio a mask is "compact" (a head seen from above)
HEAD_RATIO = 1.6         # one end this much wider than the shank = a head
HEAD_MIN_FILL = 0.55
MAX_WIDTH_RATIO = 1.3    # nothing wider than 1.3 heads is a single screw
MAX_HEAD_RATIO = 1.4
ATTACH_DIST = 0.8        # rule 5: head-to-shank attachment distance (x head size)
ATTACH_LATERAL = 0.6
JOIN_ANGLE_DEG = 8.0     # rule 6: collinear shank pieces
JOIN_LATERAL = 0.5
JOIN_GAP = 1.0
FRAGMENT_FRAC = 0.45     # rule 7: drop compact pieces much smaller than a head


@dataclass
class Part:
    """One candidate mask and its rotated-box geometry."""
    mask: np.ndarray
    area: int
    center: np.ndarray
    axis: np.ndarray       # unit vector along the long side
    length: float
    width: float
    fill: float            # mask area / rotated-box area
    bbox: tuple[int, int, int, int]
    head_end: int = 0      # +1 / -1 if a wide head was found at that end, 0 if none
    kind: str = "elongated"  # "elongated" or "compact"

    @property
    def aspect(self) -> float:
        return self.length / max(self.width, 1.0)

    @property
    def size(self) -> float:
        return max(self.length, self.width)

    def endpoint(self, sign: int) -> np.ndarray:
        return self.center + sign * self.axis * self.length / 2


# --------------------------------------------------------------------------- model
def load_sam() -> SAM:
    """Load SAM 2.1 tiny (downloaded by Ultralytics if models/sam2.1_t.pt is missing)."""
    model = SAM(str(SAM_WEIGHTS) if SAM_WEIGHTS.is_file() else "sam2.1_t.pt")
    # A tiny warm-up call creates the predictor object used by segment_everything(). A single point
    # prompt is enough for that and takes under a second; an unprompted call would run the full
    # "segment everything" pass on the blank image and take ~35 s.
    model.predict(np.zeros((64, 64, 3), np.uint8), points=[[32, 32]], labels=[1], imgsz=1024, device="cpu",
                  verbose=False)
    return model


def segment_everything(model: SAM, image: np.ndarray) -> np.ndarray:
    """Return all SAM masks (N x H x W bool) from a 32 x 32 grid of point prompts."""
    result = model.predictor(image, points_stride=32, points_batch_size=16,
                             conf_thres=0.6, stability_score_thresh=0.8)[0]
    if result.masks is None or len(result.masks) == 0:
        return np.zeros((0, *image.shape[:2]), bool)
    return result.masks.data.cpu().numpy().astype(bool)


# --------------------------------------------------------------------------- geometry helpers
def make_part(mask: np.ndarray) -> Part | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    if w >= h:
        length, width, theta = w, h, np.deg2rad(ang)
    else:
        length, width, theta = h, w, np.deg2rad(ang + 90)
    part = Part(mask=mask, area=len(xs), center=np.array([cx, cy]),
                axis=np.array([np.cos(theta), np.sin(theta)]),
                length=float(max(length, 1.0)), width=float(max(width, 1.0)),
                fill=float(len(xs) / max(1.0, length * width)),
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    part.head_end = find_head_end(pts, part)
    return part


def find_head_end(pts: np.ndarray, part: Part) -> int:
    """+1 / -1 if one end of the mask is clearly wider than the middle (a head), else 0."""
    if part.length / part.width < 1.6:
        return 0
    rel = pts - part.center
    t = rel @ part.axis
    n = rel @ np.array([-part.axis[1], part.axis[0]])
    bins = np.linspace(-part.length / 2, part.length / 2, 11)
    widths = []
    for a, b in zip(bins[:-1], bins[1:]):
        sel = (t >= a) & (t < b)
        widths.append(float(n[sel].max() - n[sel].min()) if sel.sum() > 2 else 0.0)
    widths = np.array(widths)
    core = np.median(widths[2:-2]) if np.any(widths[2:-2] > 0) else np.median(widths)
    lo, hi = widths[:2].max(), widths[-2:].max()
    if max(lo, hi) < HEAD_RATIO * max(core, 1.0):
        return 0
    return 1 if hi >= lo else -1


def overlap(a: Part, b: Part) -> int:
    x1, y1 = max(a.bbox[0], b.bbox[0]), max(a.bbox[1], b.bbox[1])
    x2, y2 = min(a.bbox[2], b.bbox[2]), min(a.bbox[3], b.bbox[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return int(np.count_nonzero(a.mask[y1:y2, x1:x2] & b.mask[y1:y2, x1:x2]))


def bbox_gap(a: Part, b: Part) -> float:
    dx = max(0, max(a.bbox[0], b.bbox[0]) - min(a.bbox[2], b.bbox[2]))
    dy = max(0, max(a.bbox[1], b.bbox[1]) - min(a.bbox[3], b.bbox[3]))
    return float(np.hypot(dx, dy))


def join(a: Part, b: Part) -> Part:
    return make_part(a.mask | b.mask)


# --------------------------------------------------------------------------- merging rules
def merge_masks(masks: np.ndarray) -> tuple[list[Part], float | None]:
    """Apply rules 1-7. Returns (one Part per screw, head diameter in pixels or None)."""
    if len(masks) == 0:
        return [], None
    image_area = float(masks[0].shape[0] * masks[0].shape[1])

    # Rule 1: size filter.
    parts = []
    for m in masks:
        if MIN_AREA_FRAC <= m.sum() / image_area <= MAX_AREA_FRAC:
            p = make_part(m)
            if p is not None:
                parts.append(p)

    # Scale of this image: median size of well-filled compact blobs (screw heads).
    heads = [p.size for p in parts if p.aspect < COMPACT_ASPECT and p.fill >= HEAD_MIN_FILL]
    head_px = float(np.median(heads)) if heads else None
    max_width = MAX_WIDTH_RATIO * head_px if head_px else float("inf")

    # Rule 2: drop masks covering several screws.
    def is_multi(p: Part) -> bool:
        return ((p.aspect >= COMPACT_ASPECT and p.fill < MIN_FILL) or p.width > max_width
                or (p.aspect < COMPACT_ASPECT and head_px is not None and p.size > MAX_HEAD_RATIO * head_px))
    parts = [p for p in parts if not is_multi(p)]

    # Rule 3: drop nested duplicates (largest first).
    parts.sort(key=lambda p: -p.area)
    kept: list[Part] = []
    for p in parts:
        if not any(overlap(p, k) >= CONTAIN_FRAC * p.area for k in kept):
            kept.append(p)
    for p in kept:
        p.kind = "compact" if p.aspect < COMPACT_ASPECT else "elongated"

    # Rule 4: join touching compact pieces (hex head + washer).
    changed = True
    while changed:
        changed = False
        compact = [p for p in kept if p.kind == "compact"]
        for i, a in enumerate(compact):
            for b in compact[i + 1:]:
                if bbox_gap(a, b) <= 0.1 * max(a.size, b.size) and \
                        np.linalg.norm(a.center - b.center) <= 0.9 * max(a.size, b.size):
                    m = join(a, b)
                    if head_px and m.size > MAX_HEAD_RATIO * head_px:
                        continue
                    m.kind = "compact" if m.aspect < COMPACT_ASPECT else "elongated"
                    kept = [k for k in kept if k is not a and k is not b] + [m]
                    changed = True
                    break
            if changed:
                break

    # Rule 5: attach a head to the end of a headless shank lying on its axis (closest first).
    heads_only = [p for p in kept if p.kind == "compact"]
    pairs = []
    for h in heads_only:
        for s in kept:
            if s.kind != "elongated" or s.head_end != 0:
                continue
            for sign in (1, -1):
                dist = np.linalg.norm(h.center - s.endpoint(sign))
                rel = h.center - s.center
                lateral = abs(rel @ np.array([-s.axis[1], s.axis[0]]))
                along = sign * (rel @ s.axis)
                if dist <= ATTACH_DIST * h.size and lateral <= ATTACH_LATERAL * h.size and along >= 0.3 * s.length:
                    pairs.append((dist, h, s))
    used: set[int] = set()
    for _, h, s in sorted(pairs, key=lambda t: t[0]):
        if id(h) in used or id(s) in used:
            continue
        m = join(h, s)
        if m.width > max_width:
            continue
        m.kind = "elongated"
        kept = [k for k in kept if k is not h and k is not s] + [m]
        used.update({id(h), id(s)})

    # Rule 6: join two shank pieces on the same axis.
    changed = True
    while changed:
        changed = False
        shanks = [p for p in kept if p.kind == "elongated"]
        for i, a in enumerate(shanks):
            for b in shanks[i + 1:]:
                if a.head_end and b.head_end:
                    continue
                if abs(float(a.axis @ b.axis)) < np.cos(np.deg2rad(JOIN_ANGLE_DEG)):
                    continue
                normal = np.array([-a.axis[1], a.axis[0]])
                if abs((b.center - a.center) @ normal) > JOIN_LATERAL * max(a.width, b.width):
                    continue
                gap = abs((b.center - a.center) @ a.axis) - (a.length + b.length) / 2
                if gap > JOIN_GAP * max(a.width, b.width) or gap < -0.3 * min(a.length, b.length):
                    continue
                m = join(a, b)
                if m.width > max_width:
                    continue
                m.kind = "elongated"
                kept = [k for k in kept if k is not a and k is not b] + [m]
                changed = True
                break
            if changed:
                break

    # Rule 7: drop compact fragments much smaller than a head.
    if head_px:
        kept = [p for p in kept if not (p.kind == "compact" and p.size < FRAGMENT_FRAC * head_px)]
    return kept, head_px


# --------------------------------------------------------------------------- classification
def mask_shape_and_brightness(image: np.ndarray, mask: np.ndarray) -> tuple[float, float, float] | None:
    """(length, width, 75th-percentile HSV brightness) of one screw mask."""
    m = mask.astype(np.uint8)
    if m.sum() < 20:
        return None
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    _, (w, h), _ = cv2.minAreaRect(np.vstack(contours))
    brightness = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[mask][:, 2].astype(float)
    return float(max(w, h)), float(max(1.0, min(w, h))), float(np.percentile(brightness, 75))


def detect_screws(model: SAM, image: np.ndarray) -> list[tuple[int, float, float, float, float]]:
    """Detect and classify screws. Returns [(class_id, x1, y1, x2, y2), ...] in original pixels."""
    full_h, full_w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(full_h, full_w))
    if scale < 1.0:
        image = cv2.resize(image, (round(full_w * scale), round(full_h * scale)), interpolation=cv2.INTER_AREA)

    screws, head_px = merge_masks(segment_everything(model, image))
    measured = []
    for p in screws:
        feats = mask_shape_and_brightness(image, p.mask)
        if feats is not None:
            measured.append((p, *feats))

    # Brightness is judged relative to the brightest screws in the same image.
    values = [v for *_, v in measured]
    reference = (float(np.percentile(values, REFERENCE_PERCENTILE)) if len(values) >= 3 else 0.0) or 255.0

    detections, heads_only = [], []
    for p, length, width, v in measured:
        if v / reference < DARK_RATIO:
            cls = TYPE_C
        else:
            cls = TYPE_A if length / (head_px or width) >= LONG_RATIO else TYPE_B
        if p.kind == "compact" and cls != TYPE_C:
            heads_only.append(p)  # only the head is visible: length cannot be measured
        else:
            detections.append((cls, p))

    # A silver head without a visible shank gets the most common silver type in the image.
    silver = [c for c, _ in detections if c in (TYPE_A, TYPE_B)]
    majority = max((TYPE_A, TYPE_B), key=silver.count) if silver else TYPE_A
    detections += [(majority, p) for p in heads_only]

    inv = 1.0 / scale
    return [(cls, p.bbox[0] * inv, p.bbox[1] * inv, min(full_w, p.bbox[2] * inv), min(full_h, p.bbox[3] * inv))
            for cls, p in detections]
