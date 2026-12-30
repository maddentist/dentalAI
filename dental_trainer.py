"""
DentalAI Dual-Model YOLO11-seg Training & ONNX Export Pipeline.

This module downloads, converts, trains, evaluates, and exports two complementary Ultralytics
YOLO11 instance-segmentation models from the Hugging Face DENTEX panoramic radiograph
dataset (`ibrahimhamamci/DENTEX`) for client-side inference in DentalAI's Blazor/WinUI app:

1. `fdi` (`teeth_fdi_seg.onnx`, 32 classes, default imgsz=640):
   Segments every permanent tooth and classifies its FDI number (11-18, 21-28, 31-38, 41-48).
   IMPORTANT: Standard Ultralytics `fliplr` MUST remain 0.0 for FDI training because blind
   mirroring swaps left and right dental quadrants (Q1 <-> Q2, Q4 <-> Q3). Instead, Tier 1
   generates offline anatomically mirrored training pairs (`*_mirror.png` + remapped labels)
   exclusively in the `train` split, safely doubling effective FDI training data with zero
   validation leakage.

2. `disease` (`disease_seg.onnx`, 4 classes, default imgsz=1024):
   Segments dental pathologies (`Impacted`, `Caries`, `Periapical Lesion`, `Deep Caries`).
   Trained at higher resolution (1024px) to preserve small interproximal caries and periapical
   radiolucencies; horizontal flipping (`fliplr=0.5`) is safe here because pathologies are
   left/right symmetric. Supports cross-task weight transfer (`init_from_fdi=True`) so the
   pathology detector starts from learned panoramic dental anatomy instead of generic COCO weights.

Tier 1 Accuracy Upgrades (Kaggle `GPU T4 x2` & ONNX Runtime Web friendly):
    - Anatomically valid horizontal-flip mirroring for FDI (`1x <-> 2x`, `4x <-> 3x`).
    - Iterative multi-label stratified train/val splitting (balanced rare pathologies & wisdom teeth).
    - Semi-supervised FDI pseudo-labeling over DENTEX's ~2,969 extra `training_data` panoramic
      X-rays (`unlabelled`, `quadrant`, `quadrant-enumeration-disease`) with strict anatomical
      plausibility gating and zero leakage from `validation_data` or `test_data`.
    - Cross-task `fdi -> disease` backbone weight transfer + `yolo11m-seg` Kaggle preset.
    - Post-training per-class `AP50` and optimal F1 confidence threshold reporting (`*_eval_report.json`).

The trained `.onnx` exports use fixed static input shapes (`dynamic=False`, `opset=12`,
`simplify=True`) so they run directly in ONNX Runtime Web (WebGPU / WASM) inside
`DentalInferenceService.cs` + `yoloInterop.js`.

Usage:
    - Locally: `python dental_trainer.py` (interactive CLI menu) or via `train.bat`.
    - On Kaggle: Pulled directly from GitHub (`maddentist/dentalAI`, branch `master`) into
      `/kaggle/working/dental_dual_trainer.py` and invoked programmatically with `/tmp`
      working directories to stay within Kaggle's ~20 GB `/kaggle/working` quota.
"""

import json
import logging
import math
import os
import random
import shutil
import traceback
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from tqdm import tqdm
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)

# Module-level logger shared across all dataset, training, evaluation, and ONNX export stages.
log = logging.getLogger("DentalDualTrainer")

# ---------------------------------------------------------------------------
# Class Definitions & DENTEX Category Mappings
# ---------------------------------------------------------------------------

# Ordered 4 pathology class names matching DENTEX `category_id_3` (0..3) AND C# `PathologyKind`.
# Do not reorder without updating `DentalAnalysisModels.cs` and `DentalInferenceService.cs`.
DISEASE_CLASSES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]

# Maps DENTEX `category_id_1` (quadrant index 0..3) to the FDI tens digit (1..4):
#   0 -> Q1 (Upper Right), 1 -> Q2 (Upper Left), 2 -> Q3 (Lower Left), 3 -> Q4 (Lower Right).
FDI_QUADRANTS = {0: 1, 1: 2, 2: 3, 3: 4}

# Horizontal-flip quadrant swap table for panoramic radiographs:
# Mirroring a panoramic X-ray left-to-right swaps Upper Right <-> Upper Left (1 <-> 2)
# and Lower Left <-> Lower Right (3 <-> 4) while preserving each tooth's mesial-distal rank (1..8).
FDI_MIRROR_QUADRANTS = {1: 2, 2: 1, 3: 4, 4: 3}

# Canonical 32 permanent tooth FDI codes (11..18, 21..28, 31..38, 41..48).
# Must stay in exact 1:1 order with `DentalInferenceService.FdiClasses` in C#.
FDI_CLASSES = [f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)]

# Reverse lookup table mapping an FDI code string (e.g. "46") to its YOLO class index (0..31).
FDI_TO_IDX = {code: idx for idx, code in enumerate(FDI_CLASSES)}

# Supported panoramic radiograph image extensions when scanning DENTEX folders.
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# Filename prefix applied to every pseudo-labeled image/label written to `train/`
# so re-running pseudo-label generation cleanly replaces earlier pseudo-labels without touching GT.
PSEUDO_FILE_PREFIX = "pseudo_"


def map_disease_class(ann: dict) -> int | None:
    """
    Extracts and validates the pathology class index (0..3) from a DENTEX COCO annotation.

    Args:
        ann: Single annotation dictionary from the DENTEX `quadrant-enumeration-disease` JSON.

    Returns:
        Integer class index in `0..len(DISEASE_CLASSES)-1`, or `None` if missing/out of range.
    """
    cid = ann.get("category_id_3")
    if cid is None:
        return None
    try:
        cid = int(cid)
    except (TypeError, ValueError):
        return None
    return cid if 0 <= cid < len(DISEASE_CLASSES) else None


def map_fdi_class(ann: dict) -> int | None:
    """
    Converts DENTEX quadrant (`category_id_1`, 0..3) and tooth enumeration (`category_id_2`, 0..7)
    into a canonical 32-class FDI YOLO index (0..31).

    Args:
        ann: Single annotation dictionary from the DENTEX `quadrant_enumeration` JSON.

    Returns:
        Integer class index in `0..31` matching `FDI_CLASSES`, or `None` if invalid/incomplete.
    """
    q = ann.get("category_id_1")
    e = ann.get("category_id_2")
    if q is None or e is None:
        return None
    try:
        q = int(q)
        e = int(e)
    except (TypeError, ValueError):
        return None
    if q not in FDI_QUADRANTS or not (0 <= e <= 7):
        return None
    # DENTEX enumerates teeth 0..7 from midline outward; FDI numbers them 1..8.
    fdi_code = f"{FDI_QUADRANTS[q]}{e + 1}"
    return FDI_TO_IDX.get(fdi_code)


# ---------------------------------------------------------------------------
# Pure Tier 1 Helpers (Mirroring, Stratification, Pseudo-Label Filtering, Eval)
# ---------------------------------------------------------------------------
def mirror_fdi_class_idx(class_idx: int) -> int | None:
    """
    Maps a 32-class FDI YOLO index (`0..31`) to its anatomically valid horizontally mirrored
    counterpart (`1x <-> 2x`, `4x <-> 3x`).

    Args:
        class_idx: Original FDI class index in `0..31` matching `FDI_CLASSES`.

    Returns:
        Mirrored FDI class index in `0..31`, or `None` if `class_idx` is out of range.
    """
    if not isinstance(class_idx, int) or not (0 <= class_idx < len(FDI_CLASSES)):
        return None
    fdi_code = FDI_CLASSES[class_idx]
    quadrant = int(fdi_code[0])
    tooth_rank = fdi_code[1]
    mirrored_quadrant = FDI_MIRROR_QUADRANTS[quadrant]
    return FDI_TO_IDX[f"{mirrored_quadrant}{tooth_rank}"]


def format_yolo_seg_line(
    class_idx: int,
    polygon_xy: list[tuple[float, float]],
) -> str | None:
    """
    Formats a class index and list of normalized `(x, y)` polygon vertices into a single
    Ultralytics YOLO-seg label line (`<class_id> x1 y1 x2 y2 ... xn yn`).

    Args:
        class_idx: Non-negative integer class index.
        polygon_xy: Ordered polygon vertices in normalized `[0.0, 1.0]` image coordinates.
            Requires at least 3 vertices to define a valid closed polygon.

    Returns:
        Formatted YOLO-seg label line, or `None` if the polygon has fewer than 3 vertices or
        contains non-finite coordinates.
    """
    if class_idx < 0 or len(polygon_xy) < 3:
        return None

    coords: list[str] = []
    for raw_x, raw_y in polygon_xy:
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            return None
        px = max(0.0, min(1.0, float(raw_x)))
        py = max(0.0, min(1.0, float(raw_y)))
        coords.append(f"{px:.6f} {py:.6f}")

    return f"{class_idx} " + " ".join(coords)


def mirror_yolo_seg_line(line: str, remap_fdi: bool = True) -> str | None:
    """
    Horizontally mirrors a single YOLO-seg polygon label line (`x' = 1.0 - x`, `y' = y`) and
    optionally remaps its FDI class index (`1x <-> 2x`, `4x <-> 3x`).

    Args:
        line: Single YOLO-seg annotation line (`<class_id> x1 y1 x2 y2 ...`).
        remap_fdi: When True, translates the class index via `mirror_fdi_class_idx()`.
            Set False for symmetric tasks where class indices do not flip.

    Returns:
        Mirrored YOLO-seg label line, or `None` if the input line is malformed or has an
        invalid class index.
    """
    tokens = line.strip().split()
    # Minimum valid polygon line: 1 class token + 3 (x, y) pairs = 7 tokens, always odd.
    if len(tokens) < 7 or len(tokens) % 2 == 0:
        return None

    try:
        class_idx = int(tokens[0])
    except ValueError:
        return None

    if remap_fdi:
        mirrored_cls = mirror_fdi_class_idx(class_idx)
        if mirrored_cls is None:
            return None
        class_idx = mirrored_cls

    mirrored_pts: list[tuple[float, float]] = []
    try:
        for i in range(1, len(tokens), 2):
            orig_x = float(tokens[i])
            orig_y = float(tokens[i + 1])
            mirrored_pts.append((1.0 - orig_x, orig_y))
    except ValueError:
        return None

    return format_yolo_seg_line(class_idx, mirrored_pts)


def stratified_train_val_split(
    image_classes: dict[int, set[int]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[int], set[int]]:
    """
    Performs deterministic iterative multi-label stratification (Sechidis et al.) to partition
    annotated images into `train` and `val` sets while preserving per-class proportions —
    especially for rare pathologies (e.g., `Periapical Lesion`) and wisdom teeth (`18/28/38/48`).

    Algorithm:
        1. Compute the desired total validation image count and desired validation count per class.
        2. At each step, pick the rarest class that still has unassigned candidate images and
           positive remaining validation quota (breaking ties deterministically with `seed`).
        3. Among unassigned images containing that class, select the image that satisfies the
           most remaining positive class quotas (and minimizes overshooting already-filled classes).
        4. Assign it to `val` and decrement remaining quotas for every class present in that image.
        5. If `val` still has fewer images than the target total, fill remaining slots from the
           remaining pool in seeded random order.

    Args:
        image_classes: Mapping of `image_id -> set[class_id]` present in that image.
        val_ratio: Desired fraction of images placed in the validation split (`0.0 < val_ratio < 1.0`).
        seed: Random seed ensuring identical splits across machines and Kaggle runs.

    Returns:
        tuple[list[int], set[int]]: `(train_ids, val_ids)` partition of `image_classes.keys()`.
    """
    all_ids = sorted(image_classes.keys())
    total_images = len(all_ids)
    if total_images == 0:
        return [], set()
    if total_images == 1 or val_ratio <= 0.0:
        return list(all_ids), set()

    rng = random.Random(seed)
    target_val_total = max(1, min(total_images - 1, int(round(total_images * val_ratio))))

    # Step 1: Count image-level presence per class and compute floating-point validation quotas.
    class_to_imgs: dict[int, set[int]] = {}
    for img_id, cls_set in image_classes.items():
        for cls_id in cls_set:
            class_to_imgs.setdefault(cls_id, set()).add(img_id)

    desired_val_per_class: dict[int, float] = {
        cls_id: len(imgs) * val_ratio for cls_id, imgs in class_to_imgs.items()
    }

    # Shuffle candidate order once so all tie-breaks are reproducible and unbiased.
    shuffled_order = list(all_ids)
    rng.shuffle(shuffled_order)
    order_rank = {img_id: idx for idx, img_id in enumerate(shuffled_order)}

    unassigned = set(all_ids)
    val_ids: set[int] = set()

    # Step 2: Greedily assign images to validation prioritizing the rarest unfilled classes first.
    while len(val_ids) < target_val_total and unassigned:
        # Eligible classes still have positive remaining quota and >=1 unassigned image.
        eligible_classes = [
            cls_id
            for cls_id, quota in desired_val_per_class.items()
            if quota > 1e-9 and (class_to_imgs[cls_id] & unassigned)
        ]
        if not eligible_classes:
            break

        # Choose the class with the fewest remaining unassigned images (rarest first);
        # break ties by larger remaining quota, then deterministic class id.
        rarest_cls = min(
            eligible_classes,
            key=lambda c: (len(class_to_imgs[c] & unassigned), -desired_val_per_class[c], c),
        )

        candidates = list(class_to_imgs[rarest_cls] & unassigned)

        # Score each candidate image: prefer images that help the most unfilled classes
        # while avoiding overshooting classes whose validation quota is already met.
        def _candidate_score(img_id: int) -> tuple[float, int, int]:
            cls_in_img = image_classes[img_id]
            gain = sum(min(1.0, max(0.0, desired_val_per_class[c])) for c in cls_in_img)
            overshoot = sum(1 for c in cls_in_img if desired_val_per_class[c] <= 1e-9)
            return (-gain, overshoot, order_rank[img_id])

        chosen_img = min(candidates, key=_candidate_score)
        val_ids.add(chosen_img)
        unassigned.remove(chosen_img)

        for cls_id in image_classes[chosen_img]:
            desired_val_per_class[cls_id] -= 1.0

    # Step 3: Fill any remaining validation slots up to target_val_total deterministically.
    if len(val_ids) < target_val_total:
        remaining_ordered = [img_id for img_id in shuffled_order if img_id in unassigned]
        needed = target_val_total - len(val_ids)
        val_ids.update(remaining_ordered[:needed])

    train_ids = [img_id for img_id in shuffled_order if img_id not in val_ids]
    return train_ids, val_ids


def check_fdi_anatomical_plausibility(
    detections: list[dict[str, Any]],
    min_teeth: int = 12,
    min_quadrants: int = 3,
) -> tuple[bool, str]:
    """
    Validates that a set of unique FDI tooth predictions obeys basic panoramic dental anatomy
    before accepting an image as a semi-supervised pseudo-label.

    Anatomical checks performed (in normalized `[0, 1]` panoramic image coordinates):
        1. Minimum tooth count: at least `min_teeth` unique high-confidence teeth.
        2. Quadrant coverage: detections span at least `min_quadrants` of the 4 jaw quadrants.
        3. Vertical jaw separation: Upper arch (Q1 + Q2) mean centroid `cy` is strictly above
           Lower arch (Q3 + Q4) mean centroid `cy` (smaller `y` in image coordinates).
        4. Horizontal midline separation: Patient's right side (Q1 + Q4, viewer's left) has
           mean centroid `cx` strictly less than patient's left side (Q2 + Q3, viewer's right).

    Args:
        detections: Deduplicated list of prediction dicts, each containing at least
            `class_idx` (`0..31`), `cx` (`0..1`), and `cy` (`0..1`).
        min_teeth: Minimum number of unique teeth required to accept the X-ray.
        min_quadrants: Minimum distinct quadrants (`1..4`) required.

    Returns:
        tuple[bool, str]: `(True, "ok")` if anatomically consistent, else `(False, reason_code)`.
    """
    if len(detections) < min_teeth:
        return False, "too_few_teeth"

    quadrants_seen: set[int] = set()
    upper_ys: list[float] = []
    lower_ys: list[float] = []
    right_xs: list[float] = []  # Patient right = Q1 & Q4 = viewer left (smaller x)
    left_xs: list[float] = []   # Patient left  = Q2 & Q3 = viewer right (larger x)

    for det in detections:
        cls_idx = det["class_idx"]
        if not (0 <= cls_idx < len(FDI_CLASSES)):
            return False, "invalid_class_idx"
        quad = int(FDI_CLASSES[cls_idx][0])
        quadrants_seen.add(quad)

        cx = float(det["cx"])
        cy = float(det["cy"])
        if quad in (1, 2):
            upper_ys.append(cy)
        else:
            lower_ys.append(cy)

        if quad in (1, 4):
            right_xs.append(cx)
        else:
            left_xs.append(cx)

    if len(quadrants_seen) < min_quadrants:
        return False, "too_few_quadrants"

    # Upper arch must sit above lower arch on standard panoramic radiographs.
    if len(upper_ys) >= 2 and len(lower_ys) >= 2:
        if (sum(upper_ys) / len(upper_ys)) >= (sum(lower_ys) / len(lower_ys)):
            return False, "inverted_vertical_arches"

    # Patient's right (Q1/Q4) must appear on viewer's left (smaller x) of patient's left (Q2/Q3).
    if len(right_xs) >= 2 and len(left_xs) >= 2:
        if (sum(right_xs) / len(right_xs)) >= (sum(left_xs) / len(left_xs)):
            return False, "inverted_horizontal_quadrants"

    return True, "ok"


def filter_fdi_pseudo_detections(
    raw_detections: list[dict[str, Any]],
    min_conf: float = 0.65,
    min_teeth: int = 12,
    min_quadrants: int = 3,
) -> tuple[list[dict[str, Any]], str]:
    """
    Applies confidence thresholding, per-FDI-class deduplication, polygon validation, and
    anatomical plausibility gating to teacher model predictions for one unlabeled X-ray.

    Args:
        raw_detections: List of teacher predictions, each a dict with keys:
            `class_idx` (int), `conf` (float), `cx` (float), `cy` (float),
            `polygon` (list[tuple[float, float]]).
        min_conf: Minimum confidence required to retain a tooth prediction (default `0.65`).
        min_teeth: Minimum unique accepted teeth required to accept the whole X-ray.
        min_quadrants: Minimum distinct jaw quadrants required.

    Returns:
        tuple[list[dict], str]: `(kept_detections, reason)` where `kept_detections` is empty
        when the image is rejected, and `reason` is `"ok"` or a diagnostic rejection code.
    """
    # Step 1: Keep only high-confidence predictions with valid classes and >=3 polygon vertices,
    # keeping strictly the single highest-confidence prediction per FDI tooth number.
    best_by_class: dict[int, dict[str, Any]] = {}
    for det in raw_detections:
        cls_idx = int(det.get("class_idx", -1))
        conf = float(det.get("conf", 0.0))
        polygon = det.get("polygon") or []
        if conf < min_conf or not (0 <= cls_idx < len(FDI_CLASSES)) or len(polygon) < 3:
            continue

        prev = best_by_class.get(cls_idx)
        if prev is None or conf > float(prev["conf"]):
            best_by_class[cls_idx] = det

    deduped = [best_by_class[k] for k in sorted(best_by_class.keys())]

    # Step 2: Run anatomical consistency gate across the full jaw before accepting the image.
    is_valid, reason = check_fdi_anatomical_plausibility(
        deduped,
        min_teeth=min_teeth,
        min_quadrants=min_quadrants,
    )
    if not is_valid:
        return [], reason

    return deduped, "ok"


def discover_extra_fdi_images(
    raw_dir: Path,
    exclude_dirs: list[Path] | None = None,
) -> list[tuple[str, Path]]:
    """
    Discovers leak-free extra panoramic radiographs inside DENTEX's `training_data` subsets
    (`unlabelled`, `quadrant`, and `quadrant-enumeration-disease`) for semi-supervised FDI
    pseudo-labeling.

    Leakage safeguards:
        - Strictly excludes `validation_data/`, `test_data/`, `quadrant_enumeration/` (already
          labeled for FDI), and hidden checkpoint folders (e.g., `.ipynb_checkpoints`).
        - Prefixes every discovered path with its source subset tag (`unlbl`, `quad`, `dis`) so
          identically named DENTEX PNGs (e.g. `train_0.png` across subfolders) never collide.

    Args:
        raw_dir: Root directory containing the extracted DENTEX archive.
        exclude_dirs: Optional additional directory paths to exclude from discovery.

    Returns:
        list[tuple[str, Path]]: Deterministic sorted list of `(subset_tag, image_path)` pairs.
    """
    resolved_excludes = [p.resolve() for p in (exclude_dirs or [])]
    discovered: list[tuple[str, Path]] = []

    # Map DENTEX folder name keywords -> concise collision-free subset prefix.
    subset_rules = [
        ("unlabelled", "unlbl"),
        ("unlabeled", "unlbl"),
        ("quadrant-enumeration-disease", "dis"),
        ("quadrant_enumeration_disease", "dis"),
        ("quadrant", "quad"),
    ]

    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        parts_lower = [part.lower() for part in img_path.parts]

        # Skip hidden/notebook checkpoint folders and never touch validation or test data!
        if any(part.startswith(".") for part in parts_lower):
            continue
        if any("validation" in part or "test_data" in part or part == "test" for part in parts_lower):
            continue
        # Only pull from training_data subsets when training_data exists in the path hierarchy.
        if "training_data" not in parts_lower:
            continue

        # Skip the ground-truth FDI enumeration folder (exact match, not quadrant-enumeration-disease).
        if any(part in ("quadrant_enumeration", "quadrant-enumeration") for part in parts_lower):
            continue

        # Honor explicit caller exclusion directories if provided.
        resolved_img = img_path.resolve()
        if any(
            resolved_img == ex or ex in resolved_img.parents
            for ex in resolved_excludes
        ):
            continue

        # Identify which DENTEX training subset owns this X-ray.
        subset_tag = None
        for folder_key, tag in subset_rules:
            if any(part == folder_key for part in parts_lower):
                subset_tag = tag
                break

        if subset_tag is not None:
            discovered.append((subset_tag, img_path))

    return discovered


def compute_optimal_conf_thresholds(
    f1_curve: Any,
    conf_grid: Any,
    class_names: list[str],
    class_indices: list[int] | None = None,
) -> dict[str, dict[str, float]]:
    """
    Finds the confidence threshold that maximizes F1 score for each class from Ultralytics'
    validation F1-confidence curve matrix.

    Args:
        f1_curve: 2D array-like of shape `(num_eval_classes, num_bins)` containing F1 values
            across confidence thresholds.
        conf_grid: 1D array-like of length `num_bins` containing the confidence threshold axis
            (typically `np.linspace(0, 1, 1000)` in Ultralytics).
        class_names: Canonical ordered list of class names for the pipeline.
        class_indices: Optional list mapping row `i` of `f1_curve` to its canonical class index
            in `class_names` (matches Ultralytics `metrics.box.ap_class_index` when some classes
            have zero validation instances). Defaults to `range(len(f1_curve))`.

    Returns:
        dict[str, dict[str, float]]: Mapping of `class_name -> {"best_f1": float, "best_conf": float}`
        plus an `"_macro"` summary entry containing the mean optimal confidence across evaluated classes.
    """
    if f1_curve is None or conf_grid is None:
        return {}

    conf_list = [float(x) for x in conf_grid]
    if not conf_list:
        return {}

    rows = [list(row) for row in f1_curve]
    if not rows:
        return {}

    indices = (
        [int(i) for i in class_indices]
        if class_indices is not None
        else list(range(len(rows)))
    )

    report: dict[str, dict[str, float]] = {}
    best_confs: list[float] = []
    best_f1s: list[float] = []

    for row_idx, raw_scores in enumerate(rows):
        if row_idx >= len(indices):
            break
        cls_idx = indices[row_idx]
        if not (0 <= cls_idx < len(class_names)):
            continue
        scores = [float(v) for v in raw_scores]
        if len(scores) != len(conf_list) or not scores:
            continue

        # Locate the confidence bin that maximizes F1 for this class.
        best_bin = max(range(len(scores)), key=lambda b: scores[b])
        best_f1 = round(scores[best_bin], 4)
        best_conf = round(conf_list[best_bin], 4)

        report[class_names[cls_idx]] = {
            "best_f1": best_f1,
            "best_conf": best_conf,
        }
        best_confs.append(best_conf)
        best_f1s.append(best_f1)

    if best_confs:
        report["_macro"] = {
            "mean_best_f1": round(sum(best_f1s) / len(best_f1s), 4),
            "mean_best_conf": round(sum(best_confs) / len(best_confs), 4),
        }

    return report


def get_tier1_config(
    key: str,
    imgsz: int | None = None,
    model: str = "yolo11m-seg.pt",
) -> dict[str, Any]:
    """
    Returns the recommended Tier 1 Kaggle (`GPU T4 x2`) training configuration for `"fdi"` or
    `"disease"`, tuned for grayscale panoramic dental radiographs and client-side ONNX export.

    Key radiographic tuning choices:
        - `yolo11m-seg.pt`: Stronger representational capacity than `yolo11s-seg.pt` while staying
          compact (~45 MB ONNX) for ONNX Runtime Web.
        - `hsv_h=0.0, hsv_s=0.0`: Panoramic X-rays are grayscale; hue/saturation jitter adds noise.
        - `hsv_v=0.25`: Simulates realistic X-ray exposure / brightness variation across machines.
        - `cos_lr=True`: Smooth cosine learning-rate decay improves late-epoch convergence.
        - `init_from_fdi=True` (for `disease`): Transfers learned panoramic dental anatomy from
          the trained FDI model into the pathology detector instead of starting from generic COCO.

    Args:
        key: Pipeline identifier (`"fdi"` or `"disease"`).
        imgsz: Optional override for input image size. Defaults to `640` for `"fdi"` and `1024`
            for `"disease"` to match `DentalInferenceService.cs`.
        model: Base Ultralytics YOLO11-seg checkpoint filename (default `"yolo11m-seg.pt"`).

    Returns:
        dict[str, Any]: Complete hyperparameter dictionary accepted by `train_pipeline()`.

    Raises:
        ValueError: If `key` is not `"fdi"` or `"disease"`.
    """
    if key == "fdi":
        return {
            "model": model,
            "imgsz": imgsz if imgsz is not None else 640,
            "batch": 16,
            "epochs": 100,
            "patience": 25,
            "fliplr": 0.0,  # Offline anatomically remapped mirrors are generated in train/.
            "flipud": 0.0,
            "degrees": 5.0,
            "scale": 0.3,
            "mosaic": 0.0,
            "cos_lr": True,
            "close_mosaic": 10,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.25,
            "init_from_fdi": False,
        }

    if key == "disease":
        return {
            "model": model,
            "imgsz": imgsz if imgsz is not None else 1024,
            "batch": 8,
            "epochs": 150,
            "patience": 30,
            "fliplr": 0.5,  # Pathologies are left/right symmetric.
            "flipud": 0.0,
            "degrees": 5.0,
            "scale": 0.3,
            "mosaic": 0.2,
            "cos_lr": True,
            "close_mosaic": 15,
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.25,
            "init_from_fdi": True,  # Cross-task weight transfer: FDI dental anatomy -> Disease.
        }

    raise ValueError(f"Unknown pipeline key '{key}'. Expected 'fdi' or 'disease'.")


# ---------------------------------------------------------------------------
# Dual Pipeline Trainer
# ---------------------------------------------------------------------------
class DentalDualTrainer:
    """
    End-to-end manager for both the FDI tooth segmentation pipeline (`fdi`) and the
    dental pathology segmentation pipeline (`disease`).

    Attributes:
        raw_dir (Path): Directory holding raw downloaded DENTEX archives, JSONs, and PNGs.
        datasets_root (Path): Root folder where converted YOLO-seg datasets (`images/`, `labels/`,
            `data.yaml`) are written.
        exports_dir (Path): Output directory where final `.onnx` model artifacts and evaluation
            reports (`*_eval_report.json`) are copied.
        runs_dir (Path): Directory where Ultralytics training checkpoints (`weights/best.pt`) live.
        pipelines (dict): Per-pipeline metadata registry keyed by `"fdi"` and `"disease"`.
    """

    def __init__(
        self,
        raw_dir: str | Path = "data_raw",
        datasets_root: str | Path = "datasets",
        exports_dir: str | Path = "exports",
        runs_dir: str | Path = "runs/segment",
    ):
        """
        Initializes workspace paths and registers pipeline configurations.

        Args:
            raw_dir: Path where raw Hugging Face DENTEX files are downloaded/extracted.
            datasets_root: Path where transformed YOLO-seg datasets are generated.
            exports_dir: Path where final ONNX models and eval reports are saved.
            runs_dir: Directory where Ultralytics training checkpoints (`weights/best.pt`) are saved.
                Defaults to `"runs/segment"` for full backwards compatibility with both local runs
                and existing Kaggle notebooks.
        """
        self.raw_dir = Path(raw_dir)
        self.datasets_root = Path(datasets_root)
        self.exports_dir = Path(exports_dir)
        self.runs_dir = Path(runs_dir)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        # Declarative configuration for each independent YOLO11-seg training pipeline.
        self.pipelines = {
            "fdi": {
                "title": "FDI Teeth Segmentation (32 classes, sound + diseased)",
                "dataset_dir": self.datasets_root / "dentex_fdi_seg",
                "classes": FDI_CLASSES,
                "class_mapper": map_fdi_class,
                # Match the enumeration-only JSON (covers all sound + diseased teeth, not just diseased).
                "json_filter": lambda name: "enumeration" in name and "disease" not in name,
                "run_name": "dentex_fdi_seg",
                "export_name": "teeth_fdi_seg.onnx",
                "default_imgsz": 640,
            },
            "disease": {
                "title": "Dental Pathology Segmentation (4 classes)",
                "dataset_dir": self.datasets_root / "dentex_disease_seg",
                "classes": DISEASE_CLASSES,
                "class_mapper": map_disease_class,
                # Match the disease-annotated JSON subset containing category_id_3 labels.
                "json_filter": lambda name: "disease" in name,
                "run_name": "dentex_disease_seg",
                "export_name": "disease_seg.onnx",
                "default_imgsz": 1024,
            },
        }

    # -----------------------------------------------------------------------
    # 1. Download DENTEX Raw Dataset
    # -----------------------------------------------------------------------
    def download_data(self, repo_id: str | None = None):
        """
        Downloads the DENTEX dataset snapshot from Hugging Face into `self.raw_dir`
        and automatically extracts every `.zip` archive found inside it.

        Note:
            Requires `huggingface_hub` (`pip install huggingface_hub`) and an authenticated
            Hugging Face token (`HF_TOKEN` env var or `huggingface-cli login`) because DENTEX
            is a gated medical dataset.

        Args:
            repo_id: Optional Hugging Face dataset repo slug. If omitted, prompts interactively
                with default `"ibrahimhamamci/DENTEX"`.
        """
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not repo_id:
            repo_id = input(
                "Hugging Face dataset repo [default=ibrahimhamamci/DENTEX]: "
            ).strip() or "ibrahimhamamci/DENTEX"

        log.info(f"Downloading DENTEX from '{repo_id}' into {self.raw_dir}...")
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            log.error(
                "Missing 'huggingface_hub'. Install it with:\n"
                "  pip install huggingface_hub"
            )
            return

        # Step 1: Pull all dataset files into raw_dir (resumable via Hugging Face cache).
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(self.raw_dir),
            )
            log.info("Download complete.")
        except Exception:
            log.error("Download failed:")
            log.error(traceback.format_exc())
            return

        # Step 2: Auto-extract any downloaded .zip archives alongside their parent directories.
        zips = list(self.raw_dir.rglob("*.zip"))
        for zpath in zips:
            extract_target = zpath.parent
            log.info(f"Extracting {zpath} -> {extract_target}...")
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(extract_target)
            except Exception as exc:
                log.warning(f"Could not extract {zpath}: {exc}")

        log.info("DENTEX download & extraction step finished.")

    # -----------------------------------------------------------------------
    # Device & Runtime Configuration
    # -----------------------------------------------------------------------
    def detect_device(self):
        """
        Auto-detects the best available PyTorch compute accelerator and chooses a safe
        DataLoader worker count for Ultralytics training.

        Returns:
            tuple[int | list[int] | str, int]: `(device, workers)` pair passed to `YOLO.train()`:
                - Multi-GPU CUDA (e.g. Kaggle T4 x2): `([0, 1], min(8, 2 * gpu_count))`
                - Single CUDA GPU: `(0, 4)`
                - Apple Silicon MPS: `("mps", 2)`
                - CPU fallback: `("cpu", 0)` (avoids Windows multiprocessing overhead on CPU)
        """
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

            if gpu_count > 1:
                devices = list(range(gpu_count))  # e.g., [0, 1] on Kaggle T4 x2
                workers = min(8, 2 * gpu_count)
                log.info(
                    f"{gpu_count} GPUs detected ({', '.join(names)}, ~{vram_gb:.1f} GB each) "
                    f"-> device={devices}, workers={workers}"
                )
                return devices, workers

            log.info(f"1 GPU detected: {names[0]} (~{vram_gb:.1f} GB VRAM) -> device=0, workers=4")
            return 0, 4

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            log.info("Apple Silicon GPU (MPS) detected -> device='mps', workers=2")
            return "mps", 2

        log.info("No CUDA/MPS GPU detected -> falling back to CPU (workers=0)")
        return "cpu", 0

    @staticmethod
    def _prompt_int(prompt: str, default: int, min_value: int = 1) -> int:
        """
        Prompts for an integer CLI input, falling back cleanly to `default` when blank or invalid
        so accidental typos never crash an interactive training session.

        Args:
            prompt: Text prompt displayed to the user in the terminal.
            default: Fallback integer returned when input is blank, non-numeric, or below `min_value`.
            min_value: Minimum inclusive integer accepted before falling back to `default`.

        Returns:
            int: Validated integer input or `default`.
        """
        raw = input(prompt).strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value < min_value:
                log.warning(f"Value {value} is below minimum {min_value}; using default {default}.")
                return default
            return value
        except ValueError:
            log.warning(f"Invalid integer '{raw}'; using default {default}.")
            return default

    def prompt_training_config(self) -> dict:
        """
        Interactively prompts the user in CLI mode to choose a preset or custom YOLO11-seg
        training hyperparameter dictionary (`model`, `imgsz`, `batch`, `epochs`).

        Returns:
            dict: Hyperparameter configuration dictionary passed into `train_pipeline()`.
        """
        print("\n=== Training Speed / Accuracy Profile (YOLO11-seg) ===")
        print("1. Fast     (yolo11n-seg.pt | imgsz=416 | batch=4 | epochs=10)")
        print("2. Balanced (yolo11n-seg.pt | imgsz=640 | batch=2 | epochs=25)")
        print("3. Accurate (yolo11s-seg.pt | imgsz=640 | batch=2 | epochs=50)")
        print("4. Tier 1   (yolo11m-seg.pt | dental-tuned | cos_lr | FDI->Disease transfer)")
        print("5. Custom   (pick each option manually)")
        choice = input("Select profile [1-5, default=1]: ").strip() or "1"

        if choice == "1":
            return {"model": "yolo11n-seg.pt", "imgsz": 416, "batch": 4, "epochs": 10}
        if choice == "2":
            return {"model": "yolo11n-seg.pt", "imgsz": 640, "batch": 2, "epochs": 25}
        if choice == "3":
            return {"model": "yolo11s-seg.pt", "imgsz": 640, "batch": 2, "epochs": 50}
        if choice == "4":
            return {"_tier1_preset": True, "model": "yolo11m-seg.pt"}

        model = input("Model [default=yolo11n-seg.pt]: ").strip() or "yolo11n-seg.pt"
        imgsz = self._prompt_int("Image size (416 / 512 / 640 / 1024) [default=640]: ", default=640, min_value=64)
        batch = self._prompt_int("Batch size (1 / 2 / 4 / 8 / 16) [default=2]: ", default=2, min_value=1)
        epochs = self._prompt_int("Epochs [default=20]: ", default=20, min_value=1)
        return {"model": model, "imgsz": imgsz, "batch": batch, "epochs": epochs}

    def prompt_pipeline_keys(self) -> list[str]:
        """
        Interactively prompts the user to select which pipeline(s) to operate on.

        Returns:
            list[str]: Subset of `["fdi", "disease"]`, or `[]` if an invalid choice was entered.
        """
        print("\n=== Target Pipeline ===")
        print("1. BOTH    (FDI Teeth + Disease)")
        print("2. FDI     (32 classes, sound + diseased)")
        print("3. Disease (4 pathology classes)")
        sel = input("Select target [1-3, default=1]: ").strip() or "1"
        if sel == "1":
            return ["fdi", "disease"]
        if sel == "2":
            return ["fdi"]
        if sel == "3":
            return ["disease"]
        log.error("Invalid selection.")
        return []

    # -----------------------------------------------------------------------
    # 2. Transform / Convert (COCO Segmentation Polygons -> YOLO-seg Format)
    # -----------------------------------------------------------------------
    def _write_yaml(self, dataset_dir: Path, classes: list[str]) -> Path:
        """
        Generates an Ultralytics `data.yaml` descriptor pointing to `images/train` and
        `images/val` with explicit class index -> name mappings.

        Args:
            dataset_dir: Root directory of the converted YOLO-seg dataset.
            classes: Ordered list of class names for this pipeline.

        Returns:
            Path: Path to the written `data.yaml` file.
        """
        yaml_path = dataset_dir / "data.yaml"
        lines = [
            f"path: {dataset_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "names:",
        ]
        for idx, name in enumerate(classes):
            lines.append(f"  {idx}: '{name}'")
        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log.info(f"Wrote YAML config: {yaml_path}")
        return yaml_path

    def purge_caches(self, dataset_dir: Path):
        """
        Deletes Ultralytics `*.cache` label index files under `dataset_dir` so stale label
        metadata from earlier dataset builds cannot corrupt a fresh training run.
        """
        for cache_file in dataset_dir.rglob("*.cache"):
            cache_file.unlink(missing_ok=True)

    @staticmethod
    def _write_mirrored_fdi_pair(
        source_img: Path,
        label_lines: list[str],
        target_img_dir: Path,
        target_lbl_dir: Path,
        output_stem: str,
    ) -> bool:
        """
        Creates an anatomically valid horizontally mirrored panoramic image (`<stem>_mirror.png`)
        and its corresponding FDI-remapped YOLO-seg label file (`<stem>_mirror.txt`).

        Args:
            source_img: Path to the original panoramic radiograph image.
            label_lines: Original YOLO-seg label lines for `source_img`.
            target_img_dir: Destination `images/train` directory.
            target_lbl_dir: Destination `labels/train` directory.
            output_stem: Base filename stem (without extension) for the mirrored copy.

        Returns:
            bool: True if at least one valid mirrored label was produced and written, else False.
        """
        mirrored_lines = [
            m for line in label_lines
            if (m := mirror_yolo_seg_line(line, remap_fdi=True)) is not None
        ]
        if not mirrored_lines:
            return False

        mirror_img_path = target_img_dir / f"{output_stem}_mirror{source_img.suffix}"
        mirror_lbl_path = target_lbl_dir / f"{output_stem}_mirror.txt"

        with Image.open(source_img) as im:
            ImageOps.mirror(im).save(mirror_img_path)

        mirror_lbl_path.write_text("\n".join(mirrored_lines), encoding="utf-8")
        return True

    def prepare_dataset(
        self,
        key: str,
        val_ratio: float = 0.2,
        seed: int = 42,
        stratified: bool = True,
        mirror_fdi_train: bool = True,
    ) -> Path | None:
        """
        Converts a DENTEX COCO-style JSON annotation file and its corresponding panoramic PNGs
        into a clean YOLO11-seg dataset directory (`images/{train,val}`, `labels/{train,val}`,
        and `data.yaml`) with a deterministic, optionally stratified train/val split.

        Key data-hygiene & Tier 1 steps performed:
            1. Restricts PNG lookup strictly to the JSON's parent folder (DENTEX reuses filenames
               like `train_0.png` across different task subfolders, so global lookup would mix images).
            2. Reads actual PNG pixel dimensions via PIL instead of trusting JSON width/height
               (correcting any metadata mismatches before normalizing polygon coordinates).
            3. Keeps the largest contour per annotation, clamps normalized coordinates to `[0, 1]`,
               and logs counts of any skipped/malformed annotations.
            4. Applies iterative multi-label stratification (`stratified=True`) so rare pathologies
               and rare wisdom teeth appear proportionally in both `train` and `val`.
            5. For `"fdi"` with `mirror_fdi_train=True`, writes anatomically valid horizontally
               mirrored copies (`1x <-> 2x`, `4x <-> 3x`) strictly into `train/` (never `val/`).

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            val_ratio: Fraction of valid annotated images reserved for validation (default `0.2`).
            seed: Random seed ensuring reproducible train/val splits across runs.
            stratified: When True (default), uses multi-label iterative stratification instead of
                a plain unstratified random shuffle.
            mirror_fdi_train: When True (default) and `key == "fdi"`, doubles the training split
                with anatomically mirrored panoramic copies (`*_mirror`). Ignored for `"disease"`.

        Returns:
            Path | None: Path to the generated `data.yaml`, or `None` if no matching JSON was found.
        """
        pipe = self.pipelines[key]
        dataset_dir: Path = pipe["dataset_dir"]
        classes = pipe["classes"]
        class_mapper = pipe["class_mapper"]
        json_filter = pipe["json_filter"]

        log.info(f"\n=== Transforming Dataset: {pipe['title']} ===")

        # Step 1: Rebuild the target YOLO dataset directory from scratch to avoid leftover files.
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        train_img = dataset_dir / "images/train"
        train_lbl = dataset_dir / "labels/train"
        val_img = dataset_dir / "images/val"
        val_lbl = dataset_dir / "labels/val"
        for d in (train_img, train_lbl, val_img, val_lbl):
            d.mkdir(parents=True, exist_ok=True)

        # Step 2: Locate the matching DENTEX COCO JSON file for this pipeline.
        # Prefer files under `training_data` so official validation/test JSONs are never picked.
        jsons = sorted(self.raw_dir.rglob("*.json"))
        train_jsons = [j for j in jsons if "training_data" in [p.lower() for p in j.parts]]
        search_pool = train_jsons if train_jsons else jsons
        target_json = next((j for j in search_pool if json_filter(j.name.lower())), None)
        if not target_json:
            log.error(f"Could not find JSON file for pipeline '{key}' under {self.raw_dir}")
            return None

        # Restrict image search strictly to target_json's subtree so identically named PNGs
        # from other DENTEX task folders are never mismatched.
        img_search_root = target_json.parent
        log.info(f"Selected JSON: {target_json}")
        log.info(f"Restricting image lookup to: {img_search_root}")

        with open(target_json, encoding="utf-8") as f:
            data = json.load(f)

        # Map COCO image_id -> image metadata dict.
        images = {img["id"]: img for img in data["images"]}
        log.info(f"JSON contains {len(images)} images and {len(data['annotations'])} annotations.")

        # Step 3: Build an O(1) filename -> Path index once (avoids O(N^2) recursive rglob per image).
        img_index = {
            p.name: p
            for p in img_search_root.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.parts)
        }

        # Step 4: Verify every referenced PNG exists and read its true pixel dimensions.
        resolved_imgs = {}
        missing_imgs = 0
        dim_mismatches = 0

        for img_id, img_info in tqdm(images.items(), desc=f"[{key}] Checking PNGs"):
            img_name = os.path.basename(img_info["file_name"])
            source_img = img_index.get(img_name)
            if not source_img:
                missing_imgs += 1
                continue

            with Image.open(source_img) as im:
                actual_w, actual_h = im.size

            json_w, json_h = img_info.get("width"), img_info.get("height")
            if (actual_w, actual_h) != (json_w, json_h):
                dim_mismatches += 1
                if dim_mismatches <= 5:
                    log.warning(
                        f"Dimension mismatch for {img_name}: "
                        f"JSON=({json_w}x{json_h}) vs PNG=({actual_w}x{actual_h})"
                    )

            resolved_imgs[img_id] = (source_img, img_name, actual_w, actual_h)

        if dim_mismatches:
            log.warning(f"Total dimension mismatches corrected: {dim_mismatches}")
        else:
            log.info("All JSON dimensions match actual PNG dimensions.")
        if missing_imgs:
            log.warning(f"Missing image files: {missing_imgs}")

        # Step 5: Convert COCO polygon segmentations to normalized YOLO-seg lines:
        # `<class_id> x1 y1 x2 y2 ... xn yn` with coordinates clamped to [0.0, 1.0].
        valid_labels: dict[int, list[str]] = {}
        image_classes: dict[int, set[int]] = {}
        skip_reasons = Counter()
        class_counts = Counter()

        for ann in tqdm(data["annotations"], desc=f"[{key}] Converting Polygons"):
            class_id = class_mapper(ann)
            if class_id is None:
                skip_reasons["invalid_or_missing_class"] += 1
                continue

            img_id = ann.get("image_id")
            if img_id not in resolved_imgs:
                skip_reasons["missing_image_file"] += 1
                continue

            _, _, bw, bh = resolved_imgs[img_id]
            if bw <= 0 or bh <= 0:
                skip_reasons["non_positive_img_dim"] += 1
                continue

            segs = ann.get("segmentation")
            if not segs or not isinstance(segs, list) or not segs[0]:
                skip_reasons["missing_segmentation"] += 1
                continue

            # If an annotation contains multiple polygon fragments, retain the primary (longest) contour.
            poly = max(segs, key=len)
            if len(poly) < 6 or len(poly) % 2 != 0:
                skip_reasons["invalid_polygon"] += 1
                continue

            poly_xy = [(poly[i] / bw, poly[i + 1] / bh) for i in range(0, len(poly), 2)]
            yolo_line = format_yolo_seg_line(class_id, poly_xy)
            if yolo_line is None:
                skip_reasons["invalid_polygon"] += 1
                continue

            valid_labels.setdefault(img_id, []).append(yolo_line)
            image_classes.setdefault(img_id, set()).add(class_id)
            class_counts[class_id] += 1

        # Step 6: Deterministic train/val split (multi-label stratified by default).
        if stratified:
            train_ids, val_ids = stratified_train_val_split(
                image_classes,
                val_ratio=val_ratio,
                seed=seed,
            )
            img_ids = train_ids + sorted(val_ids)
        else:
            img_ids = list(valid_labels.keys())
            random.Random(seed).shuffle(img_ids)
            val_count = max(1, int(len(img_ids) * val_ratio))
            val_ids = set(img_ids[:val_count])

        val_count = len(val_ids)
        train_count = len(img_ids) - val_count
        split_mode = "stratified" if stratified else "random"
        log.info(
            f"[{key}] Valid images: {len(img_ids)} ({split_mode} split) -> "
            f"train={train_count}, val={val_count}"
        )
        log.info(f"[{key}] Active classes detected: {len(class_counts)}/{len(classes)}")
        if skip_reasons:
            log.info(f"[{key}] Skipped annotations: {dict(skip_reasons)}")

        # Log per-class train/val image balance (always for <=10 classes like disease; summary for 32 FDI).
        train_cls_imgs = Counter()
        val_cls_imgs = Counter()
        for img_id, cls_set in image_classes.items():
            target_counter = val_cls_imgs if img_id in val_ids else train_cls_imgs
            for cls_id in cls_set:
                target_counter[cls_id] += 1

        if len(classes) <= 10:
            balance_parts = [
                f"{classes[i]}(tr={train_cls_imgs[i]}, val={val_cls_imgs[i]})"
                for i in range(len(classes))
            ]
            log.info(f"[{key}] Class image balance: " + " | ".join(balance_parts))
        else:
            min_val_cls = min(val_cls_imgs.get(i, 0) for i in range(len(classes)))
            max_val_cls = max(val_cls_imgs.get(i, 0) for i in range(len(classes)))
            log.info(
                f"[{key}] Per-class val image count range across {len(classes)} FDI classes: "
                f"min={min_val_cls}, max={max_val_cls}"
            )

        # Step 7: Copy PNGs and write matching `.txt` YOLO label files into train/ and val/ splits.
        # When mirror_fdi_train=True for FDI, also write anatomically mirrored training pairs.
        do_mirror = key == "fdi" and mirror_fdi_train
        mirrored_written = 0

        for img_id in tqdm(img_ids, desc=f"[{key}] Writing Files"):
            source_img, img_name, _, _ = resolved_imgs[img_id]
            is_val = img_id in val_ids
            target_img_dir = val_img if is_val else train_img
            target_lbl_dir = val_lbl if is_val else train_lbl

            shutil.copy2(source_img, target_img_dir / img_name)
            with open(target_lbl_dir / f"{Path(img_name).stem}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(valid_labels[img_id]))

            if do_mirror and not is_val:
                if self._write_mirrored_fdi_pair(
                    source_img=source_img,
                    label_lines=valid_labels[img_id],
                    target_img_dir=train_img,
                    target_lbl_dir=train_lbl,
                    output_stem=Path(img_name).stem,
                ):
                    mirrored_written += 1

        if do_mirror:
            log.info(
                f"[{key}] Anatomically mirrored FDI train copies added: +{mirrored_written} "
                f"(total train images={train_count + mirrored_written}, val untouched={val_count})"
            )

        yaml_path = self._write_yaml(dataset_dir, classes)
        return yaml_path

    # -----------------------------------------------------------------------
    # 3. Semi-Supervised Pseudo-Labeling (FDI Teacher -> Extra Training X-Rays)
    # -----------------------------------------------------------------------
    def find_latest_weights(
        self,
        key: str,
        run_name_prefix: str | None = None,
    ) -> Path | None:
        """
        Locates the most recently modified `best.pt` checkpoint for the given pipeline.

        Search behavior:
            - When `self.runs_dir` is an explicit absolute path (e.g., `/tmp/runs` on Kaggle
              or a temp directory in tests), searches strictly inside `self.runs_dir` so stale
              checkpoints in the current working directory are never accidentally loaded.
            - When `self.runs_dir` is relative (default `"runs/segment"`), searches `self.runs_dir`
              first and falls back to `Path(".")` for backwards compatibility with older layouts.
            - Prefers final pipeline runs over intermediate `*_teacher` runs unless a teacher
              prefix was explicitly requested.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            run_name_prefix: Optional explicit run folder prefix (defaults to `pipe["run_name"]`).

        Returns:
            Path | None: Path to the newest matching `best.pt`, or `None` if none was found.
        """
        prefix = run_name_prefix or self.pipelines[key]["run_name"]
        allow_teacher_priority = "_teacher" in prefix

        if self.runs_dir.is_absolute():
            search_roots = [self.runs_dir] if self.runs_dir.exists() else []
        else:
            search_roots = [self.runs_dir, Path(".")] if self.runs_dir.exists() else [Path(".")]

        for root in search_roots:
            candidates = sorted(
                root.rglob(f"{prefix}*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                continue

            # Prefer non-teacher final runs when both final and *_teacher runs exist.
            if not allow_teacher_priority:
                non_teacher = [
                    p for p in candidates if "_teacher" not in p.parent.parent.name.lower()
                ]
                if non_teacher:
                    return non_teacher[0]
            return candidates[0]

        return None

    def generate_fdi_pseudo_labels(
        self,
        teacher_weights: Path | str | None = None,
        imgsz: int | None = None,
        min_conf: float = 0.65,
        min_teeth: int = 12,
        min_quadrants: int = 3,
        max_images: int | None = None,
        include_pseudo_mirrors: bool = False,
        device: Any = None,
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """
        Uses a trained FDI teacher model (`best.pt`) to generate quality-gated pseudo-labels
        over DENTEX's extra `training_data` panoramic X-rays (`unlabelled`, `quadrant`, and
        `quadrant-enumeration-disease`) and writes accepted samples exclusively into
        `dentex_fdi_seg/images/train` and `labels/train`.

        Safety & hygiene guarantees:
            - Validation split (`val/`) is NEVER modified — evaluation stays 100% human-labeled.
            - `validation_data/` and `test_data/` are NEVER scanned — zero evaluation leakage.
            - Re-running cleans up previous `pseudo_*` files first (idempotent).
            - Every image must pass confidence thresholding, per-FDI deduplication, and
              anatomical jaw plausibility (`check_fdi_anatomical_plausibility`).

        Args:
            teacher_weights: Explicit path to FDI teacher `best.pt`. Auto-detected if `None`.
            imgsz: Inference size used by the teacher model (defaults to `pipelines["fdi"]["default_imgsz"]`).
            min_conf: Minimum per-tooth confidence threshold (default `0.65`).
            min_teeth: Minimum unique high-confidence teeth required to accept an X-ray (default `12`).
            min_quadrants: Minimum distinct quadrants required (default `3`).
            max_images: Optional cap on how many extra X-rays to scan (`None` = scan all ~2,969).
            include_pseudo_mirrors: When True, also generates mirrored copies of accepted pseudo-labels
                (default False to keep ground-truth images strongly weighted vs. pseudo-labels).
            device: Optional PyTorch device passed to Ultralytics `predict()`.
            batch_size: Number of images inferred per batch (default `8`, safe for T4 VRAM).

        Returns:
            dict[str, Any]: Summary dictionary with `scanned`, `accepted`, `rejected`,
            `mirrors_added`, `rejection_reasons`, and `total_train_images`.
        """
        pipe = self.pipelines["fdi"]
        dataset_dir: Path = pipe["dataset_dir"]
        train_img_dir = dataset_dir / "images/train"
        train_lbl_dir = dataset_dir / "labels/train"

        if not train_img_dir.exists() or not train_lbl_dir.exists():
            log.error(f"Missing FDI dataset at {dataset_dir}. Run prepare_dataset('fdi') first!")
            return {"scanned": 0, "accepted": 0, "rejected": 0, "error": "missing_dataset"}

        # Step 1: Resolve teacher checkpoint path.
        resolved_weights = (
            Path(teacher_weights)
            if teacher_weights is not None
            else self.find_latest_weights("fdi")
        )
        if resolved_weights is None or not resolved_weights.exists():
            log.error(f"Could not locate FDI teacher weights: {resolved_weights}")
            return {"scanned": 0, "accepted": 0, "rejected": 0, "error": "missing_weights"}

        eval_imgsz = imgsz if imgsz is not None else pipe["default_imgsz"]

        # Step 2: Remove any earlier pseudo_* files in train/ so this step is cleanly idempotent.
        removed_old = 0
        for folder in (train_img_dir, train_lbl_dir):
            for old_file in folder.glob(f"{PSEUDO_FILE_PREFIX}*"):
                old_file.unlink(missing_ok=True)
                removed_old += 1
        if removed_old:
            log.info(f"[fdi-pseudo] Cleaned {removed_old} previous pseudo-label files from train/.")

        # Step 3: Discover leak-free extra panoramic radiographs strictly from training_data.
        extra_images = discover_extra_fdi_images(self.raw_dir)
        if max_images is not None and max_images > 0:
            extra_images = extra_images[:max_images]

        if not extra_images:
            log.warning(f"[fdi-pseudo] No extra training_data images found under {self.raw_dir}.")
            return {"scanned": 0, "accepted": 0, "rejected": 0, "rejection_reasons": {}}

        log.info(
            f"\n=== Generating FDI Pseudo-Labels ===\n"
            f"teacher={resolved_weights} | imgsz={eval_imgsz} | min_conf={min_conf} | "
            f"min_teeth={min_teeth} | candidates={len(extra_images)}"
        )

        # Step 4: Run chunked batch inference using the teacher model.
        # Use single GPU index (0) during predict if device is a multi-GPU list to avoid DDP overhead.
        pred_device = device[0] if isinstance(device, list) and device else device
        teacher = YOLO(str(resolved_weights))

        accepted = 0
        rejected = 0
        mirrors_added = 0
        rejection_reasons = Counter()

        for start in tqdm(
            range(0, len(extra_images), max(1, batch_size)),
            desc="[fdi-pseudo] Teacher inference",
        ):
            chunk = extra_images[start : start + max(1, batch_size)]
            chunk_paths = [str(p) for _, p in chunk]

            results = teacher.predict(
                source=chunk_paths,
                imgsz=eval_imgsz,
                conf=min_conf,
                iou=0.5,
                device=pred_device,
                verbose=False,
            )

            for (subset_tag, img_path), res in zip(chunk, results):
                boxes = res.boxes
                masks = res.masks
                if boxes is None or masks is None or len(boxes) == 0:
                    rejected += 1
                    rejection_reasons["no_detections"] += 1
                    continue

                # Convert Ultralytics tensors into plain normalized detection dicts for pure filtering.
                cls_ids = boxes.cls.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                xywhn = boxes.xywhn.cpu().tolist()
                polys_xyn = masks.xyn  # list of (N_pts, 2) normalized float arrays

                raw_dets: list[dict[str, Any]] = []
                for idx in range(min(len(cls_ids), len(polys_xyn))):
                    poly_arr = polys_xyn[idx]
                    poly_pts = [(float(pt[0]), float(pt[1])) for pt in poly_arr]
                    raw_dets.append(
                        {
                            "class_idx": int(cls_ids[idx]),
                            "conf": float(confs[idx]),
                            "cx": float(xywhn[idx][0]),
                            "cy": float(xywhn[idx][1]),
                            "polygon": poly_pts,
                        }
                    )

                kept, reason = filter_fdi_pseudo_detections(
                    raw_dets,
                    min_conf=min_conf,
                    min_teeth=min_teeth,
                    min_quadrants=min_quadrants,
                )
                if not kept:
                    rejected += 1
                    rejection_reasons[reason] += 1
                    continue

                # Format YOLO-seg label lines for every accepted tooth polygon.
                yolo_lines = [
                    line
                    for det in kept
                    if (line := format_yolo_seg_line(det["class_idx"], det["polygon"])) is not None
                ]
                if len(yolo_lines) < min_teeth:
                    rejected += 1
                    rejection_reasons["invalid_polygons"] += 1
                    continue

                # Write collision-free pseudo-labeled image + label pair into train/.
                stem = f"{PSEUDO_FILE_PREFIX}{subset_tag}_{img_path.stem}"
                dest_img = train_img_dir / f"{stem}{img_path.suffix}"
                dest_lbl = train_lbl_dir / f"{stem}.txt"

                shutil.copy2(img_path, dest_img)
                dest_lbl.write_text("\n".join(yolo_lines), encoding="utf-8")
                accepted += 1

                if include_pseudo_mirrors:
                    if self._write_mirrored_fdi_pair(
                        source_img=img_path,
                        label_lines=yolo_lines,
                        target_img_dir=train_img_dir,
                        target_lbl_dir=train_lbl_dir,
                        output_stem=stem,
                    ):
                        mirrors_added += 1

        # Step 5: Purge Ultralytics label caches so the student run indexes all newly added samples.
        self.purge_caches(dataset_dir)
        total_train = sum(1 for p in train_img_dir.iterdir() if p.is_file())

        summary = {
            "scanned": len(extra_images),
            "accepted": accepted,
            "rejected": rejected,
            "mirrors_added": mirrors_added,
            "rejection_reasons": dict(rejection_reasons),
            "total_train_images": total_train,
        }
        log.info(
            f"[fdi-pseudo] Done: scanned={summary['scanned']} | accepted={accepted} | "
            f"rejected={rejected} | mirrors=+{mirrors_added} | total_train={total_train}"
        )
        if rejection_reasons:
            log.info(f"[fdi-pseudo] Rejection breakdown: {dict(rejection_reasons)}")

        return summary

    # -----------------------------------------------------------------------
    # 4. Evaluation, Weight Transfer, Training & ONNX Export
    # -----------------------------------------------------------------------
    def resolve_init_weights(self, key: str, cfg: dict[str, Any]) -> str:
        """
        Determines the initial `.pt` checkpoint to load before training `key`.
        When `key == "disease"` and `cfg.get("init_from_fdi")` is True, automatically transfers
        learned dental X-ray backbone/neck weights from the latest trained FDI `best.pt` checkpoint
        (falling back cleanly to `cfg["model"]` if no FDI checkpoint exists yet).

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            cfg: Hyperparameter dictionary containing `"model"` and optional `"init_from_fdi"` /
                `"init_weights"` keys.

        Returns:
            str: Path or Ultralytics model identifier to pass into `YOLO(...)`.
        """
        # Explicit caller override always wins if the file exists.
        explicit = cfg.get("init_weights")
        if explicit:
            explicit_path = Path(explicit)
            if explicit_path.exists():
                log.info(f"[{key}] Using explicit initial weights: {explicit_path}")
                return str(explicit_path)
            log.warning(f"[{key}] Explicit init_weights not found ({explicit_path}); falling back.")

        # Cross-task transfer: initialize pathology detector from trained FDI tooth detector.
        if key == "disease" and cfg.get("init_from_fdi", False):
            fdi_best = self.find_latest_weights("fdi")
            if fdi_best is not None and fdi_best.exists():
                log.info(
                    f"[disease] Cross-task weight transfer enabled: initializing from FDI "
                    f"checkpoint {fdi_best} (Ultralytics automatically adapts 32 -> 4 head classes)."
                )
                return str(fdi_best)
            log.warning(
                f"[disease] init_from_fdi=True requested, but no trained FDI best.pt was found; "
                f"falling back to '{cfg['model']}'."
            )

        return str(cfg["model"])

    def evaluate_pipeline(
        self,
        key: str,
        weights_path: Path | str | None = None,
        imgsz: int | None = None,
        device: Any = None,
        save_report: bool = True,
    ) -> dict[str, Any] | None:
        """
        Runs Ultralytics validation on `key`'s validation split, logs Box/Mask `mAP50`, `mAP50-95`,
        per-class `AP50`, and per-class **optimal F1 confidence thresholds**, and optionally writes
        a JSON report (`<key>_eval_report.json`) into `self.exports_dir`.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            weights_path: Path to `best.pt`. Automatically locates the newest checkpoint if `None`.
            imgsz: Validation image size (defaults to `pipe["default_imgsz"]`).
            device: Optional PyTorch device spec (uses first GPU if given a multi-GPU list).
            save_report: When True, writes `self.exports_dir / f"{key}_eval_report.json"`.

        Returns:
            dict[str, Any] | None: Structured metrics & optimal thresholds dictionary, or `None`
            if the dataset or checkpoint was missing.
        """
        pipe = self.pipelines[key]
        yaml_path = pipe["dataset_dir"] / "data.yaml"
        if not yaml_path.exists():
            log.error(f"[{key}] Cannot evaluate: missing {yaml_path}.")
            return None

        resolved_weights = (
            Path(weights_path)
            if weights_path is not None
            else self.find_latest_weights(key)
        )
        if resolved_weights is None or not resolved_weights.exists():
            log.error(f"[{key}] Cannot evaluate: weights not found ({resolved_weights}).")
            return None

        eval_imgsz = imgsz if imgsz is not None else pipe["default_imgsz"]
        val_device = device[0] if isinstance(device, list) and device else device

        log.info(f"\n=== Evaluating [{key}] ({resolved_weights}) at imgsz={eval_imgsz} ===")
        model = YOLO(str(resolved_weights))
        metrics = model.val(
            data=str(yaml_path),
            imgsz=eval_imgsz,
            split="val",
            device=val_device,
            verbose=False,
        )

        # Extract headline box and mask metrics safely across Ultralytics versions.
        box_m = getattr(metrics, "box", None)
        seg_m = getattr(metrics, "seg", None)
        classes = pipe["classes"]

        def _safe_float(obj: Any, attr: str) -> float:
            val = getattr(obj, attr, None)
            try:
                return round(float(val), 4) if val is not None else 0.0
            except (TypeError, ValueError):
                return 0.0

        report: dict[str, Any] = {
            "pipeline": key,
            "weights": str(resolved_weights),
            "imgsz": eval_imgsz,
            "box": {
                "mAP50": _safe_float(box_m, "map50"),
                "mAP50_95": _safe_float(box_m, "map"),
                "precision": _safe_float(box_m, "mp"),
                "recall": _safe_float(box_m, "mr"),
            },
            "mask": {
                "mAP50": _safe_float(seg_m, "map50"),
                "mAP50_95": _safe_float(seg_m, "map"),
                "precision": _safe_float(seg_m, "mp"),
                "recall": _safe_float(seg_m, "mr"),
            },
            "per_class_box_ap50": {},
            "per_class_mask_ap50": {},
            "optimal_conf_thresholds": {},
        }

        # Populate per-class AP50 for both bounding boxes and segmentation masks.
        if box_m is not None and getattr(box_m, "ap50", None) is not None:
            ap_idx = getattr(box_m, "ap_class_index", list(range(len(box_m.ap50))))
            for i, cls_idx in enumerate(ap_idx):
                c_i = int(cls_idx)
                if 0 <= c_i < len(classes) and i < len(box_m.ap50):
                    report["per_class_box_ap50"][classes[c_i]] = round(float(box_m.ap50[i]), 4)

        if seg_m is not None and getattr(seg_m, "ap50", None) is not None:
            ap_idx = getattr(seg_m, "ap_class_index", list(range(len(seg_m.ap50))))
            for i, cls_idx in enumerate(ap_idx):
                c_i = int(cls_idx)
                if 0 <= c_i < len(classes) and i < len(seg_m.ap50):
                    report["per_class_mask_ap50"][classes[c_i]] = round(float(seg_m.ap50[i]), 4)

        # Compute optimal per-class confidence thresholds maximizing F1 score.
        if box_m is not None:
            f1_curve = getattr(box_m, "f1_curve", None)
            px_grid = getattr(box_m, "px", None)
            ap_idx = getattr(box_m, "ap_class_index", None)
            if f1_curve is not None and px_grid is not None:
                report["optimal_conf_thresholds"] = compute_optimal_conf_thresholds(
                    f1_curve=f1_curve,
                    conf_grid=px_grid,
                    class_names=classes,
                    class_indices=list(ap_idx) if ap_idx is not None else None,
                )

        # Log concise human-readable summary table.
        log.info(
            f"[{key}] Box  mAP50={report['box']['mAP50']:.4f} | "
            f"mAP50-95={report['box']['mAP50_95']:.4f} | "
            f"P={report['box']['precision']:.4f} | R={report['box']['recall']:.4f}"
        )
        log.info(
            f"[{key}] Mask mAP50={report['mask']['mAP50']:.4f} | "
            f"mAP50-95={report['mask']['mAP50_95']:.4f} | "
            f"P={report['mask']['precision']:.4f} | R={report['mask']['recall']:.4f}"
        )

        opt_thresholds = report["optimal_conf_thresholds"]
        if len(classes) <= 10:
            for cname in classes:
                b_ap = report["per_class_box_ap50"].get(cname, 0.0)
                m_ap = report["per_class_mask_ap50"].get(cname, 0.0)
                t_info = opt_thresholds.get(cname, {})
                log.info(
                    f"  - {cname:<18s} | Box AP50={b_ap:.4f} | Mask AP50={m_ap:.4f} | "
                    f"Best F1={t_info.get('best_f1', 0.0):.4f} @ conf={t_info.get('best_conf', 0.25):.3f}"
                )
        elif "_macro" in opt_thresholds:
            macro = opt_thresholds["_macro"]
            log.info(
                f"[{key}] Macro optimal F1={macro['mean_best_f1']:.4f} "
                f"@ mean conf={macro['mean_best_conf']:.3f}"
            )

        if save_report:
            self.exports_dir.mkdir(parents=True, exist_ok=True)
            report_path = self.exports_dir / f"{key}_eval_report.json"
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            log.info(f"[{key}] Saved evaluation report -> {report_path}")

        return report

    def export_onnx(
        self,
        key: str,
        weights_path: Path | str | None = None,
        imgsz: int = 640,
    ) -> Path | None:
        """
        Exports a trained PyTorch `best.pt` checkpoint to a static-shape ONNX model compatible
        with ONNX Runtime Web (opset 12, simplified graph, fixed input dimensions) and copies
        it into `self.exports_dir` under the canonical filename expected by the UI.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            weights_path: Explicit path to `best.pt`. If `None`, automatically locates the most
                recently modified matching `best.pt` under `self.runs_dir` / current directory.
            imgsz: Square export input size (must match `FdiInputSize=640` / `DiseaseInputSize=1024`
                in `DentalInferenceService.cs` unless the UI constant is updated to match).

        Returns:
            Path | None: Destination path of the copied `.onnx` file, or `None` if weights were missing.
        """
        pipe = self.pipelines[key]
        exports_dir = Path(self.exports_dir)
        exports_dir.mkdir(parents=True, exist_ok=True)

        # Warn if exporting at a non-default resolution so UI constants stay aligned.
        if imgsz != pipe["default_imgsz"]:
            log.warning(
                f"[{key}] Exporting ONNX at imgsz={imgsz} (UI default is {pipe['default_imgsz']}). "
                f"Remember to update DentalInferenceService.cs if deploying this model to the app!"
            )

        # Step 1: Locate best.pt automatically if not explicitly provided.
        if weights_path is None:
            resolved_weights = self.find_latest_weights(key)
            if resolved_weights is None:
                log.error(f"No best.pt found for pipeline '{key}'.")
                return None
            weights_path = resolved_weights
        else:
            weights_path = Path(weights_path)
            if not weights_path.exists():
                log.error(f"Specified weights not found: {weights_path}")
                return None

        log.info(f"Exporting '{key}' from {weights_path} at imgsz={imgsz}...")

        # Step 2: Export to ONNX with fixed static dimensions (required for optimal WebGPU/WASM execution).
        model = YOLO(str(weights_path))
        exported_path = Path(
            model.export(
                format="onnx",
                imgsz=imgsz,
                opset=12,
                simplify=True,
                dynamic=False,
            )
        )

        # Step 3: Copy exported ONNX into exports_dir using the canonical filename expected by sync-kaggle-models.ps1.
        dest_name = pipe.get("export_name", f"{key}_seg.onnx")
        dest_path = exports_dir / dest_name
        shutil.copy2(exported_path, dest_path)

        size_mb = dest_path.stat().st_size / (1024 ** 2)
        log.info(f"Saved ONNX export for '{key}' -> {dest_path} ({size_mb:.1f} MB)")
        return dest_path

    def train_pipeline(
        self,
        key: str,
        cfg: dict[str, Any],
        device,
        workers: int,
        do_export: bool = True,
        do_eval: bool = True,
        run_name_override: str | None = None,
    ) -> Path | None:
        """
        Trains a YOLO11-seg model for the specified pipeline (`"fdi"` or `"disease"`), optionally
        evaluates per-class metrics + optimal F1 thresholds, and exports `best.pt` to ONNX.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            cfg: Hyperparameter dict (`model`, `imgsz`, `batch`, `epochs`, plus optional `patience`,
                `fliplr`, `flipud`, `degrees`, `scale`, `mosaic`, `cos_lr`, `close_mosaic`,
                `hsv_h`, `hsv_s`, `hsv_v`, `init_from_fdi`, `init_weights`).
            device: PyTorch device spec returned by `detect_device()` (int, list[int], or str).
            workers: Number of DataLoader worker processes.
            do_export: When True, exports `best.pt` to ONNX at `cfg["imgsz"]` after training completes.
            do_eval: When True, runs `evaluate_pipeline()` and writes `<key>_eval_report.json`.
            run_name_override: Optional custom Ultralytics run folder name (e.g., `"dentex_fdi_seg_teacher"`).

        Returns:
            Path | None: Path to the trained `best.pt` checkpoint if training succeeded, else `None`.
        """
        # Expand CLI Tier 1 preset marker into per-pipeline tuned defaults cleanly.
        if cfg.get("_tier1_preset"):
            cfg = get_tier1_config(key, model=cfg.get("model", "yolo11m-seg.pt"))

        pipe = self.pipelines[key]
        dataset_dir: Path = pipe["dataset_dir"]
        yaml_path = dataset_dir / "data.yaml"

        if not yaml_path.exists():
            log.error(f"Missing {yaml_path}. Run Transform first!")
            return None

        # Step 1: Clear stale label caches so Ultralytics rescans the freshly generated dataset.
        self.purge_caches(dataset_dir)

        # Step 2: Resolve initial weights (supports FDI -> Disease cross-task weight transfer).
        init_weights = self.resolve_init_weights(key, cfg)
        run_name = run_name_override or pipe["run_name"]

        log.info(
            f"\n=== Training [{key}] ({run_name}): {pipe['title']} ===\n"
            f"weights={init_weights} | imgsz={cfg['imgsz']} | batch={cfg['batch']} | "
            f"epochs={cfg['epochs']} | device={device} | workers={workers}"
        )

        # Step 3: Ensure total batch size is evenly divisible by GPU count in DDP multi-GPU runs.
        batch = cfg["batch"]
        if isinstance(device, list) and len(device) > 1:
            n_gpus = len(device)
            if batch < n_gpus or batch % n_gpus != 0:
                adjusted = max(n_gpus, ((batch + n_gpus - 1) // n_gpus) * n_gpus)
                log.warning(
                    f"Batch size {batch} is not divisible by {n_gpus} GPUs. "
                    f"Auto-adjusting batch -> {adjusted} ({adjusted // n_gpus} per GPU)."
                )
                batch = adjusted

        project_dir = str(self.runs_dir.resolve())

        # Step 4: Build Ultralytics train kwargs with dental-safe augmentation defaults.
        train_kwargs: dict[str, Any] = {
            "data": str(yaml_path),
            "epochs": cfg["epochs"],
            "imgsz": cfg["imgsz"],
            "batch": batch,
            "workers": workers,
            "device": device,
            "patience": cfg.get("patience", 20),
            "fliplr": cfg.get("fliplr", 0.0),
            "flipud": cfg.get("flipud", 0.0),
            "degrees": cfg.get("degrees", 5.0),
            "scale": cfg.get("scale", 0.3),
            "mosaic": cfg.get("mosaic", 0.0),
            "project": project_dir,
            "name": run_name,
            "exist_ok": True,
            "verbose": True,
        }

        # Forward optional Tier 1 Ultralytics hyperparameters when present in cfg.
        for opt_key in ("cos_lr", "close_mosaic", "hsv_h", "hsv_s", "hsv_v", "erasing", "cls", "box"):
            if opt_key in cfg:
                train_kwargs[opt_key] = cfg[opt_key]

        try:
            model = YOLO(init_weights)
            results = model.train(**train_kwargs)

            save_dir = getattr(results, "save_dir", None)
            best_pt = Path(save_dir) / "weights" / "best.pt" if save_dir else None
            weights_arg = best_pt if best_pt and best_pt.exists() else self.find_latest_weights(key, run_name)

            # Step 5: Evaluate per-class AP50 & optimal F1 confidence thresholds (never blocks export).
            if do_eval and weights_arg is not None:
                try:
                    self.evaluate_pipeline(
                        key,
                        weights_path=weights_arg,
                        imgsz=cfg["imgsz"],
                        device=device,
                        save_report=True,
                    )
                except Exception:
                    log.warning(f"Post-training evaluation failed for '{key}' (continuing to export):")
                    log.warning(traceback.format_exc())

            # Step 6: Export the exact run's best.pt checkpoint directly to ONNX.
            if do_export:
                self.export_onnx(key, weights_path=weights_arg, imgsz=cfg["imgsz"])

            return weights_arg
        except Exception:
            log.error(f"Pipeline '{key}' crashed:")
            log.error(traceback.format_exc())
            return None

    # -----------------------------------------------------------------------
    # 5. Tier 1 End-to-End Orchestrator (Kaggle Notebook & Local CLI Friendly)
    # -----------------------------------------------------------------------
    def run_tier1_pipeline(
        self,
        model: str = "yolo11m-seg.pt",
        fdi_imgsz: int = 640,
        disease_imgsz: int = 1024,
        use_pseudo_labels: bool = True,
        pseudo_min_conf: float = 0.65,
        pseudo_min_teeth: int = 12,
        max_pseudo_images: int | None = None,
        mirror_fdi_train: bool = True,
        fdi_teacher_epochs: int = 80,
        fdi_student_epochs: int = 100,
        disease_epochs: int = 150,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        Executes the full Tier 1 training workflow end-to-end in a single call (ideal for Kaggle
        notebooks running on `GPU T4 x2`):

            1. Build stratified `fdi` dataset (+ anatomically mirrored `train/` pairs).
            2. Train `fdi` model (or `fdi` teacher -> generate quality-gated pseudo-labels over
               DENTEX's ~2,969 extra `training_data` panoramic X-rays -> train `fdi` student).
            3. Evaluate `fdi` per-class metrics and export `teeth_fdi_seg.onnx`.
            4. Build stratified `disease` dataset.
            5. Train `disease` model initialized from the trained `fdi` `best.pt` weights,
               evaluate per-class metrics + optimal F1 thresholds, and export `disease_seg.onnx`.

        Args:
            model: Base Ultralytics YOLO11-seg checkpoint (default `"yolo11m-seg.pt"`).
            fdi_imgsz: Input size for `fdi` training & ONNX export (default `640`, matching UI).
            disease_imgsz: Input size for `disease` training & ONNX export (default `1024`, matching UI).
            use_pseudo_labels: When True, runs the teacher -> pseudo-label -> student loop for `fdi`.
            pseudo_min_conf: Teacher confidence gate for pseudo-labeling (default `0.65`).
            pseudo_min_teeth: Minimum unique teeth required to accept a pseudo-labeled X-ray.
            max_pseudo_images: Optional limit on extra X-rays scanned (`None` = all ~2,969).
            mirror_fdi_train: When True, adds anatomically remapped horizontal flips to `fdi` train.
            fdi_teacher_epochs: Training epochs for the FDI teacher model (when pseudo-labeling).
            fdi_student_epochs: Training epochs for the final FDI model.
            disease_epochs: Training epochs for the Disease model.
            val_ratio: Validation fraction for stratified splitting (default `0.2`).
            seed: Random seed for reproducible dataset splits.

        Returns:
            dict[str, Any]: Summary containing `fdi_weights`, `disease_weights`, and `pseudo_summary`.
        """
        device, workers = self.detect_device()
        summary: dict[str, Any] = {
            "fdi_weights": None,
            "disease_weights": None,
            "pseudo_summary": None,
        }

        # Stage 1: Prepare stratified FDI dataset with anatomically valid train mirrors.
        fdi_yaml = self.prepare_dataset(
            "fdi",
            val_ratio=val_ratio,
            seed=seed,
            stratified=True,
            mirror_fdi_train=mirror_fdi_train,
        )
        if fdi_yaml is None:
            return summary

        fdi_cfg = get_tier1_config("fdi", imgsz=fdi_imgsz, model=model)

        # Stage 2: Optional Teacher -> Pseudo-Label -> Student loop for FDI.
        if use_pseudo_labels:
            teacher_cfg = dict(fdi_cfg)
            teacher_cfg["epochs"] = fdi_teacher_epochs
            log.info("\n=== [Tier 1] Stage 2a: Training FDI Teacher Model ===")
            teacher_best = self.train_pipeline(
                "fdi",
                teacher_cfg,
                device,
                workers,
                do_export=False,
                do_eval=True,
                run_name_override="dentex_fdi_seg_teacher",
            )
            if teacher_best is not None:
                log.info("\n=== [Tier 1] Stage 2b: Generating Quality-Gated FDI Pseudo-Labels ===")
                summary["pseudo_summary"] = self.generate_fdi_pseudo_labels(
                    teacher_weights=teacher_best,
                    imgsz=fdi_imgsz,
                    min_conf=pseudo_min_conf,
                    min_teeth=pseudo_min_teeth,
                    max_images=max_pseudo_images,
                    device=device,
                )

            # Fine-tune student from teacher weights (or base model if teacher failed).
            student_cfg = dict(fdi_cfg)
            student_cfg["epochs"] = fdi_student_epochs
            if teacher_best is not None and teacher_best.exists():
                student_cfg["init_weights"] = str(teacher_best)

            log.info("\n=== [Tier 1] Stage 2c: Training FDI Student Model ===")
            summary["fdi_weights"] = self.train_pipeline(
                "fdi",
                student_cfg,
                device,
                workers,
                do_export=True,
                do_eval=True,
            )
        else:
            fdi_cfg["epochs"] = fdi_student_epochs
            summary["fdi_weights"] = self.train_pipeline(
                "fdi",
                fdi_cfg,
                device,
                workers,
                do_export=True,
                do_eval=True,
            )

        # Stage 3: Prepare stratified Disease dataset and transfer trained FDI weights.
        disease_yaml = self.prepare_dataset(
            "disease",
            val_ratio=val_ratio,
            seed=seed,
            stratified=True,
            mirror_fdi_train=False,
        )
        if disease_yaml is None:
            return summary

        disease_cfg = get_tier1_config("disease", imgsz=disease_imgsz, model=model)
        disease_cfg["epochs"] = disease_epochs
        disease_cfg["init_from_fdi"] = True
        if summary["fdi_weights"] is not None:
            disease_cfg["init_weights"] = str(summary["fdi_weights"])

        log.info("\n=== [Tier 1] Stage 3: Training Disease Model (FDI -> Disease Weight Transfer) ===")
        summary["disease_weights"] = self.train_pipeline(
            "disease",
            disease_cfg,
            device,
            workers,
            do_export=True,
            do_eval=True,
        )

        return summary

    # -----------------------------------------------------------------------
    # Interactive CLI Menu (for Local Execution)
    # -----------------------------------------------------------------------
    def run_cli(self):
        """
        Runs an interactive terminal menu allowing developers to download DENTEX, convert datasets,
        train models, generate FDI pseudo-labels, evaluate per-class thresholds, run the full
        Tier 1 pipeline, or export ONNX checkpoints on demand.
        """
        device, workers = self.detect_device()

        print("\n=== DENTEX Dual Segmentation Pipeline ===")
        print("1. Download DENTEX raw dataset (Hugging Face -> data_raw/)")
        print("2. Transform ONLY (stratified YOLO-seg + anatomically mirrored FDI train)")
        print("3. Train ONLY (use existing datasets/, optional ONNX export)")
        print("4. Full Run (Transform + Train + Eval + Export ONNX)")
        print("5. Export ONNX ONLY (from existing best.pt weights)")
        print("6. Tier 1 Full Run (Stratified + FDI Mirror + Pseudo-Labels + FDI->Disease Transfer)")
        print("7. Generate FDI Pseudo-Labels ONLY (from existing FDI best.pt)")
        print("8. Evaluate ONLY (per-class AP50 & optimal F1 confidence thresholds)")
        action = input("Select action [1-8, default=4]: ").strip() or "4"

        if action == "1":
            self.download_data()
            return

        if action == "6":
            use_pl = input("Enable semi-supervised FDI pseudo-labeling? [Y/n]: ").strip().lower() != "n"
            model = input("Base model [default=yolo11m-seg.pt]: ").strip() or "yolo11m-seg.pt"
            self.run_tier1_pipeline(model=model, use_pseudo_labels=use_pl)
            return

        if action == "7":
            min_conf_raw = input("Minimum teacher confidence [default=0.65]: ").strip()
            try:
                min_conf = float(min_conf_raw) if min_conf_raw else 0.65
            except ValueError:
                min_conf = 0.65
            self.generate_fdi_pseudo_labels(min_conf=min_conf, device=device)
            return

        keys = self.prompt_pipeline_keys()
        if not keys:
            return

        if action == "2":
            for key in keys:
                self.prepare_dataset(key)
            return

        if action == "3":
            cfg = self.prompt_training_config()
            exp_in = input("Export to ONNX after training? [Y/n]: ").strip().lower()
            do_export = exp_in != "n"
            for key in keys:
                self.train_pipeline(key, cfg, device, workers, do_export=do_export)
            return

        if action == "4":
            cfg = self.prompt_training_config()
            for key in keys:
                yaml_path = self.prepare_dataset(key)
                if yaml_path:
                    self.train_pipeline(key, cfg, device, workers, do_export=True)
            return

        if action == "5":
            imgsz_in = input("Export imgsz [leave blank for per-model default]: ").strip()
            custom_imgsz = None
            if imgsz_in:
                try:
                    parsed = int(imgsz_in)
                    if parsed >= 64:
                        custom_imgsz = parsed
                    else:
                        log.warning(f"Image size {parsed} is too small; using per-model defaults.")
                except ValueError:
                    log.warning(f"Invalid integer '{imgsz_in}'; using per-model defaults.")
            for key in keys:
                imgsz = custom_imgsz if custom_imgsz is not None else self.pipelines[key]["default_imgsz"]
                self.export_onnx(key, imgsz=imgsz)
            return

        if action == "8":
            for key in keys:
                self.evaluate_pipeline(key, device=device, save_report=True)
            return

        log.error("Invalid choice.")


if __name__ == "__main__":
    trainer = DentalDualTrainer(
        raw_dir="data_raw",
        datasets_root="datasets",
        exports_dir="exports",
    )
    trainer.run_cli()
