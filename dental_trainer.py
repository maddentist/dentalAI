"""
DentalAI Dual-Model YOLO11-seg Training & ONNX Export Pipeline.

This module downloads, converts, trains, and exports two complementary Ultralytics
YOLO11 instance-segmentation models from the Hugging Face DENTEX panoramic radiograph
dataset (`ibrahimhamamci/DENTEX`) for client-side inference in DentalAI's Blazor/WinUI app:

1. `fdi` (`teeth_fdi_seg.onnx`, 32 classes, default imgsz=640):
   Segments every permanent tooth and classifies its FDI number (11-18, 21-28, 31-38, 41-48).
   IMPORTANT: Horizontal flipping (`fliplr`) MUST remain 0.0 for FDI training because
   mirroring a panoramic X-ray swaps left and right dental quadrants (Q1 <-> Q2, Q4 <-> Q3).

2. `disease` (`disease_seg.onnx`, 4 classes, default imgsz=1024):
   Segments dental pathologies (`Impacted`, `Caries`, `Periapical Lesion`, `Deep Caries`).
   Trained at higher resolution (1024px) to preserve small interproximal caries and periapical
   radiolucencies; horizontal flipping (`fliplr=0.5`) is safe here because pathologies are
   left/right symmetric.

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
import os
import random
import shutil
import traceback
import zipfile
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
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

# Module-level logger shared across all dataset, training, and ONNX export stages.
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

# Canonical 32 permanent tooth FDI codes (11..18, 21..28, 31..38, 41..48).
# Must stay in exact 1:1 order with `DentalInferenceService.FdiClasses` in C#.
FDI_CLASSES = [f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)]

# Reverse lookup table mapping an FDI code string (e.g. "46") to its YOLO class index (0..31).
FDI_TO_IDX = {code: idx for idx, code in enumerate(FDI_CLASSES)}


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
        exports_dir (Path): Output directory where final `.onnx` model artifacts are copied.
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
            exports_dir: Path where final ONNX models are saved for UI consumption.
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
        print("4. Custom   (pick each option manually)")
        choice = input("Select profile [1-4, default=1]: ").strip() or "1"

        if choice == "1":
            return {"model": "yolo11n-seg.pt", "imgsz": 416, "batch": 4, "epochs": 10}
        if choice == "2":
            return {"model": "yolo11n-seg.pt", "imgsz": 640, "batch": 2, "epochs": 25}
        if choice == "3":
            return {"model": "yolo11s-seg.pt", "imgsz": 640, "batch": 2, "epochs": 50}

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

    def prepare_dataset(self, key: str, val_ratio: float = 0.2, seed: int = 42) -> Path | None:
        """
        Converts a DENTEX COCO-style JSON annotation file and its corresponding panoramic PNGs
        into a clean YOLO11-seg dataset directory (`images/{train,val}`, `labels/{train,val}`,
        and `data.yaml`) with a deterministic train/val split.

        Key data-hygiene steps performed:
            1. Restricts PNG lookup strictly to the JSON's parent folder (DENTEX reuses filenames
               like `train_0.png` across different task subfolders, so global lookup would mix images).
            2. Reads actual PNG pixel dimensions via PIL instead of trusting JSON width/height
               (correcting any metadata mismatches before normalizing polygon coordinates).
            3. Keeps the largest contour per annotation, clamps normalized coordinates to `[0, 1]`,
               and logs counts of any skipped/malformed annotations.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            val_ratio: Fraction of valid annotated images reserved for validation (default `0.2`).
            seed: Random seed ensuring reproducible train/val splits across runs.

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
        jsons = list(self.raw_dir.rglob("*.json"))
        target_json = next((j for j in jsons if json_filter(j.name.lower())), None)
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
        img_index = {p.name: p for p in img_search_root.rglob("*") if p.is_file()}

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

            coords = []
            for i in range(0, len(poly), 2):
                px = max(0.0, min(1.0, poly[i] / bw))
                py = max(0.0, min(1.0, poly[i + 1] / bh))
                coords.append(f"{px:.6f} {py:.6f}")

            valid_labels.setdefault(img_id, []).append(f"{class_id} " + " ".join(coords))
            class_counts[class_id] += 1

        # Step 6: Deterministic shuffled train/val split over all images that have >=1 valid label.
        img_ids = list(valid_labels.keys())
        random.Random(seed).shuffle(img_ids)
        val_count = max(1, int(len(img_ids) * val_ratio))
        val_ids = set(img_ids[:val_count])

        log.info(f"[{key}] Valid images: {len(img_ids)} -> train={len(img_ids) - val_count}, val={val_count}")
        log.info(f"[{key}] Active classes detected: {len(class_counts)}/{len(classes)}")
        if skip_reasons:
            log.info(f"[{key}] Skipped annotations: {dict(skip_reasons)}")

        # Step 7: Copy PNGs and write matching `.txt` YOLO label files into train/ and val/ splits.
        for img_id in tqdm(img_ids, desc=f"[{key}] Writing Files"):
            source_img, img_name, _, _ = resolved_imgs[img_id]
            target_img_dir = val_img if img_id in val_ids else train_img
            target_lbl_dir = val_lbl if img_id in val_ids else train_lbl

            shutil.copy2(source_img, target_img_dir / img_name)
            with open(target_lbl_dir / f"{Path(img_name).stem}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(valid_labels[img_id]))

        yaml_path = self._write_yaml(dataset_dir, classes)
        return yaml_path

    # -----------------------------------------------------------------------
    # 3. Training & ONNX Export
    # -----------------------------------------------------------------------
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
                recently modified matching `best.pt` under the current working directory.
            imgsz: Square export input size (must match `FdiInputSize=640` / `DiseaseInputSize=1024`
                in `DentalInferenceService.cs`).

        Returns:
            Path | None: Destination path of the copied `.onnx` file, or `None` if weights were missing.
        """
        pipe = self.pipelines[key]
        exports_dir = Path(self.exports_dir)
        exports_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Locate best.pt automatically under self.runs_dir first, then fallback to CWD.
        if weights_path is None:
            search_roots = [self.runs_dir, Path(".")] if self.runs_dir.exists() else [Path(".")]
            candidates = []
            for root in search_roots:
                candidates = sorted(
                    root.rglob(f"{pipe['run_name']}*/weights/best.pt"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                if candidates:
                    break
            if not candidates:
                log.error(f"No best.pt found for pipeline '{key}'.")
                return None
            weights_path = candidates[0]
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
        cfg: dict,
        device,
        workers: int,
        do_export: bool = True,
    ):
        """
        Trains a YOLO11-seg model for the specified pipeline (`"fdi"` or `"disease"`) and optionally
        exports its best checkpoint (`best.pt`) to ONNX immediately upon completion.

        Args:
            key: Pipeline identifier (`"fdi"` or `"disease"`).
            cfg: Hyperparameter dict (`model`, `imgsz`, `batch`, `epochs`, plus optional `patience`,
                `fliplr`, `flipud`, `degrees`, `scale`, `mosaic`).
            device: PyTorch device spec returned by `detect_device()` (int, list[int], or str).
            workers: Number of DataLoader worker processes.
            do_export: When True, exports `best.pt` to ONNX at `cfg["imgsz"]` after training completes.
        """
        pipe = self.pipelines[key]
        dataset_dir: Path = pipe["dataset_dir"]
        yaml_path = dataset_dir / "data.yaml"

        if not yaml_path.exists():
            log.error(f"Missing {yaml_path}. Run Transform first!")
            return

        # Step 1: Clear stale label caches so Ultralytics rescans the freshly generated dataset.
        self.purge_caches(dataset_dir)

        log.info(
            f"\n=== Training [{key}]: {pipe['title']} ===\n"
            f"model={cfg['model']} | imgsz={cfg['imgsz']} | batch={cfg['batch']} | "
            f"epochs={cfg['epochs']} | device={device} | workers={workers}"
        )

        # Step 2: Ensure total batch size is evenly divisible by GPU count in DDP multi-GPU runs.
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

        # Step 3: Launch Ultralytics YOLO11-seg training with dental-safe augmentation defaults
        # (no vertical flip, gentle rotation, and fliplr=0.0 by default to preserve left/right quadrants).
        try:
            model = YOLO(cfg["model"])
            results = model.train(
                data=str(yaml_path),
                epochs=cfg["epochs"],
                imgsz=cfg["imgsz"],
                batch=batch,
                workers=workers,
                device=device,
                patience=cfg.get("patience", 20),
                fliplr=cfg.get("fliplr", 0.0),
                flipud=cfg.get("flipud", 0.0),
                degrees=cfg.get("degrees", 5.0),
                scale=cfg.get("scale", 0.3),
                mosaic=cfg.get("mosaic", 0.0),
                project=project_dir,
                name=pipe["run_name"],
                exist_ok=True,
                verbose=True,
            )

            # Step 4: Export the exact run's best.pt checkpoint directly to ONNX.
            if do_export:
                save_dir = getattr(results, "save_dir", None)
                best_pt = Path(save_dir) / "weights" / "best.pt" if save_dir else None
                weights_arg = best_pt if best_pt and best_pt.exists() else None
                self.export_onnx(key, weights_path=weights_arg, imgsz=cfg["imgsz"])
        except Exception:
            log.error(f"Pipeline '{key}' crashed:")
            log.error(traceback.format_exc())

    # -----------------------------------------------------------------------
    # Interactive CLI Menu (for Local Execution)
    # -----------------------------------------------------------------------
    def run_cli(self):
        """
        Runs an interactive terminal menu allowing developers to download DENTEX, convert datasets,
        train models, run the full pipeline, or export ONNX checkpoints on demand.
        """
        device, workers = self.detect_device()

        print("\n=== DENTEX Dual Segmentation Pipeline ===")
        print("1. Download DENTEX raw dataset (Hugging Face -> data_raw/)")
        print("2. Transform ONLY (JSON polygons -> YOLO-seg + 80/20 split)")
        print("3. Train ONLY (use existing datasets/, optional ONNX export)")
        print("4. Full Run (Transform + Train + Export ONNX)")
        print("5. Export ONNX ONLY (from existing best.pt weights)")
        action = input("Select action [1-5, default=4]: ").strip() or "4"

        if action == "1":
            self.download_data()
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

        log.error("Invalid choice.")


if __name__ == "__main__":
    trainer = DentalDualTrainer(
        raw_dir="data_raw",
        datasets_root="datasets",
        exports_dir="exports",
    )
    trainer.run_cli()
