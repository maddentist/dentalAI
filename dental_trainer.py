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
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("DentalDualTrainer")

# ---------------------------------------------------------------------------
# Class Definitions
# ---------------------------------------------------------------------------
DISEASE_CLASSES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]

# DENTEX quadrant_id (0..3) -> FDI tens digit (1..4)
FDI_QUADRANTS = {0: 1, 1: 2, 2: 3, 3: 4}
FDI_CLASSES = [f"{q}{n}" for q in (1, 2, 3, 4) for n in range(1, 9)]  # 32 classes
FDI_TO_IDX = {code: idx for idx, code in enumerate(FDI_CLASSES)}


def map_disease_class(ann):
    cid = ann.get("category_id_3")
    if cid is None:
        return None
    try:
        cid = int(cid)
    except (TypeError, ValueError):
        return None
    return cid if 0 <= cid < len(DISEASE_CLASSES) else None


def map_fdi_class(ann):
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
    fdi_code = f"{FDI_QUADRANTS[q]}{e + 1}"
    return FDI_TO_IDX.get(fdi_code)


# ---------------------------------------------------------------------------
# Dual Pipeline Trainer
# ---------------------------------------------------------------------------
class DentalDualTrainer:
    def __init__(
        self,
        raw_dir="data_raw",
        datasets_root="datasets",
        exports_dir="exports",
    ):
        self.raw_dir = Path(raw_dir)
        self.datasets_root = Path(datasets_root)
        self.exports_dir = Path(exports_dir)
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        self.pipelines = {
            "fdi": {
                "title": "FDI Teeth Segmentation (32 classes, sound + diseased)",
                "dataset_dir": self.datasets_root / "dentex_fdi_seg",
                "classes": FDI_CLASSES,
                "class_mapper": map_fdi_class,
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
        Downloads the DENTEX dataset from Hugging Face into self.raw_dir
        and extracts any .zip archives found.
        Requires: pip install huggingface_hub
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

        # Auto-extract any downloaded .zip files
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
    # Device & Runtime Config
    # -----------------------------------------------------------------------
    def detect_device(self):
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

            if gpu_count > 1:
                devices = list(range(gpu_count))  # e.g. [0, 1]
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

    def prompt_training_config(self):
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
        imgsz = int(input("Image size (416 / 512 / 640) [default=640]: ").strip() or 640)
        batch = int(input("Batch size (1 / 2 / 4 / 8) [default=2]: ").strip() or 2)
        epochs = int(input("Epochs [default=20]: ").strip() or 20)
        return {"model": model, "imgsz": imgsz, "batch": batch, "epochs": epochs}

    def prompt_pipeline_keys(self):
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
    # 2. Transform / Convert (COCO Segmentation Polygon -> YOLO-seg)
    # -----------------------------------------------------------------------
    def _write_yaml(self, dataset_dir: Path, classes: list[str]):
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
        for cache_file in dataset_dir.rglob("*.cache"):
            cache_file.unlink(missing_ok=True)

    def prepare_dataset(self, key: str, val_ratio: float = 0.2, seed: int = 42):
        pipe = self.pipelines[key]
        dataset_dir: Path = pipe["dataset_dir"]
        classes = pipe["classes"]
        class_mapper = pipe["class_mapper"]
        json_filter = pipe["json_filter"]

        log.info(f"\n=== Transforming Dataset: {pipe['title']} ===")
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)

        train_img = dataset_dir / "images/train"
        train_lbl = dataset_dir / "labels/train"
        val_img = dataset_dir / "images/val"
        val_lbl = dataset_dir / "labels/val"
        for d in (train_img, train_lbl, val_img, val_lbl):
            d.mkdir(parents=True, exist_ok=True)

        jsons = list(self.raw_dir.rglob("*.json"))
        target_json = next((j for j in jsons if json_filter(j.name.lower())), None)
        if not target_json:
            log.error(f"Could not find JSON file for pipeline '{key}' under {self.raw_dir}")
            return None

        # Restrict image search strictly to the folder containing target_json
        img_search_root = target_json.parent
        log.info(f"Selected JSON: {target_json}")
        log.info(f"Restricting image lookup to: {img_search_root}")

        with open(target_json, encoding="utf-8") as f:
            data = json.load(f)

        images = {img["id"]: img for img in data["images"]}
        log.info(f"JSON contains {len(images)} images and {len(data['annotations'])} annotations.")

        # Index all files under img_search_root once (avoids O(N^2) rglob per image)
        img_index = {p.name: p for p in img_search_root.rglob("*") if p.is_file()}

        # Resolve image paths and verify actual PNG dimensions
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

        # Convert segmentation polygons to normalized YOLO-seg format
        valid_labels = {}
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

        # Reproducible 80/20 split
        img_ids = list(valid_labels.keys())
        random.Random(seed).shuffle(img_ids)
        val_count = max(1, int(len(img_ids) * val_ratio))
        val_ids = set(img_ids[:val_count])

        log.info(f"[{key}] Valid images: {len(img_ids)} -> train={len(img_ids) - val_count}, val={val_count}")
        log.info(f"[{key}] Active classes detected: {len(class_counts)}/{len(classes)}")
        if skip_reasons:
            log.info(f"[{key}] Skipped annotations: {dict(skip_reasons)}")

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
    def export_onnx(self, key: str, weights_path: Path | str | None = None, imgsz: int = 640):
        pipe = self.pipelines[key]
        exports_dir = Path(self.exports_dir)
        exports_dir.mkdir(parents=True, exist_ok=True)

        # 1. Locate best.pt automatically if not explicitly provided
        if weights_path is None:
            candidates = sorted(
                Path(".").rglob(f"{pipe['run_name']}*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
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

        # 2. Export to ONNX (fixed input shape matching Blazor/ONNX Runtime Web)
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

        # 3. Move/copy to exports_dir with the expected filename
        dest_name = pipe.get("export_name", f"{key}_seg.onnx")
        dest_path = exports_dir / dest_name
        shutil.copy2(exported_path, dest_path)

        size_mb = dest_path.stat().st_size / (1024 ** 2)
        log.info(f"Saved ONNX export for '{key}' -> {dest_path} ({size_mb:.1f} MB)")
        return dest_path

    def train_pipeline(self, key: str, cfg: dict, device, workers: int, do_export: bool = True):
        pipe = self.pipelines[key]
        dataset_dir: Path = pipe["dataset_dir"]
        yaml_path = dataset_dir / "data.yaml"

        if not yaml_path.exists():
            log.error(f"Missing {yaml_path}. Run Transform first!")
            return

        self.purge_caches(dataset_dir)

        log.info(
            f"\n=== Training [{key}]: {pipe['title']} ===\n"
            f"model={cfg['model']} | imgsz={cfg['imgsz']} | batch={cfg['batch']} | "
            f"epochs={cfg['epochs']} | device={device} | workers={workers}"
        )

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

        project_dir = str(Path("runs/segment").resolve())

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

            if do_export:
                save_dir = getattr(results, "save_dir", None)
                best_pt = Path(save_dir) / "weights" / "best.pt" if save_dir else None
                weights_arg = best_pt if best_pt and best_pt.exists() else None
                self.export_onnx(key, weights_path=weights_arg, imgsz=cfg["imgsz"])
        except Exception:
            log.error(f"Pipeline '{key}' crashed:")
            log.error(traceback.format_exc())

    # -----------------------------------------------------------------------
    # CLI Menu
    # -----------------------------------------------------------------------
    def run_cli(self):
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
            for key in keys:
                imgsz = int(imgsz_in) if imgsz_in else self.pipelines[key]["default_imgsz"]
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
