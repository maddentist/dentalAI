import os
import json
import shutil
import zipfile
import logging
import traceback
import torch
import random
from collections import Counter
from pathlib import Path
from huggingface_hub import login, snapshot_download
from ultralytics import YOLO
from tqdm import tqdm
from PIL import Image

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("dental_trainer.log", mode="w", encoding="utf-8")
    ]
)
log = logging.getLogger("DentalTrainer")

# DENTEX Disease Mapping (category_id_3)
DISEASES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]


class DentalMasterTrainer:
    def __init__(self):
        self.project_dir = Path(os.getcwd())
        self.raw_dir = self.project_dir / "data_raw"
        self.yolo_dir = self.project_dir / "datasets" / "dentex_pro"
        self.yolo_model = "yolo11s.pt"
        log.info(f"Project dir: {self.project_dir}")
        log.info(f"Raw dir:     {self.raw_dir}")
        log.info(f"YOLO dir:    {self.yolo_dir}")

    def download_and_extract(self):
        log.info("[1/4] Starting download & extraction...")
        token = os.getenv("HF_TOKEN") or input("Enter HF Token: ").strip()
        login(token=token)
        log.info("Authenticated with Hugging Face.")

        path = snapshot_download(repo_id="ibrahimhamamci/DENTEX", repo_type="dataset")
        log.info(f"HF snapshot path: {path}")

        copied = 0
        for item in Path(path).rglob("*"):
            if item.is_file():
                dest = self.raw_dir / item.relative_to(path)
                os.makedirs(dest.parent, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(item, dest)
                    copied += 1
        log.info(f"Copied {copied} new file(s) from cache to {self.raw_dir}")

        zips = list(self.raw_dir.rglob("*.zip"))
        log.info(f"Found {len(zips)} zip file(s): {[z.name for z in zips]}")
        for zf in zips:
            extract_to = zf.parent / zf.stem
            marker = extract_to / ".extracted_ok"

            # Verify every JSON inside the zip is actually present on disk
            with zipfile.ZipFile(zf, 'r') as zip_ref:
                expected_jsons = [n for n in zip_ref.namelist() if n.endswith('.json')]
                missing_jsons = [n for n in expected_jsons if not (extract_to / n).exists()]

                if marker.exists() and not missing_jsons:
                    log.info(f"Skipping {zf.name} (verified complete)")
                    continue

                if extract_to.exists() and (not marker.exists() or missing_jsons):
                    log.warning(
                        f"Incomplete extraction detected for {zf.name} "
                        f"(missing {len(missing_jsons)} JSON file(s)). Re-extracting..."
                    )

                log.info(f"Extracting {zf.name} -> {extract_to}")
                extract_to.mkdir(parents=True, exist_ok=True)
                zip_ref.extractall(extract_to)
                marker.write_text("ok", encoding="utf-8")

        log.info("Extraction complete.")

    def transform_data(self, val_ratio=0.2, seed=42):
        log.info("[2/4] Converting JSON annotations to YOLO format (with 80/20 train/val split)...")
        if self.yolo_dir.exists():
            log.info(f"Removing existing {self.yolo_dir}")
            shutil.rmtree(self.yolo_dir)

        train_img = self.yolo_dir / "images/train"
        train_lbl = self.yolo_dir / "labels/train"
        val_img = self.yolo_dir / "images/val"
        val_lbl = self.yolo_dir / "labels/val"
        for d in (train_img, train_lbl, val_img, val_lbl):
            d.mkdir(parents=True, exist_ok=True)

        jsons = list(self.raw_dir.rglob("*.json"))
        target_json = next((j for j in jsons if "disease" in j.name.lower()), None)
        if not target_json:
            log.error("No JSON file with 'disease' in its name was found!")
            return

        log.info(f"Selected JSON: {target_json}")
        img_search_root = target_json.parent
        log.info(f"Restricting image search to: {img_search_root}")
        
        with open(target_json, encoding="utf-8") as f:
            data = json.load(f)

        images = {img['id']: img for img in data['images']}
        log.info(f"JSON contains {len(images)} images and {len(data['annotations'])} annotations.")

        # Résolution des images sur disque + lecture des VRAIES dimensions PNG
        resolved_imgs = {}
        missing_imgs = 0
        dim_mismatches = 0

        for img_id, img_info in tqdm(images.items(), desc="Checking Image Dimensions"):
            img_name = os.path.basename(img_info['file_name'])
            source_img = next(img_search_root.rglob(img_name), None)
            if not source_img:
                missing_imgs += 1
                continue

            with Image.open(source_img) as im:
                actual_w, actual_h = im.size

            json_w, json_h = img_info.get('width'), img_info.get('height')
            if (actual_w, actual_h) != (json_w, json_h):
                dim_mismatches += 1
                if dim_mismatches <= 5:
                    log.warning(
                        f"Dimension mismatch for {img_name}: "
                        f"JSON=({json_w}x{json_h}) vs PNG=({actual_w}x{actual_h})"
                    )

            resolved_imgs[img_id] = (source_img, img_name, actual_w, actual_h)

        if dim_mismatches:
            log.warning(f"Total dimension mismatches corrected using actual PNG size: {dim_mismatches}")
        else:
            log.info("All JSON dimensions match actual PNG dimensions.")

        valid_labels = {}
        skip_reasons = Counter()
        class_counts = Counter()

        for ann in tqdm(data['annotations'], desc="Filtering Labels"):
            disease_id = ann.get('category_id_3')
            if disease_id is None:
                skip_reasons["missing_category_id_3"] += 1
                continue
            try:
                disease_id = int(disease_id)
            except (TypeError, ValueError):
                skip_reasons["non_integer_disease_id"] += 1
                continue
            if not (0 <= disease_id <= 3):
                skip_reasons[f"out_of_range_id_{disease_id}"] += 1
                continue

            img_id = ann['image_id']
            if img_id not in resolved_imgs:
                skip_reasons["missing_image_file"] += 1
                continue

            _, _, bw, bh = resolved_imgs[img_id]
            if bw <= 0 or bh <= 0:
                skip_reasons["non_positive_img_dim"] += 1
                continue

            segs = ann.get("segmentation")
            if not segs or not isinstance(segs, list) or len(segs[0]) < 6:
                skip_reasons["missing_or_invalid_segmentation"] += 1
                continue

            # Take the largest polygon if multiple are present
            poly = max(segs, key=len)
            if len(poly) < 6 or len(poly) % 2 != 0:
                skip_reasons["invalid_polygon_coords"] += 1
                continue

            coords = []
            for i in range(0, len(poly), 2):
                px = max(0.0, min(1.0, poly[i] / bw))
                py = max(0.0, min(1.0, poly[i + 1] / bh))
                coords.append(f"{px:.6f} {py:.6f}")

            valid_labels.setdefault(img_id, []).append(
                f"{disease_id} " + " ".join(coords)
            )
            class_counts[disease_id] += 1

        # Split 80/20 train/val
        img_ids = list(valid_labels.keys())
        random.Random(seed).shuffle(img_ids)
        val_count = max(1, int(len(img_ids) * val_ratio))
        val_ids = set(img_ids[:val_count])

        log.info(f"Valid images: {len(img_ids)} -> train={len(img_ids) - val_count}, val={val_count}")
        log.info(f"Class distribution: {dict(sorted(class_counts.items()))}")
        if skip_reasons:
            log.info(f"Skipped annotations breakdown: {dict(skip_reasons)}")

        for img_id in tqdm(img_ids, desc="Writing Files"):
            source_img, img_name, _, _ = resolved_imgs[img_id]
            labels = valid_labels[img_id]
            target_img_dir = val_img if img_id in val_ids else train_img
            target_lbl_dir = val_lbl if img_id in val_ids else train_lbl

            shutil.copy2(source_img, target_img_dir / img_name)
            with open(target_lbl_dir / f"{Path(img_name).stem}.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(labels))

        self._write_yaml()
        self.verify_dataset()

    def verify_dataset(self):
        """Sanity check before YOLO starts scanning."""
        log.info("--- Dataset Sanity Check ---")
        imgs = list((self.yolo_dir / "images/train").glob("*"))
        lbls = list((self.yolo_dir / "labels/train").glob("*.txt"))
        log.info(f"Images in train/: {len(imgs)} | Labels in train/: {len(lbls)}")

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        unmatched_lbls = lbl_stems - img_stems
        unmatched_imgs = img_stems - lbl_stems
        if unmatched_lbls:
            log.warning(f"{len(unmatched_lbls)} label(s) have no matching image. Sample: {list(unmatched_lbls)[:5]}")
        if unmatched_imgs:
            log.warning(f"{len(unmatched_imgs)} image(s) have no matching label. Sample: {list(unmatched_imgs)[:5]}")

        if lbls:
            sample = lbls[0]
            content = sample.read_text(encoding="utf-8").strip().splitlines()
            log.info(f"Sample label ({sample.name}, {len(content)} box(es)):")
            for line in content[:5]:
                log.info(f"  {line}")
        log.info("----------------------------")

    def _write_yaml(self):
        yaml_path = self.yolo_dir / "data.yaml"
        lines = [
            f"path: {self.yolo_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "names:",
        ]
        for idx, name in enumerate(DISEASES):
            lines.append(f"  {idx}: '{name}'")
        yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log.info(f"Wrote YAML config to {yaml_path}")
        
    def purge_caches(self):
        removed = 0
        for cache in self.yolo_dir.rglob("*.cache"):
            try:
                cache.unlink()
                log.info(f"Purged stale cache: {cache}")
                removed += 1
            except OSError as e:
                log.warning(f"Could not remove cache {cache}: {e}")
        log.info(f"Cache purge complete ({removed} file(s) removed).")

    def prompt_training_config(self):
        print("\n=== Training Speed / Accuracy Profile ===")
        print("1. Fast     (yolo11n-seg.pt | imgsz=416 | batch=4 | epochs=10)  ~3-5x faster on CPU")
        print("2. Balanced (yolo11n-seg.pt | imgsz=640 | batch=2 | epochs=15)  good for small lesions")
        print("3. Accurate (yolo11s-seg.pt | imgsz=640 | batch=2 | epochs=30)  slowest on CPU")
        print("4. Custom   (pick each option manually)")
        choice = input("Select profile [1-4, default=1]: ").strip() or "1"

        if choice == "1":
            return {"model": "yolo11n-seg.pt", "imgsz": 416, "batch": 4, "epochs": 10}
        elif choice == "2":
            return {"model": "yolo11n-seg.pt", "imgsz": 640, "batch": 2, "epochs": 15}
        elif choice == "3":
            return {"model": "yolo11s-seg.pt", "imgsz": 640, "batch": 2, "epochs": 30}

        # Custom manual selection
        model = input(f"Model (yolo11n-seg.pt / yolo11s-seg.pt) [default={self.yolo_model}]: ").strip() or self.yolo_model
        imgsz = int(input("Image size (416 / 512 / 640) [default=640]: ").strip() or 640)
        batch = int(input("Batch size (1 / 2 / 4 / 8) [default=2]: ").strip() or 2)
        epochs = int(input("Epochs [default=10]: ").strip() or 10)
        return {"model": model, "imgsz": imgsz, "batch": batch, "epochs": epochs}
    
    def detect_device(self):
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            log.info(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM) -> using device=0")
            return 0, 4  # (device, recommended workers)

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            log.info("Apple Silicon GPU (MPS) detected -> using device='mps'")
            return "mps", 2

        log.info("No CUDA/MPS GPU detected -> falling back to CPU (workers=0)")
        return "cpu", 0
    
    def train(self):
        log.info("[3/4] Starting YOLO Training...")
        yaml_path = self.yolo_dir / "data.yaml"
        if not yaml_path.exists():
            log.error(f"Missing {yaml_path}. Run Option 1 or 2 first to build the dataset.")
            return

        device, workers = self.detect_device()
        cfg = self.prompt_training_config()
        log.info(
            f"Training config -> model={cfg['model']}, imgsz={cfg['imgsz']}, "
            f"batch={cfg['batch']}, epochs={cfg['epochs']}, "
            f"device={device}, workers={workers}"
        )

        self.purge_caches()
        self.verify_dataset()

        try:
            model = YOLO(cfg["model"])
            results = model.train(
                data=str(yaml_path),
                epochs=cfg["epochs"],
                imgsz=cfg["imgsz"],
                batch=cfg["batch"],
                workers=workers,      # Keeps ARM64 / SQ3 from hanging
                device=device,
                verbose=True
            )
            
            save_dir = getattr(results, "save_dir", None)
            best_pt = Path(save_dir) / "weights" / "best.pt" if save_dir else None

            if best_pt and best_pt.exists():
                self.export_onnx(weights_path=best_pt, imgsz=cfg["imgsz"])
            else:
                # Fallback: grab the most recent runs/detect/train*/weights/best.pt
                self.export_onnx(imgsz=cfg["imgsz"])
        except Exception:
            log.error("Training crashed with full traceback:")
            log.error(traceback.format_exc())

    def export_onnx(self, weights_path=None, imgsz=416):
        if weights_path is None:
            # Grab the most recent runs/segment/train*/weights/best.pt
            candidates = sorted(
                Path("runs/segment").glob("train*/weights/best.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
                )
            if not candidates:
                log.error("No best.pt found under runs/detect/train*/weights/")
                return None
            weights_path = candidates[0]

        log.info(f"[4/4] Exporting {weights_path} to ONNX (imgsz={imgsz})...")
        model = YOLO(str(weights_path))
        onnx_path = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=17,
            simplify=True,
            dynamic=False,
        )
        log.info(f"ONNX model saved to: {onnx_path}")
        return onnx_path
    
if __name__ == "__main__":
    t = DentalMasterTrainer()
    print("--- Dental AI Trainer (Verbose Mode) ---")
    print("1. Full Pipeline (Download + Convert + Train)")
    print("2. Re-Convert & Train")
    print("3. Train Only")

    choice = input("> ").strip()
    if choice == '1':
        t.download_and_extract()
        t.transform_data()
    elif choice == '2':
        t.transform_data()

    t.train()