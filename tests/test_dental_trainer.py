"""
Unit Tests for DentalAI's Tier 1 Training Pipeline (`dental_trainer.py`).

Verifies all pure clinical, geometric, dataset-splitting, pseudo-labeling, weight-transfer,
and threshold-optimization helpers using Python's built-in `unittest` module (no external
test runner required).

Run locally:
    .\\venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

# Ensure the parent `DentalAI.train` directory is importable regardless of working directory.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import dental_trainer as dt  # noqa: E402


class TestClassMappersAndFdiMirroring(unittest.TestCase):
    """Tests DENTEX COCO category mapping and anatomically valid horizontal FDI mirroring."""

    def test_map_fdi_class_valid_and_invalid(self):
        """Verifies quadrant/enumeration mapping to canonical 32-class FDI indices."""
        # Quadrant 0 (Q1) + tooth 0 -> FDI "11" (index 0)
        self.assertEqual(dt.map_fdi_class({"category_id_1": 0, "category_id_2": 0}), 0)
        # Quadrant 3 (Q4) + tooth 7 -> FDI "48" (index 31)
        self.assertEqual(dt.map_fdi_class({"category_id_1": 3, "category_id_2": 7}), 31)
        # Out-of-range or missing fields return None
        self.assertIsNone(dt.map_fdi_class({"category_id_1": 4, "category_id_2": 0}))
        self.assertIsNone(dt.map_fdi_class({"category_id_1": 1, "category_id_2": 8}))
        self.assertIsNone(dt.map_fdi_class({"category_id_1": None, "category_id_2": 2}))

    def test_map_disease_class_valid_and_invalid(self):
        """Verifies 4-class pathology index validation."""
        for idx in range(len(dt.DISEASE_CLASSES)):
            self.assertEqual(dt.map_disease_class({"category_id_3": idx}), idx)
        self.assertIsNone(dt.map_disease_class({"category_id_3": -1}))
        self.assertIsNone(dt.map_disease_class({"category_id_3": 4}))
        self.assertIsNone(dt.map_disease_class({}))

    def test_mirror_fdi_class_idx_swaps_quadrants_and_is_involution(self):
        """Mirroring swaps Q1<->Q2 and Q3<->Q4 while preserving tooth rank, and double-mirror is identity."""
        expected_pairs = [
            ("11", "21"),
            ("18", "28"),
            ("31", "41"),
            ("36", "46"),
            ("48", "38"),
        ]
        for orig_fdi, mirrored_fdi in expected_pairs:
            orig_idx = dt.FDI_TO_IDX[orig_fdi]
            expected_idx = dt.FDI_TO_IDX[mirrored_fdi]
            self.assertEqual(dt.mirror_fdi_class_idx(orig_idx), expected_idx)

        # Every valid FDI index must map back to itself when mirrored twice.
        for idx in range(len(dt.FDI_CLASSES)):
            mirrored = dt.mirror_fdi_class_idx(idx)
            self.assertIsNotNone(mirrored)
            self.assertNotEqual(mirrored, idx)
            self.assertEqual(dt.mirror_fdi_class_idx(mirrored), idx)

        self.assertIsNone(dt.mirror_fdi_class_idx(-1))
        self.assertIsNone(dt.mirror_fdi_class_idx(32))

    def test_mirror_yolo_seg_line_flips_x_and_remaps_fdi(self):
        """Horizontal line mirroring transforms x -> 1-x, keeps y fixed, and remaps Q1->Q2."""
        # Tooth 16 (index 5) with triangle polygon
        line = f"{dt.FDI_TO_IDX['16']} 0.200000 0.300000 0.250000 0.350000 0.220000 0.400000"
        mirrored = dt.mirror_yolo_seg_line(line, remap_fdi=True)
        expected = f"{dt.FDI_TO_IDX['26']} 0.800000 0.300000 0.750000 0.350000 0.780000 0.400000"
        self.assertEqual(mirrored, expected)

        # Without FDI remapping, class index stays unchanged.
        mirrored_same_cls = dt.mirror_yolo_seg_line(line, remap_fdi=False)
        self.assertTrue(mirrored_same_cls.startswith(f"{dt.FDI_TO_IDX['16']} 0.800000 0.300000"))

        # Malformed lines (too few tokens or odd coordinate count) return None.
        self.assertIsNone(dt.mirror_yolo_seg_line("0 0.1 0.2 0.3 0.4"))
        self.assertIsNone(dt.mirror_yolo_seg_line("0 0.1 0.2 0.3 0.4 0.5"))
        self.assertIsNone(dt.mirror_yolo_seg_line("99 0.1 0.2 0.3 0.4 0.5 0.6", remap_fdi=True))

    def test_format_yolo_seg_line_clamps_and_validates(self):
        """Coordinates outside [0, 1] are clamped; non-finite or <3 vertex polygons return None."""
        formatted = dt.format_yolo_seg_line(2, [(-0.2, 1.5), (0.5, 0.5), (0.8, 0.2)])
        self.assertEqual(formatted, "2 0.000000 1.000000 0.500000 0.500000 0.800000 0.200000")
        self.assertIsNone(dt.format_yolo_seg_line(0, [(0.1, 0.2), (0.3, 0.4)]))
        self.assertIsNone(dt.format_yolo_seg_line(0, [(float("nan"), 0.2), (0.3, 0.4), (0.5, 0.6)]))


class TestStratifiedSplit(unittest.TestCase):
    """Tests iterative multi-label stratification across rare and common classes."""

    def test_stratified_split_preserves_rare_class_balance_and_determinism(self):
        """Ensures rare pathology classes appear proportionally in both train and val splits."""
        # Construct 100 multi-label images:
        #   class 0 (common): 80 images
        #   class 1 (medium): 40 images
        #   class 2 (rare, e.g., Periapical Lesion): 15 images
        #   class 3 (very rare): 10 images
        image_classes: dict[int, set[int]] = {}
        for img_id in range(100):
            cls_set: set[int] = set()
            if img_id < 80:
                cls_set.add(0)
            if img_id % 5 in (0, 1):
                cls_set.add(1)
            if img_id < 15:
                cls_set.add(2)
            if img_id >= 90:
                cls_set.add(3)
            if not cls_set:
                cls_set.add(0)
            image_classes[img_id] = cls_set

        train_a, val_a = dt.stratified_train_val_split(image_classes, val_ratio=0.2, seed=42)
        train_b, val_b = dt.stratified_train_val_split(image_classes, val_ratio=0.2, seed=42)

        # Deterministic & complete disjoint partition
        self.assertEqual(train_a, train_b)
        self.assertEqual(val_a, val_b)
        self.assertEqual(len(val_a), 20)
        self.assertEqual(len(train_a), 80)
        self.assertTrue(set(train_a).isdisjoint(val_a))
        self.assertEqual(set(train_a) | val_a, set(image_classes.keys()))

        # Rare class 2 (15 imgs -> target 3 in val) and class 3 (10 imgs -> target 2 in val)
        val_c2 = sum(1 for i in val_a if 2 in image_classes[i])
        val_c3 = sum(1 for i in val_a if 3 in image_classes[i])
        self.assertGreaterEqual(val_c2, 2)
        self.assertLessEqual(val_c2, 4)
        self.assertGreaterEqual(val_c3, 1)
        self.assertLessEqual(val_c3, 3)

    def test_stratified_split_edge_cases(self):
        """Empty and single-image inputs do not crash and return valid partitions."""
        self.assertEqual(dt.stratified_train_val_split({}, val_ratio=0.2), ([], set()))
        self.assertEqual(dt.stratified_train_val_split({1: {0}}, val_ratio=0.2), ([1], set()))


class TestPseudoLabelFilteringAndDiscovery(unittest.TestCase):
    """Tests teacher pseudo-label anatomical gating and leak-free image discovery."""

    @staticmethod
    def _build_valid_jaw_detections(conf: float = 0.85) -> list[dict]:
        """Creates 16 anatomically valid detections (4 teeth per quadrant) on a panoramic canvas."""
        dets = []
        # Q1 (upper-right -> viewer left, upper)
        for rank, cx in zip((1, 2, 3, 4), (0.45, 0.38, 0.31, 0.24)):
            dets.append({
                "class_idx": dt.FDI_TO_IDX[f"1{rank}"],
                "conf": conf,
                "cx": cx,
                "cy": 0.35,
                "polygon": [(cx - 0.02, 0.30), (cx + 0.02, 0.30), (cx, 0.40)],
            })
        # Q2 (upper-left -> viewer right, upper)
        for rank, cx in zip((1, 2, 3, 4), (0.55, 0.62, 0.69, 0.76)):
            dets.append({
                "class_idx": dt.FDI_TO_IDX[f"2{rank}"],
                "conf": conf,
                "cx": cx,
                "cy": 0.35,
                "polygon": [(cx - 0.02, 0.30), (cx + 0.02, 0.30), (cx, 0.40)],
            })
        # Q3 (lower-left -> viewer right, lower)
        for rank, cx in zip((1, 2, 3, 4), (0.55, 0.62, 0.69, 0.76)):
            dets.append({
                "class_idx": dt.FDI_TO_IDX[f"3{rank}"],
                "conf": conf,
                "cx": cx,
                "cy": 0.68,
                "polygon": [(cx - 0.02, 0.63), (cx + 0.02, 0.63), (cx, 0.73)],
            })
        # Q4 (lower-right -> viewer left, lower)
        for rank, cx in zip((1, 2, 3, 4), (0.45, 0.38, 0.31, 0.24)):
            dets.append({
                "class_idx": dt.FDI_TO_IDX[f"4{rank}"],
                "conf": conf,
                "cx": cx,
                "cy": 0.68,
                "polygon": [(cx - 0.02, 0.63), (cx + 0.02, 0.63), (cx, 0.73)],
            })
        return dets

    def test_filter_accepts_valid_jaw_and_deduplicates_classes(self):
        """Accepts a clean panoramic prediction set and keeps only the highest-conf duplicate."""
        dets = self._build_valid_jaw_detections(conf=0.80)
        # Inject a lower-confidence duplicate of tooth 11 and a sub-threshold noise box.
        dets.append({
            "class_idx": dt.FDI_TO_IDX["11"],
            "conf": 0.66,
            "cx": 0.44,
            "cy": 0.35,
            "polygon": [(0.42, 0.30), (0.46, 0.30), (0.44, 0.40)],
        })
        dets.append({
            "class_idx": dt.FDI_TO_IDX["18"],
            "conf": 0.30,  # below min_conf=0.65
            "cx": 0.15,
            "cy": 0.35,
            "polygon": [(0.13, 0.30), (0.17, 0.30), (0.15, 0.40)],
        })

        kept, reason = dt.filter_fdi_pseudo_detections(dets, min_conf=0.65, min_teeth=12)
        self.assertEqual(reason, "ok")
        self.assertEqual(len(kept), 16)
        tooth_11 = next(d for d in kept if d["class_idx"] == dt.FDI_TO_IDX["11"])
        self.assertAlmostEqual(tooth_11["conf"], 0.80)

    def test_filter_rejects_inverted_arches_or_swapped_sides(self):
        """Rejects anatomically impossible vertical or horizontal jaw inversions."""
        # Flip vertical positions so upper arch sits below lower arch.
        vert_inverted = self._build_valid_jaw_detections()
        for d in vert_inverted:
            d["cy"] = 1.0 - d["cy"]
        kept, reason = dt.filter_fdi_pseudo_detections(vert_inverted, min_conf=0.65, min_teeth=12)
        self.assertEqual(kept, [])
        self.assertEqual(reason, "inverted_vertical_arches")

        # Flip horizontal positions without remapping FDI labels.
        horiz_inverted = self._build_valid_jaw_detections()
        for d in horiz_inverted:
            d["cx"] = 1.0 - d["cx"]
        kept, reason = dt.filter_fdi_pseudo_detections(horiz_inverted, min_conf=0.65, min_teeth=12)
        self.assertEqual(kept, [])
        self.assertEqual(reason, "inverted_horizontal_quadrants")

    def test_discover_extra_fdi_images_excludes_val_test_gt_and_checkpoints(self):
        """Only scans extra DENTEX training_data subsets and never leaks val/test/GT images."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DENTEX"
            files_to_create = [
                # Should be INCLUDED:
                root / "training_data/training_data/unlabelled/xrays/train_0.png",
                root / "training_data/training_data/quadrant/xrays/train_0.png",
                root / "training_data/training_data/quadrant-enumeration-disease/xrays/train_0.png",
                # Should be EXCLUDED:
                root / "training_data/training_data/quadrant_enumeration/xrays/train_0.png",
                root / "training_data/training_data/unlabelled/xrays/.ipynb_checkpoints/train_0.png",
                root / "validation_data/validation_data/quadrant_enumeration_disease/xrays/val_0.png",
                root / "test_data/disease/input/test_0.png",
            ]
            for fpath in files_to_create:
                fpath.parent.mkdir(parents=True, exist_ok=True)
                fpath.write_bytes(b"fake")

            found = dt.discover_extra_fdi_images(root)
            tags = sorted(tag for tag, _ in found)
            self.assertEqual(tags, ["dis", "quad", "unlbl"])
            for _, p in found:
                self.assertNotIn("validation_data", p.parts)
                self.assertNotIn("test_data", p.parts)
                self.assertNotIn("quadrant_enumeration", p.parts)
                self.assertNotIn(".ipynb_checkpoints", p.parts)


class TestThresholdsConfigAndDatasetPipeline(unittest.TestCase):
    """Tests optimal F1 threshold extraction, Tier 1 presets, dataset mirroring, and weight transfer."""

    def test_compute_optimal_conf_thresholds(self):
        """Locates exact confidence bin maximizing F1 per class and computes macro average."""
        conf_grid = [0.1, 0.25, 0.4, 0.6]
        f1_curve = [
            [0.40, 0.55, 0.82, 0.70],  # Impacted -> peaks at 0.4
            [0.50, 0.64, 0.60, 0.30],  # Caries   -> peaks at 0.25
        ]
        result = dt.compute_optimal_conf_thresholds(
            f1_curve=f1_curve,
            conf_grid=conf_grid,
            class_names=dt.DISEASE_CLASSES,
            class_indices=[0, 1],
        )
        self.assertAlmostEqual(result["Impacted"]["best_conf"], 0.4)
        self.assertAlmostEqual(result["Impacted"]["best_f1"], 0.82)
        self.assertAlmostEqual(result["Caries"]["best_conf"], 0.25)
        self.assertAlmostEqual(result["_macro"]["mean_best_conf"], 0.325)

    def test_get_tier1_config_defaults_and_safety(self):
        """Verifies safe dental hyperparameters for FDI and Disease Tier 1 presets."""
        fdi_cfg = dt.get_tier1_config("fdi")
        dis_cfg = dt.get_tier1_config("disease")

        self.assertEqual(fdi_cfg["fliplr"], 0.0)
        self.assertEqual(fdi_cfg["imgsz"], 1024)
        self.assertEqual(fdi_cfg["batch"], 6)
        self.assertEqual(fdi_cfg["hsv_h"], 0.0)
        self.assertEqual(fdi_cfg["hsv_s"], 0.0)
        self.assertTrue(fdi_cfg["cos_lr"])
        self.assertFalse(fdi_cfg["init_from_fdi"])

        self.assertEqual(dis_cfg["fliplr"], 0.5)
        self.assertEqual(dis_cfg["imgsz"], 1024)
        self.assertTrue(dis_cfg["init_from_fdi"])

        with self.assertRaises(ValueError):
            dt.get_tier1_config("unknown")

    def test_prepare_dataset_mirrors_only_fdi_train_never_val(self):
        """End-to-end check that FDI prepare_dataset mirrors ONLY train images with remapped labels."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            enum_dir = tmp_path / "raw/training_data/training_data/quadrant_enumeration"
            xrays_dir = enum_dir / "xrays"
            xrays_dir.mkdir(parents=True, exist_ok=True)

            # Create 5 synthetic asymmetric panoramic PNGs (left pixel white, right pixel black)
            # so we can verify actual image pixel mirroring too!
            coco_images = []
            coco_anns = []
            for idx in range(5):
                fname = f"train_{idx}.png"
                im = Image.new("RGB", (100, 50), color=(0, 0, 0))
                im.putpixel((10, 25), (255, 255, 255))
                im.save(xrays_dir / fname)

                coco_images.append({"id": idx, "file_name": fname, "width": 100, "height": 50})
                # Tooth 16 (q=0, e=5) on viewer's left side (x in 10..30)
                coco_anns.append({
                    "id": idx,
                    "image_id": idx,
                    "category_id_1": 0,
                    "category_id_2": 5,
                    "segmentation": [[10, 10, 30, 10, 20, 40]],
                })

            json_path = enum_dir / "train_quadrant_enumeration.json"
            json_path.write_text(
                json.dumps({"images": coco_images, "annotations": coco_anns}),
                encoding="utf-8",
            )

            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=tmp_path / "exports",
                runs_dir=tmp_path / "runs",
            )
            yaml_path = trainer.prepare_dataset("fdi", val_ratio=0.2, seed=42, mirror_fdi_train=True)
            self.assertIsNotNone(yaml_path)
            self.assertTrue(yaml_path.exists())

            train_imgs = sorted((tmp_path / "datasets/dentex_fdi_seg/images/train").glob("*.png"))
            val_imgs = sorted((tmp_path / "datasets/dentex_fdi_seg/images/val").glob("*.png"))

            # 5 images with val_ratio=0.2 -> 1 val (unmirrored) + 4 train * 2 = 8 train images
            self.assertEqual(len(val_imgs), 1)
            self.assertEqual(len(train_imgs), 8)
            self.assertFalse(any("_mirror" in p.stem for p in val_imgs))

            # Verify one mirrored pair has flipped pixel AND remapped FDI class (16 -> 26).
            mirror_img_path = next(p for p in train_imgs if p.stem.endswith("_mirror"))
            with Image.open(mirror_img_path) as mim:
                # Original white pixel at x=10 in width=100 maps to x=89 after ImageOps.mirror.
                self.assertEqual(mim.getpixel((89, 25)), (255, 255, 255))
                self.assertEqual(mim.getpixel((10, 25)), (0, 0, 0))

            mirror_lbl_path = (
                tmp_path / "datasets/dentex_fdi_seg/labels/train" / f"{mirror_img_path.stem}.txt"
            )
            mirror_line = mirror_lbl_path.read_text(encoding="utf-8").strip()
            self.assertTrue(mirror_line.startswith(f"{dt.FDI_TO_IDX['26']} 0.900000 0.200000"))

    def test_resolve_init_weights_transfers_fdi_to_disease(self):
        """When init_from_fdi=True, disease loads trained FDI best.pt if available, else falls back."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=tmp_path / "exports",
                runs_dir=tmp_path / "runs",
            )
            cfg = dt.get_tier1_config("disease")

            # Before FDI training exists: gracefully falls back to cfg["model"].
            self.assertEqual(trainer.resolve_init_weights("disease", cfg), "yolo11m-seg.pt")

            # Once FDI best.pt exists: automatically resolves to it, preferring final student
            # weights over intermediate *_teacher weights even if the teacher file is present.
            teacher_best = tmp_path / "runs/dentex_fdi_seg_teacher/weights/best.pt"
            teacher_best.parent.mkdir(parents=True, exist_ok=True)
            teacher_best.write_bytes(b"fake_teacher")
            self.assertEqual(trainer.resolve_init_weights("disease", cfg), str(teacher_best))

            fdi_best = tmp_path / "runs/dentex_fdi_seg/weights/best.pt"
            fdi_best.parent.mkdir(parents=True, exist_ok=True)
            fdi_best.write_bytes(b"fake_pt")
            self.assertEqual(trainer.resolve_init_weights("disease", cfg), str(fdi_best))


class TestTier2ToothCropClassifierPipeline(unittest.TestCase):
    """Tests Tier 2 tooth-crop padding, CLAHE, multi-label grouping, metrics, and ONNX export."""

    def test_compute_tooth_crop_box_pads_and_clamps(self):
        """Adds +25% horizontal and +30% vertical context margins and clamps to radiograph bounds."""
        # Box 100x200 at (500, 300) inside 2000x1000 image -> pad_x=25, pad_y=60
        cx1, cy1, cx2, cy2 = dt.compute_tooth_crop_box(500, 300, 600, 500, 2000, 1000)
        self.assertEqual((cx1, cy1, cx2, cy2), (475, 240, 625, 560))

        # Near top-left corner clamps cleanly to 0 without negative coordinates.
        cx1, cy1, cx2, cy2 = dt.compute_tooth_crop_box(5, 5, 45, 55, 100, 100)
        self.assertEqual((cx1, cy1), (0, 0))
        self.assertLessEqual(cx2, 100)
        self.assertLessEqual(cy2, 100)

    def test_group_disease_annotations_merges_multilabel_same_tooth(self):
        """Co-occurring pathologies on the same tooth merge into one multi-hot [0/1 x 4] record."""
        anns = [
            # Tooth 46 (q=3, e=5) has BOTH Deep Caries (3) and Periapical Lesion (2)
            {"category_id_1": 3, "category_id_2": 5, "category_id_3": 3, "bbox": [100, 200, 80, 140]},
            {"category_id_1": 3, "category_id_2": 5, "category_id_3": 2, "bbox": [102, 205, 78, 145]},
            # Separate tooth 38 (q=2, e=7) has Impacted (0)
            {"category_id_1": 2, "category_id_2": 7, "category_id_3": 0, "bbox": [700, 220, 90, 120]},
        ]
        groups = dt.group_disease_annotations_by_tooth(anns, img_w=1000, img_h=600)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["labels"], [0, 0, 1, 1])
        self.assertEqual(groups[1]["labels"], [1, 0, 0, 0])

    def test_extract_square_clahe_tooth_crop_preserves_shape_and_enhances_contrast(self):
        """Extracts a 224x224 RGB CLAHE-enhanced square crop with grayscale-equal channels."""
        # Create a low-contrast synthetic panoramic radiograph with a dark lesion patch inside a bright tooth.
        import numpy as np
        arr = np.full((300, 600), 110, dtype=np.uint8)
        arr[80:200, 250:320] = 145
        arr[120:150, 270:295] = 95
        pil_img = Image.fromarray(arr, mode="L").convert("RGB")

        crop = dt.extract_square_clahe_tooth_crop(pil_img, (250, 80, 320, 200), target_size=224)
        self.assertEqual(crop.size, (224, 224))
        self.assertEqual(crop.mode, "RGB")
        crop_np = np.asarray(crop)
        # All 3 channels must remain identical grayscale luminance after CLAHE.
        self.assertTrue(np.array_equal(crop_np[:, :, 0], crop_np[:, :, 1]))
        self.assertTrue(np.array_equal(crop_np[:, :, 1], crop_np[:, :, 2]))
        # CLAHE should expand dynamic range beyond the original [95..145] span.
        self.assertGreater(int(crop_np.max()) - int(crop_np.min()), 50)

    def test_multilabel_weights_and_eval_metrics(self):
        """Verifies imbalance weights boost rare classes and exact AP/F1 threshold metrics match."""
        labels = [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 1],
        ]
        pos_w, sample_w = dt.compute_multilabel_class_weights(labels)
        self.assertEqual(len(pos_w), 4)
        self.assertEqual(len(sample_w), len(labels))
        # Sound samples keep weight 1.0 while diseased samples receive > 1.0 oversampling weight.
        self.assertEqual(sample_w[0], 1.0)
        self.assertGreater(sample_w[6], 1.0)

        # Perfect predictions yield AP=1.0 and Best F1=1.0 across all 4 classes.
        probs = [
            [0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.05],
            [0.05, 0.05, 0.05, 0.05],
            [0.95, 0.05, 0.05, 0.05],
            [0.05, 0.95, 0.05, 0.05],
            [0.05, 0.05, 0.95, 0.95],
        ]
        report = dt.compute_multilabel_eval_metrics(labels, probs, dt.DISEASE_CLASSES)
        self.assertEqual(report["mode"], "tooth_crop")
        self.assertAlmostEqual(report["box"]["mAP50"], 1.0, places=4)
        self.assertIn("trained_at_utc", report)
        self.assertAlmostEqual(report["optimal_conf_thresholds"]["_macro"]["mean_best_f1"], 1.0, places=4)

    def test_resolve_fdi_inference_model_falls_back_to_exported_onnx(self):
        """Reuses exports/teeth_fdi_seg.onnx when best.pt is absent (e.g., fresh Kaggle session)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=tmp_path / "exports",
                runs_dir=tmp_path / "runs",
            )
            self.assertIsNone(trainer.resolve_fdi_inference_model())

            onnx_path = tmp_path / "exports/teeth_fdi_seg.onnx"
            onnx_path.write_bytes(b"fake_onnx")
            self.assertEqual(trainer.resolve_fdi_inference_model(), onnx_path)

    def test_export_disease_crop_onnx_produces_valid_static_opset12_model(self):
        """Exports an untrained efficientnet_b0 crop classifier to ONNX and verifies [1, 4] output."""
        import onnx
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=tmp_path / "exports",
                runs_dir=tmp_path / "runs",
            )
            model = dt.build_tooth_crop_model("efficientnet_b0", num_classes=4, pretrained=False)
            exported = trainer.export_disease_crop_onnx(model, crop_size=224)
            self.assertTrue(exported.exists())

            onnx_model = onnx.load(str(exported))
            onnx.checker.check_model(onnx_model)
            out_dims = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
            self.assertEqual(out_dims, [1, 4])

    def test_directional_apical_padding_expands_root_side_for_upper_and_lower_jaws(self):
        """Upper teeth expand +50% upward / +15% downward; lower teeth expand +15% upward / +50% downward."""
        self.assertTrue(dt.is_upper_fdi_idx(dt.FDI_TO_IDX["16"]))
        self.assertTrue(dt.is_upper_fdi_idx(dt.FDI_TO_IDX["28"]))
        self.assertFalse(dt.is_upper_fdi_idx(dt.FDI_TO_IDX["36"]))
        self.assertFalse(dt.is_upper_fdi_idx(dt.FDI_TO_IDX["41"]))
        self.assertIsNone(dt.is_upper_fdi_idx(None))

        # Box 100x200 at (500, 300..500) inside 2000x1000 image -> pad_apical=100px, pad_occlusal=30px
        upper_box = dt.compute_tooth_crop_box(500, 300, 600, 500, 2000, 1000, is_upper=True)
        self.assertEqual(upper_box, (475, 200, 625, 530))

        lower_box = dt.compute_tooth_crop_box(500, 300, 600, 500, 2000, 1000, is_upper=False)
        self.assertEqual(lower_box, (475, 270, 625, 600))

    def test_asymmetric_loss_produces_finite_loss_and_focuses_hard_negatives(self):
        """AsymmetricLossMultiLabel computes finite gradients and down-weights easy negatives."""
        import torch

        criterion = dt.AsymmetricLossMultiLabel(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)
        # Easy negative (logit=-4 -> p~0.018 < clip=0.05) should yield ~0 loss vs hard negative (logit=+2).
        easy_neg_loss = criterion(torch.tensor([[-4.0, -4.0, -4.0, -4.0]]), torch.zeros(1, 4))
        hard_neg_loss = criterion(torch.tensor([[2.0, 2.0, 2.0, 2.0]]), torch.zeros(1, 4))
        self.assertLess(float(easy_neg_loss.item()), 1e-4)
        self.assertGreater(float(hard_neg_loss.item()), 0.5)

        logits = torch.tensor([[1.5, -2.0, 0.3, -0.5]], requires_grad=True)
        targets = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
        loss = criterion(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_discover_extra_disease_images_strictly_excludes_disease_val_and_test(self):
        """Never scans quadrant-enumeration-disease, validation_data, test_data, or checkpoints."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "DENTEX"
            files = [
                # INCLUDED:
                root / "training_data/training_data/unlabelled/xrays/train_0.png",
                root / "training_data/training_data/quadrant/xrays/train_0.png",
                root / "training_data/training_data/quadrant_enumeration/xrays/train_0.png",
                # EXCLUDED:
                root / "training_data/training_data/quadrant-enumeration-disease/xrays/train_0.png",
                root / "training_data/training_data/unlabelled/xrays/.ipynb_checkpoints/train_0.png",
                root / "validation_data/validation_data/quadrant_enumeration_disease/xrays/val_0.png",
                root / "test_data/disease/input/test_0.png",
            ]
            for fp in files:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"fake")

            found = dt.discover_extra_disease_images(root)
            tags = sorted(tag for tag, _ in found)
            self.assertEqual(tags, ["enum", "quad", "unlbl"])
            for _, p in found:
                self.assertFalse(any("disease" in part.lower() for part in p.parts))
                self.assertNotIn("validation_data", p.parts)
                self.assertNotIn("test_data", p.parts)

    def test_classify_pseudo_crop_candidate_enforces_gray_zone_safety(self):
        """Accepts clean sound & clean abnormal crops while skipping ambiguous gray-zone predictions."""
        self.assertEqual(
            dt.classify_pseudo_crop_candidate([0.01, 0.02, 0.01, 0.03]),
            ("sound", [0, 0, 0, 0]),
        )
        # Clean Periapical Lesion (0.83 >= 0.80) with all other classes safely < 0.25 -> accepted!
        self.assertEqual(
            dt.classify_pseudo_crop_candidate([0.02, 0.05, 0.83, 0.10]),
            ("abnormal", [0, 0, 1, 0]),
        )
        # Periapical Lesion high (0.88), BUT Caries is ambiguous (0.55 in [0.25, 0.85)) -> skipped!
        self.assertEqual(
            dt.classify_pseudo_crop_candidate([0.02, 0.55, 0.88, 0.05]),
            ("skip", None),
        )
        # Mediocre all-around scores -> skipped!
        self.assertEqual(
            dt.classify_pseudo_crop_candidate([0.12, 0.30, 0.15, 0.10]),
            ("skip", None),
        )

    def test_select_best_crop_report_keeps_stronger_teacher_over_weaker_student(self):
        """Auto-selection never overwrites a higher-mAP Teacher with a weaker Student."""
        teacher = {"box": {"mAP50": 0.6899}, "weights": "teacher.pt"}
        weaker_student = {"box": {"mAP50": 0.6709}, "weights": "student.pt"}
        stronger_student = {"box": {"mAP50": 0.7150}, "weights": "student2.pt"}

        stage, chosen = dt.select_best_crop_report(teacher, weaker_student)
        self.assertEqual(stage, "teacher")
        self.assertEqual(chosen["weights"], "teacher.pt")

        stage, chosen = dt.select_best_crop_report(teacher, stronger_student)
        self.assertEqual(stage, "student")
        self.assertEqual(chosen["weights"], "student2.pt")

        self.assertEqual(dt.select_best_crop_report(None, None), ("none", None))

    def test_encode_fdi_position_features_is_flip_invariant(self):
        """Left/right mirror teeth share identical [is_upper, rank_1..8] conditioning features."""
        v18 = dt.encode_fdi_position_features(dt.FDI_TO_IDX["18"])
        v28 = dt.encode_fdi_position_features(dt.FDI_TO_IDX["28"])
        v36 = dt.encode_fdi_position_features(dt.FDI_TO_IDX["36"])
        v46 = dt.encode_fdi_position_features(dt.FDI_TO_IDX["46"])

        self.assertEqual(len(v18), dt.FDI_POS_DIM)
        self.assertEqual(v18, v28)
        self.assertEqual(v36, v46)
        self.assertEqual(v18, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(v36, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(dt.encode_fdi_position_features(None), [0.0] * dt.FDI_POS_DIM)

    def test_export_fdi_conditioned_gradcam_onnx_and_verify_runtime_outputs(self):
        """Exports FDI-conditioned model with exact Grad-CAM output and verifies live ORT parity."""
        import numpy as np
        import onnx
        import onnxruntime as ort
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=tmp_path / "exports",
                runs_dir=tmp_path / "runs",
            )
            model = dt.build_tooth_crop_model(
                "efficientnet_b0", num_classes=4, pretrained=False, fdi_conditioned=True
            )
            exported = trainer.export_disease_crop_onnx(model, crop_size=224)
            self.assertTrue(exported.exists())

            onnx_model = onnx.load(str(exported))
            onnx.checker.check_model(onnx_model)

            input_names = [i.name for i in onnx_model.graph.input]
            output_names = [o.name for o in onnx_model.graph.output]
            self.assertEqual(input_names, ["images", "fdi_pos"])
            self.assertEqual(output_names, ["probs", "cams"])

            # Run live ONNX Runtime inference and verify numerical parity with PyTorch wrapper.
            rng = np.random.default_rng(7)
            x_np = rng.standard_normal((1, 3, 224, 224)).astype(np.float32)
            fdi_np = np.array([dt.encode_fdi_position_features(dt.FDI_TO_IDX["46"])], dtype=np.float32)

            sess = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
            ort_probs, ort_cams = sess.run(None, {"images": x_np, "fdi_pos": fdi_np})

            self.assertEqual(ort_probs.shape, (1, 4))
            self.assertEqual(ort_cams.shape[:2], (1, 4))
            self.assertGreaterEqual(ort_cams.shape[2], 5)
            self.assertTrue(np.all((ort_probs >= 0.0) & (ort_probs <= 1.0)))
            self.assertTrue(np.all(ort_cams >= 0.0))

            wrapper = dt._ConditionedCamExportWrapper(model).eval()
            with torch.no_grad():
                pt_probs, pt_cams = wrapper(torch.from_numpy(x_np), torch.from_numpy(fdi_np))
            np.testing.assert_allclose(ort_probs, pt_probs.numpy(), atol=1e-4)
            np.testing.assert_allclose(ort_cams, pt_cams.numpy(), atol=1e-4)


class TestExportVerificationAndReleaseTrigger(unittest.TestCase):
    """Unit tests for end-of-run export verification and WinUI GitHub Actions dispatch."""

    def test_verify_exported_artifacts_valid_and_missing_cases(self):
        """Passes when required models & JSON reports are valid; fails on missing or corrupt files."""
        with tempfile.TemporaryDirectory() as tmp:
            exports = Path(tmp)
            # Write non-empty placeholder ONNX files (graph check disabled so we test file/JSON logic fast).
            (exports / "teeth_fdi_seg.onnx").write_bytes(b"fake-onnx-fdi-bytes")
            (exports / "disease_seg.onnx").write_bytes(b"fake-onnx-disease-bytes")
            (exports / "fdi_eval_report.json").write_text(
                json.dumps({"box": {"mAP50": 0.982}}), encoding="utf-8"
            )
            (exports / "disease_eval_report.json").write_text(
                json.dumps({"box": {"mAP50": 0.677}}), encoding="utf-8"
            )

            # 1. Required models present, optional crop model absent -> PASS with warning.
            res = dt.verify_exported_artifacts(exports, require_crop_model=False, check_onnx_graph=False)
            self.assertTrue(res["ok"])
            self.assertEqual(res["errors"], [])
            self.assertAlmostEqual(res["reports"]["fdi_eval_report.json"]["mAP50"], 0.982, places=3)
            self.assertFalse(res["models"][dt.DISEASE_CROP_ONNX_NAME]["present"])

            # 2. Requiring the crop model when absent -> FAIL.
            res_req_crop = dt.verify_exported_artifacts(exports, require_crop_model=True, check_onnx_graph=False)
            self.assertFalse(res_req_crop["ok"])
            self.assertTrue(any(dt.DISEASE_CROP_ONNX_NAME in e for e in res_req_crop["errors"]))

            # 3. Corrupt evaluation JSON -> FAIL.
            (exports / "disease_eval_report.json").write_text("{not-valid-json", encoding="utf-8")
            res_bad_json = dt.verify_exported_artifacts(exports, require_crop_model=False, check_onnx_graph=False)
            self.assertFalse(res_bad_json["ok"])
            self.assertTrue(any("disease_eval_report.json" in e for e in res_bad_json["errors"]))

            # 4. Missing required FDI model -> FAIL.
            (exports / "disease_eval_report.json").write_text(json.dumps({"mAP50": 0.67}), encoding="utf-8")
            (exports / "teeth_fdi_seg.onnx").unlink()
            res_missing = dt.verify_exported_artifacts(exports, require_crop_model=False, check_onnx_graph=False)
            self.assertFalse(res_missing["ok"])
            self.assertTrue(any("teeth_fdi_seg.onnx" in e for e in res_missing["errors"]))

            # 5. Tier 2.5 production setup: teeth_fdi_seg.onnx + disease_crop_cls.onnx WITHOUT disease_seg.onnx -> PASS.
            (exports / "teeth_fdi_seg.onnx").write_bytes(b"fake-onnx-fdi-bytes")
            (exports / "disease_seg.onnx").unlink()
            (exports / dt.DISEASE_CROP_ONNX_NAME).write_bytes(b"fake-onnx-crop-bytes")
            res_crop_only = dt.verify_exported_artifacts(exports, require_crop_model=True, check_onnx_graph=False)
            self.assertTrue(res_crop_only["ok"])
            self.assertEqual(res_crop_only["errors"], [])

            # 6. Neither pathology model present -> FAIL even when require_crop_model=False.
            (exports / dt.DISEASE_CROP_ONNX_NAME).unlink()
            res_no_pathology = dt.verify_exported_artifacts(exports, require_crop_model=False, check_onnx_graph=False)
            self.assertFalse(res_no_pathology["ok"])
            self.assertTrue(any("Missing pathology ONNX model" in e for e in res_no_pathology["errors"]))

    def test_get_published_kaggle_kernel_version_parses_metadata(self):
        """Parses currentVersionNumber from mocked Kaggle REST response and handles missing auth."""
        from unittest import mock

        class _FakeResp:
            def __init__(self, body: bytes):
                self._body = body

            def read(self) -> bytes:
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        fake_payload = json.dumps({"metadata": {"currentVersionNumber": 13}}).encode("utf-8")
        with mock.patch("urllib.request.urlopen", return_value=_FakeResp(fake_payload)) as mock_open:
            ver = dt.get_published_kaggle_kernel_version(
                username="mathieuderbanne",
                kernel_slug="dentalai",
                kaggle_api_token="KGAT_test_token",
            )
            self.assertEqual(ver, 13)
            req = mock_open.call_args[0][0]
            self.assertIn("userName=mathieuderbanne", req.full_url)
            self.assertIn("kernelSlug=dentalai", req.full_url)
            self.assertEqual(req.get_header("Authorization"), "Bearer KGAT_test_token")

    def test_trigger_winui_release_workflow_dispatches_and_handles_errors(self):
        """Sends properly formatted GitHub workflow_dispatch request and handles missing token/HTTP 403."""
        import io
        import os
        import urllib.error
        from unittest import mock

        class _FakeDispatchResp:
            status = 204

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        # 1. Successful dispatch (HTTP 204).
        with mock.patch("urllib.request.urlopen", return_value=_FakeDispatchResp()) as mock_open:
            res = dt.trigger_winui_release_workflow(
                github_token="ghp_test_token",
                repo="maddentist/com.maddentist.dentalAI.WebUI",
                workflow_file="release-winui.yml",
                ref="master",
                expected_min_kaggle_version=14,
                wait_for_kaggle_minutes=10,
                initial_delay_seconds=0,
            )
            self.assertTrue(res["dispatched"])
            self.assertEqual(res["status_code"], 204)
            self.assertIsNone(res["error"])

            req = mock_open.call_args[0][0]
            self.assertEqual(
                req.full_url,
                "https://api.github.com/repos/maddentist/com.maddentist.dentalAI.WebUI/actions/workflows/release-winui.yml/dispatches",
            )
            self.assertEqual(req.get_header("Authorization"), "Bearer ghp_test_token")
            sent_payload = json.loads(req.data.decode("utf-8"))
            self.assertEqual(sent_payload["ref"], "master")
            self.assertEqual(sent_payload["inputs"]["expected_min_kaggle_version"], "14")
            self.assertEqual(sent_payload["inputs"]["wait_for_kaggle_minutes"], "10")
            self.assertEqual(sent_payload["inputs"]["initial_delay_seconds"], "0")

        # 2. Missing token returns clean error dict without throwing.
        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch.object(dt, "_resolve_secret", return_value=None):
                res_no_token = dt.trigger_winui_release_workflow()
                self.assertFalse(res_no_token["dispatched"])
                self.assertIsNone(res_no_token["status_code"])
                self.assertIn("GITHUB_TOKEN", res_no_token["error"])

        # 3. HTTP 403 error returns actionable permission hint.
        http_403 = urllib.error.HTTPError(
            url="https://api.github.com/test",
            code=403,
            msg="Forbidden",
            hdrs={},
            fp=io.BytesIO(b'{"message":"Resource not accessible by personal access token"}'),
        )
        with mock.patch("urllib.request.urlopen", side_effect=http_403):
            res_403 = dt.trigger_winui_release_workflow(github_token="ghp_limited")
            self.assertFalse(res_403["dispatched"])
            self.assertEqual(res_403["status_code"], 403)
            self.assertIn("Actions: Read and write", res_403["error"])

    def test_finalize_and_trigger_release_aborts_on_failed_verification_and_dispatches_on_pass(self):
        """Never dispatches GitHub Actions when exports fail; dispatches cleanly when valid."""
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exports = tmp_path / "exports"
            exports.mkdir()
            trainer = dt.DentalDualTrainer(
                raw_dir=tmp_path / "raw",
                datasets_root=tmp_path / "datasets",
                exports_dir=exports,
                runs_dir=tmp_path / "runs",
            )

            # 1. Missing required ONNX files -> aborts without calling trigger_winui_release_workflow.
            with mock.patch.object(dt, "trigger_winui_release_workflow") as mock_trigger:
                aborted = trainer.finalize_and_trigger_release(check_onnx_graph=False)
                self.assertFalse(aborted["ok"])
                self.assertIsNone(aborted["release"])
                mock_trigger.assert_not_called()

            # 2. Valid exports -> dispatches with auto-detected published Kaggle version.
            (exports / "teeth_fdi_seg.onnx").write_bytes(b"valid-fdi-placeholder")
            (exports / "disease_seg.onnx").write_bytes(b"valid-disease-placeholder")
            (exports / "fdi_eval_report.json").write_text(json.dumps({"box": {"mAP50": 0.98}}), encoding="utf-8")

            fake_dispatch = {
                "dispatched": True,
                "status_code": 204,
                "workflow_url": "https://github.com/maddentist/com.maddentist.dentalAI.WebUI/actions/workflows/release-winui.yml",
                "expected_min_kaggle_version": 13,
                "wait_for_kaggle_minutes": 10,
                "initial_delay_seconds": 0,
                "error": None,
            }
            with (
                mock.patch.object(dt, "get_published_kaggle_kernel_version", return_value=13),
                mock.patch.object(dt, "trigger_winui_release_workflow", return_value=fake_dispatch) as mock_trigger,
            ):
                ok_res = trainer.finalize_and_trigger_release(
                    check_onnx_graph=False,
                    github_token="ghp_test",
                )
                self.assertTrue(ok_res["ok"])
                self.assertTrue(ok_res["release"]["dispatched"])
                mock_trigger.assert_called_once()
                kwargs = mock_trigger.call_args.kwargs
                self.assertEqual(kwargs["expected_min_kaggle_version"], 13)
                self.assertEqual(kwargs["initial_delay_seconds"], 0)


class FdiResolutionAblationTests(unittest.TestCase):
    """Unit tests for Issue #6 FDI input-resolution ablation helpers."""

    def test_recommended_fdi_batch_size_scales_safely(self) -> None:
        self.assertEqual(dt.recommended_fdi_batch_size(416), 16)
        self.assertEqual(dt.recommended_fdi_batch_size(640), 16)
        self.assertEqual(dt.recommended_fdi_batch_size(800), 10)
        self.assertEqual(dt.recommended_fdi_batch_size(1024), 6)
        self.assertEqual(dt.recommended_fdi_batch_size(1280), 4)
        self.assertEqual(dt.recommended_fdi_batch_size(2048), 2)

        with self.assertRaises(ValueError):
            dt.recommended_fdi_batch_size(0)
        with self.assertRaises(ValueError):
            dt.recommended_fdi_batch_size(640, base_batch=0)

    def test_get_tier1_config_fdi_scales_batch_with_imgsz(self) -> None:
        cfg_default = dt.get_tier1_config("fdi")
        cfg_640 = dt.get_tier1_config("fdi", imgsz=640)
        cfg_1024 = dt.get_tier1_config("fdi", imgsz=1024)
        self.assertEqual(cfg_default["imgsz"], 1024)
        self.assertEqual(cfg_default["batch"], 6)
        self.assertEqual(cfg_640["batch"], 16)
        self.assertEqual(cfg_640["fliplr"], 0.0)
        self.assertEqual(cfg_1024["imgsz"], 1024)
        self.assertEqual(cfg_1024["batch"], 6)
        self.assertEqual(cfg_1024["fliplr"], 0.0)

    def test_compare_fdi_resolution_reports_recommends_gain_above_threshold(self) -> None:
        reports = {
            640: {
                "box": {"mAP50": 0.9817, "mAP50_95": 0.5545},
                "mask": {"mAP50": 0.9744, "mAP50_95": 0.4887},
                "per_class_mask_ap50": {"41": 0.9181, "42": 0.9325, "11": 0.9879},
                "optimal_conf_thresholds": {"_macro": {"mean_best_f1": 0.9731}},
            },
            1024: {
                "box": {"mAP50": 0.9821, "mAP50_95": 0.5900},
                "mask": {"mAP50": 0.9750, "mAP50_95": 0.5427},
                "per_class_mask_ap50": {"41": 0.9450, "42": 0.9510, "11": 0.9890},
                "optimal_conf_thresholds": {"_macro": {"mean_best_f1": 0.9760}},
                "onnx_size_mb": 46.5,
            },
        }
        summary = dt.compare_fdi_resolution_reports(reports, baseline_imgsz=640, min_mask_map50_95_gain=0.015)
        self.assertEqual(summary["baseline_imgsz"], 640)
        self.assertEqual(summary["best_mask_map50_95_imgsz"], 1024)
        self.assertEqual(summary["recommended_imgsz"], 1024)
        res_1024 = next(r for r in summary["results"] if r["imgsz"] == 1024)
        self.assertAlmostEqual(res_1024["delta_mask_mAP50_95"], 0.054, places=4)
        self.assertEqual(res_1024["worst_5_mask_classes"][0]["fdi"], "41")

    def test_compare_fdi_resolution_reports_keeps_baseline_when_gain_is_small(self) -> None:
        reports = {
            640: {"box": {"mAP50": 0.98, "mAP50_95": 0.55}, "mask": {"mAP50": 0.97, "mAP50_95": 0.49}},
            1024: {"box": {"mAP50": 0.981, "mAP50_95": 0.555}, "mask": {"mAP50": 0.971, "mAP50_95": 0.500}},
        }
        summary = dt.compare_fdi_resolution_reports(reports, baseline_imgsz=640, min_mask_map50_95_gain=0.015)
        self.assertEqual(summary["best_mask_map50_95_imgsz"], 1024)
        self.assertEqual(summary["recommended_imgsz"], 640)

    def test_compare_fdi_resolution_reports_handles_empty(self) -> None:
        summary = dt.compare_fdi_resolution_reports({})
        self.assertIsNone(summary["recommended_imgsz"])
        self.assertEqual(summary["results"], [])

    def test_release_cuda_memory_calls_empty_cache_when_available(self) -> None:
        from unittest import mock

        with (
            mock.patch.object(dt.torch.cuda, "is_available", return_value=True),
            mock.patch.object(dt.torch.cuda, "empty_cache") as mock_empty,
            mock.patch.object(dt.torch.cuda, "ipc_collect") as mock_ipc,
        ):
            dt.release_cuda_memory()
            mock_empty.assert_called_once()
            mock_ipc.assert_called_once()

    def test_run_fdi_resolution_ablation_calls_evaluate_pipeline_and_preserves_prod_onnx(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = dt.DentalDualTrainer(
                raw_dir=root / "raw",
                datasets_root=root / "datasets",
                exports_dir=root / "exports",
                runs_dir=root / "runs",
            )
            prod_onnx = trainer.exports_dir / "teeth_fdi_seg.onnx"
            trainer.exports_dir.mkdir(parents=True, exist_ok=True)
            prod_onnx.write_bytes(b"prod-fdi-onnx")

            fake_weights = root / "best.pt"
            fake_weights.write_bytes(b"fake-pt")

            def fake_export(key: str, weights_path: Path | None = None, imgsz: int = 640) -> Path:
                prod_onnx.write_bytes(f"candidate-{imgsz}".encode("utf-8"))
                return prod_onnx

            fake_reports = {
                640: {"box": {"mAP50": 0.977, "mAP50_95": 0.574}, "mask": {"mAP50": 0.960, "mAP50_95": 0.490}},
                1024: {"box": {"mAP50": 0.980, "mAP50_95": 0.610}, "mask": {"mAP50": 0.968, "mAP50_95": 0.535}},
            }

            with (
                mock.patch.object(trainer, "detect_device", return_value=(0, 2)),
                mock.patch.object(trainer, "prepare_dataset", return_value=root / "data.yaml"),
                mock.patch.object(trainer, "train_pipeline", return_value=fake_weights),
                mock.patch.object(
                    trainer,
                    "evaluate_pipeline",
                    side_effect=lambda key, weights_path=None, imgsz=None, device=None, save_report=True: dict(fake_reports[imgsz]),
                ) as mock_eval,
                mock.patch.object(trainer, "export_onnx", side_effect=fake_export),
            ):
                summary = trainer.run_fdi_resolution_ablation(imgsz_list=(640, 1024), epochs=1, export_candidates=True)

            self.assertEqual(mock_eval.call_count, 2)
            self.assertEqual(summary["recommended_imgsz"], 1024)
            # Production ONNX must be untouched; candidate ONNX files saved alongside.
            self.assertEqual(prod_onnx.read_bytes(), b"prod-fdi-onnx")
            self.assertEqual((trainer.exports_dir / "teeth_fdi_seg_res640.onnx").read_bytes(), b"candidate-640")
            self.assertEqual((trainer.exports_dir / "teeth_fdi_seg_res1024.onnx").read_bytes(), b"candidate-1024")
            self.assertTrue((trainer.exports_dir / "fdi_resolution_ablation_report.json").exists())


if __name__ == "__main__":
    unittest.main()
