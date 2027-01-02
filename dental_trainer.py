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

Tier 2 Accuracy Upgrades (Two-Stage Native-Resolution Tooth-Crop Classifier + CLAHE):
    - Extracts every permanent tooth at native full radiograph resolution with generous context
      padding (`+25%` horizontal for interproximal contacts, `+30%` vertical for periapical bone),
      letterboxed to `224x224` with consistent 8x8 CLAHE radiographic contrast normalization.
    - Builds a leak-free radiograph-level stratified dataset combining multi-label abnormal teeth
      and verified sound teeth (`IoU < 0.15` vs. abnormal annotations) from DENTEX's 705 disease X-rays.
    - Trains a compact multi-label classifier (`efficientnet_b2` default, ~31 MB ONNX, with
      `WeightedRandomSampler` + damped `BCEWithLogitsLoss` `pos_weight` to handle rare Periapical
      Lesions) and exports `disease_crop_cls.onnx` + `disease_crop_eval_report.json`.

The trained `.onnx` exports use fixed static input shapes (`dynamic=False`, `opset=12`,
`simplify=True`) so they run directly in ONNX Runtime Web (WebGPU / WASM) inside
`DentalInferenceService.cs` + `yoloInterop.js`.

Usage:
    - Locally: `python dental_trainer.py` (interactive CLI menu) or via `train.bat`.
    - On Kaggle: Pulled directly from GitHub (`maddentist/dentalAI`, branch `master`) into
      `/kaggle/working/dental_dual_trainer.py` and invoked programmatically with `/tmp`
      working directories to stay within Kaggle's ~20 GB `/kaggle/working` quota.
"""

import base64
import json
import logging
import math
import os
import random
import shutil
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import gc
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models as tv_models
from torchvision import transforms as tv_transforms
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

# ---------------------------------------------------------------------------
# Tier 2 Tooth-Crop Classifier & CLAHE Preprocessing Contract
# (MUST stay aligned with `yoloInterop.js` `classifyToothCropsFromCanvas`!)
# ---------------------------------------------------------------------------

# Fixed square input resolution in pixels for the Tier 2 per-tooth pathology classifier.
TOOTH_CROP_SIZE = 224

# Native EfficientNet-B2 square input resolution used by Tier 2.5 (+35% more pixels per tooth).
TOOTH_CROP_TIER25_SIZE = 260

# Fractional bounding-box padding added on each side of a detected tooth before cropping:
#   +25% horizontal captures mesial/distal interproximal contact points (Caries);
#   +30% symmetric vertical fallback (Tier 2) or directional +50% apical / +15% occlusal (Tier 2.5).
TOOTH_CROP_PAD_X = 0.25
TOOTH_CROP_PAD_Y = 0.30
TOOTH_CROP_PAD_APICAL = 0.50
TOOTH_CROP_PAD_OCCLUSAL = 0.15

# Filename prefix for semi-supervised Tier 2.5 pseudo-labeled tooth crops written to `train/`.
PSEUDO_CROP_PREFIX = "pseudo_crop_"

# Number of flip-invariant anatomical FDI position features passed to the Tier 3 crop classifier:
# [is_upper (1.0/0.0), rank_1, rank_2, rank_3, rank_4, rank_5, rank_6, rank_7, rank_8].
# Identical across left/right mirrors (1x <-> 2x, 4x <-> 3x) so horizontal flip & 2x TTA remain exact.
FDI_POS_DIM = 9

# CLAHE (Contrast Limited Adaptive Histogram Equalization) parameters matched in JS inference.
TOOTH_CROP_CLAHE_CLIP = 2.0
TOOTH_CROP_CLAHE_GRID = (8, 8)

# Standard ImageNet channel normalization constants used by torchvision pretrained backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Canonical export filenames for the Tier 2 per-tooth pathology classifier.
DISEASE_CROP_ONNX_NAME = "disease_crop_cls.onnx"
DISEASE_CROP_REPORT_NAME = "disease_crop_eval_report.json"

# ---------------------------------------------------------------------------
# End-of-Run Export Verification & GitHub Actions Release Dispatch Defaults
# ---------------------------------------------------------------------------

# Companion WinUI / WebAssembly GitHub repository that hosts the automated release workflow.
DEFAULT_UI_GITHUB_REPO = "maddentist/com.maddentist.dentalAI.WebUI"

# GitHub Actions workflow filename in `DEFAULT_UI_GITHUB_REPO` triggered after new model exports.
DEFAULT_WINUI_RELEASE_WORKFLOW = "release-winui.yml"

# Kaggle account and notebook slug queried to detect the currently published model version `N`
# so GitHub Actions can wait cleanly for version `N + 1` to finish committing.
DEFAULT_KAGGLE_USERNAME = "mathieuderbanne"
DEFAULT_KAGGLE_KERNEL_SLUG = "dentalai"

# Canonical ONNX models + evaluation reports checked before triggering a CI release.
# `teeth_fdi_seg.onnx` is always mandatory; at least one pathology model (`disease_crop_cls.onnx`
# or `disease_seg.onnx`) must also be present (matching `DentalInferenceService.cs`).
REQUIRED_EXPORT_MODELS = ("teeth_fdi_seg.onnx",)
PATHOLOGY_EXPORT_MODELS = (DISEASE_CROP_ONNX_NAME, "disease_seg.onnx")
EXPORT_EVAL_REPORTS = (
    "fdi_eval_report.json",
    "disease_eval_report.json",
    DISEASE_CROP_REPORT_NAME,
)


def _resolve_secret(secret_name: str, explicit_value: str | None = None) -> str | None:
    """
    Resolves a secret value across explicit arguments, environment variables, and Kaggle Secrets.

    Lookup priority:
        1. `explicit_value` argument if non-empty.
        2. Process environment variable `os.environ[secret_name]`.
        3. Kaggle `UserSecretsClient().get_secret(secret_name)` when running inside Kaggle.

    Args:
        secret_name: Name of the environment variable or Kaggle Secret (e.g. `GITHUB_TOKEN`).
        explicit_value: Optional caller-supplied value that takes precedence over lookups.

    Returns:
        Trimmed secret string if found, or `None` if unavailable in all sources.
    """
    # 1. Explicit caller argument wins so tests and custom scripts can inject credentials cleanly.
    if explicit_value and str(explicit_value).strip():
        return str(explicit_value).strip()

    # 2. Standard environment variable (works locally, in CI, and in custom notebooks).
    env_value = os.environ.get(secret_name)
    if env_value and env_value.strip():
        return env_value.strip()

    # 3. Kaggle UserSecretsClient fallback (silently skipped outside Kaggle or if secret is absent).
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        kaggle_value = UserSecretsClient().get_secret(secret_name)
        if kaggle_value and str(kaggle_value).strip():
            return str(kaggle_value).strip()
    except Exception:
        pass

    # 4. Google Colab userdata fallback (silently skipped outside Colab or if secret is absent).
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        colab_value = userdata.get(secret_name)
        if colab_value and str(colab_value).strip():
            return str(colab_value).strip()
    except Exception:
        pass

    return None


DEFAULT_TELEMETRY_URL = "https://dentalai-telemetry.maddentist.workers.dev"


def detect_compute_provider() -> str:
    """Detect whether execution is running on Kaggle, Google Colab, or locally."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401

        return "colab"
    except Exception:
        return "local"


def _detect_gpu_name() -> str | None:
    """Return the primary CUDA GPU name if available, otherwise ``None``."""
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return None


class TrainingTelemetryReporter:
    """Best-effort HTTP heartbeat reporter for live training monitoring in DentalAI Telemetry.

    Strictly opt-in via ``TELEMETRY_TRAINING_KEY`` (env var, Kaggle Secret, or Colab Secret).
    When no key is configured, all calls are silent no-ops. Network errors are logged at debug
    level and never interrupt or fail training.
    """

    def __init__(
        self,
        model_name: str,
        total_epochs: int | None = None,
        val_metric_name: str | None = None,
        run_id: str | None = None,
        provider: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        from datetime import datetime, timezone
        import time

        self.model_name = model_name
        self.total_epochs = total_epochs
        self.val_metric_name = val_metric_name
        self.provider = (provider or detect_compute_provider()).lower()
        self.api_key = _resolve_secret("TELEMETRY_TRAINING_KEY", api_key)
        resolved_url = _resolve_secret("TELEMETRY_URL", base_url) or DEFAULT_TELEMETRY_URL
        self.endpoint = f"{resolved_url.rstrip('/')}/api/training/heartbeat"
        self.timeout_s = timeout_s
        self.gpu_name = _detect_gpu_name() if self.api_key else None
        now = datetime.now(timezone.utc)
        self.started_at = now.isoformat().replace("+00:00", "Z")
        self._start_mono = time.monotonic()
        self._best_metric: float | None = None
        stamp = now.strftime("%Y%m%d-%H%M%S")
        safe_model = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in model_name)
        self.run_id = run_id or f"{self.provider}-{safe_model}-{stamp}"

    @property
    def enabled(self) -> bool:
        """Return ``True`` when a training telemetry key is configured."""
        return bool(self.api_key)

    def send(
        self,
        status: str,
        *,
        stage: str | None = None,
        epoch: int | None = None,
        loss: float | None = None,
        val_metric: float | None = None,
        learning_rate: float | None = None,
        message: str | None = None,
        record_metric: bool = True,
    ) -> bool:
        """POST a single heartbeat payload to ``/api/training/heartbeat`` (best-effort)."""
        if not self.enabled:
            return False

        from datetime import datetime, timezone
        import time
        import urllib.request

        elapsed_s = max(0.0, time.monotonic() - self._start_mono)
        eta_s: float | None = None
        if status == "running" and epoch and epoch > 0 and self.total_epochs and self.total_epochs >= epoch:
            rate = elapsed_s / epoch
            eta_s = max(0.0, rate * (self.total_epochs - epoch))

        if val_metric is not None:
            if self._best_metric is None or val_metric > self._best_metric:
                self._best_metric = val_metric

        payload: dict[str, Any] = {
            "runId": self.run_id,
            "provider": self.provider,
            "modelName": self.model_name,
            "stage": stage,
            "status": status,
            "epoch": epoch,
            "totalEpochs": self.total_epochs,
            "loss": round(float(loss), 6) if loss is not None else None,
            "valMetric": round(float(val_metric), 6) if val_metric is not None else None,
            "valMetricName": self.val_metric_name,
            "bestMetric": round(float(self._best_metric), 6) if self._best_metric is not None else None,
            "learningRate": float(learning_rate) if learning_rate is not None else None,
            "gpuName": self.gpu_name,
            "elapsedS": round(elapsed_s, 1),
            "etaS": round(eta_s, 1) if eta_s is not None else None,
            "message": message[:500] if message else None,
            "source": "trainer",
            "startedAt": self.started_at,
            "recordedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "recordMetric": record_metric,
        }

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "dentalai-trainer/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s):
                return True
        except Exception as exc:
            log.debug(f"Training telemetry heartbeat skipped: {exc}")
            return False

    def build_ultralytics_callbacks(self) -> dict[str, Any]:
        """Create Ultralytics trainer callbacks for per-epoch YOLO heartbeat reporting."""

        def _on_train_start(trainer: Any) -> None:
            total = getattr(trainer, "epochs", None)
            if isinstance(total, int) and total > 0:
                self.total_epochs = total
            self.send("running", stage="train", epoch=0, message="YOLO training started", record_metric=False)

        def _on_fit_epoch_end(trainer: Any) -> None:
            epoch_idx = int(getattr(trainer, "epoch", 0)) + 1
            loss_val: float | None = None
            tloss = getattr(trainer, "loss_items", None)
            if tloss is not None:
                try:
                    loss_val = float(tloss.sum().item()) if hasattr(tloss, "sum") else float(sum(tloss))
                except Exception:
                    loss_val = None

            val_metric: float | None = None
            metrics = getattr(trainer, "metrics", None)
            if isinstance(metrics, dict):
                for m_key in ("metrics/mAP50(M)", "metrics/mAP50(B)", "metrics/mAP50-95(M)", "metrics/mAP50-95(B)"):
                    if m_key in metrics and metrics[m_key] is not None:
                        try:
                            val_metric = float(metrics[m_key])
                            if not self.val_metric_name:
                                self.val_metric_name = "mAP50" if "mAP50(" in m_key else "mAP50-95"
                            break
                        except Exception:
                            pass

            lr_val: float | None = None
            optimizer = getattr(trainer, "optimizer", None)
            if optimizer is not None and getattr(optimizer, "param_groups", None):
                try:
                    lr_val = float(optimizer.param_groups[0].get("lr"))
                except Exception:
                    lr_val = None

            self.send(
                "running",
                stage="train",
                epoch=epoch_idx,
                loss=loss_val,
                val_metric=val_metric,
                learning_rate=lr_val,
            )

        return {
            "on_train_start": _on_train_start,
            "on_fit_epoch_end": _on_fit_epoch_end,
        }


def verify_exported_artifacts(
    exports_dir: Path | str,
    require_crop_model: bool = False,
    check_onnx_graph: bool = True,
) -> dict[str, Any]:
    """
    Verifies all exported DentalAI ONNX models and evaluation JSON reports before saving or
    triggering a downstream WinUI GitHub Actions release.

    Checks performed:
        1. Ensures `exports_dir` exists.
        2. Verifies `teeth_fdi_seg.onnx` is present and non-empty, AND that at least one pathology
           model (`disease_crop_cls.onnx` or `disease_seg.onnx`) is present and non-empty. When
           `require_crop_model=True`, `disease_crop_cls.onnx` specifically is mandatory (while
           `disease_seg.onnx` remains optional).
        3. Optionally validates each present ONNX model graph with `onnx.checker.check_model`
           whenever `onnx` is installed.
        4. Parses every present evaluation JSON report (`fdi_eval_report.json`,
           `disease_eval_report.json`, `disease_crop_eval_report.json`) and extracts its `mAP50`.

    Args:
        exports_dir: Directory containing exported `.onnx` models and `*_eval_report.json` files
            (e.g. `/kaggle/working/exports` on Kaggle or `./exports` locally).
        require_crop_model: When `True`, requires `disease_crop_cls.onnx` specifically instead of
            accepting `disease_seg.onnx` alone as the pathology model.
        check_onnx_graph: When `True` and the `onnx` package is importable, runs structural ONNX
            graph validation on every present `.onnx` file.

    Returns:
        Structured dictionary containing:
            - `ok` (`bool`): `True` only when zero errors were detected.
            - `exports_dir` (`str`): Normalized path checked.
            - `models` (`dict`): Per-model presence, requirement flag, file size (MB), and ONNX status.
            - `reports` (`dict`): Per-report presence, JSON validity, and parsed `mAP50`.
            - `errors` (`list[str]`): Blocking validation failures.
            - `warnings` (`list[str]`): Non-blocking advisories (e.g. optional crop model absent).
    """
    exports_path = Path(exports_dir)
    errors: list[str] = []
    warnings: list[str] = []
    models_info: dict[str, dict[str, Any]] = {}
    reports_info: dict[str, dict[str, Any]] = {}

    if not exports_path.exists():
        errors.append(f"Exports directory does not exist: {exports_path}")
        return {
            "ok": False,
            "exports_dir": str(exports_path),
            "models": models_info,
            "reports": reports_info,
            "errors": errors,
            "warnings": warnings,
        }

    # Import `onnx` lazily so environments without the `onnx` package still run file/size checks.
    onnx_mod = None
    if check_onnx_graph:
        try:
            import onnx as _onnx  # type: ignore[import-not-found]

            onnx_mod = _onnx
        except Exception:
            warnings.append("`onnx` package not installed; skipped ONNX graph integrity check.")

    required_names = list(REQUIRED_EXPORT_MODELS)
    if require_crop_model:
        required_names.append(DISEASE_CROP_ONNX_NAME)
    all_model_names = list(REQUIRED_EXPORT_MODELS) + list(PATHOLOGY_EXPORT_MODELS)

    # Step 1: Verify every known ONNX model file (`teeth_fdi_seg.onnx` + pathology models).
    log.info(f"[verify] Checking exported artifacts in {exports_path} ...")
    for name in all_model_names:
        is_required = name in required_names
        model_path = exports_path / name
        if not model_path.exists():
            models_info[name] = {
                "present": False,
                "required": is_required,
                "size_mb": 0.0,
                "onnx_valid": None,
            }
            if is_required:
                errors.append(f"Missing required ONNX model: {name}")
            else:
                warnings.append(f"Optional ONNX model not present: {name}")
            continue

        size_bytes = model_path.stat().st_size
        size_mb = round(size_bytes / (1024.0 * 1024.0), 2)
        onnx_valid: bool | None = None

        if size_bytes <= 0:
            errors.append(f"ONNX model is empty (0 bytes): {name}")
            onnx_valid = False
        elif onnx_mod is not None:
            try:
                # Pass file path directly (supported in onnx >= 1.12); fall back to ModelProto load.
                try:
                    onnx_mod.checker.check_model(str(model_path))
                except TypeError:
                    onnx_mod.checker.check_model(onnx_mod.load(str(model_path)))
                onnx_valid = True
            except Exception as exc:
                onnx_valid = False
                errors.append(f"ONNX validation failed for {name}: {exc}")

        models_info[name] = {
            "present": True,
            "required": is_required,
            "size_mb": size_mb,
            "onnx_valid": onnx_valid,
        }
        status_label = "OK" if onnx_valid is not False else "INVALID"
        log.info(f"[verify]   Model  {name:<26} {size_mb:>7.2f} MB  [{status_label}]")

    # Ensure at least one valid pathology model (disease_crop_cls.onnx OR disease_seg.onnx) is present.
    has_any_pathology_model = any(
        models_info.get(pname, {}).get("present", False) for pname in PATHOLOGY_EXPORT_MODELS
    )
    if not has_any_pathology_model and not require_crop_model:
        errors.append(
            "Missing pathology ONNX model: expected at least one of "
            + ", ".join(PATHOLOGY_EXPORT_MODELS)
        )

    # Step 2: Verify every evaluation JSON report that is present in exports_dir.
    for report_name in EXPORT_EVAL_REPORTS:
        report_path = exports_path / report_name
        if not report_path.exists():
            reports_info[report_name] = {
                "present": False,
                "valid_json": False,
                "mAP50": None,
            }
            warnings.append(f"Evaluation report not present: {report_name}")
            continue

        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Expected top-level JSON object")

            # Extract headline mAP50 regardless of whether the report is YOLO or crop classifier.
            map50 = None
            box_metrics = payload.get("box")
            if isinstance(box_metrics, dict) and "mAP50" in box_metrics:
                map50 = float(box_metrics["mAP50"])
            elif "mAP50" in payload:
                map50 = float(payload["mAP50"])

            reports_info[report_name] = {
                "present": True,
                "valid_json": True,
                "mAP50": map50,
            }
            metric_str = f"mAP50={map50:.4f}" if map50 is not None else "parsed OK"
            log.info(f"[verify]   Report {report_name:<26} {metric_str}")
        except Exception as exc:
            reports_info[report_name] = {
                "present": True,
                "valid_json": False,
                "mAP50": None,
            }
            errors.append(f"Corrupt evaluation JSON report {report_name}: {exc}")

    # Step 3: Emit clear summary status.
    ok = len(errors) == 0
    for warn in warnings:
        log.warning(f"[verify]   WARN: {warn}")
    for err in errors:
        log.error(f"[verify]   FAIL: {err}")

    log.info(
        f"[verify] Verification {'PASSED' if ok else 'FAILED'} "
        f"({len(errors)} error(s), {len(warnings)} warning(s))."
    )
    return {
        "ok": ok,
        "exports_dir": str(exports_path),
        "models": models_info,
        "reports": reports_info,
        "errors": errors,
        "warnings": warnings,
    }


def _build_kaggle_auth_header(
    kaggle_json: str | None = None,
    kaggle_api_token: str | None = None,
) -> str | None:
    """
    Constructs an HTTP `Authorization` header for Kaggle's REST API from available secrets or
    local `~/.kaggle/kaggle.json`.

    Supports both modern Kaggle API tokens (`KGAT_...` via `Bearer`) and legacy `username` + `key`
    JSON pairs (via `Basic`).

    Args:
        kaggle_json: Optional raw JSON string or `KGAT_...` token.
        kaggle_api_token: Optional `KGAT_...` Bearer token.

    Returns:
        Formatted `Authorization` header string (`Bearer ...` or `Basic ...`), or `None` if no
        Kaggle credentials are configured.
    """
    # 1. Explicit/secret/env Bearer token (`KAGGLE_API_TOKEN`).
    token = _resolve_secret("KAGGLE_API_TOKEN", kaggle_api_token)
    if token:
        return f"Bearer {token}"

    # 2. Explicit/secret/env `KAGGLE_JSON` (either a raw `KGAT_...` token or JSON object).
    raw_json = _resolve_secret("KAGGLE_JSON", kaggle_json)
    if raw_json:
        if raw_json.startswith("KGAT_"):
            return f"Bearer {raw_json}"
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                if parsed.get("token"):
                    return f"Bearer {str(parsed['token']).strip()}"
                if parsed.get("username") and parsed.get("key"):
                    creds = f"{parsed['username']}:{parsed['key']}".encode("utf-8")
                    return "Basic " + base64.b64encode(creds).decode("ascii")
        except Exception:
            pass

    # 3. Legacy `KAGGLE_USERNAME` + `KAGGLE_KEY` secret/env pair.
    username = _resolve_secret("KAGGLE_USERNAME")
    api_key = _resolve_secret("KAGGLE_KEY")
    if username and api_key:
        creds = f"{username}:{api_key}".encode("utf-8")
        return "Basic " + base64.b64encode(creds).decode("ascii")

    # 4. Local developer `~/.kaggle/kaggle.json` fallback.
    local_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    if local_kaggle.exists():
        try:
            parsed = json.loads(local_kaggle.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and parsed.get("username") and parsed.get("key"):
                creds = f"{parsed['username']}:{parsed['key']}".encode("utf-8")
                return "Basic " + base64.b64encode(creds).decode("ascii")
        except Exception:
            pass

    return None


def get_published_kaggle_kernel_version(
    username: str = DEFAULT_KAGGLE_USERNAME,
    kernel_slug: str = DEFAULT_KAGGLE_KERNEL_SLUG,
    kaggle_json: str | None = None,
    kaggle_api_token: str | None = None,
    timeout_sec: int = 15,
) -> int | None:
    """
    Queries Kaggle's REST API for the currently published `currentVersionNumber` of the training
    notebook so GitHub Actions can poll cleanly for version `N + 1` after the run saves.

    Gracefully returns `None` if no Kaggle API credentials are stored in Kaggle Secrets / env
    (in which case `finalize_and_trigger_release` falls back to a timed grace delay).

    Args:
        username: Kaggle account username owning the notebook (default: `mathieuderbanne`).
        kernel_slug: Kaggle notebook slug (default: `dentalai`).
        kaggle_json: Optional raw `KAGGLE_JSON` secret value.
        kaggle_api_token: Optional `KAGGLE_API_TOKEN` secret value.
        timeout_sec: HTTP request timeout in seconds.

    Returns:
        Positive integer version number `N` currently published on Kaggle, or `None` if unavailable.
    """
    auth_header = _build_kaggle_auth_header(
        kaggle_json=kaggle_json,
        kaggle_api_token=kaggle_api_token,
    )
    if not auth_header:
        return None

    query = urllib.parse.urlencode({"userName": username, "kernelSlug": kernel_slug})
    url = f"https://www.kaggle.com/api/v1/kernels/pull?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": auth_header,
            "Accept": "application/json",
            "User-Agent": "DentalAI-Kaggle-Trainer",
        },
        method="GET",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        # Kaggle returns version metadata under `metadata.currentVersionNumber` (or top-level).
        meta = data.get("metadata") if isinstance(data, dict) else None
        raw_ver = None
        if isinstance(meta, dict):
            raw_ver = meta.get("currentVersionNumber")
        if raw_ver is None and isinstance(data, dict):
            raw_ver = data.get("currentVersionNumber")
        ver = int(raw_ver) if raw_ver is not None else 0
        return ver if ver > 0 else None
    except Exception as exc:
        log.warning(f"[release] Could not query current Kaggle kernel version ({exc}); will use delay fallback.")
        return None


def trigger_winui_release_workflow(
    github_token: str | None = None,
    repo: str = DEFAULT_UI_GITHUB_REPO,
    workflow_file: str = DEFAULT_WINUI_RELEASE_WORKFLOW,
    ref: str = "master",
    expected_min_kaggle_version: int = 0,
    wait_for_kaggle_minutes: int = 10,
    initial_delay_seconds: int = 0,
    timeout_sec: int = 20,
) -> dict[str, Any]:
    """
    Dispatches the WinUI GitHub Actions release workflow (`release-winui.yml`) via GitHub's
    `workflow_dispatch` REST API so a freshly trained Kaggle model automatically produces a new
    signed/versioned `win-x64` + `win-arm64` GitHub Release.

    Token permissions required on `repo` (`maddentist/com.maddentist.dentalAI.WebUI`):
        - Fine-grained PAT: **Actions: Read and write**
        - Classic PAT: `repo` + `workflow`

    Args:
        github_token: Optional explicit GitHub token; auto-resolved from `GITHUB_TOKEN` env var
            or Kaggle Secret when omitted.
        repo: Target GitHub repository in `owner/repo` format.
        workflow_file: Workflow filename inside `.github/workflows/`.
        ref: Git branch or tag to run the workflow on (default: `master`).
        expected_min_kaggle_version: Minimum Kaggle notebook version number for CI to wait for
            before syncing (`0` = sync immediately after `initial_delay_seconds`).
        wait_for_kaggle_minutes: Maximum minutes CI will poll Kaggle for `expected_min_kaggle_version`.
        initial_delay_seconds: Optional grace wait in seconds before CI pulls Kaggle outputs
            (useful when Kaggle credentials are not in Kaggle Secrets).
        timeout_sec: HTTP timeout in seconds for the GitHub API call.

    Returns:
        Dictionary with keys `dispatched` (`bool`), `status_code` (`int | None`),
        `workflow_url` (`str`), `expected_min_kaggle_version` (`int`),
        `wait_for_kaggle_minutes` (`int`), `initial_delay_seconds` (`int`), and `error` (`str | None`).
    """
    workflow_url = f"https://github.com/{repo}/actions/workflows/{workflow_file}"
    min_ver = max(0, int(expected_min_kaggle_version))
    wait_mins = max(0, int(wait_for_kaggle_minutes))
    delay_sec = max(0, int(initial_delay_seconds))

    token = _resolve_secret("GITHUB_TOKEN", github_token)
    if not token:
        msg = (
            "GITHUB_TOKEN not found in arguments, environment variables, or Kaggle Secrets. "
            "Add a GitHub PAT with 'Actions: Read and write' on "
            f"'{repo}' as a Kaggle Secret named GITHUB_TOKEN."
        )
        log.error(f"[release] {msg}")
        return {
            "dispatched": False,
            "status_code": None,
            "workflow_url": workflow_url,
            "expected_min_kaggle_version": min_ver,
            "wait_for_kaggle_minutes": wait_mins,
            "initial_delay_seconds": delay_sec,
            "error": msg,
        }

    # Build the GitHub REST `workflow_dispatch` request (all workflow_dispatch inputs are strings).
    api_url = f"https://api.github.com/repos/{repo}/actions/workflows/{workflow_file}/dispatches"
    payload = {
        "ref": ref,
        "inputs": {
            "expected_min_kaggle_version": str(min_ver),
            "wait_for_kaggle_minutes": str(wait_mins),
            "initial_delay_seconds": str(delay_sec),
        },
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        api_url,
        data=body_bytes,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "DentalAI-Kaggle-Trainer",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = int(getattr(resp, "status", 204))
        dispatched = status_code in (200, 201, 202, 204)
        if dispatched:
            log.info(
                f"[release] Dispatched '{workflow_file}' on {repo}@{ref} (HTTP {status_code}). "
                f"Track progress: {workflow_url}"
            )
            return {
                "dispatched": True,
                "status_code": status_code,
                "workflow_url": workflow_url,
                "expected_min_kaggle_version": min_ver,
                "wait_for_kaggle_minutes": wait_mins,
                "initial_delay_seconds": delay_sec,
                "error": None,
            }
        err_msg = f"Unexpected HTTP status {status_code} from GitHub workflow_dispatch."
        log.error(f"[release] {err_msg}")
        return {
            "dispatched": False,
            "status_code": status_code,
            "workflow_url": workflow_url,
            "expected_min_kaggle_version": min_ver,
            "wait_for_kaggle_minutes": wait_mins,
            "initial_delay_seconds": delay_sec,
            "error": err_msg,
        }
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        hint = ""
        if exc.code in (401, 403):
            hint = (
                " Ensure GITHUB_TOKEN has 'Actions: Read and write' on "
                f"'{repo}' (fine-grained PAT) or 'repo' + 'workflow' scopes (classic PAT)."
            )
        elif exc.code == 404:
            hint = (
                f" Verify '{workflow_file}' exists on '{repo}@{ref}' and GITHUB_TOKEN has access."
            )
        err_msg = f"GitHub API HTTP {exc.code}: {detail or exc.reason}.{hint}"
        log.error(f"[release] {err_msg}")
        return {
            "dispatched": False,
            "status_code": int(exc.code),
            "workflow_url": workflow_url,
            "expected_min_kaggle_version": min_ver,
            "wait_for_kaggle_minutes": wait_mins,
            "initial_delay_seconds": delay_sec,
            "error": err_msg,
        }
    except Exception as exc:
        err_msg = f"Failed to reach GitHub Actions API: {exc}"
        log.error(f"[release] {err_msg}")
        return {
            "dispatched": False,
            "status_code": None,
            "workflow_url": workflow_url,
            "expected_min_kaggle_version": min_ver,
            "wait_for_kaggle_minutes": wait_mins,
            "initial_delay_seconds": delay_sec,
            "error": err_msg,
        }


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


def release_cuda_memory() -> None:
    """
    Runs Python garbage collection and releases cached PyTorch CUDA allocator blocks.

    Prevents parent Jupyter kernel processes from retaining multi-GB VRAM caches across
    sequential YOLO teacher/pseudo-label/student DDP stages (e.g. Kaggle T4 x2).
    """
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        # Best-effort cleanup; never abort a training run on allocator housekeeping errors.
        pass


def recommended_fdi_batch_size(imgsz: int, base_batch: int = 16) -> int:
    """
    Computes a VRAM-safe batch size for FDI YOLO11-seg training on a 16 GB GPU (e.g. Kaggle T4)
    as input resolution scales above the `640px` baseline.

    Scaling follows approximate activation memory growth (`(640 / imgsz) ** 2`), clamped to
    multiples of 2 (minimum 2) while preserving `base_batch` exactly at `imgsz <= 640`.

    Args:
        imgsz: Square training input resolution in pixels (must be positive).
        base_batch: Baseline batch size at `imgsz=640` (default `16`).

    Returns:
        int: Recommended batch size for the requested `imgsz`.

    Raises:
        ValueError: If `imgsz` or `base_batch` is not positive.
    """
    if imgsz <= 0:
        raise ValueError(f"imgsz must be positive, got {imgsz}")
    if base_batch <= 0:
        raise ValueError(f"base_batch must be positive, got {base_batch}")

    if imgsz <= 640:
        return base_batch

    # Quadratic memory scaling approximation rounded down to a safe power-of-2-friendly step.
    scaled = int(base_batch * (640.0 / float(imgsz)) ** 2)
    rounded = max(2, (scaled // 2) * 2)
    return min(base_batch, rounded)


def compare_fdi_resolution_reports(
    reports: dict[int, dict[str, Any]],
    baseline_imgsz: int = 640,
    min_mask_map50_95_gain: float = 0.015,
) -> dict[str, Any]:
    """
    Compares FDI segmentation evaluation reports across input resolutions (`imgsz`), focusing
    on mask boundary quality (`mask.mAP50_95`) as recommended by Rehan et al. (arXiv:2609.21628).

    Args:
        reports: Mapping from `imgsz` (e.g., `640`, `1024`, `1280`) to `evaluate_model()` report dicts.
        baseline_imgsz: Reference resolution used to compute metric deltas (default `640`).
        min_mask_map50_95_gain: Minimum `mask.mAP50_95` improvement over `baseline_imgsz` required
            to recommend adopting a higher resolution (default `+0.015`).

    Returns:
        dict[str, Any]: Summary containing `baseline_imgsz`, per-resolution `results`,
        `best_mask_map50_95_imgsz`, and `recommended_imgsz`.
    """
    if not reports:
        return {
            "baseline_imgsz": baseline_imgsz,
            "min_mask_map50_95_gain": min_mask_map50_95_gain,
            "results": [],
            "best_mask_map50_95_imgsz": None,
            "recommended_imgsz": None,
        }

    # Fall back to the smallest evaluated resolution if baseline_imgsz is absent.
    ref_imgsz = baseline_imgsz if baseline_imgsz in reports else min(reports.keys())
    ref = reports[ref_imgsz]
    ref_box = ref.get("box", {})
    ref_mask = ref.get("mask", {})
    ref_macro_f1 = ref.get("optimal_conf_thresholds", {}).get("_macro", {}).get("mean_best_f1")

    results: list[dict[str, Any]] = []
    for imgsz in sorted(reports.keys()):
        rep = reports[imgsz]
        box = rep.get("box", {})
        mask = rep.get("mask", {})
        macro_f1 = rep.get("optimal_conf_thresholds", {}).get("_macro", {}).get("mean_best_f1")

        # Extract the 5 weakest mask AP50 classes to track anterior/third-molar bottlenecks.
        per_class_mask = rep.get("per_class_mask_ap50", {})
        worst_5 = sorted(per_class_mask.items(), key=lambda kv: kv[1])[:5]

        def _delta(cur: float | None, base: float | None) -> float | None:
            if cur is None or base is None:
                return None
            return round(float(cur) - float(base), 4)

        results.append(
            {
                "imgsz": imgsz,
                "box_mAP50": box.get("mAP50"),
                "box_mAP50_95": box.get("mAP50_95"),
                "mask_mAP50": mask.get("mAP50"),
                "mask_mAP50_95": mask.get("mAP50_95"),
                "macro_f1": macro_f1,
                "delta_box_mAP50": _delta(box.get("mAP50"), ref_box.get("mAP50")),
                "delta_box_mAP50_95": _delta(box.get("mAP50_95"), ref_box.get("mAP50_95")),
                "delta_mask_mAP50": _delta(mask.get("mAP50"), ref_mask.get("mAP50")),
                "delta_mask_mAP50_95": _delta(mask.get("mAP50_95"), ref_mask.get("mAP50_95")),
                "delta_macro_f1": _delta(macro_f1, ref_macro_f1),
                "worst_5_mask_classes": [{"fdi": k, "ap50": v} for k, v in worst_5],
                "onnx_size_mb": rep.get("onnx_size_mb"),
            }
        )

    valid_mask = [r for r in results if r["mask_mAP50_95"] is not None]
    best_entry = max(valid_mask, key=lambda r: r["mask_mAP50_95"]) if valid_mask else None
    best_imgsz = best_entry["imgsz"] if best_entry is not None else ref_imgsz

    # Only recommend promoting a higher resolution if it clears the practical gain threshold.
    recommended_imgsz = ref_imgsz
    if (
        best_entry is not None
        and best_entry["delta_mask_mAP50_95"] is not None
        and best_entry["delta_mask_mAP50_95"] >= min_mask_map50_95_gain
    ):
        recommended_imgsz = best_entry["imgsz"]

    return {
        "baseline_imgsz": ref_imgsz,
        "min_mask_map50_95_gain": min_mask_map50_95_gain,
        "results": results,
        "best_mask_map50_95_imgsz": best_imgsz,
        "recommended_imgsz": recommended_imgsz,
    }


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
        effective_imgsz = imgsz if imgsz is not None else 1024
        return {
            "model": model,
            "imgsz": effective_imgsz,
            "batch": recommended_fdi_batch_size(effective_imgsz, base_batch=16),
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
# Pure Tier 2 Helpers (Tooth Cropping, CLAHE, Multi-Label Imbalance & Eval)
# ---------------------------------------------------------------------------
def compute_box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """
    Computes axis-aligned bounding-box Intersection-over-Union (IoU) in `[0.0, 1.0]`
    for two `(x1, y1, x2, y2)` rectangles.

    Args:
        box_a: First box `(x1, y1, x2, y2)`.
        box_b: Second box `(x1, y1, x2, y2)`.

    Returns:
        float: IoU overlap ratio in `[0.0, 1.0]`.
    """
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def is_upper_fdi_idx(fdi_idx: int | None) -> bool | None:
    """
    Returns True if a canonical 0..31 FDI YOLO class index belongs to the upper jaw (Q1: 11-18,
    Q2: 21-28), False if it belongs to the lower jaw (Q3: 31-38, Q4: 41-48), or None if invalid.
    """
    if fdi_idx is None or not (0 <= int(fdi_idx) < len(FDI_CLASSES)):
        return None
    return int(FDI_CLASSES[int(fdi_idx)][0]) in (1, 2)


def encode_fdi_position_features(fdi_idx: int | None) -> list[float]:
    """
    Encodes a canonical 0..31 FDI tooth class index into a 9-element flip-invariant anatomical
    feature vector `[is_upper, rank_1, rank_2, ..., rank_8]` for FDI-conditioned pathology classification.

    Why flip-invariant?
        Horizontal mirroring swaps Q1 <-> Q2 and Q3 <-> Q4 while keeping both jaw (`is_upper`)
        and mesial-distal tooth rank (`1..8`) unchanged. Thus `RandomHorizontalFlip` training and
        2x Flip TTA share the exact same conditioning vector and pool statistical strength across
        left and right jaws (e.g., wisdom teeth 18/28 and 38/48).

    Args:
        fdi_idx: Canonical FDI class index `0..31`, or `None` when unknown.

    Returns:
        list[float]: Length-9 float vector (all zeros if `fdi_idx` is `None` or out of range).
    """
    vec = [0.0] * FDI_POS_DIM
    if fdi_idx is None:
        return vec
    idx = int(fdi_idx)
    if not (0 <= idx < len(FDI_CLASSES)):
        return vec

    fdi_code = FDI_CLASSES[idx]
    quadrant = int(fdi_code[0])  # 1..4
    rank = int(fdi_code[1])      # 1..8
    vec[0] = 1.0 if quadrant in (1, 2) else 0.0
    vec[rank] = 1.0  # indices 1..8 correspond to tooth ranks 1..8
    return vec


def compute_tooth_crop_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    pad_x: float = TOOTH_CROP_PAD_X,
    pad_y: float = TOOTH_CROP_PAD_Y,
    is_upper: bool | None = None,
    pad_apical: float = TOOTH_CROP_PAD_APICAL,
    pad_occlusal: float = TOOTH_CROP_PAD_OCCLUSAL,
) -> tuple[int, int, int, int]:
    """
    Expands a tooth's native-resolution bounding box by fractional horizontal/vertical margins
    to include neighboring interproximal contacts and periapical bone, clamping cleanly inside
    the radiograph dimensions.

    When `is_upper` is provided (Tier 2.5 directional apical padding):
        - Upper teeth (`is_upper=True`, Q1/Q2): root apex points UP -> `+pad_apical` top, `+pad_occlusal` bottom.
        - Lower teeth (`is_upper=False`, Q3/Q4): root apex points DOWN -> `+pad_occlusal` top, `+pad_apical` bottom.
    When `is_upper is None` (Tier 2 legacy): symmetric `+pad_y` top and bottom.

    Args:
        x1, y1, x2, y2: Raw tooth bounding box in native image pixels.
        img_w, img_h: Full panoramic radiograph dimensions in pixels.
        pad_x: Fractional margin added to both left and right edges (default `0.25`).
        pad_y: Symmetric vertical margin fallback when `is_upper is None` (default `0.30`).
        is_upper: True for upper arch (Q1/Q2), False for lower arch (Q3/Q4), None for symmetric.
        pad_apical: Directional fractional margin on the root-apex side (default `0.50`).
        pad_occlusal: Directional fractional margin on the crown/occlusal side (default `0.15`).

    Returns:
        tuple[int, int, int, int]: Clamped integer crop box `(cx1, cy1, cx2, cy2)`.
    """
    bw = max(1.0, float(x2) - float(x1))
    bh = max(1.0, float(y2) - float(y1))
    mx = bw * pad_x

    if is_upper is True:
        my_top = bh * pad_apical
        my_bottom = bh * pad_occlusal
    elif is_upper is False:
        my_top = bh * pad_occlusal
        my_bottom = bh * pad_apical
    else:
        my_top = bh * pad_y
        my_bottom = bh * pad_y

    cx1 = max(0, min(img_w - 1, int(math.floor(x1 - mx))))
    cy1 = max(0, min(img_h - 1, int(math.floor(y1 - my_top))))
    cx2 = max(cx1 + 1, min(img_w, int(math.ceil(x2 + mx))))
    cy2 = max(cy1 + 1, min(img_h, int(math.ceil(y2 + my_bottom))))
    return cx1, cy1, cx2, cy2


def _annotation_to_xyxy(ann: dict[str, Any], img_w: int, img_h: int) -> tuple[float, float, float, float] | None:
    """
    Extracts a clamped `(x1, y1, x2, y2)` pixel box from a DENTEX COCO annotation, preferring
    explicit `bbox` (`[x, y, w, h]`) and falling back to its polygon bounds if `bbox` is absent.
    """
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        x, y, w, h = (float(v) for v in bbox)
        if w > 1.0 and h > 1.0:
            x1 = max(0.0, min(float(img_w - 1), x))
            y1 = max(0.0, min(float(img_h - 1), y))
            x2 = max(x1 + 1.0, min(float(img_w), x + w))
            y2 = max(y1 + 1.0, min(float(img_h), y + h))
            return (x1, y1, x2, y2)

    segs = ann.get("segmentation")
    if isinstance(segs, list) and segs and isinstance(segs[0], list) and len(segs[0]) >= 6:
        poly = max(segs, key=len)
        xs = poly[0::2]
        ys = poly[1::2]
        x1 = max(0.0, min(float(img_w - 1), float(min(xs))))
        y1 = max(0.0, min(float(img_h - 1), float(min(ys))))
        x2 = max(x1 + 1.0, min(float(img_w), float(max(xs))))
        y2 = max(y1 + 1.0, min(float(img_h), float(max(ys))))
        return (x1, y1, x2, y2)

    return None


def group_disease_annotations_by_tooth(
    annotations: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    iou_merge_thresh: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Merges multiple DENTEX pathology annotations that belong to the same physical tooth on a
    radiograph (e.g., co-occurring `Deep Caries` + `Periapical Lesion`) into a single multi-label
    tooth record with a 4-element binary label vector `[Impacted, Caries, Periapical, Deep Caries]`.

    Args:
        annotations: List of COCO annotations belonging to a single radiograph.
        img_w, img_h: True pixel dimensions of that radiograph.
        iou_merge_thresh: Minimum IoU to merge two annotations when FDI codes are absent or differ.

    Returns:
        list[dict]: Each dict has `"box"` `(x1, y1, x2, y2)`, `"labels"` (`list[int]` length 4),
        and optional `"fdi_idx"` (`int | None`).
    """
    groups: list[dict[str, Any]] = []

    for ann in annotations:
        disease_idx = map_disease_class(ann)
        if disease_idx is None:
            continue
        box = _annotation_to_xyxy(ann, img_w, img_h)
        if box is None:
            continue
        fdi_idx = map_fdi_class(ann)

        # Match against an existing tooth group by exact FDI index or high box overlap.
        matched = None
        for grp in groups:
            same_fdi = fdi_idx is not None and grp["fdi_idx"] == fdi_idx
            high_overlap = compute_box_iou(grp["box"], box) >= iou_merge_thresh
            if same_fdi or high_overlap:
                matched = grp
                break

        if matched is None:
            labels = [0] * len(DISEASE_CLASSES)
            labels[disease_idx] = 1
            groups.append({"box": box, "labels": labels, "fdi_idx": fdi_idx})
        else:
            matched["labels"][disease_idx] = 1
            # Expand group box to the union of all merged pathology boxes on this tooth.
            bx1, by1, bx2, by2 = matched["box"]
            matched["box"] = (
                min(bx1, box[0]),
                min(by1, box[1]),
                max(bx2, box[2]),
                max(by2, box[3]),
            )

    return groups


def apply_radiographic_clahe(
    gray_u8: np.ndarray,
    clip_limit: float = TOOTH_CROP_CLAHE_CLIP,
    tile_grid: tuple[int, int] = TOOTH_CROP_CLAHE_GRID,
) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to an 8-bit grayscale
    tooth radiograph crop to enhance subtle interproximal caries and periapical radiolucencies.

    Args:
        gray_u8: 2D `uint8` grayscale image array `(H, W)`.
        clip_limit: Contrast amplification limit (default `2.0`).
        tile_grid: Grid of local histogram tiles `(cols, rows)` (default `(8, 8)`).

    Returns:
        np.ndarray: Enhanced 2D `uint8` grayscale array of identical shape `(H, W)`.
    """
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    return clahe.apply(gray_u8)


def extract_square_clahe_tooth_crop(
    pil_img: Image.Image,
    box_xyxy: tuple[float, float, float, float],
    target_size: int = TOOTH_CROP_SIZE,
    pad_x: float = TOOTH_CROP_PAD_X,
    pad_y: float = TOOTH_CROP_PAD_Y,
    clip_limit: float = TOOTH_CROP_CLAHE_CLIP,
    tile_grid: tuple[int, int] = TOOTH_CROP_CLAHE_GRID,
    is_upper: bool | None = None,
    pad_apical: float = TOOTH_CROP_PAD_APICAL,
    pad_occlusal: float = TOOTH_CROP_PAD_OCCLUSAL,
) -> Image.Image:
    """
    Extracts a native-resolution padded crop around `box_xyxy`, letterboxes it onto a black
    `target_size x target_size` square canvas preserving aspect ratio, applies CLAHE contrast
    normalization on 8-bit luminance, and returns an RGB `PIL.Image`.

    IMPORTANT: Keep the exact sequence (padded crop -> aspect-preserving square letterbox ->
    8x8 CLAHE with clipLimit=2.0) synchronized with `yoloInterop.js`.

    Args:
        pil_img: Full panoramic radiograph `PIL.Image`.
        box_xyxy: Native-resolution tooth bounding box `(x1, y1, x2, y2)`.
        target_size: Output square crop dimension in pixels (default `224`; `260` for Tier 2.5).
        pad_x, pad_y: Horizontal and symmetric vertical fallback fractional padding.
        clip_limit, tile_grid: CLAHE contrast enhancement parameters.
        is_upper: Optional jaw indicator (`True`=upper, `False`=lower) enabling directional apical padding.
        pad_apical, pad_occlusal: Directional root-apex and crown fractional margins.

    Returns:
        Image.Image: Enhanced `target_size x target_size` RGB image ready for saving or inference.
    """
    img_w, img_h = pil_img.size
    cx1, cy1, cx2, cy2 = compute_tooth_crop_box(
        box_xyxy[0], box_xyxy[1], box_xyxy[2], box_xyxy[3],
        img_w, img_h,
        pad_x=pad_x, pad_y=pad_y,
        is_upper=is_upper, pad_apical=pad_apical, pad_occlusal=pad_occlusal,
    )

    # Step 1: Crop at native resolution and convert to single-channel 8-bit luminance.
    crop_gray = pil_img.crop((cx1, cy1, cx2, cy2)).convert("L")
    cw, ch = crop_gray.size

    # Step 2: Aspect-preserving letterbox resize into a black target_size x target_size canvas.
    scale = target_size / float(max(cw, ch))
    new_w = max(1, min(target_size, int(round(cw * scale))))
    new_h = max(1, min(target_size, int(round(ch * scale))))
    resized = crop_gray.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("L", (target_size, target_size), color=0)
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))

    # Step 3: Apply local radiographic CLAHE enhancement and replicate to 3 RGB channels.
    enhanced_u8 = apply_radiographic_clahe(
        np.asarray(canvas, dtype=np.uint8),
        clip_limit=clip_limit,
        tile_grid=tile_grid,
    )
    rgb_u8 = np.stack([enhanced_u8, enhanced_u8, enhanced_u8], axis=-1)
    return Image.fromarray(rgb_u8, mode="RGB")


def compute_multilabel_class_weights(
    label_matrix: list[list[int]],
    max_pos_weight: float = 12.0,
) -> tuple[list[float], list[float]]:
    """
    Computes damped `BCEWithLogitsLoss` positive-class weights AND per-sample sampling weights
    for `WeightedRandomSampler` to counter heavy DENTEX class imbalance (e.g., ~158 Periapical
    Lesions vs. ~15,000 sound teeth).

    Args:
        label_matrix: List of `N` multi-hot label lists of length `C` (values `0` or `1`).
        max_pos_weight: Upper cap on per-class `pos_weight` to prevent gradient explosion.

    Returns:
        tuple[list[float], list[float]]:
            - `pos_weights` (length `C`): Damped `min(max_pos_weight, sqrt(neg / max(1, pos)))`.
            - `sample_weights` (length `N`): Sampling weight for each training tooth crop
              (sound crops get weight `1.0`; diseased crops get the maximum inverse-prevalence
              boost among their active pathologies, capped gently so sound teeth remain well-seen).
    """
    if not label_matrix:
        return [1.0] * len(DISEASE_CLASSES), []

    arr = np.asarray(label_matrix, dtype=np.float64)
    n_samples, n_classes = arr.shape
    pos_counts = arr.sum(axis=0)
    neg_counts = n_samples - pos_counts

    # Damped sqrt inverse-frequency pos_weight stabilizes rare-class gradients (Periapical Lesion).
    pos_weights: list[float] = []
    for c in range(n_classes):
        pos = max(1.0, float(pos_counts[c]))
        neg = max(1.0, float(neg_counts[c]))
        w = min(float(max_pos_weight), math.sqrt(neg / pos))
        pos_weights.append(round(w, 4))

    # Per-sample oversampling weight: sound teeth = 1.0; abnormal teeth boosted by rarest active class.
    sample_weights: list[float] = []
    for row in arr:
        active = [c for c in range(n_classes) if row[c] > 0.5]
        if not active:
            sample_weights.append(1.0)
        else:
            boost = max(pos_weights[c] for c in active)
            sample_weights.append(round(min(8.0, max(1.5, boost)), 4))

    return pos_weights, sample_weights


def compute_binary_average_precision(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
) -> float:
    """
    Computes exact precision-recall Average Precision (AP) for a single binary class without
    requiring `scikit-learn`.

    Args:
        y_true: Binary ground-truth labels (`0` or `1`) of length `N`.
        y_score: Predicted class probabilities in `[0.0, 1.0]` of length `N`.

    Returns:
        float: Area under the precision-recall curve in `[0.0, 1.0]` (`0.0` if no positives exist).
    """
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    total_pos = int(yt.sum())
    if total_pos == 0 or len(yt) == 0:
        return 0.0

    # Sort predictions from highest to lowest confidence.
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]

    tp = np.cumsum(yt_sorted == 1)
    fp = np.cumsum(yt_sorted == 0)
    recalls = tp / float(total_pos)
    precisions = tp / np.maximum(1, tp + fp)

    # Compute precision envelope (monotonically non-increasing from right to left) + step area.
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    change_idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_idx + 1] - mrec[change_idx]) * mpre[change_idx + 1]))
    return max(0.0, min(1.0, ap))


def compute_multilabel_eval_metrics(
    y_true: np.ndarray | list[list[int]],
    y_probs: np.ndarray | list[list[float]],
    class_names: list[str] | None = None,
    num_bins: int = 200,
) -> dict[str, Any]:
    """
    Evaluates a multi-label tooth-crop classifier across all pathology classes, computing per-class
    Average Precision (AP), optimal F1 confidence thresholds, and macro Precision/Recall/AP in a
    schema directly compatible with DentalAI's `ModelEvalReport` and `ModelInfoDialog`.

    Args:
        y_true: Binary target matrix of shape `(N, C)`.
        y_probs: Predicted sigmoid probability matrix of shape `(N, C)`.
        class_names: Ordered class names (defaults to `DISEASE_CLASSES`).
        num_bins: Number of candidate confidence thresholds swept in `[0.05, 0.95]`.

    Returns:
        dict[str, Any]: Structured evaluation dictionary ready to save as `disease_crop_eval_report.json`.
    """
    names = class_names or DISEASE_CLASSES
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_probs, dtype=np.float64)
    n_samples, n_classes = yt.shape if yt.ndim == 2 else (0, len(names))

    conf_grid = np.linspace(0.05, 0.95, max(10, num_bins))
    per_class_ap: dict[str, float] = {}
    optimal_thresholds: dict[str, dict[str, float]] = {}

    aps: list[float] = []
    best_precs: list[float] = []
    best_recs: list[float] = []
    best_f1s: list[float] = []
    best_confs: list[float] = []

    for c in range(min(n_classes, len(names))):
        cname = names[c]
        col_true = yt[:, c] if n_samples > 0 else np.array([], dtype=np.int32)
        col_prob = yp[:, c] if n_samples > 0 else np.array([], dtype=np.float64)

        ap = compute_binary_average_precision(col_true, col_prob)
        per_class_ap[cname] = round(ap, 4)
        aps.append(ap)

        best_f1 = 0.0
        best_conf = 0.25
        best_p = 0.0
        best_r = 0.0

        total_pos = int(col_true.sum())
        if total_pos > 0:
            for thr in conf_grid:
                preds = (col_prob >= thr).astype(np.int32)
                tp = int(((preds == 1) & (col_true == 1)).sum())
                fp = int(((preds == 1) & (col_true == 0)).sum())
                fn = total_pos - tp
                prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
                f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_conf = float(thr)
                    best_p = prec
                    best_r = rec

        optimal_thresholds[cname] = {
            "best_f1": round(best_f1, 4),
            "best_conf": round(best_conf, 4),
        }
        best_precs.append(best_p)
        best_recs.append(best_r)
        best_f1s.append(best_f1)
        best_confs.append(best_conf)

    mean_ap = round(sum(aps) / len(aps), 4) if aps else 0.0
    mean_prec = round(sum(best_precs) / len(best_precs), 4) if best_precs else 0.0
    mean_rec = round(sum(best_recs) / len(best_recs), 4) if best_recs else 0.0
    if best_f1s:
        optimal_thresholds["_macro"] = {
            "mean_best_f1": round(sum(best_f1s) / len(best_f1s), 4),
            "mean_best_conf": round(sum(best_confs) / len(best_confs), 4),
        }

    return {
        "pipeline": "disease_crop",
        "mode": "tooth_crop",
        "imgsz": TOOTH_CROP_SIZE,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "val_tooth_crops": int(n_samples),
        "box": {
            "mAP50": mean_ap,
            "mAP50_95": mean_ap,
            "precision": mean_prec,
            "recall": mean_rec,
        },
        "per_class_box_ap50": per_class_ap,
        "optimal_conf_thresholds": optimal_thresholds,
    }


class FdiConditionedToothCropModel(nn.Module):
    """
    FDI-conditioned multi-label tooth-crop pathology classifier with exact built-in Grad-CAM support.

    Architecture:
        1. Convolutional backbone (`efficientnet_b2`, `efficientnet_b0`, `convnext_tiny`, or
           `resnet34`) extracts spatial feature map `F` of shape `(B, C_feat, H_f, W_f)`.
        2. Global Average Pooling summarizes visual evidence into `(B, C_feat)`.
        3. Lightweight anatomical MLP embeds the 9-dim flip-invariant FDI position vector
           `[is_upper, rank_1..8]` into `(B, 32)`.
        4. A single linear classification head maps `[pooled_visual, fdi_emb]` -> 4 pathology logits.

    Exact Grad-CAM property:
        Because the visual branch flows directly from Global Average Pooling into a linear layer
        `W_vis = head.weight[:, :C_feat]`, applying a 1x1 convolution `ReLU(conv2d(F, W_vis))`
        produces the exact mathematical Grad-CAM spatial attribution map `(B, 4, H_f, W_f)` inside
        ONNX inference with zero extra parameters and zero backpropagation in the browser!
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b2",
        num_classes: int = len(DISEASE_CLASSES),
        fdi_dim: int = FDI_POS_DIM,
        pos_emb_dim: int = 32,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone.lower().strip()
        self.num_classes = num_classes
        self.fdi_dim = fdi_dim

        if self.backbone_name == "efficientnet_b2":
            weights = tv_models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
            base = tv_models.efficientnet_b2(weights=weights)
            self.features: nn.Module = base.features
            self.feature_dim = int(base.classifier[1].in_features)
        elif self.backbone_name == "efficientnet_b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = tv_models.efficientnet_b0(weights=weights)
            self.features = base.features
            self.feature_dim = int(base.classifier[1].in_features)
        elif self.backbone_name == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = tv_models.convnext_tiny(weights=weights)
            self.features = base.features
            self.feature_dim = int(base.classifier[2].in_features)
        elif self.backbone_name == "resnet34":
            weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
            base = tv_models.resnet34(weights=weights)
            self.features = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3, base.layer4,
            )
            self.feature_dim = int(base.fc.in_features)
        else:
            raise ValueError(
                f"Unsupported tooth-crop backbone '{backbone}'. "
                "Choose one of: efficientnet_b2, efficientnet_b0, convnext_tiny, resnet34."
            )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.pos_mlp = nn.Sequential(
            nn.Linear(fdi_dim, pos_emb_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.dropout = nn.Dropout(p=0.3)
        self.head = nn.Linear(self.feature_dim + pos_emb_dim, num_classes)

    def forward_with_features(
        self,
        x: torch.Tensor,
        fdi_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Runs a forward pass returning both the final spatial feature map `(B, C_feat, H_f, W_f)`
        (used for exact Grad-CAM calculation) and raw pathology logits `(B, num_classes)`.
        """
        feat_map = self.features(x)
        pooled = self.avgpool(feat_map).flatten(1)
        if fdi_pos is None:
            fdi_pos = torch.zeros(x.shape[0], self.fdi_dim, dtype=x.dtype, device=x.device)
        pos_emb = self.pos_mlp(fdi_pos)
        fused = torch.cat([pooled, pos_emb], dim=1)
        logits = self.head(self.dropout(fused))
        return feat_map, logits

    def forward(
        self,
        x: torch.Tensor,
        fdi_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns raw pathology logits `(B, num_classes)`."""
        _, logits = self.forward_with_features(x, fdi_pos)
        return logits


def build_tooth_crop_model(
    backbone: str = "efficientnet_b2",
    num_classes: int = len(DISEASE_CLASSES),
    pretrained: bool = True,
    fdi_conditioned: bool = False,
) -> nn.Module:
    """
    Constructs a multi-label PyTorch CNN classifier for Tier 2 / 2.5 / 3 tooth crops.

    Args:
        backbone: Architecture slug (`efficientnet_b2`, `efficientnet_b0`, `convnext_tiny`, `resnet34`).
        num_classes: Output logit count (default `4` for DENTEX pathologies).
        pretrained: When True, initializes from ImageNet-1K pretrained torchvision weights.
        fdi_conditioned: When True (Tier 3), returns an `FdiConditionedToothCropModel` fusing
            9-dim flip-invariant FDI position features and exposing exact Grad-CAM spatial maps.

    Returns:
        nn.Module: Classifier outputting raw logits of shape `(B, num_classes)`.
    """
    if fdi_conditioned:
        return FdiConditionedToothCropModel(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
        )

    key = backbone.lower().strip()
    if key == "efficientnet_b2":
        weights = tv_models.EfficientNet_B2_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.3, inplace=True), nn.Linear(in_features, num_classes))
        return model

    if key == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = tv_models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.25, inplace=True), nn.Linear(in_features, num_classes))
        return model

    if key == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = tv_models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
        return model

    if key == "resnet34":
        weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
        model = tv_models.resnet34(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, num_classes))
        return model

    raise ValueError(
        f"Unsupported tooth-crop backbone '{backbone}'. "
        "Choose one of: efficientnet_b2, efficientnet_b0, convnext_tiny, resnet34."
    )


class AsymmetricLossMultiLabel(nn.Module):
    """
    Asymmetric Loss (ASL, Ridnik et al. ICCV 2021) for heavily imbalanced multi-label classification.

    Down-weights easy healthy-tooth negatives via focal focusing (`gamma_neg=4.0`) and probability
    margin shifting (`clip=0.05`) so rare positive findings (e.g., 126 training Periapical Lesions
    among ~15,000 sound tooth crops) drive gradient updates cleanly without loss collapse.

    Args:
        gamma_neg: Focusing exponent applied to negative samples (default `4.0`).
        gamma_pos: Focusing exponent applied to positive samples (default `1.0`).
        clip: Probability margin subtracted from negative predictions before focusing (default `0.05`).
        pos_weight: Optional per-class tensor multiplying positive terms (damped, e.g., `<= 4.0`).
        eps: Small numerical stability floor inside `log()`.
    """

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        pos_weight: torch.Tensor | None = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_neg = float(gamma_neg)
        self.gamma_pos = float(gamma_pos)
        self.clip = float(clip)
        self.eps = float(eps)
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.float())
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability under AMP autocast.
        logits_f = logits.float()
        targets_f = targets.float()

        probs_pos = torch.sigmoid(logits_f)
        probs_neg = 1.0 - probs_pos

        # Asymmetric probability shifting discards ultra-easy negative gradients (p < clip).
        if self.clip > 0.0:
            probs_neg = (probs_neg + self.clip).clamp(max=1.0)

        los_pos = targets_f * torch.log(probs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets_f) * torch.log(probs_neg.clamp(min=self.eps))

        if self.pos_weight is not None:
            los_pos = los_pos * self.pos_weight

        # Asymmetric focal modulation.
        pt = probs_pos * targets_f + probs_neg * (1.0 - targets_f)
        gamma = self.gamma_pos * targets_f + self.gamma_neg * (1.0 - targets_f)
        focal_weight = torch.pow((1.0 - pt).clamp(min=0.0), gamma)

        loss = -(los_pos + los_neg) * focal_weight
        return loss.mean()


def discover_extra_disease_images(
    raw_dir: Path,
    exclude_dirs: list[Path] | None = None,
) -> list[tuple[str, Path]]:
    """
    Discovers leak-free extra panoramic radiographs strictly from DENTEX's non-disease `training_data`
    subsets (`unlabelled`, `quadrant`, and `quadrant_enumeration` — ~2,898 X-rays) for Tier 2.5
    semi-supervised tooth-crop pseudo-labeling.

    Leakage safeguards:
        - Strictly EXCLUDES `quadrant-enumeration-disease/` (which holds the 705 disease train/val
          radiographs), `validation_data/`, `test_data/`, and hidden folders (`.ipynb_checkpoints`).

    Args:
        raw_dir: Root directory containing the extracted DENTEX archive.
        exclude_dirs: Optional additional directory paths to exclude.

    Returns:
        list[tuple[str, Path]]: Deterministic sorted list of `(subset_tag, image_path)` pairs.
    """
    resolved_excludes = [p.resolve() for p in (exclude_dirs or [])]
    discovered: list[tuple[str, Path]] = []

    subset_rules = [
        ("unlabelled", "unlbl"),
        ("unlabeled", "unlbl"),
        ("quadrant_enumeration", "enum"),
        ("quadrant-enumeration", "enum"),
        ("quadrant", "quad"),
    ]

    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        parts_lower = [part.lower() for part in img_path.parts]

        if any(part.startswith(".") for part in parts_lower):
            continue
        if any("validation" in part or "test_data" in part or part == "test" for part in parts_lower):
            continue
        if "training_data" not in parts_lower:
            continue
        # CRITICAL: Never scan the 705 disease X-rays (prevents any leakage from the 141 disease val X-rays!).
        if any("disease" in part for part in parts_lower):
            continue

        resolved_img = img_path.resolve()
        if any(resolved_img == ex or ex in resolved_img.parents for ex in resolved_excludes):
            continue

        subset_tag = None
        for folder_key, tag in subset_rules:
            if any(part == folder_key for part in parts_lower):
                subset_tag = tag
                break

        if subset_tag is not None:
            discovered.append((subset_tag, img_path))

    return discovered


def classify_pseudo_crop_candidate(
    probs: list[float],
    pos_thresholds: list[float] | None = None,
    ambiguous_low: float = 0.25,
    neg_max_prob: float = 0.06,
) -> tuple[str, list[int] | None]:
    """
    Quality-gates a teacher model's 4-class pathology probabilities for a single unlabeled tooth crop.

    Decision rules:
        1. `"sound"` (`[0, 0, 0, 0]`): Every class probability is strictly below `neg_max_prob`.
        2. `"abnormal"` (`[0/1 x 4]`): At least one class `c` exceeds `pos_thresholds[c]` AND no
           other class falls into the ambiguous gray zone `[ambiguous_low, pos_thresholds[c])`
           (preventing uncertain co-occurring lesions from being mislabeled as `0`).
        3. `"skip"` (`None`): Uncertain predictions that should not enter student training.

    Args:
        probs: Length-4 probability vector `[Impacted, Caries, Periapical Lesion, Deep Caries]`.
        pos_thresholds: Per-class positive acceptance thresholds (defaults to `[0.85, 0.85, 0.80, 0.85]`).
        ambiguous_low: Lower bound of the uncertain gray zone for non-triggered classes.
        neg_max_prob: Upper probability bound required across ALL classes to accept as verified Sound.

    Returns:
        tuple[str, list[int] | None]: `(category, binary_labels)` where `category` is
        `"sound"`, `"abnormal"`, or `"skip"`.
    """
    thresholds = pos_thresholds or [0.85, 0.85, 0.80, 0.85]
    if len(probs) != len(thresholds):
        return "skip", None

    if all(p < neg_max_prob for p in probs):
        return "sound", [0] * len(probs)

    has_positive = any(p >= t for p, t in zip(probs, thresholds))
    if not has_positive:
        return "skip", None

    # Reject if any non-triggered class sits in the ambiguous zone to keep multi-label targets clean.
    for p, t in zip(probs, thresholds):
        if ambiguous_low <= p < t:
            return "skip", None

    return "abnormal", [1 if p >= t else 0 for p, t in zip(probs, thresholds)]


def select_best_crop_report(
    teacher_report: dict[str, Any] | None,
    student_report: dict[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    """
    Compares Tier 2.5 Teacher and Student validation reports on the untouched ground-truth split
    and selects whichever achieved the higher macro validation `mAP50`, preventing a noisy
    pseudo-labeled Student from ever overwriting a stronger pure-GT Teacher.

    Args:
        teacher_report: Validation report dictionary produced by the pure-GT Teacher model.
        student_report: Validation report dictionary produced by the pseudo-labeled Student model.

    Returns:
        tuple[str, dict | None]: `(stage_name, winning_report)` where `stage_name` is
        `"student"`, `"teacher"`, or `"none"`.
    """
    if teacher_report is None and student_report is None:
        return "none", None
    if teacher_report is None:
        return "student", student_report
    if student_report is None:
        return "teacher", teacher_report

    teacher_map = float(teacher_report.get("box", {}).get("mAP50", 0.0))
    student_map = float(student_report.get("box", {}).get("mAP50", 0.0))
    if student_map > teacher_map:
        return "student", student_report
    return "teacher", teacher_report


class _SigmoidExportWrapper(nn.Module):
    """Wraps a legacy unconditioned classifier during ONNX export so browser inference receives `[0, 1]` probabilities."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.base_model(x))


class _ConditionedCamExportWrapper(nn.Module):
    """
    Wraps an `FdiConditionedToothCropModel` for ONNX export so a single static forward pass yields:
        - `probs` `[1, 4]`: Post-sigmoid multi-label pathology probabilities in `[0, 1]`.
        - `cams` `[1, 4, H_f, W_f]`: Exact non-negative Grad-CAM class activation maps for all 4
          pathologies, computed via 1x1 convolution of the final feature map with the visual slice
          of the linear head weights (zero extra parameters, zero browser backpropagation).
    """

    def __init__(self, conditioned_model: FdiConditionedToothCropModel):
        super().__init__()
        self.model = conditioned_model

    def forward(self, images: torch.Tensor, fdi_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat_map, logits = self.model.forward_with_features(images, fdi_pos)
        probs = torch.sigmoid(logits)
        # Visual slice of linear head weights: [num_classes, feature_dim, 1, 1]
        vis_weights = self.model.head.weight[:, : self.model.feature_dim].unsqueeze(-1).unsqueeze(-1)
        cams = torch.relu(nn.functional.conv2d(feat_map, vis_weights))
        return probs, cams


class ToothCropDataset(Dataset):
    """
    PyTorch Dataset loading pre-extracted CLAHE panoramic tooth crops, optional 9-dim flip-invariant
    FDI tooth-position features, and 4-class multi-hot pathology targets from `manifest.json`.
    """

    def __init__(
        self,
        dataset_dir: Path,
        records: list[dict[str, Any]],
        crop_size: int = TOOTH_CROP_SIZE,
        is_train: bool = True,
        return_fdi_pos: bool = False,
        fdi_dropout_prob: float = 0.10,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.records = records
        self.is_train = is_train
        self.return_fdi_pos = return_fdi_pos
        self.fdi_dropout_prob = float(fdi_dropout_prob)

        if is_train:
            # Dental-safe augmentations: horizontal flip (symmetric pathologies & flip-invariant FDI pos),
            # mild rotation/scale, radiographic exposure jitter, and mild random erasing.
            self.transform = tv_transforms.Compose([
                tv_transforms.Resize((crop_size, crop_size)),
                tv_transforms.RandomHorizontalFlip(p=0.5),
                tv_transforms.RandomAffine(
                    degrees=10.0,
                    translate=(0.06, 0.06),
                    scale=(0.90, 1.10),
                    fill=0,
                ),
                tv_transforms.ColorJitter(brightness=0.20, contrast=0.20),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                tv_transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), value=0.0),
            ])
        else:
            self.transform = tv_transforms.Compose([
                tv_transforms.Resize((crop_size, crop_size)),
                tv_transforms.ToTensor(),
                tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img_path = self.dataset_dir / rec["file"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        tensor_x = self.transform(rgb)
        tensor_y = torch.tensor(rec["labels"], dtype=torch.float32)

        if self.return_fdi_pos:
            # Randomly drop FDI conditioning 10% of the time during training so the CNN never
            # over-relies on position priors and always learns sharp visual lesion features.
            if self.is_train and self.fdi_dropout_prob > 0.0 and random.random() < self.fdi_dropout_prob:
                fdi_vec = [0.0] * FDI_POS_DIM
            else:
                fdi_vec = encode_fdi_position_features(rec.get("fdi_idx"))
            return tensor_x, torch.tensor(fdi_vec, dtype=torch.float32), tensor_y

        return tensor_x, tensor_y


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
                "default_imgsz": 1024,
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

        # Release teacher GPU weights & allocator cache before Student DDP spawns child processes.
        del teacher
        release_cuda_memory()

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
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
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

        del model
        release_cuda_memory()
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
            imgsz: Square export input size (must match `FdiInputSize=1024` / `DiseaseInputSize=1024`
                in `DentalInferenceService.cs`, or match `fdi_eval_report.json` `imgsz`).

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

        reporter = TrainingTelemetryReporter(
            model_name=key,
            total_epochs=int(cfg["epochs"]),
            val_metric_name="mAP50",
            run_id=f"{detect_compute_provider()}-{run_name}",
        )
        reporter.send("running", stage="setup", epoch=0, message=f"Starting {run_name}", record_metric=False)

        model: YOLO | None = None
        try:
            model = YOLO(init_weights)
            if reporter.enabled:
                for event_name, cb in reporter.build_ultralytics_callbacks().items():
                    model.add_callback(event_name, cb)
            results = model.train(**train_kwargs)

            save_dir = getattr(results, "save_dir", None)
            best_pt = Path(save_dir) / "weights" / "best.pt" if save_dir else None
            weights_arg = best_pt if best_pt and best_pt.exists() else self.find_latest_weights(key, run_name)

            # Free training model VRAM before running validation/export in the same process.
            del model
            model = None
            release_cuda_memory()

            # Step 5: Evaluate per-class AP50 & optimal F1 confidence thresholds (never blocks export).
            if do_eval and weights_arg is not None:
                reporter.send("running", stage="eval", message="Evaluating best checkpoint", record_metric=False)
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
                reporter.send("running", stage="export", message="Exporting ONNX artifact", record_metric=False)
                self.export_onnx(key, weights_path=weights_arg, imgsz=cfg["imgsz"])

            reporter.send("completed", stage="done", epoch=int(cfg["epochs"]), message=f"Finished {run_name}", record_metric=False)
            return weights_arg
        except Exception as exc:
            log.error(f"Pipeline '{key}' crashed:")
            log.error(traceback.format_exc())
            reporter.send("failed", stage="error", message=str(exc), record_metric=False)
            return None
        finally:
            if model is not None:
                del model
            release_cuda_memory()

    # -----------------------------------------------------------------------
    # 5. Tier 1 End-to-End Orchestrator (Kaggle Notebook & Local CLI Friendly)
    # -----------------------------------------------------------------------
    def run_tier1_pipeline(
        self,
        model: str = "yolo11m-seg.pt",
        fdi_imgsz: int = 1024,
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

    def run_fdi_resolution_ablation(
        self,
        imgsz_list: tuple[int, ...] = (640, 1024),
        model: str = "yolo11m-seg.pt",
        epochs: int = 100,
        val_ratio: float = 0.2,
        seed: int = 42,
        mirror_fdi_train: bool = True,
        min_mask_map50_95_gain: float = 0.015,
        export_candidates: bool = False,
    ) -> dict[str, Any]:
        """
        Runs a controlled FDI tooth segmentation resolution ablation (Issue #6) comparing
        `mask.mAP50_95`, `box.mAP50_95`, `macro_f1`, and worst-5 class AP50 across `imgsz_list`.

        Each resolution trains in its own isolated run directory (`dentex_fdi_seg_res<imgsz>`)
        and leaves `exports/teeth_fdi_seg.onnx` untouched unless `export_candidates=True`.
        The comparison summary is written to `exports/fdi_resolution_ablation_report.json`.

        Args:
            imgsz_list: Candidate square input resolutions to benchmark (default `(640, 1024)`).
            model: Base Ultralytics YOLO11-seg checkpoint (default `"yolo11m-seg.pt"`).
            epochs: Training epochs per resolution (default `100`).
            val_ratio: Validation fraction for stratified splitting (default `0.2`).
            seed: Random seed shared across all resolutions for a fair paired comparison.
            mirror_fdi_train: When True, includes anatomically mirrored horizontal flips in train.
            min_mask_map50_95_gain: Minimum mask `mAP50_95` improvement over the baseline to
                recommend promoting a higher resolution (default `0.015`).
            export_candidates: When True, exports candidate ONNX files per resolution to record
                exported file sizes without overwriting `teeth_fdi_seg.onnx`.

        Returns:
            dict[str, Any]: Comparison report generated by `compare_fdi_resolution_reports()`.
        """
        device, workers = self.detect_device()

        # Step 1: Prepare one shared stratified FDI dataset split for fair cross-resolution comparison.
        fdi_yaml = self.prepare_dataset(
            "fdi",
            val_ratio=val_ratio,
            seed=seed,
            stratified=True,
            mirror_fdi_train=mirror_fdi_train,
        )
        if fdi_yaml is None:
            return compare_fdi_resolution_reports({}, min_mask_map50_95_gain=min_mask_map50_95_gain)

        reports: dict[int, dict[str, Any]] = {}
        for imgsz in imgsz_list:
            cfg = get_tier1_config("fdi", imgsz=imgsz, model=model)
            cfg["epochs"] = epochs
            run_name = f"dentex_fdi_seg_res{imgsz}"
            log.info(
                f"\n=== [FDI Ablation] imgsz={imgsz} | batch={cfg['batch']} | epochs={epochs} | run={run_name} ==="
            )
            best_weights = self.train_pipeline(
                "fdi",
                cfg,
                device,
                workers,
                do_export=False,
                do_eval=False,
                run_name_override=run_name,
            )
            if best_weights is None:
                continue

            report = self.evaluate_pipeline(
                "fdi",
                weights_path=best_weights,
                imgsz=imgsz,
                device=device,
                save_report=False,
            )
            if report is None:
                continue

            if export_candidates:
                prod_onnx = self.exports_dir / "teeth_fdi_seg.onnx"
                backup_onnx = self.exports_dir / ".teeth_fdi_seg.onnx.bak"
                had_prod = prod_onnx.exists()
                try:
                    if had_prod:
                        shutil.copy2(prod_onnx, backup_onnx)
                    self.export_onnx("fdi", weights_path=best_weights, imgsz=imgsz)
                    if prod_onnx.exists():
                        candidate_out = self.exports_dir / f"teeth_fdi_seg_res{imgsz}.onnx"
                        shutil.copy2(prod_onnx, candidate_out)
                        report["onnx_size_mb"] = round(candidate_out.stat().st_size / (1024 * 1024), 2)
                except Exception as exc:  # pragma: no cover - optional export failure
                    log.warning(f"[FDI Ablation] Candidate ONNX export failed for imgsz={imgsz}: {exc}")
                finally:
                    # Strictly preserve any existing production teeth_fdi_seg.onnx during ablation.
                    if had_prod and backup_onnx.exists():
                        shutil.move(str(backup_onnx), str(prod_onnx))
                    elif not had_prod and prod_onnx.exists():
                        prod_onnx.unlink()

            reports[imgsz] = report

        baseline_imgsz = 640 if 640 in reports else (min(reports.keys()) if reports else 640)
        summary = compare_fdi_resolution_reports(
            reports,
            baseline_imgsz=baseline_imgsz,
            min_mask_map50_95_gain=min_mask_map50_95_gain,
        )

        # Persist comparison JSON for reproducible review before changing production defaults.
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.exports_dir / "fdi_resolution_ablation_report.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log.info(f"[FDI Ablation] Saved comparison report -> {out_path}")
        return summary

    # -----------------------------------------------------------------------
    # 6. Tier 2: Two-Stage Native-Resolution Tooth-Crop Classifier + CLAHE
    # -----------------------------------------------------------------------
    def resolve_fdi_inference_model(self, fdi_weights: Path | str | None = None) -> Path | None:
        """
        Locates an FDI tooth segmentation model usable for extracting sound tooth crops from
        DENTEX's 705 disease X-rays. Checks in priority order:
            1. Explicit `fdi_weights` argument (`.pt` or `.onnx`).
            2. Newest trained `dentex_fdi_seg*/weights/best.pt` via `find_latest_weights("fdi")`.
            3. Already-exported `self.exports_dir / "teeth_fdi_seg.onnx"` (lets Kaggle Tier 2
               sessions reuse a previously exported FDI model without re-training FDI!).

        Args:
            fdi_weights: Optional explicit path to an FDI `.pt` or `.onnx` model.

        Returns:
            Path | None: Resolved model path, or `None` if no FDI model exists locally.
        """
        if fdi_weights is not None:
            explicit = Path(fdi_weights)
            if explicit.exists():
                return explicit
            log.warning(f"[tier2] Explicit fdi_weights not found: {explicit}")

        latest_pt = self.find_latest_weights("fdi")
        if latest_pt is not None and latest_pt.exists():
            return latest_pt

        exported_onnx = self.exports_dir / self.pipelines["fdi"]["export_name"]
        if exported_onnx.exists():
            return exported_onnx

        return None

    def prepare_disease_crop_dataset(
        self,
        fdi_weights: Path | str | None = None,
        val_ratio: float = 0.2,
        seed: int = 42,
        crop_size: int = TOOTH_CROP_SIZE,
        fdi_imgsz: int = 640,
        fdi_conf: float = 0.45,
        sound_max_iou: float = 0.15,
        directional_apical_pad: bool = True,
        device: Any = None,
        batch_size: int = 8,
    ) -> Path | None:
        """
        Builds a leak-free, radiograph-level stratified tooth-crop classification dataset from
        DENTEX's 705 `quadrant-enumeration-disease` panoramic radiographs:

            1. Splits the 705 radiographs into `train` (80%) and `val` (20%) BEFORE cropping
               using `stratified_train_val_split` so teeth from the same patient never cross splits.
            2. Groups overlapping abnormal annotations per tooth into multi-label `[0/1 x 4]` targets.
            3. Runs the trained FDI tooth detector over all 705 X-rays to locate every tooth,
               labeling detections with `max_IoU < sound_max_iou` against all abnormal teeth on
               that X-ray as **verified sound teeth** `[0, 0, 0, 0]`.
            4. Saves native-resolution padded (`+50%` apical / `+15%` occlusal when
               `directional_apical_pad=True`, or symmetric `+30%`), `crop_size x crop_size`
               letterboxed, CLAHE-enhanced PNG crops + `manifest.json` under
               `datasets_root/dentex_disease_crops`.

        Args:
            fdi_weights: Path to trained FDI `best.pt` or `teeth_fdi_seg.onnx` (auto-resolved if `None`).
            val_ratio: Validation fraction of radiographs (default `0.2`).
            seed: Random seed matching Tier 1 splits for apples-to-apples comparison.
            crop_size: Square crop dimension in pixels (`224` for Tier 2, `260` for Tier 2.5).
            fdi_imgsz: Input resolution passed to the FDI detector (default `640`).
            fdi_conf: Confidence threshold for FDI detections used as sound-tooth candidates.
            sound_max_iou: Maximum IoU with any abnormal tooth allowed to treat a tooth as Sound.
            directional_apical_pad: When True (Tier 2.5), uses asymmetric `+50%` apical / `+15%`
                occlusal padding oriented by upper vs. lower jaw to capture full root-apex bone.
            device: Optional PyTorch device for FDI inference.
            batch_size: Radiographs per batch during FDI tooth discovery.

        Returns:
            Path | None: Path to generated `manifest.json`, or `None` on failure.
        """
        fdi_model_path = self.resolve_fdi_inference_model(fdi_weights)
        if fdi_model_path is None:
            log.error(
                "[tier2] No FDI model found (expected dentex_fdi_seg/weights/best.pt or "
                "exports/teeth_fdi_seg.onnx). Train FDI first or pass fdi_weights=..."
            )
            return None

        # Step 1: Locate DENTEX's training_data disease JSON and verify PNG dimensions.
        jsons = sorted(self.raw_dir.rglob("*.json"))
        train_jsons = [j for j in jsons if "training_data" in [p.lower() for p in j.parts]]
        search_pool = train_jsons if train_jsons else jsons
        disease_filter = self.pipelines["disease"]["json_filter"]
        target_json = next((j for j in search_pool if disease_filter(j.name.lower())), None)
        if target_json is None:
            log.error(f"[tier2] Could not find DENTEX disease JSON under {self.raw_dir}")
            return None

        img_search_root = target_json.parent
        with open(target_json, encoding="utf-8") as f:
            data = json.load(f)

        images = {img["id"]: img for img in data["images"]}
        img_index = {
            p.name: p
            for p in img_search_root.rglob("*")
            if p.is_file() and not any(part.startswith(".") for part in p.parts)
        }

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in data["annotations"]:
            anns_by_img.setdefault(ann["image_id"], []).append(ann)

        # Resolve image paths and group multi-label abnormal teeth per radiograph.
        resolved_imgs: dict[int, tuple[Path, str, int, int]] = {}
        abnormal_by_img: dict[int, list[dict[str, Any]]] = {}
        image_classes: dict[int, set[int]] = {}

        for img_id, img_info in images.items():
            img_name = os.path.basename(img_info["file_name"])
            src = img_index.get(img_name)
            if src is None:
                continue
            with Image.open(src) as im:
                actual_w, actual_h = im.size
            grouped = group_disease_annotations_by_tooth(
                anns_by_img.get(img_id, []), actual_w, actual_h
            )
            if not grouped:
                continue
            resolved_imgs[img_id] = (src, img_name, actual_w, actual_h)
            abnormal_by_img[img_id] = grouped
            cls_present = {
                c for grp in grouped for c, flag in enumerate(grp["labels"]) if flag == 1
            }
            image_classes[img_id] = cls_present

        # Step 2: Radiograph-level stratified 80/20 split (ZERO patient leakage!).
        train_img_ids, val_img_ids = stratified_train_val_split(
            image_classes, val_ratio=val_ratio, seed=seed
        )
        all_img_ids = train_img_ids + sorted(val_img_ids)

        crop_dir = self.datasets_root / "dentex_disease_crops"
        if crop_dir.exists():
            shutil.rmtree(crop_dir)
        (crop_dir / "train").mkdir(parents=True, exist_ok=True)
        (crop_dir / "val").mkdir(parents=True, exist_ok=True)

        pad_mode = "directional_apical" if directional_apical_pad else "symmetric"
        log.info(
            f"\n=== [Tier 2] Extracting Native-Resolution CLAHE Tooth Crops ===\n"
            f"fdi_model={fdi_model_path} | radiographs={len(all_img_ids)} "
            f"(train={len(train_img_ids)}, val={len(val_img_ids)}) | "
            f"crop_size={crop_size} | pad_mode={pad_mode}"
        )

        # Step 3: Run FDI detector in batches to discover every sound tooth & jaw side on the 705 X-rays.
        pred_device = device[0] if isinstance(device, list) and device else device
        fdi_model = YOLO(str(fdi_model_path), task="segment")
        detected_teeth_by_img: dict[int, list[tuple[tuple[float, float, float, float], int | None]]] = {}

        for start in tqdm(
            range(0, len(all_img_ids), max(1, batch_size)),
            desc="[tier2] Locating all teeth via FDI",
        ):
            chunk_ids = all_img_ids[start : start + max(1, batch_size)]
            chunk_paths = [str(resolved_imgs[iid][0]) for iid in chunk_ids]
            is_onnx = fdi_model_path.suffix.lower() == ".onnx"
            if is_onnx:
                results = [
                    fdi_model.predict(
                        source=p, imgsz=fdi_imgsz, conf=fdi_conf, iou=0.45,
                        device=pred_device, verbose=False,
                    )[0]
                    for p in chunk_paths
                ]
            else:
                results = fdi_model.predict(
                    source=chunk_paths, imgsz=fdi_imgsz, conf=fdi_conf, iou=0.45,
                    device=pred_device, verbose=False,
                )

            for iid, res in zip(chunk_ids, results):
                teeth_list: list[tuple[tuple[float, float, float, float], int | None]] = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxys = res.boxes.xyxy.cpu().tolist()
                    clss = res.boxes.cls.cpu().tolist()
                    for xyxy, cls_val in zip(xyxys, clss):
                        box = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                        teeth_list.append((box, int(cls_val)))
                detected_teeth_by_img[iid] = teeth_list

        # Step 4: Extract and save CLAHE square crops for every abnormal & verified-sound tooth.
        train_records: list[dict[str, Any]] = []
        val_records: list[dict[str, Any]] = []
        stats = Counter()

        for iid in tqdm(all_img_ids, desc="[tier2] Writing CLAHE tooth crops"):
            src_path, img_name, _, img_h = resolved_imgs[iid]
            split_name = "val" if iid in val_img_ids else "train"
            target_records = val_records if split_name == "val" else train_records
            stem = Path(img_name).stem

            abnormal_groups = abnormal_by_img[iid]
            abnormal_boxes = [g["box"] for g in abnormal_groups]

            with Image.open(src_path) as full_im:
                # 4a. Save every ground-truth abnormal tooth (multi-label + canonical FDI index).
                for idx, grp in enumerate(abnormal_groups):
                    grp_fdi_idx = grp.get("fdi_idx")
                    if directional_apical_pad:
                        upper_flag = is_upper_fdi_idx(grp_fdi_idx)
                        if upper_flag is None:
                            cy = 0.5 * (grp["box"][1] + grp["box"][3])
                            upper_flag = cy < (img_h * 0.5)
                    else:
                        upper_flag = None

                    crop_im = extract_square_clahe_tooth_crop(
                        full_im, grp["box"], target_size=crop_size, is_upper=upper_flag
                    )
                    rel_file = f"{split_name}/{stem}_abn_{idx}.png"
                    crop_im.save(crop_dir / rel_file)
                    target_records.append({
                        "file": rel_file,
                        "image_id": iid,
                        "fdi_idx": grp_fdi_idx,
                        "is_abnormal": True,
                        "is_pseudo": False,
                        "labels": grp["labels"],
                    })
                    stats[f"{split_name}_abnormal"] += 1
                    for c, flag in enumerate(grp["labels"]):
                        if flag:
                            stats[f"{split_name}_cls_{c}"] += 1

                # 4b. Save FDI-detected teeth strictly outside any abnormal tooth (max IoU < sound_max_iou).
                sound_idx = 0
                for det_box, det_fdi_idx in detected_teeth_by_img.get(iid, []):
                    max_iou = max((compute_box_iou(det_box, ab) for ab in abnormal_boxes), default=0.0)
                    if max_iou >= sound_max_iou:
                        continue
                    det_is_upper = is_upper_fdi_idx(det_fdi_idx)
                    if directional_apical_pad:
                        upper_flag = det_is_upper if det_is_upper is not None else (0.5 * (det_box[1] + det_box[3]) < img_h * 0.5)
                    else:
                        upper_flag = None

                    crop_im = extract_square_clahe_tooth_crop(
                        full_im, det_box, target_size=crop_size, is_upper=upper_flag
                    )
                    rel_file = f"{split_name}/{stem}_snd_{sound_idx}.png"
                    crop_im.save(crop_dir / rel_file)
                    target_records.append({
                        "file": rel_file,
                        "image_id": iid,
                        "fdi_idx": det_fdi_idx,
                        "is_abnormal": False,
                        "is_pseudo": False,
                        "labels": [0] * len(DISEASE_CLASSES),
                    })
                    sound_idx += 1
                    stats[f"{split_name}_sound"] += 1

        manifest = {
            "crop_size": crop_size,
            "pad_mode": pad_mode,
            "pad_x": TOOTH_CROP_PAD_X,
            "pad_y": TOOTH_CROP_PAD_Y,
            "pad_apical": TOOTH_CROP_PAD_APICAL,
            "pad_occlusal": TOOTH_CROP_PAD_OCCLUSAL,
            "clahe_clip": TOOTH_CROP_CLAHE_CLIP,
            "clahe_grid": list(TOOTH_CROP_CLAHE_GRID),
            "classes": DISEASE_CLASSES,
            "train": train_records,
            "val": val_records,
        }
        manifest_path = crop_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        log.info(
            f"[tier2] Tooth-crop dataset ready -> {manifest_path}\n"
            f"  train: {len(train_records)} crops (abnormal={stats['train_abnormal']}, sound={stats['train_sound']})\n"
            f"  val:   {len(val_records)} crops (abnormal={stats['val_abnormal']}, sound={stats['val_sound']})"
        )
        cls_summary = " | ".join(
            f"{DISEASE_CLASSES[c]}(tr={stats[f'train_cls_{c}']}, val={stats[f'val_cls_{c}']})"
            for c in range(len(DISEASE_CLASSES))
        )
        log.info(f"[tier2] Per-pathology crop balance: {cls_summary}")
        return manifest_path

    def generate_disease_crop_pseudo_labels(
        self,
        teacher_ckpt: Path | str,
        fdi_weights: Path | str | None = None,
        crop_size: int | None = None,
        directional_apical_pad: bool | None = None,
        pos_thresholds: list[float] | None = None,
        ambiguous_low: float = 0.25,
        neg_max_prob: float = 0.06,
        max_pseudo_sound: int = 6000,
        max_images: int | None = None,
        fdi_imgsz: int = 640,
        fdi_conf: float = 0.50,
        device: Any = None,
        batch_size: int = 64,
    ) -> dict[str, Any]:
        """
        Tier 2.5 semi-supervised tooth-crop pseudo-labeling: runs the trained FDI detector and
        Tier 2.5 pathology Teacher (with 2x horizontal-flip TTA) over DENTEX's ~2,898 non-disease
        `training_data` panoramic X-rays (`unlabelled`, `quadrant`, `quadrant_enumeration`), keeping
        only ultra-high-confidence abnormal teeth (especially rare `Periapical Lesion`!) and capped
        ultra-clean sound teeth inside `train/` ONLY.

        Leakage safeguards:
            - Validation split (`val` in `manifest.json`) is NEVER modified.
            - `quadrant-enumeration-disease/`, `validation_data/`, and `test_data/` are NEVER scanned.
            - Re-running removes prior `pseudo_crop_*` files and manifest entries first (idempotent).

        Args:
            teacher_ckpt: Path to trained Tier 2.5 teacher `.pt` checkpoint.
            fdi_weights: Path to FDI `best.pt` or `teeth_fdi_seg.onnx` (auto-resolved if `None`).
            crop_size: Square crop dimension (inherits `manifest.json`'s `crop_size` if `None`).
            directional_apical_pad: Padding mode (inherits `manifest.json`'s `pad_mode` if `None`).
            pos_thresholds: Per-class positive acceptance cutoffs (default `[0.85, 0.85, 0.80, 0.85]`).
            ambiguous_low: Lower bound of uncertain gray zone for non-triggered classes.
            neg_max_prob: Max probability across all 4 classes required to accept a sound tooth.
            max_pseudo_sound: Cap on pseudo-labeled sound crops so rare positives stay well-represented.
            max_images: Optional cap on extra radiographs scanned (`None` = all ~2,898).
            fdi_imgsz: FDI model inference size (default `640`).
            fdi_conf: Minimum FDI tooth confidence to consider a crop (default `0.50`).
            device: PyTorch compute device.
            batch_size: Tooth crops classified per GPU batch (default `64`).

        Returns:
            dict[str, Any]: Summary stats of scanned radiographs, candidate crops, and accepted counts.
        """
        crop_dir = self.datasets_root / "dentex_disease_crops"
        manifest_path = crop_dir / "manifest.json"
        if not manifest_path.exists():
            log.error(f"[tier2.5] Missing {manifest_path}. Run prepare_disease_crop_dataset() first!")
            return {"error": "missing_manifest"}

        fdi_model_path = self.resolve_fdi_inference_model(fdi_weights)
        if fdi_model_path is None:
            log.error("[tier2.5] Missing FDI model for tooth-crop pseudo-labeling.")
            return {"error": "missing_fdi_model"}

        teacher_path = Path(teacher_ckpt)
        if not teacher_path.exists():
            log.error(f"[tier2.5] Missing teacher checkpoint: {teacher_path}")
            return {"error": "missing_teacher_ckpt"}

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eff_crop_size = crop_size if crop_size is not None else int(manifest.get("crop_size", TOOTH_CROP_TIER25_SIZE))
        eff_directional = (
            directional_apical_pad
            if directional_apical_pad is not None
            else (manifest.get("pad_mode") == "directional_apical")
        )
        eff_pos_thresholds = pos_thresholds or [0.85, 0.85, 0.80, 0.85]

        # Step 1: Clean up any earlier pseudo_crop_* files/entries so re-runs are idempotent.
        manifest["train"] = [r for r in manifest["train"] if not r.get("is_pseudo", False)]
        train_dir = crop_dir / "train"
        for old_file in train_dir.glob(f"{PSEUDO_CROP_PREFIX}*"):
            old_file.unlink(missing_ok=True)

        # Step 2: Discover leak-free extra training_data X-rays (STRICTLY excluding disease/val/test!).
        extra_images = discover_extra_disease_images(self.raw_dir)
        if max_images is not None and max_images > 0:
            extra_images = extra_images[:max_images]
        if not extra_images:
            log.warning(f"[tier2.5] No extra non-disease training_data X-rays found under {self.raw_dir}.")
            return {"scanned_images": 0, "accepted_abnormal": 0, "accepted_sound": 0}

        # Step 3: Load Teacher classifier & FDI detector.
        if device is None:
            device, _ = self.detect_device()
        if isinstance(device, list):
            torch_device = torch.device(f"cuda:{device[0]}" if device else "cpu")
            fdi_device = device[0] if device else "cpu"
        elif isinstance(device, int):
            torch_device = torch.device(f"cuda:{device}")
            fdi_device = device
        else:
            torch_device = torch.device(str(device))
            fdi_device = device

        use_amp = torch_device.type == "cuda"
        ckpt = torch.load(teacher_path, map_location="cpu", weights_only=True)
        backbone = ckpt.get("backbone", "efficientnet_b2")
        teacher_fdi_cond = bool(ckpt.get("fdi_conditioned", False))
        teacher_model = build_tooth_crop_model(
            backbone=backbone,
            num_classes=len(DISEASE_CLASSES),
            pretrained=False,
            fdi_conditioned=teacher_fdi_cond,
        )
        teacher_model.load_state_dict(ckpt["state_dict"])
        teacher_model.to(torch_device).eval()

        fdi_model = YOLO(str(fdi_model_path), task="segment")
        eval_transform = tv_transforms.Compose([
            tv_transforms.Resize((eff_crop_size, eff_crop_size)),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        log.info(
            f"\n=== [Tier 2.5] Generating Tooth-Crop Pseudo-Labels (2x Flip TTA) ===\n"
            f"teacher={teacher_path} ({backbone}, fdi_cond={teacher_fdi_cond}) | extra_xrays={len(extra_images)} | "
            f"crop_size={eff_crop_size} | pos_thresholds={eff_pos_thresholds} | "
            f"neg_max_prob={neg_max_prob} | max_pseudo_sound={max_pseudo_sound}"
        )

        accepted_abnormal = 0
        accepted_sound = 0
        skipped_crops = 0
        total_crops = 0
        cls_counts = Counter()

        # Step 4: Stream over extra X-rays, classify all detected teeth in batches with 2x Flip TTA,
        # and persist only high-confidence pseudo-labeled crops into train/.
        for subset_tag, img_path in tqdm(extra_images, desc="[tier2.5] Pseudo-labeling teeth"):
            res = fdi_model.predict(
                source=str(img_path),
                imgsz=fdi_imgsz,
                conf=fdi_conf,
                iou=0.45,
                device=fdi_device,
                verbose=False,
            )[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue

            xyxys = res.boxes.xyxy.cpu().tolist()
            clss = res.boxes.cls.cpu().tolist()

            crops_pil: list[Image.Image] = []
            tensors: list[torch.Tensor] = []
            fdi_indices: list[int] = []
            fdi_pos_tensors: list[torch.Tensor] = []

            with Image.open(img_path) as full_im:
                _, img_h = full_im.size
                for xyxy, cls_val in zip(xyxys, clss):
                    fdi_i = int(cls_val)
                    box = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
                    if eff_directional:
                        upper_flag = is_upper_fdi_idx(fdi_i)
                        if upper_flag is None:
                            upper_flag = (0.5 * (box[1] + box[3])) < (img_h * 0.5)
                    else:
                        upper_flag = None
                    crop_im = extract_square_clahe_tooth_crop(
                        full_im, box, target_size=eff_crop_size, is_upper=upper_flag
                    )
                    crops_pil.append(crop_im)
                    tensors.append(eval_transform(crop_im))
                    fdi_indices.append(fdi_i)
                    fdi_pos_tensors.append(torch.tensor(encode_fdi_position_features(fdi_i), dtype=torch.float32))

            if not tensors:
                continue

            total_crops += len(tensors)
            probs_all: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(tensors), max(1, batch_size)):
                    end = start + max(1, batch_size)
                    xb = torch.stack(tensors[start:end]).to(torch_device, non_blocking=use_amp)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        if teacher_fdi_cond:
                            fb = torch.stack(fdi_pos_tensors[start:end]).to(torch_device, non_blocking=use_amp)
                            p_orig = torch.sigmoid(teacher_model(xb, fb))
                            p_flip = torch.sigmoid(teacher_model(torch.flip(xb, dims=[3]), fb))
                        else:
                            p_orig = torch.sigmoid(teacher_model(xb))
                            p_flip = torch.sigmoid(teacher_model(torch.flip(xb, dims=[3])))
                        p_avg = 0.5 * (p_orig + p_flip)
                    probs_all.append(p_avg.float().cpu().numpy())

            probs_np = np.concatenate(probs_all, axis=0)
            stem = img_path.stem

            for idx, (crop_im, fdi_i, prob_vec) in enumerate(zip(crops_pil, fdi_indices, probs_np)):
                category, labels = classify_pseudo_crop_candidate(
                    prob_vec.tolist(),
                    pos_thresholds=eff_pos_thresholds,
                    ambiguous_low=ambiguous_low,
                    neg_max_prob=neg_max_prob,
                )
                if category == "skip" or labels is None:
                    skipped_crops += 1
                    continue
                if category == "sound" and accepted_sound >= max_pseudo_sound:
                    skipped_crops += 1
                    continue

                rel_file = f"train/{PSEUDO_CROP_PREFIX}{subset_tag}_{stem}_{idx}.png"
                crop_im.save(crop_dir / rel_file)
                manifest["train"].append({
                    "file": rel_file,
                    "image_id": -1,
                    "fdi_idx": fdi_i,
                    "is_abnormal": category == "abnormal",
                    "is_pseudo": True,
                    "labels": labels,
                })

                if category == "abnormal":
                    accepted_abnormal += 1
                    for c, flag in enumerate(labels):
                        if flag:
                            cls_counts[c] += 1
                else:
                    accepted_sound += 1

        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        cls_summary = " | ".join(
            f"{DISEASE_CLASSES[c]}=+{cls_counts[c]}" for c in range(len(DISEASE_CLASSES))
        )
        summary = {
            "scanned_images": len(extra_images),
            "scanned_crops": total_crops,
            "accepted_abnormal": accepted_abnormal,
            "accepted_sound": accepted_sound,
            "skipped_crops": skipped_crops,
            "added_per_class": {DISEASE_CLASSES[c]: int(cls_counts[c]) for c in range(len(DISEASE_CLASSES))},
            "total_train_crops": len(manifest["train"]),
        }
        log.info(
            f"[tier2.5] Pseudo-labeling complete: scanned={len(extra_images)} X-rays ({total_crops} teeth) | "
            f"accepted abnormal=+{accepted_abnormal} ({cls_summary}) | sound=+{accepted_sound} | "
            f"total train crops={len(manifest['train'])} (val untouched={len(manifest['val'])})"
        )
        return summary

    def export_disease_crop_onnx(
        self,
        model: nn.Module,
        crop_size: int = TOOTH_CROP_SIZE,
    ) -> Path:
        """
        Exports a trained tooth-crop pathology classifier to a static-shape opset-12 ONNX model at
        `self.exports_dir / disease_crop_cls.onnx`.

        Export contract:
            - When `model` is an `FdiConditionedToothCropModel` (Tier 3):
                - Inputs:  `images [1, 3, crop_size, crop_size]`, `fdi_pos [1, 9]`
                - Outputs: `probs [1, 4]` (post-sigmoid), `cams [1, 4, H_f, W_f]` (exact Grad-CAM maps)
            - When `model` is a legacy unconditioned classifier (Tier 2 / 2.5):
                - Input:   `images [1, 3, crop_size, crop_size]`
                - Output:  `probs [1, 4]` (post-sigmoid)

        Args:
            model: Trained PyTorch classifier returning raw logits `(B, 4)`.
            crop_size: Square crop dimension in pixels (default `224`; `260` for Tier 2.5/3).

        Returns:
            Path: Destination path of the exported `.onnx` model.
        """
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        dest_path = self.exports_dir / DISEASE_CROP_ONNX_NAME

        is_conditioned = isinstance(model, FdiConditionedToothCropModel)
        dummy_img = torch.zeros(1, 3, crop_size, crop_size, dtype=torch.float32)

        if is_conditioned:
            wrapper: nn.Module = _ConditionedCamExportWrapper(model).cpu().eval()
            dummy_fdi = torch.zeros(1, FDI_POS_DIM, dtype=torch.float32)
            dummy_inputs: Any = (dummy_img, dummy_fdi)
            export_kwargs: dict[str, Any] = {
                "opset_version": 12,
                "input_names": ["images", "fdi_pos"],
                "output_names": ["probs", "cams"],
                "do_constant_folding": True,
            }
        else:
            wrapper = _SigmoidExportWrapper(model).cpu().eval()
            dummy_inputs = dummy_img
            export_kwargs = {
                "opset_version": 12,
                "input_names": ["images"],
                "output_names": ["probs"],
                "do_constant_folding": True,
            }

        # Prefer legacy TorchScript ONNX exporter on PyTorch 2.x for clean opset-12 web compatibility.
        try:
            torch.onnx.export(wrapper, dummy_inputs, str(dest_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, dummy_inputs, str(dest_path), **export_kwargs)

        # Simplify the ONNX graph when onnxslim is installed (already bundled with Ultralytics).
        try:
            import onnxslim
            slim_model = onnxslim.slim(str(dest_path))
            if slim_model is not None:
                import onnx
                onnx.save(slim_model, str(dest_path))
        except Exception:
            pass

        size_mb = dest_path.stat().st_size / (1024 ** 2)
        mode_tag = "FDI-conditioned + Grad-CAM" if is_conditioned else "unconditioned"
        log.info(f"[tier2] Exported {mode_tag} tooth-crop ONNX -> {dest_path} ({size_mb:.1f} MB)")
        return dest_path

    def train_disease_crop_classifier(
        self,
        backbone: str = "efficientnet_b2",
        crop_size: int = TOOTH_CROP_SIZE,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        patience: int = 8,
        loss_type: str = "asl",
        val_flip_tta: bool = True,
        fdi_conditioned: bool = True,
        fdi_dropout_prob: float = 0.10,
        init_checkpoint: Path | str | None = None,
        run_name: str = "dentex_disease_crop_cls",
        device: Any = None,
        workers: int = 4,
        do_export: bool = True,
        save_report: bool = True,
    ) -> dict[str, Any] | None:
        """
        Trains the Tier 2 / 2.5 / 3 multi-label native-resolution tooth-crop pathology classifier
        with optional FDI tooth-position conditioning (`fdi_conditioned=True`), exact Grad-CAM ONNX
        export, imbalance-aware sampling (`WeightedRandomSampler`), Asymmetric Loss (`loss_type="asl"`),
        and 2x Flip TTA validation.
        """
        crop_dir = self.datasets_root / "dentex_disease_crops"
        manifest_path = crop_dir / "manifest.json"
        if not manifest_path.exists():
            log.error(f"[tier2] Missing {manifest_path}. Run prepare_disease_crop_dataset() first!")
            return None

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_records = manifest["train"]
        val_records = manifest["val"]
        if not train_records or not val_records:
            log.error("[tier2] Tooth-crop manifest has empty train or val split.")
            return None

        # Step 1: Select compute device (single CUDA GPU 0 cleanly; batch=32 on 260x260 flies on T4).
        if device is None:
            device, workers = self.detect_device()
        if isinstance(device, list):
            torch_device = torch.device(f"cuda:{device[0]}" if device else "cpu")
        elif isinstance(device, int):
            torch_device = torch.device(f"cuda:{device}")
        else:
            torch_device = torch.device(str(device))

        use_amp = torch_device.type == "cuda"
        num_workers = workers if torch_device.type != "cpu" else 0

        # Step 2: Build datasets, imbalance-aware WeightedRandomSampler, and loss function.
        train_ds = ToothCropDataset(
            crop_dir,
            train_records,
            crop_size=crop_size,
            is_train=True,
            return_fdi_pos=fdi_conditioned,
            fdi_dropout_prob=fdi_dropout_prob,
        )
        val_ds = ToothCropDataset(
            crop_dir,
            val_records,
            crop_size=crop_size,
            is_train=False,
            return_fdi_pos=fdi_conditioned,
            fdi_dropout_prob=0.0,
        )

        max_pw = 4.0 if loss_type == "asl" else 12.0
        pos_weights, sample_weights = compute_multilabel_class_weights(
            [r["labels"] for r in train_records], max_pos_weight=max_pw
        )
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_records),
            replacement=True,
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=use_amp,
            drop_last=len(train_records) >= batch_size,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_amp,
        )

        pretrained_init = init_checkpoint is None
        model = build_tooth_crop_model(
            backbone=backbone,
            num_classes=len(DISEASE_CLASSES),
            pretrained=pretrained_init,
            fdi_conditioned=fdi_conditioned,
        )
        if init_checkpoint is not None and Path(init_checkpoint).exists():
            ckpt_in = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt_in["state_dict"])
            log.info(f"[tier2] Initialized student model from teacher checkpoint: {init_checkpoint}")
        model.to(torch_device)

        pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32, device=torch_device)
        if loss_type == "asl":
            criterion: nn.Module = AsymmetricLossMultiLabel(
                gamma_neg=4.0,
                gamma_pos=1.0,
                clip=0.05,
                pos_weight=pos_weight_tensor,
            ).to(torch_device)
        else:
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        run_dir = self.runs_dir / run_name / "weights"
        run_dir.mkdir(parents=True, exist_ok=True)
        best_pt_path = run_dir / "best.pt"

        crop_padding_meta = {
            "mode": manifest.get("pad_mode", "symmetric"),
            "pad_x": float(manifest.get("pad_x", TOOTH_CROP_PAD_X)),
            "pad_y": float(manifest.get("pad_y", TOOTH_CROP_PAD_Y)),
            "pad_apical": float(manifest.get("pad_apical", TOOTH_CROP_PAD_APICAL)),
            "pad_occlusal": float(manifest.get("pad_occlusal", TOOTH_CROP_PAD_OCCLUSAL)),
        }

        log.info(
            f"\n=== [Tier 2/3] Training Tooth-Crop Pathology Classifier ({run_name}) ===\n"
            f"backbone={backbone} | crop_size={crop_size} | fdi_cond={fdi_conditioned} | "
            f"loss={loss_type} | val_tta={val_flip_tta} | pad_mode={crop_padding_meta['mode']} | "
            f"epochs={epochs} | batch={batch_size} | lr={lr} | device={torch_device} | pos_weights={pos_weights}"
        )

        best_val_ap = -1.0
        epochs_no_improve = 0
        best_report: dict[str, Any] | None = None

        reporter = TrainingTelemetryReporter(
            model_name="disease_crop_cls",
            total_epochs=int(epochs),
            val_metric_name="mAP50",
            run_id=f"{detect_compute_provider()}-{run_name}",
        )
        reporter.send("running", stage="train", epoch=0, message=f"Starting {run_name}", record_metric=False)

        # Step 3: Training & validation loop selecting checkpoint strictly by macro validation AP.
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            seen_batches = 0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                if fdi_conditioned:
                    xb, fb, yb = batch
                    xb = xb.to(torch_device, non_blocking=use_amp)
                    fb = fb.to(torch_device, non_blocking=use_amp)
                    yb = yb.to(torch_device, non_blocking=use_amp)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xb, fb)
                        loss = criterion(logits, yb)
                else:
                    xb, yb = batch
                    xb = xb.to(torch_device, non_blocking=use_amp)
                    yb = yb.to(torch_device, non_blocking=use_amp)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(xb)
                        loss = criterion(logits, yb)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                running_loss += float(loss.item())
                seen_batches += 1

            scheduler.step()
            avg_loss = running_loss / max(1, seen_batches)

            # Evaluate on full untouched patient-stratified validation set (with optional 2x Flip TTA).
            model.eval()
            all_true: list[np.ndarray] = []
            all_probs: list[np.ndarray] = []
            with torch.no_grad():
                for batch in val_loader:
                    if fdi_conditioned:
                        xb, fb, yb = batch
                        xb = xb.to(torch_device, non_blocking=use_amp)
                        fb = fb.to(torch_device, non_blocking=use_amp)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            probs = torch.sigmoid(model(xb, fb))
                            if val_flip_tta:
                                # FDI position features [is_upper, rank_1..8] are 100% flip-invariant!
                                probs_flip = torch.sigmoid(model(torch.flip(xb, dims=[3]), fb))
                                probs = 0.5 * (probs + probs_flip)
                    else:
                        xb, yb = batch
                        xb = xb.to(torch_device, non_blocking=use_amp)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            probs = torch.sigmoid(model(xb))
                            if val_flip_tta:
                                probs_flip = torch.sigmoid(model(torch.flip(xb, dims=[3])))
                                probs = 0.5 * (probs + probs_flip)
                    all_true.append(yb.numpy().astype(np.int32))
                    all_probs.append(probs.float().cpu().numpy())

            y_true_val = np.concatenate(all_true, axis=0)
            y_probs_val = np.concatenate(all_probs, axis=0)
            report = compute_multilabel_eval_metrics(y_true_val, y_probs_val, DISEASE_CLASSES)
            val_map = float(report["box"]["mAP50"])

            per_cls_log = " | ".join(
                f"{k}={v:.3f}" for k, v in report["per_class_box_ap50"].items()
            )
            log.info(
                f"[tier2] Epoch {epoch:02d}/{epochs} | loss={avg_loss:.4f} | "
                f"val mAP={val_map:.4f} ({per_cls_log})"
            )

            lr_now = float(optimizer.param_groups[0]["lr"]) if optimizer.param_groups else None
            reporter.send(
                "running",
                stage="train",
                epoch=epoch,
                loss=avg_loss,
                val_metric=val_map,
                learning_rate=lr_now,
            )

            if val_map > best_val_ap:
                best_val_ap = val_map
                epochs_no_improve = 0
                best_report = report
                best_report["backbone"] = backbone
                best_report["imgsz"] = crop_size
                best_report["loss_type"] = loss_type
                best_report["val_flip_tta"] = val_flip_tta
                best_report["fdi_conditioned"] = fdi_conditioned
                best_report["has_gradcam"] = fdi_conditioned
                best_report["crop_padding"] = crop_padding_meta
                best_report["weights"] = str(best_pt_path)
                torch.save(
                    {
                        "backbone": backbone,
                        "crop_size": crop_size,
                        "fdi_conditioned": fdi_conditioned,
                        "crop_padding": crop_padding_meta,
                        "state_dict": model.state_dict(),
                    },
                    best_pt_path,
                )
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    log.info(f"[tier2] Early stopping triggered after {patience} epochs without mAP improvement.")
                    break

        if best_report is None:
            reporter.send("failed", stage="error", message="No valid checkpoint produced", record_metric=False)
            return None

        reporter.send(
            "completed",
            stage="done",
            val_metric=best_val_ap,
            message=f"Best val mAP={best_val_ap:.4f}",
            record_metric=False,
        )

        # Step 4: Save disease_crop_eval_report.json and export best checkpoint to static ONNX.
        if save_report:
            self.exports_dir.mkdir(parents=True, exist_ok=True)
            report_path = self.exports_dir / DISEASE_CROP_REPORT_NAME
            report_path.write_text(json.dumps(best_report, indent=2), encoding="utf-8")
            log.info(f"[tier2] Best val mAP={best_val_ap:.4f} | Saved report -> {report_path}")

        opt = best_report["optimal_conf_thresholds"]
        for cname in DISEASE_CLASSES:
            ap = best_report["per_class_box_ap50"].get(cname, 0.0)
            info = opt.get(cname, {})
            log.info(
                f"  - {cname:<18s} | AP={ap:.4f} | "
                f"Best F1={info.get('best_f1', 0.0):.4f} @ conf={info.get('best_conf', 0.25):.3f}"
            )

        if do_export and best_pt_path.exists():
            ckpt = torch.load(best_pt_path, map_location="cpu", weights_only=True)
            best_model = build_tooth_crop_model(
                backbone=backbone,
                num_classes=len(DISEASE_CLASSES),
                pretrained=False,
                fdi_conditioned=bool(ckpt.get("fdi_conditioned", fdi_conditioned)),
            )
            best_model.load_state_dict(ckpt["state_dict"])
            self.export_disease_crop_onnx(best_model, crop_size=crop_size)

        return best_report

    def run_tier2_pipeline(
        self,
        backbone: str = "efficientnet_b2",
        crop_size: int = TOOTH_CROP_SIZE,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 3e-4,
        fdi_weights: Path | str | None = None,
        fdi_imgsz: int = 640,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        End-to-end Tier 2 orchestrator (single-stage tooth-crop classifier with symmetric padding).
        """
        device, workers = self.detect_device()
        manifest_path = self.prepare_disease_crop_dataset(
            fdi_weights=fdi_weights,
            val_ratio=val_ratio,
            seed=seed,
            crop_size=crop_size,
            fdi_imgsz=fdi_imgsz,
            directional_apical_pad=False,
            device=device,
        )
        if manifest_path is None:
            return {"manifest_path": None, "eval_report": None}

        report = self.train_disease_crop_classifier(
            backbone=backbone,
            crop_size=crop_size,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            loss_type="bce",
            val_flip_tta=True,
            fdi_conditioned=False,
            device=device,
            workers=workers,
            do_export=True,
        )
        return {"manifest_path": str(manifest_path), "eval_report": report}

    def run_tier25_pipeline(
        self,
        backbone: str = "efficientnet_b2",
        crop_size: int = TOOTH_CROP_TIER25_SIZE,
        teacher_epochs: int = 25,
        student_epochs: int = 25,
        batch_size: int = 32,
        teacher_lr: float = 3e-4,
        student_lr: float = 1.5e-4,
        use_pseudo_labels: bool = False,
        pos_thresholds: list[float] | None = None,
        neg_max_prob: float = 0.06,
        max_pseudo_sound: int = 6000,
        max_pseudo_images: int | None = None,
        fdi_weights: Path | str | None = None,
        fdi_imgsz: int = 640,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> dict[str, Any]:
        """
        End-to-end Tier 2.5 orchestrator targeting rare `Periapical Lesion` and `Deep Caries`:
            1. Extracts native-resolution `260x260` CLAHE tooth crops with **anatomically directional
               apical padding** (`+50%` root-apex side, `+15%` occlusal side, `+25%` interproximal).
            2. Trains a pure-GT classifier with **Asymmetric Loss (ASL)** + 2x Flip TTA validation.
            3. (Optional, default False) When `use_pseudo_labels=True`, harvests high-confidence
               tooth crops across DENTEX's ~2,898 unseen `training_data` panoramic X-rays, fine-tunes
               a Student model, and automatically exports **whichever of Teacher vs. Student achieved
               the higher untouched validation mAP** so a weaker Student can never overwrite a
               stronger Teacher.

        Args:
            backbone: Torchvision architecture (default `"efficientnet_b2"`).
            crop_size: Square crop dimension in pixels (default `260` native EfficientNet-B2).
            teacher_epochs: Epochs for the pure-GT Tier 2.5 model (default `25`).
            student_epochs: Epochs for optional Student fine-tuning when `use_pseudo_labels=True`.
            batch_size: Mini-batch size (default `32`).
            teacher_lr: Initial AdamW LR for pure-GT training (default `3e-4`).
            student_lr: Initial AdamW LR for Student fine-tuning (default `1.5e-4`).
            use_pseudo_labels: Opt-in semi-supervised crop pseudo-labeling (default `False` because
                clean GT + directional apical padding + ASL typically outperforms noisy pseudo-labels).
            pos_thresholds: Per-class positive acceptance cutoffs (default `[0.85, 0.85, 0.80, 0.85]`).
            neg_max_prob: Max probability across all 4 classes required to accept a pseudo sound tooth.
            max_pseudo_sound: Cap on pseudo-labeled sound crops (default `6000`).
            max_pseudo_images: Optional cap on extra radiographs scanned (`None` = all ~2,898).
            fdi_weights: Path to FDI `best.pt` or `teeth_fdi_seg.onnx` (auto-resolved if `None`).
            fdi_imgsz: FDI model input resolution (default `640`).
            val_ratio: Radiograph-level stratified validation fraction (default `0.2`).
            seed: Random seed (default `42`).

        Returns:
            dict[str, Any]: Summary containing `manifest_path`, `teacher_report`, `pseudo_summary`,
            `student_report`, `selected_stage`, and `selected_report`.
        """
        device, workers = self.detect_device()
        summary: dict[str, Any] = {
            "manifest_path": None,
            "teacher_report": None,
            "pseudo_summary": None,
            "student_report": None,
            "selected_stage": "none",
            "selected_report": None,
        }

        # Stage 1: Build directionally padded 260x260 CLAHE tooth-crop dataset (80/20 radiograph split).
        manifest_path = self.prepare_disease_crop_dataset(
            fdi_weights=fdi_weights,
            val_ratio=val_ratio,
            seed=seed,
            crop_size=crop_size,
            fdi_imgsz=fdi_imgsz,
            directional_apical_pad=True,
            device=device,
        )
        if manifest_path is None:
            return summary
        summary["manifest_path"] = str(manifest_path)

        if use_pseudo_labels:
            # Stage 2a: Train Tier 2.5 Teacher with Asymmetric Loss + 2x Flip TTA validation.
            log.info("\n=== [Tier 2.5] Stage 2a: Training Tooth-Crop Teacher (Directional + ASL) ===")
            teacher_report = self.train_disease_crop_classifier(
                backbone=backbone,
                crop_size=crop_size,
                epochs=teacher_epochs,
                batch_size=batch_size,
                lr=teacher_lr,
                loss_type="asl",
                val_flip_tta=True,
                run_name="dentex_disease_crop_teacher",
                device=device,
                workers=workers,
                do_export=False,
                save_report=False,
            )
            summary["teacher_report"] = teacher_report
            if teacher_report is None:
                return summary

            teacher_ckpt = teacher_report["weights"]

            # Stage 2b: Harvest high-confidence tooth crops across 2,898 unseen training_data X-rays.
            log.info("\n=== [Tier 2.5] Stage 2b: Pseudo-Labeling ~2,898 Extra Training X-Rays ===")
            summary["pseudo_summary"] = self.generate_disease_crop_pseudo_labels(
                teacher_ckpt=teacher_ckpt,
                fdi_weights=fdi_weights,
                crop_size=crop_size,
                directional_apical_pad=True,
                pos_thresholds=pos_thresholds,
                neg_max_prob=neg_max_prob,
                max_pseudo_sound=max_pseudo_sound,
                max_images=max_pseudo_images,
                fdi_imgsz=fdi_imgsz,
                device=device,
            )

            # Stage 2c: Fine-tune Student on GT + high-confidence pseudo-labels without overwriting exports yet.
            log.info("\n=== [Tier 2.5] Stage 2c: Fine-Tuning Tooth-Crop Student (GT + Pseudo-Labels) ===")
            student_report = self.train_disease_crop_classifier(
                backbone=backbone,
                crop_size=crop_size,
                epochs=student_epochs,
                batch_size=batch_size,
                lr=student_lr,
                loss_type="asl",
                val_flip_tta=True,
                init_checkpoint=teacher_ckpt,
                run_name="dentex_disease_crop_cls",
                device=device,
                workers=workers,
                do_export=False,
                save_report=False,
            )
            summary["student_report"] = student_report

            # Stage 2d: Safeguard — export strictly whichever model scored higher on untouched validation.
            winner_stage, winner_report = select_best_crop_report(teacher_report, student_report)
            summary["selected_stage"] = winner_stage
            summary["selected_report"] = winner_report

            if winner_report is not None:
                t_map = float(teacher_report.get("box", {}).get("mAP50", 0.0))
                s_map = float(student_report.get("box", {}).get("mAP50", 0.0)) if student_report else 0.0
                log.info(
                    f"[tier2.5] Auto-selection: Teacher mAP={t_map:.4f} vs Student mAP={s_map:.4f} "
                    f"-> exporting winning '{winner_stage}' checkpoint!"
                )
                self.exports_dir.mkdir(parents=True, exist_ok=True)
                report_path = self.exports_dir / DISEASE_CROP_REPORT_NAME
                report_path.write_text(json.dumps(winner_report, indent=2), encoding="utf-8")

                winner_pt = Path(winner_report["weights"])
                if winner_pt.exists():
                    ckpt = torch.load(winner_pt, map_location="cpu", weights_only=True)
                    best_model = build_tooth_crop_model(
                        backbone=ckpt.get("backbone", backbone),
                        num_classes=len(DISEASE_CLASSES),
                        pretrained=False,
                        fdi_conditioned=bool(ckpt.get("fdi_conditioned", True)),
                    )
                    best_model.load_state_dict(ckpt["state_dict"])
                    self.export_disease_crop_onnx(best_model, crop_size=int(ckpt.get("crop_size", crop_size)))
        else:
            report = self.train_disease_crop_classifier(
                backbone=backbone,
                crop_size=crop_size,
                epochs=teacher_epochs,
                batch_size=batch_size,
                lr=teacher_lr,
                loss_type="asl",
                val_flip_tta=True,
                fdi_conditioned=True,
                run_name="dentex_disease_crop_cls",
                device=device,
                workers=workers,
                do_export=True,
                save_report=True,
            )
            summary["teacher_report"] = report
            summary["selected_stage"] = "teacher" if report is not None else "none"
            summary["selected_report"] = report

        return summary

    # -----------------------------------------------------------------------
    # End-of-Run Export Verification & Automated WinUI GitHub Release Trigger
    # -----------------------------------------------------------------------
    def finalize_and_trigger_release(
        self,
        require_crop_model: bool = False,
        check_onnx_graph: bool = True,
        trigger_github_release: bool = True,
        expected_min_kaggle_version: int | None = None,
        wait_for_kaggle_minutes: int = 10,
        initial_delay_seconds: int | None = None,
        github_token: str | None = None,
        repo: str = DEFAULT_UI_GITHUB_REPO,
        workflow_file: str = DEFAULT_WINUI_RELEASE_WORKFLOW,
        ref: str = "master",
        kaggle_username: str = DEFAULT_KAGGLE_USERNAME,
        kaggle_kernel_slug: str = DEFAULT_KAGGLE_KERNEL_SLUG,
    ) -> dict[str, Any]:
        """
        Finalizes a training run by verifying every exported ONNX model and evaluation report in
        `self.exports_dir` and optionally dispatching the companion WinUI GitHub Actions release
        workflow so a new installer is built automatically whenever the AI model changes.

        Important note on Kaggle saving:
            Kaggle does not expose a Python API inside a notebook cell to click the browser's
            "Quick Save" button on itself. To prevent GitHub Actions from downloading stale
            models before Kaggle finishes committing `/kaggle/working/exports/`:
            - **Recommended (`Save Version -> Save & Run All`)**: Kaggle commits outputs
              automatically as soon as this final cell completes.
            - **Interactive session**: Click **Save Version -> Quick Save** immediately after
              this cell finishes.
            In both cases, when `KAGGLE_JSON` (or `KAGGLE_API_TOKEN`) is available, this method
            reads the currently published Kaggle kernel version `N` and tells GitHub Actions to
            poll until version `N + 1` is published (up to `wait_for_kaggle_minutes`). If Kaggle
            credentials are not set inside the notebook, it falls back to a 90-second grace delay.

        Args:
            require_crop_model: Require `disease_crop_cls.onnx` in addition to `teeth_fdi_seg.onnx`
                and `disease_seg.onnx`.
            check_onnx_graph: Run `onnx.checker.check_model` on every present `.onnx` file.
            trigger_github_release: When `True` and verification passes, trigger GitHub Actions.
            expected_min_kaggle_version: Optional explicit minimum Kaggle version for CI to wait
                for. When `None`, auto-detected as `current_published_version + 1` if possible.
            wait_for_kaggle_minutes: Maximum minutes CI will wait for the new Kaggle version.
            initial_delay_seconds: Optional explicit grace delay before CI pulls Kaggle outputs.
                Defaults to `0` when version polling is active, or `90` when falling back to delay.
            github_token: Optional GitHub PAT override (auto-resolved from `GITHUB_TOKEN` otherwise).
            repo: Companion UI GitHub repository (`owner/repo`).
            workflow_file: GitHub Actions workflow filename (`release-winui.yml`).
            ref: Target Git branch in `repo` (default: `master`).
            kaggle_username: Kaggle username for auto-detecting the published notebook version.
            kaggle_kernel_slug: Kaggle notebook slug for auto-detecting the published version.

        Returns:
            Dictionary combining `verification` (output of `verify_exported_artifacts`) and
            `release` (output of `trigger_winui_release_workflow`, or `None` if skipped/aborted).
        """
        # Step 1: Validate every exported ONNX artifact and evaluation JSON report.
        verification = verify_exported_artifacts(
            self.exports_dir,
            require_crop_model=require_crop_model,
            check_onnx_graph=check_onnx_graph,
        )
        result: dict[str, Any] = {
            "ok": verification["ok"],
            "verification": verification,
            "release": None,
        }

        if not verification["ok"]:
            log.error(
                "[release] Aborting GitHub Actions release dispatch because export verification failed."
            )
            return result

        if not trigger_github_release:
            log.info("[release] Export verification passed; GitHub Actions dispatch disabled by caller.")
            return result

        # Step 2: Determine race-free Kaggle synchronization settings for GitHub Actions.
        running_on_kaggle = Path("/kaggle/working").exists()
        target_version = 0
        delay_seconds = 0

        if expected_min_kaggle_version is not None:
            target_version = max(0, int(expected_min_kaggle_version))
            delay_seconds = max(0, int(initial_delay_seconds)) if initial_delay_seconds is not None else 0
        else:
            published_ver = get_published_kaggle_kernel_version(
                username=kaggle_username,
                kernel_slug=kaggle_kernel_slug,
            )
            if published_ver is not None:
                # Wait for the freshly saved version (published + 1) when running on Kaggle.
                target_version = published_ver + 1 if running_on_kaggle else published_ver
                delay_seconds = max(0, int(initial_delay_seconds)) if initial_delay_seconds is not None else 0
                log.info(
                    f"[release] Current published Kaggle version is v{published_ver}; "
                    f"CI will wait for v{target_version} (up to {wait_for_kaggle_minutes} min)."
                )
            else:
                target_version = 0
                # On Kaggle without KAGGLE_JSON secret, give Kaggle ~90s to commit outputs after cell exit.
                default_delay = 90 if running_on_kaggle else 0
                delay_seconds = (
                    max(0, int(initial_delay_seconds))
                    if initial_delay_seconds is not None
                    else default_delay
                )
                if running_on_kaggle:
                    log.info(
                        f"[release] KAGGLE_JSON not set in Kaggle Secrets; CI will wait {delay_seconds}s "
                        "before downloading exports (add KAGGLE_JSON secret for exact vN+1 polling)."
                    )

        # Step 3: Trigger the WinUI GitHub Actions release workflow.
        release_result = trigger_winui_release_workflow(
            github_token=github_token,
            repo=repo,
            workflow_file=workflow_file,
            ref=ref,
            expected_min_kaggle_version=target_version,
            wait_for_kaggle_minutes=wait_for_kaggle_minutes if target_version > 0 else 0,
            initial_delay_seconds=delay_seconds,
        )
        result["release"] = release_result
        result["ok"] = bool(verification["ok"] and release_result["dispatched"])

        # Step 4: Print clear next-step instructions for Kaggle users.
        if release_result["dispatched"] and running_on_kaggle:
            log.info(
                "[release] Kaggle note: If you ran via 'Save Version -> Save & Run All', Kaggle "
                "will commit /kaggle/working/exports automatically when this cell exits. "
                "If you are in an interactive editor session, click 'Save Version -> Quick Save' "
                "now so GitHub Actions downloads your newly trained models."
            )

        return result

    # -----------------------------------------------------------------------
    # Interactive CLI Menu (for Local Execution)
    # -----------------------------------------------------------------------
    def run_cli(self):
        """
        Runs an interactive terminal menu allowing developers to download DENTEX, convert datasets,
        train models, generate FDI pseudo-labels, evaluate per-class thresholds, run the full
        Tier 1 pipeline, export ONNX checkpoints, or verify exports & trigger a WinUI release.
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
        print("9. Tier 2 Tooth-Crop Pathology Classifier + CLAHE (224px, symmetric)")
        print("10. Tier 2.5 Tooth-Crop Classifier (260px + Directional Apical Pad + ASL + Pseudo-Labels)")
        print("11. Verify Exports & Trigger WinUI GitHub Release (workflow_dispatch)")
        action = input("Select action [1-11, default=4]: ").strip() or "4"

        if action == "1":
            self.download_data()
            return

        if action == "11":
            req_crop = input("Require Tier 2/2.5 disease_crop_cls.onnx? [y/N]: ").strip().lower() == "y"
            do_trigger = input("Trigger WinUI GitHub Actions release after verification? [Y/n]: ").strip().lower() != "n"
            self.finalize_and_trigger_release(
                require_crop_model=req_crop,
                trigger_github_release=do_trigger,
            )
            return

        if action == "9":
            backbone = input("Backbone (efficientnet_b2 / efficientnet_b0 / convnext_tiny) [default=efficientnet_b2]: ").strip() or "efficientnet_b2"
            epochs = self._prompt_int("Epochs [default=30]: ", default=30, min_value=1)
            self.run_tier2_pipeline(backbone=backbone, epochs=epochs)
            return

        if action == "10":
            backbone = input("Backbone (efficientnet_b2 / efficientnet_b0 / convnext_tiny) [default=efficientnet_b2]: ").strip() or "efficientnet_b2"
            use_pl = input("Enable experimental tooth-crop pseudo-labeling (~2,898 X-rays)? [y/N]: ").strip().lower() == "y"
            self.run_tier25_pipeline(backbone=backbone, use_pseudo_labels=use_pl)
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
