# Contributing to DentalAI.train (AI Training & ONNX Export Pipeline)

Thank you for your interest in contributing to **DentalAI.train**! Contributions to dataset preprocessing, model accuracy, evaluation metrics, ONNX export compatibility, Kaggle workflow automation, and unit tests are warmly welcome.

> [!IMPORTANT]
> **Clinical, Privacy & Licensing Notice:**
> - DentalAI models are strictly for **informational and research purposes** and are **not** certified medical devices.
> - **Never commit** API keys or tokens (`HF_TOKEN`, `GITHUB_TOKEN`, `kaggle.json`, `HFtoken.txt`), raw datasets (`data_raw/`, `datasets/`), or identifiable patient radiographs.
> - Models trained on the **[DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX)** dataset are subject to **CC BY-NC-SA 4.0** (**Non-Commercial**).

---

## Ways to Contribute

- **Report training, evaluation, or ONNX export bugs** using our [Issue Templates](../../issues/new/choose).
- **Propose model or data-augmentation experiments** (keeping ONNX Runtime Web WebGPU/WASM compatibility and Kaggle `GPU T4 x2` limits in mind).
- **Improve unit tests, documentation, or Kaggle/CI sync scripts.**

> Looking for the Blazor WebAssembly / WinUI 3 clinical application? Visit **[dentalAI.UI (`maddentist/com.maddentist.dentalAI.WebUI`)](https://github.com/maddentist/com.maddentist.dentalAI.WebUI)**.

---

## Development Setup

### Prerequisites
- **Python 3.10+** (3.11–3.13 recommended)
- *(Optional for local GPU training)* CUDA-capable GPU
- Core packages:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  pip install ultralytics torch torchvision opencv-python pillow numpy scikit-learn tqdm huggingface_hub onnx onnxsim onnxruntime
  ```

### Fork, Branch & Run Tests
1. **Fork** this repository and clone your fork locally.
2. Create a descriptive branch from `master`:
   ```powershell
   git checkout -b feat/short-description
   ```
3. Run the full Python unit test suite:
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Coding Standards & Pipeline Rules

### 1. Local + Kaggle Backwards Compatibility (Critical)
`dental_trainer.py` runs both **locally** (interactive CLI menu) and **programmatically inside Kaggle notebooks** (`GPU T4 x2`, pulled directly from `master`).
- Do **not** break existing `DentalDualTrainer` constructor signatures or `/tmp` Kaggle paths (`raw_dir="/tmp/data_raw"`, `datasets_root="/tmp/datasets"`, `exports_dir="/kaggle/working/exports"`).
- Respect Kaggle's ~20 GB `/kaggle/working` storage budget: keep raw downloads and YOLO datasets in `raw_dir` / `datasets_root` (`/tmp` on Kaggle) and write only final `.onnx` exports and `*_eval_report.json` reports to `exports_dir`.

### 2. Anatomical & Client Inference Contracts (Critical)
- **FDI horizontal flip rule:** Never enable standard Ultralytics `fliplr > 0` for `fdi` tooth training — blind horizontal flipping swaps left/right dental quadrants (`Q1 ↔ Q2`, `Q4 ↔ Q3`). Use the anatomically remapped offline mirroring helpers in `dental_trainer.py` instead.
- **Class ordering:** `FDI_CLASSES` (`11`–`48`) and `DISEASE_CLASSES` (`["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]`) must remain in exact 1:1 order with `DentalInferenceService.cs` in `dentalAI.UI`.
- **Static ONNX exports:** Export fixed-shape ONNX graphs (`dynamic=False`, `opset=12`, `simplify=True`) compatible with ONNX Runtime Web (WebGPU / WASM), and keep CLAHE / crop padding constants aligned with `yoloInterop.js`.
- **Zero leakage:** Semi-supervised pseudo-labeling must never read images from `validation_data` or `test_data`.

### 3. Comprehensive Code Documentation
- **Python:** Module/script headers, full docstrings (`Args` / `Returns`) on every class, method, helper, and unit test, plus step-by-step inline comments inside multi-step algorithms.
- **PowerShell:** Full comment-based help (`.SYNOPSIS`, `.DESCRIPTION`, `.PARAMETER`) and inline step comments.

### 4. Automated Unit Tests
- Add or update unit tests in `tests/test_dental_trainer.py` for every pure helper, preprocessing, evaluation, ONNX export, or release-trigger change.
- Ensure `python -m unittest discover -s tests -v` passes with zero failures.

### 5. Documentation & Legal Notices
- Update [`README.md`](README.md) whenever adding pipeline stages, CLI options, Kaggle Secrets, or export artifacts.
- Update [`NOTICE`](NOTICE) if adding any new third-party library, model architecture, or dataset reference.

---

## Submitting a Pull Request

1. Keep PRs focused on a single improvement or fix.
2. Target the **`master`** branch.
3. Fill out the Pull Request template completely (include validation metrics such as `mAP50`, precision/recall, or ONNX export size when modifying model training).
4. Verify no credentials, `.pt` checkpoints, or dataset images are staged.

---

## Contributor Recognition & Licensing

- **Contributor attribution:** Merged contributors appear in DentalAI's in-app **About → Contributors** dialog by their **GitHub username** (preserving real-name anonymity) with an AI contribution badge.
- **License:** By submitting a Pull Request, you agree that your code contributions are licensed under the **[Apache License, Version 2.0](LICENSE)** (preserving [NOTICE](NOTICE)). Note that Ultralytics YOLO11 is licensed under **AGPL-3.0** and DENTEX-derived weights are **CC BY-NC-SA 4.0 (Non-Commercial)**.
