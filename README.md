# DentalAI — Panoramic FDI & Pathology Training & ONNX Export Pipeline

> [!WARNING]
> **Clinical & Research Disclaimer:** DentalAI training scripts and exported ONNX models are intended strictly for **informational and research purposes**. Resulting models are **not certified medical devices** and **must not be used for medical or dental diagnosis where prohibited by law**. Additionally, weights trained on the DENTEX dataset (`CC BY-NC-SA 4.0`) are **non-commercial only**.

This repository contains the Python / PyTorch / Ultralytics training, evaluation, and static ONNX export pipeline for **DentalAI**, along with a PowerShell sync tool that pulls trained artifacts from Kaggle directly into the client application.

Companion UI & inference repository: **[dentalAI.UI (`maddentist/com.maddentist.dentalAI.WebUI`)](https://github.com/maddentist/com.maddentist.dentalAI.WebUI)**

---

## Pipeline Architecture

`dental_trainer.py` downloads and converts the Hugging Face **[DENTEX](https://huggingface.co/datasets/ibrahimhamamci/DENTEX)** panoramic radiograph dataset and produces fixed-shape ONNX models (`dynamic=False`, `opset=12`, `simplify=True`) ready for client-side **ONNX Runtime Web** (WebGPU / WASM) inference:

| Artifact | Task & Architecture | Highlights |
| :--- | :--- | :--- |
| **`teeth_fdi_seg.onnx`** | **FDI Tooth Segmentation** (32 permanent teeth: `11`–`18`, `21`–`28`, `31`–`38`, `41`–`48`) — Ultralytics YOLO11-seg | Keeps `fliplr=0.0` (blind flips break left/right quadrant numbering) and instead generates **anatomically valid mirrored training pairs** (`1x ↔ 2x`, `4x ↔ 3x`) exclusively in `train/`, iterative multi-label stratified splits, and optional **semi-supervised FDI pseudo-labeling** over DENTEX's ~2,969 extra panoramic X-rays with strict anatomical plausibility gating. |
| **`disease_crop_cls.onnx`** | **Two-Stage Tooth-Crop Pathology Classifier** (4 classes: `Impacted`, `Caries`, `Periapical Lesion`, `Deep Caries`) — PyTorch / TorchVision `EfficientNet-B2` | Inspired by the DENTEX 2023 1st-place two-stage architecture (`sjtu-seiee-426`). Crops each tooth at native full radiograph resolution (Tier 2 `224px` symmetric `+25%`/`+30%` padding or Tier 2.5 `260px` directional `+50%` apical / `+15%` occlusal padding), applies 8×8 **CLAHE** contrast normalization, trains with **FDI Tooth-Position Conditioning**, Asymmetric Loss (**ASL**) / damped `BCEWithLogitsLoss`, optional semi-supervised crop pseudo-labeling (with Teacher-vs-Student auto-selection), and exports **Grad-CAM** spatial feature maps for lesion localization. |
| **`disease_seg.onnx`** | **Panoramic Pathology Segmentation** (4 classes) — Ultralytics YOLO11-seg (`imgsz=1024`) | High-resolution panoramic segmentation with optional cross-task **`fdi → disease` backbone weight transfer** so pathology training starts from learned dental anatomy rather than generic COCO weights. |
| **`*_eval_report.json`** | **Evaluation Reports** (`fdi_eval_report.json`, `disease_eval_report.json`, `disease_crop_eval_report.json`) | Per-class AP50, precision, recall, and optimal F1 confidence thresholds consumed directly by DentalAI's in-app **Model Information** dialog and inference cutoffs. |

---

## Repository Contents

| File | Description |
| :--- | :--- |
| [`dental_trainer.py`](dental_trainer.py) | End-to-end DENTEX downloader, COCO-to-YOLO converter, stratified splitter, anatomical mirror & pseudo-label generator, multi-stage trainer (`fdi`, `disease`, `disease_crop`), evaluator, static ONNX exporter, and end-of-run export verifier + WinUI GitHub Actions release dispatcher (`finalize_and_trigger_release`). Works both interactively locally and programmatically on Kaggle. |
| [`sync-kaggle-models.ps1`](sync-kaggle-models.ps1) | Zero-dependency PowerShell script (called automatically `BeforeBuild` by `dentalAI.UI/Directory.Build.targets`) that downloads the latest `.onnx` models and evaluation JSON reports from Kaggle into `exports/` and `../dentalAI.UI/com.maddentist.dentalAI.WebUI/wwwroot/models/`. |
| [`train.bat`](train.bat) | Windows convenience launcher for running `dental_trainer.py` inside the local virtual environment. |
| [`tests/`](tests/) | Python `unittest` suite validating FDI mappings, anatomical mirroring, stratification, directional crop extraction, Grad-CAM ONNX Runtime parity, export verification, and GitHub Actions release dispatch. |

---

## Usage

### 1. Local Execution

```powershell
# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install core dependencies
pip install ultralytics torch torchvision opencv-python pillow numpy scikit-learn tqdm huggingface_hub onnx onnxsim

# Launch the interactive CLI menu
python dental_trainer.py
```

### 2. Kaggle Notebook (`GPU T4 x2`) & Automated WinUI Release Trigger

Because Kaggle's `/kaggle/working` directory has a ~20 GB quota, run raw downloads and intermediate YOLO datasets in `/tmp` while writing final `.onnx` exports and evaluation JSON reports to `/kaggle/working/exports/`:

1. Configure Kaggle Secrets (**Add-ons → Secrets** — make sure each secret's checkbox is **toggled ON** for the notebook):
   - `HF_TOKEN` — Hugging Face access token for `ibrahimhamamci/DENTEX`
   - `GITHUB_TOKEN` — GitHub Personal Access Token used both to pull `dental_trainer.py` from `maddentist/dentalAI` (`master`) and to trigger the WinUI release workflow on `maddentist/com.maddentist.dentalAI.WebUI` (**Contents: Read-only** + **Actions: Read and write** on a fine-grained PAT for both repos, or `repo` + `workflow` scopes on a classic PAT)
   - `KAGGLE_JSON` *(optional, recommended)* — Your `kaggle.json` contents (or `KAGGLE_API_TOKEN`) so the final cell can detect the current published Kaggle version `N` and instruct GitHub Actions to wait cleanly until version `N + 1` is committed before downloading the new ONNX models (otherwise CI falls back to a 90-second grace delay).
2. Instantiate `DentalDualTrainer(raw_dir="/tmp/data_raw", datasets_root="/tmp/datasets", exports_dir="/kaggle/working/exports")` and invoke the desired pipeline stages.
3. In the **final notebook cell**, verify all exported ONNX models / JSON reports and automatically dispatch the WinUI GitHub Actions release workflow:

```python
result = trainer.finalize_and_trigger_release(
    require_crop_model=True,       # Requires teeth_fdi_seg.onnx + disease_crop_cls.onnx (set False for YOLO-only disease_seg.onnx)
    trigger_github_release=True,   # Triggers maddentist/com.maddentist.dentalAI.WebUI release-winui.yml
    wait_for_kaggle_minutes=10,    # Keep <= 30 min; CI waits for Kaggle to finish committing v(N+1)
)
assert result["ok"], f"Export verification or release dispatch failed: {result}"
```

> [!NOTE]
> **Kaggle Saving Behavior (`Save & Run All` vs. `Quick Save`):** Kaggle does not provide a Python API inside a notebook cell to click the browser's **Quick Save** button on itself.
> - **Recommended (`Save Version → Save & Run All`):** Kaggle commits `/kaggle/working/exports/` automatically the moment the final cell finishes, and the waiting GitHub Actions job downloads the new models and publishes a new WinUI GitHub Release (`win-x64` + `win-arm64`) with the bumped AI model version `xx`.
> - **Interactive session:** Run the final cell and click **Save Version → Quick Save** right away; GitHub Actions waits for the newly saved version before pulling models. As an additional safety net, `dentalAI.UI`'s `release-winui.yml` also runs a lightweight daily Ubuntu cron check (`05:00 UTC`) that automatically triggers a release whenever Kaggle has a newer model version than the latest GitHub Release.

### 3. Syncing Trained Models from Kaggle to `dentalAI.UI`

Place your Kaggle API credentials in `kaggle.json` in the parent workspace directory (`../kaggle.json`), then run:

```powershell
# Check remote Kaggle kernel version & available exports without downloading
.\sync-kaggle-models.ps1 -CheckOnly

# Sync latest models & evaluation JSON reports (respects 5-minute cooldown)
.\sync-kaggle-models.ps1

# Force a fresh download ignoring cooldown and cached fingerprints
.\sync-kaggle-models.ps1 -Force
```

---

## Scientific & Dataset Attributions

- **DENTEX Dataset & Benchmark (`CC BY-NC-SA 4.0`):**
  [Hugging Face — `ibrahimhamamci/DENTEX`](https://huggingface.co/datasets/ibrahimhamamci/DENTEX)
  - Hamamci, I. E., Er, S., Simsar, E., et al., *"DENTEX: An Abnormal Tooth Detection with Dental Enumeration and Diagnosis Benchmark for Panoramic X-rays"*, MICCAI 2023 ([arXiv:2305.19112](https://arxiv.org/abs/2305.19112)).
  - Hamamci, I. E., et al., *"Diffusion-based hierarchical multi-label object detection to analyze panoramic dental x-rays"*, MICCAI 2023, pp. 389–399 (Springer).
- **DENTEX 2023 Challenge 1st-Place Two-Stage Strategy (`sjtu-seiee-426`):**
  - He, L., Liu, Y., & Wang, L., *"Integrated Segmentation and Detection Models for Dentex Challenge 2023"*, Shanghai Jiao Tong University, MICCAI 2023 ([arXiv:2308.14161](https://arxiv.org/abs/2308.14161)).

---

## Contributing

Contributions, bug reports, model experiments, and pull requests are welcome! Please read **[CONTRIBUTING.md](CONTRIBUTING.md)** for local + Kaggle compatibility rules, anatomical invariants, documentation expectations, and unit testing guidelines, and use the structured [GitHub Issue Templates](../../issues/new/choose) when opening an issue.

If you find DentalAI useful and would like to help fund development and AI training, you can also support the project on **[Buy Me a Coffee](https://www.buymeacoffee.com/maddentist)**.

---

## Authorship & License

**Copyright © 2026 Mathieu A. Derbanne, DDS, MS, PhD**

- **Training & sync scripts:** Licensed under the **[Apache License, Version 2.0](LICENSE)**. Redistributions and derivative works must retain the attribution notices in **[NOTICE](NOTICE)**.
- **Upstream restrictions:**
  - **DENTEX dataset & derived weights:** Licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (**Non-Commercial**). Commercial deployment requires retraining on commercially licensed or proprietary clinical radiographs.
  - **Ultralytics YOLO11:** Licensed under **[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.en.html)** (or a commercial Ultralytics Enterprise License).
- See [NOTICE](NOTICE) for full third-party framework and library attributions.
