@echo off
REM ============================================================================
REM Local Windows launcher for the DentalAI YOLO11-seg training CLI.
REM Activates the local Python venv, ensures training dependencies are up to
REM date, works around Polars CPU feature checks on ARM64/older CPUs, and
REM starts dental_trainer.py.
REM ============================================================================

REM 1. Activate the project's local Python virtual environment.
call .\venv\Scripts\activate.bat

REM 2. Upgrade pip and ensure Ultralytics + DENTEX helper packages are installed.
echo "Installing requirements..."
python -m pip install --upgrade pip
pip install ultralytics huggingface_hub tqdm opencv-python-headless "polars[rtcompat]"

REM 3. Prevent Polars from aborting on CPUs without AVX2/AVX-512 (e.g., Windows ARM64 emulation).
set POLARS_SKIP_CPU_CHECK=1

REM 4. Launch the interactive dual-pipeline training & ONNX export CLI.
echo "training..."
python dental_trainer.py
