call .\venv\Scripts\activate.bat
echo "Installing requirements..."
python -m pip install --upgrade pip
pip install ultralytics huggingface_hub tqdm opencv-python-headless "polars[rtcompat]"
set POLARS_SKIP_CPU_CHECK=1
echo "training..."
python dental_trainer.py