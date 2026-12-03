"""Global paths and constants. Override the data folder with MODELLAB_DATA_DIR."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("MODELLAB_DATA_DIR", ROOT / "data")).expanduser().resolve()
MODELS_DIR = DATA_DIR / "models"
RUNS_DIR = DATA_DIR / "runs"
TB_DIR = DATA_DIR / "tensorboard"
TMP_DIR = DATA_DIR / "tmp"

APP_NAME = "ModelLab"
APP_VERSION = "1.0.0"

TB_HOST = os.environ.get("MODELLAB_TB_HOST", "127.0.0.1")
TB_PORT = int(os.environ.get("MODELLAB_TB_PORT", "6006"))
# If the app is deployed on a server, set this to the URL users can reach TensorBoard on.
TB_PUBLIC_URL = os.environ.get("MODELLAB_TB_URL", f"http://localhost:{TB_PORT}")

TASKS = {
    "image-classification": "Image classification",
    "text-classification": "Text classification",
}
BACKENDS = {
    "torchscript": "TorchScript (.pt / .torchscript)",
    "onnx": "ONNX (.onnx)",
    "pytorch": "PyTorch state_dict + model_def.py",
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, RUNS_DIR, TB_DIR, TMP_DIR):
        d.mkdir(parents=True, exist_ok=True)
