"""Central configuration for the Deepfake detection project."""
import os
from pathlib import Path

# Keras 3 is backend-agnostic. On native Windows TensorFlow has no GPU support,
# so we default to the PyTorch backend (CUDA). Set KERAS_BACKEND=tensorflow to
# run the exact same code with TensorFlow (e.g. on Google Colab).
os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT = Path(__file__).resolve().parent                # Deepfake-Detection/
DATASET_DIR = ROOT / "dataset"                        # dataset/real, dataset/fake
SPLITS_CSV = DATASET_DIR / "splits.csv"
MODELS_DIR = ROOT / "models" / "trained_model"
RESULTS_DIR = ROOT / "training" / "results"

CLASS_NAMES = ["real", "fake"]  # label 0 = real, label 1 = fake  -> sigmoid = P(fake)
SEED = 42

# Per-model settings
MODEL_CONFIGS = {
    "cnn": {"img_size": 192, "batch_size": 64},
    "efficientnet": {"img_size": 224, "batch_size": 32},
}

# Face crop margin used at inference time (the dataset crops include hair/neck)
FACE_MARGIN = 1.7
