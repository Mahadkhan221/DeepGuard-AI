"""DeepGuard AI v3 image forensics package."""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF_CACHE_DIR = os.path.join(PROJECT_ROOT, "ai_model", "hf_cache")
os.makedirs(HF_CACHE_DIR, exist_ok=True)
os.environ.setdefault("HF_HOME", HF_CACHE_DIR)
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_CACHE_DIR, "hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CLASS_NAMES = ["REAL", "DEEPFAKE", "AI_EDITED"]
SUBCATEGORY_NAMES = [
    "real_ffpp",
    "real_photo",
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
    "ai_edited",
    "ai_generated",
]

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DINO_MODEL_ID = "facebook/dinov2-small"
