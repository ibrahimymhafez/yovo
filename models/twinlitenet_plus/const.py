"""Constants for TwinLiteNet+ training and evaluation."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HYP_DIR = REPO_ROOT / "configs" / "twinlitenet_plus" / "hyperparameters"

INPUT_WIDTH = 640
INPUT_HEIGHT = 384
TARGET_WIDTH = 640
TARGET_HEIGHT = 360
LETTERBOX_PAD_TOP = 12
LETTERBOX_PAD_BOTTOM = 12

NUM_CLASSES = 2
VALID_CONFIGS = ("nano", "small", "medium", "large")
VALID_TASKS = ("multi", "DA", "LL")

