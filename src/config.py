import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

if "google.colab" in sys.modules:
    DRIVE = Path("/content/drive/MyDrive/CV_Team_Project_v2")
    DATA = Path(os.environ.get("CV_DATA", DRIVE / "dataset" / "extracted"))
    OUT = DRIVE / "outputs"
else:
    DATA = Path(os.environ.get("CV_DATA", REPO / "data" / "raw"))
    OUT = REPO / "outputs"

RESULTS = REPO / "results"
MODELS = REPO / "models"
EXPECTED_COUNTS = {"train": 7057, "valid": 2048, "test": 1020}
PLATE_COLOUR = (0, 200, 0)

for folder in (OUT, RESULTS, MODELS):
    folder.mkdir(parents=True, exist_ok=True)
