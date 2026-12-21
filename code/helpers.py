"""helpers.py — code used by more than one stage (Requirement 4.9)."""
from pathlib import Path

import numpy as np
from PIL import Image

# Paths relative to the repository root: run every stage from there.
DATA = Path("data")
FIGURES = Path("figures")

# Data files, numbered by the step that creates them (step 0X = code/0X_*.py).
RAW = DATA / "raw"                                # step 1: downloaded sources and API cache
METADATA = DATA / "01_paintings_metadata.csv"    # step 1: all 9,070 Open Access paintings
IMAGES = DATA / "01_images"                      # step 1 (--images): one .jpg per painting
CLEAN = DATA / "02_paintings_clean.csv"          # step 2: paintings kept for the analysis
CLEANING_STEPS = DATA / "02_cleaning_steps.csv"  # step 2: paintings kept and dropped by each rule
FEATURES = DATA / "03_features.csv"              # step 3: colour features per painting
EXCLUDED = DATA / "03_excluded.csv"              # step 3: paintings left out, with the reason
CV_SCORES = DATA / "04_cv_scores.csv"            # step 4: cross-validation score of each model
TEST_SCORE = DATA / "04_test_score.csv"          # step 4: final score on the held-out test set
PREDICTIONS = DATA / "04_test_predictions.csv"   # step 4: true and predicted year, test paintings
IMPORTANCE = DATA / "04_importance.csv"          # step 4: permutation importance of each feature
DIAGNOSTICS = DATA / "04_diagnostics.csv"        # step 4: is the model learning colour, or common dates?
BY_CENTURY = DATA / "04_by_century.csv"          # step 4: test errors century by century

SEED = 42  # one seed for every stage, so results can be reproduced

SIZE = 256      # px: longest side of an image after shrinking (steps 3 and 5)
BORDER = 0.05   # share of width/height cut from each edge (frames, mounts, background)


def set_seed(seed: int = SEED) -> None:
    """Fix numpy's random seed."""
    np.random.seed(seed)


def load_image(path) -> Image.Image:
    """Open one painting, shrink it to SIZE px and cut BORDER off each edge."""
    img = Image.open(path).convert("RGB")
    img.thumbnail((SIZE, SIZE))
    w, h = img.size
    dx, dy = round(w * BORDER), round(h * BORDER)
    return img.crop((dx, dy, w - dx, h - dy))
