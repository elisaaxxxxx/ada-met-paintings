"""
predict_date.py — Estimate when a painting was painted, from a photo of it.

Not one of the five stages: a small tool that reuses them. It computes the same
50 features as step 3 (colour, position, texture) on your image, and predicts the
year with the same model as step 4 (gradient boosting, all features), trained on
all 5,615 Met paintings of data/03_features.csv. Two more models of the same kind
(quantile loss, 5% and 95%) give a range that contains the true year for 8
paintings out of 10: checked with 5-fold cross-validation grouped by artist
(10%/90% quantiles covered only 68% on unseen artists, so they were widened).
The range is wide, about 400 years for a typical painting.

Run:   python3 code/predict_date.py my_painting.jpg [other.jpg ...]
       (from anywhere; takes ~10 s to train, then a fraction of a second per image)

Works best on a colour photo of the painted surface alone: crop frames and
backgrounds. Like the model in the paper, it is off by about 115 years on average,
and it is most useful for telling early paintings (before 1600) from later ones.

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import argparse
import importlib.util
import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent


def load_step3():
    """Import code/03_features.py (its name starts with a digit, so not a plain import)."""
    spec = importlib.util.spec_from_file_location("features", ROOT / "code" / "03_features.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description="Estimate the date of a painting from a photo.")
    parser.add_argument("images", nargs="+", help="image files (jpg, png...)")
    images = [Path(p).resolve() for p in parser.parse_args().images]   # before changing folder
    os.chdir(ROOT)   # the stages use paths relative to the repository root

    import helpers
    step3 = load_step3()
    helpers.set_seed()
    feats = pd.read_csv(helpers.FEATURES)
    years = pd.read_csv(helpers.CLEAN).set_index("objectID")["dateMid"]
    cols = [c for c in feats.columns if c != "objectID"]
    X, y = feats[cols], years.loc[feats["objectID"]].to_numpy()

    print(f"Training on {len(X)} Met paintings...", flush=True)
    point = HistGradientBoostingRegressor(random_state=helpers.SEED).fit(X, y)
    low, high = (HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                               random_state=helpers.SEED).fit(X, y)
                 for q in (0.05, 0.95))

    for path in images:
        print(f"\n{path.name}")
        if not path.exists():
            print("  file not found")
            continue
        rgb = step3.load_pixels(path)
        problem = step3.photo_problem(rgb)
        if problem:
            print(f"  warning: {problem}. The model was trained without such photos,"
                  f" so this estimate is unreliable.")
        row = pd.DataFrame([step3.image_features(rgb)])[cols]
        year, lo, hi = point.predict(row)[0], low.predict(row)[0], high.predict(row)[0]
        lo, hi = min(lo, year), max(hi, year)
        print(f"  estimated year: about {year:.0f}")
        print(f"  likely range (80%): {lo:.0f} – {hi:.0f}")
        print(f"  lightness {row['L_mean'][0]:.0f}/100 · warmth {row['b_mean'][0]:.0f}"
              f" · colourfulness {row['colourfulness'][0]:.0f}"
              f" · fine detail {row['tex_fine_detail'][0]:.1f}")


if __name__ == "__main__":
    main()
