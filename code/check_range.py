"""
check_range.py — How often does the range of predict_date.py contain the true year?

Not one of the five stages: it checks the claim made in predict_date.py, the README
and section 5 of the paper. With 5-fold cross-validation grouped by artist (so
every painting is predicted by models that never saw its artist), it fits the
same three models as predict_date.py (gradient boosting for the year, and two
quantile-loss models for the range) and counts how often the true year falls
inside the range, for two choices of quantiles:

  10% and 90%   the first version: covers about 68% of paintings (too narrow)
   5% and 95%   the version used:   covers about 80% of paintings

Run:   python3 code/check_range.py      (from the repository root, ~1 min)

Written with Claude (Anthropic).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from helpers import CLEAN, FEATURES, SEED, set_seed

N_FOLDS = 5
QUANTILES = [(0.10, 0.90), (0.05, 0.95)]


def fit_predict(X_fit, y_fit, X_new, **kwargs):
    model = HistGradientBoostingRegressor(random_state=SEED, **kwargs)
    return model.fit(X_fit, y_fit).predict(X_new)


def main():
    set_seed()
    feats = pd.read_csv(FEATURES)
    meta = pd.read_csv(CLEAN)[["objectID", "dateMid", "artist"]]
    data = feats.merge(meta, on="objectID")
    cols = [c for c in feats.columns if c != "objectID"]
    X, y = data[cols], data["dateMid"].to_numpy()
    groups = data["artist"].fillna("no artist " + data["objectID"].astype(str))

    for q_low, q_high in QUANTILES:
        point, low, high = (np.empty(len(y)) for _ in range(3))
        for fit_idx, new_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
            X_fit, y_fit, X_new = X.iloc[fit_idx], y[fit_idx], X.iloc[new_idx]
            point[new_idx] = fit_predict(X_fit, y_fit, X_new)
            low[new_idx] = fit_predict(X_fit, y_fit, X_new, loss="quantile", quantile=q_low)
            high[new_idx] = fit_predict(X_fit, y_fit, X_new, loss="quantile", quantile=q_high)
        # as in predict_date.py, the range always contains the point estimate
        low, high = np.minimum(low, point), np.maximum(high, point)
        coverage = np.mean((y >= low) & (y <= high))
        print(f"quantiles {q_low:.0%}-{q_high:.0%}: range contains the true year for "
              f"{coverage:.1%} of paintings; median width {np.median(high - low):.0f} years")


if __name__ == "__main__":
    main()
