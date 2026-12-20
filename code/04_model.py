"""
04_model.py — Stage 4 — Models.

Can a painting's colours predict when it was painted?
Loads data/03_features.csv (34 colour features, 11 position features pos_*,
5 texture features tex_*) and data/02_paintings_clean.csv
(target: dateMid, the midpoint of the Met's date range), then:

  1. holds out 20% of the paintings as a test set, split BY ARTIST: all works
     of one artist fall on the same side, so the model cannot score by
     recognising an artist (paintings with no artist are each their own group);
  2. compares models with 5-fold cross-validation (also grouped by artist)
     on the other 80%:
       - baseline: always predict the median year (no colours at all)
       - ridge regression (linear)
       - random forest
       - gradient boosting
  3. robustness checks, same cross-validation:
       - department only (no colours), colours + department: is the signal
         colour, or just "which department the painting comes from"?
       - European Paintings only: does colour still work within one tradition?
       - feature sets (best model type): colour alone, + position, + texture,
         + both: is it the colours, or where they are and how they are painted?
  4. refits the best model on the 80%, on colour alone and on all features,
     and scores both ONCE on the test set;
  5. permutation importance on the test set: which features each model relies on.

Scores: MAE (mean absolute error, in years), R², and century accuracy
(share of paintings whose predicted year falls in the right century).

Saves data/04_cv_scores.csv, 04_test_score.csv, 04_test_predictions.csv,
04_importance.csv.

Run:   python3 code/04_model.py      (from the repository root, ~2 min)

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from helpers import (CLEAN, CV_SCORES, FEATURES, IMPORTANCE, PREDICTIONS, SEED,
                     TEST_SCORE, set_seed)

TEST_SHARE = 0.2
N_FOLDS = 5


def century_accuracy(y_true, y_pred):
    """Share of paintings whose predicted year is in the true century."""
    return np.mean(np.floor(y_true / 100) == np.floor(y_pred / 100))


def scores(y_true, y_pred):
    return {"MAE_years": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "century_acc": century_accuracy(y_true, y_pred)}


def colour_models():
    """The models compared on the colour features."""
    return {
        "baseline (median year)": DummyRegressor(strategy="median"),
        "ridge regression": make_pipeline(StandardScaler(),
                                          RidgeCV(alphas=np.logspace(-3, 3, 13))),
        "random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                               n_jobs=-1, random_state=SEED),
        "gradient boosting": HistGradientBoostingRegressor(random_state=SEED),
    }


def cross_validate(model, X, y, groups):
    """Grouped K-fold CV; scores computed on all out-of-fold predictions."""
    pred = np.empty(len(y))
    for fit_idx, val_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        m = clone(model).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        pred[val_idx] = m.predict(X.iloc[val_idx])
    return scores(y, pred)


def main():
    set_seed()
    feats = pd.read_csv(FEATURES)
    pos_cols = [c for c in feats.columns if c.startswith("pos_")]
    tex_cols = [c for c in feats.columns if c.startswith("tex_")]
    colour_cols = [c for c in feats.columns
                   if c != "objectID" and c not in pos_cols + tex_cols]
    feature_sets = {"colour": colour_cols,
                    "colour + position": colour_cols + pos_cols,
                    "colour + texture": colour_cols + tex_cols,
                    "colour + position + texture": colour_cols + pos_cols + tex_cols}
    all_cols = feature_sets["colour + position + texture"]
    meta = pd.read_csv(CLEAN)[["objectID", "dateMid", "department", "artist"]]
    data = feats.merge(meta, on="objectID")
    # Group = artist; a painting with no artist is its own group.
    groups = data["artist"].fillna("no artist " + data["objectID"].astype(str))
    print(f"{len(data)} paintings, {len(colour_cols)} colour, {len(pos_cols)} position, "
          f"{len(tex_cols)} texture features, {groups.nunique()} artist groups")

    # 1. Held-out test set, split by artist.
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SHARE, random_state=SEED)
    train_idx, test_idx = next(split.split(data, groups=groups))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    g_train = groups.iloc[train_idx]
    print(f"train {len(train)} / test {len(test)} paintings")

    # 2. Compare colour models with cross-validation on the training set.
    rows = []
    models = colour_models()
    for name, model in models.items():
        s = cross_validate(model, train[colour_cols], train["dateMid"], g_train)
        rows.append({"check": "main", "features": "colour", "model": name, **s})
        print(f"  {name:24s} MAE {s['MAE_years']:6.1f} years   R² {s['R2']:5.2f}"
              f"   century {s['century_acc']:.0%}")
    cv = pd.DataFrame(rows)
    best_name = cv.loc[cv["MAE_years"].idxmin(), "model"]
    best = models[best_name]
    print(f"best: {best_name}")

    # 3a. Department only vs colours + department (same model type as the best).
    one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    for label, cols in [("department only", ["department"]),
                        ("colour + department", colour_cols + ["department"])]:
        model = make_pipeline(
            ColumnTransformer([("dept", one_hot, ["department"])], remainder="passthrough"),
            clone(best))
        s = cross_validate(model, train[cols], train["dateMid"], g_train)
        rows.append({"check": "department", "features": label, "model": best_name, **s})
        print(f"  {label:24s} MAE {s['MAE_years']:6.1f} years   R² {s['R2']:5.2f}"
              f"   century {s['century_acc']:.0%}")

    # 3b. European Paintings only: baseline vs best colour model.
    eur = (train["department"] == "European Paintings").to_numpy()
    for name in ["baseline (median year)", best_name]:
        s = cross_validate(models[name], train.loc[eur, colour_cols],
                           train.loc[eur, "dateMid"], g_train[eur])
        rows.append({"check": "European Paintings only", "features": "colour",
                     "model": name, **s})
        print(f"  European only, {name:20s} MAE {s['MAE_years']:6.1f} years"
              f"   R² {s['R2']:5.2f}   century {s['century_acc']:.0%}")
    s = cross_validate(best, train.loc[eur, all_cols], train.loc[eur, "dateMid"], g_train[eur])
    rows.append({"check": "European Paintings only", "features": "colour + position + texture",
                 "model": best_name, **s})
    print(f"  European only, all features    MAE {s['MAE_years']:6.1f} years"
          f"   R² {s['R2']:5.2f}   century {s['century_acc']:.0%}")

    # 3c. Feature sets: does knowing where colours are, and the texture, help?
    for label, cols in feature_sets.items():
        s = cross_validate(best, train[cols], train["dateMid"], g_train)
        rows.append({"check": "feature sets", "features": label, "model": best_name, **s})
        print(f"  {label:28s} MAE {s['MAE_years']:6.1f} years   R² {s['R2']:5.2f}"
              f"   century {s['century_acc']:.0%}")
    pd.DataFrame(rows).to_csv(CV_SCORES, index=False)

    # 4. Final scores: refit on all training paintings, score once on the test set.
    base = clone(models["baseline (median year)"]).fit(train[colour_cols], train["dateMid"])
    test_rows = [{"model": "baseline (median year)", "features": "none",
                  **scores(test["dateMid"], base.predict(test[colour_cols]))}]
    finals, preds = {}, {}
    for label in ["colour", "colour + position + texture"]:
        cols = feature_sets[label]
        finals[label] = clone(best).fit(train[cols], train["dateMid"])
        preds[label] = finals[label].predict(test[cols])
        test_rows.append({"model": best_name, "features": label,
                          **scores(test["dateMid"], preds[label])})
    pd.DataFrame(test_rows).to_csv(TEST_SCORE, index=False)
    print("TEST SET:")
    for r in test_rows:
        print(f"  {r['model']:22s} {r['features']:28s} MAE {r['MAE_years']:6.1f} years"
              f"   R² {r['R2']:5.2f}   century {r['century_acc']:.0%}")
    (test[["objectID", "department", "dateMid"]]
     .assign(predicted=preds["colour"], error=preds["colour"] - test["dateMid"],
             predicted_all=preds["colour + position + texture"],
             error_all=preds["colour + position + texture"] - test["dateMid"])
     .to_csv(PREDICTIONS, index=False))

    # 5. Permutation importance on the test set: rise in MAE when a feature is shuffled.
    tables = []
    for label, model in finals.items():
        cols = feature_sets[label]
        imp = permutation_importance(model, test[cols], test["dateMid"],
                                     scoring="neg_mean_absolute_error",
                                     n_repeats=10, random_state=SEED, n_jobs=-1)
        tables.append(pd.DataFrame({"features": label, "feature": cols,
                                    "MAE_increase_years": imp.importances_mean,
                                    "std": imp.importances_std})
                      .sort_values("MAE_increase_years", ascending=False))
        print(f"most important features ({label}):")
        print(tables[-1].head(8)[["feature", "MAE_increase_years", "std"]]
              .to_string(index=False, float_format="%.1f"))
    pd.concat(tables).to_csv(IMPORTANCE, index=False)


if __name__ == "__main__":
    main()
