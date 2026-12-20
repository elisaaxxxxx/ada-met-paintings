"""
05_figures.py — Stage 5 — Figures.

Makes every figure in the paper from the outputs of steps 2–4; saves them in figures/.

  fig1_examples.png           four paintings and their basic-colour shares (the method)
  fig2_colour_by_century.png  lightness, redness, warmth, colourfulness by century
  fig3_model_comparison.png   cross-validation error of each model and check
  fig4_predicted_vs_true.png  predicted vs true year, test paintings
  fig5_error_by_century.png   test error by century, model vs baseline
  fig6_importance.png         permutation importance of the colour features
  fig7_importance_all.png     permutation importance, colour + position + texture model

Run:   python3 code/05_figures.py      (from the repository root)

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import shutil

from helpers import (CLEAN, CV_SCORES, DATA, FEATURES, FIGURES, IMAGES, IMPORTANCE,
                     PREDICTIONS, load_image, set_seed)

# Colours: reference data-viz palette (light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#9c9c9c"                      # baseline / reference marks
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# The 11 basic colours drawn in their own colour (here colour IS the data).
BASIC_COLOURS = {"black": "#000000", "white": "#ffffff", "grey": "#808080",
                 "red": "#c62828", "orange": "#ef8a17", "yellow": "#e8c81e",
                 "green": "#3a8a3a", "blue": "#2f5fb3", "purple": "#7b3fa0",
                 "pink": "#f2a0b8", "brown": "#7a4a1e"}

EXAMPLES = [436899, 436675, 45076, 11225]   # Lippi, de Hooch, Kenzan, Inness
# The 4 example images are committed (small, CC0), so this step runs without
# downloading the 944 MB of images; copied from data/01_images/ if missing.
EXAMPLES_DIR = DATA / "examples"

# Readable names for the features.
LABELS = {"L_mean": "lightness (mean)", "L_std": "lightness (spread)",
          "a_mean": "redness (mean)", "a_std": "redness (spread)",
          "b_mean": "warmth (mean)", "b_std": "warmth (spread)",
          "sat_mean": "saturation (mean)", "sat_std": "saturation (spread)",
          "contrast": "contrast", "colourfulness": "colourfulness",
          "hue_grey": "hue: colourless pixels"}
LABELS.update({f"basic_{c}": f"share of {c}" for c in BASIC_COLOURS})
LABELS.update({f"hue_{d:03d}": f"hue {d}–{d + 30}°" for d in range(0, 360, 30)})
CHANNEL = {"L": "lightness", "a": "redness", "b": "warmth"}
LABELS.update({f"pos_{part}_{c}": f"{part} third: {name}"
               for part in ("top", "middle", "bottom") for c, name in CHANNEL.items()})
LABELS.update({"pos_centre_minus_edge_L": "centre minus edges: lightness",
               "pos_centre_minus_edge_b": "centre minus edges: warmth",
               "tex_gradient": "texture: mean gradient", "tex_edges": "texture: share of edges",
               "tex_fine_detail": "texture: fine detail", "tex_block_std": "texture: block spread",
               "tex_flat_blocks": "texture: share of flat blocks"})

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIGURES / name)
    plt.close(fig)
    print(f"  figures/{name}")


def fig_examples(feats, meta):
    fig, ax = plt.subplots(len(EXAMPLES), 2, figsize=(8, 2.3 * len(EXAMPLES)),
                           gridspec_kw={"width_ratios": [1, 1.3]})
    names = list(BASIC_COLOURS)
    for r, oid in enumerate(EXAMPLES):
        m, f = meta.loc[oid], feats.loc[oid]
        ax[r, 0].imshow(load_image(EXAMPLES_DIR / f"{oid}.jpg"))
        ax[r, 0].axis("off")
        ax[r, 0].set_title(f"{str(m['title']).split('|')[-1]}\n{m['artist']}, c. {m['dateMid']:.0f}",
                           fontsize=8.5)
        shares = [f[f"basic_{c}"] for c in names]
        ax[r, 1].barh(names, shares, height=0.7, color=list(BASIC_COLOURS.values()),
                      edgecolor=GREY, linewidth=0.5)
        ax[r, 1].invert_yaxis()
        ax[r, 1].set_xlim(0, 1)
        ax[r, 1].grid(axis="y", visible=False)
        ax[r, 1].tick_params(axis="y", length=0, labelsize=8)
        ax[r, 1].set_title(f"lightness {f['L_mean']:.0f} · warmth {f['b_mean']:.0f} · "
                           f"colourfulness {f['colourfulness']:.0f}", fontsize=8, color=TEXT_2)
    ax[-1, 1].set_xlabel("share of pixels")
    fig.tight_layout()
    save(fig, "fig1_examples.png")


def fig_colour_by_century(data):
    cols = ["L_mean", "a_mean", "b_mean", "colourfulness"]
    by = data.groupby("century")
    centuries = np.array(sorted(data["century"].unique()))
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.2), sharex=True)
    for ax, col in zip(axes.flat, cols):
        q = by[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(centuries, q[0.25], q[0.75], color=BLUE, alpha=0.15, linewidth=0,
                        label="middle 50% of paintings")
        ax.plot(centuries, q[0.5], color=BLUE, linewidth=2, marker="o", markersize=4,
                label="median")
        ax.set_title(LABELS[col], loc="left")
    for ax in axes[1]:
        ax.set_xticks(centuries, [f"{c}s" for c in centuries], rotation=45)
        ax.set_xlabel("century")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    counts = by.size()
    fig.text(0.01, -0.02, "Paintings per century: " +
             ", ".join(f"{c}s {n}" for c, n in counts.items()), fontsize=7.5, color=TEXT_2)
    fig.tight_layout()
    save(fig, "fig2_colour_by_century.png")


def fig_model_comparison(cv):
    rows = [  # (label, check, features, model)
        ("Baseline: median year", "main", "colour", "baseline (median year)"),
        ("Colour · ridge regression", "main", "colour", "ridge regression"),
        ("Colour · random forest", "main", "colour", "random forest"),
        ("Colour · gradient boosting", "main", "colour", "gradient boosting"),
        ("Department only", "department", "department only", None),
        ("Colour + department", "department", "colour + department", None),
        ("Colour + position", "feature sets", "colour + position", None),
        ("Colour + texture", "feature sets", "colour + texture", None),
        ("Colour + position + texture", "feature sets", "colour + position + texture", None),
        ("European only · baseline", "European Paintings only", "colour", "baseline (median year)"),
        ("European only · colour", "European Paintings only", "colour", None),
        ("European only · colour + pos. + tex.", "European Paintings only",
         "colour + position + texture", None),
    ]
    labels, mae, colours = [], [], []
    for label, check, features, model in rows:
        sel = cv[(cv["check"] == check) & (cv["features"] == features)]
        sel = sel[sel["model"] == model] if model else sel[sel["model"] != "baseline (median year)"]
        labels.append(label)
        mae.append(sel["MAE_years"].iloc[0])
        colours.append(GREY if "aseline" in label or label == "Department only" else BLUE)
    y = np.arange(len(rows)) + np.repeat([0, 0.6, 1.2, 1.8], [4, 2, 3, 3])  # gaps between groups
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(y, mae, height=0.65, color=colours)
    for yi, v in zip(y, mae):
        ax.text(v + 2, yi, f"{v:.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mean absolute error (years) — lower is better")
    ax.set_xlim(0, max(mae) * 1.1)
    ax.set_title("Cross-validation error (5 folds, grouped by artist)", loc="left")
    fig.tight_layout()
    save(fig, "fig3_model_comparison.png")


def fig_predicted_vs_true(pred):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pred["dateMid"], pred["predicted"], s=8, color=BLUE, alpha=0.35, linewidth=0)
    lo, hi = 1000, 1950
    ax.plot([lo, hi], [lo, hi], color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(1150, 1110, "perfect prediction", fontsize=8, color=TEXT_2,
            rotation=45, rotation_mode="anchor")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("true year (midpoint of the Met's date)")
    ax.set_ylabel("predicted year")
    mae = pred["error"].abs().mean()
    ax.set_title(f"Test set: {len(pred)} paintings, mean error {mae:.0f} years", loc="left")
    fig.tight_layout()
    save(fig, "fig4_predicted_vs_true.png")


def fig_error_by_century(pred, train_median):
    pred = pred.assign(century=(pred["dateMid"] // 100 * 100).astype(int),
                       model=pred["error"].abs(),
                       baseline=(pred["dateMid"] - train_median).abs())
    by = pred.groupby("century")
    t = by[["model", "baseline"]].mean()
    n = by.size()
    x = np.arange(len(t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - w / 2 - 0.01, t["baseline"], w, color=GREY, label="baseline: median year")
    ax.bar(x + w / 2 + 0.01, t["model"], w, color=BLUE, label="gradient boosting on colour")
    ax.set_xticks(x, [f"{c}s\nn={n[c]}" for c in t.index], fontsize=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean absolute error (years)")
    ax.set_title("Test error by true century", loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig5_error_by_century.png")


def fig_importance(imp, top=15):
    imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([LABELS[f] for f in imp["feature"]], imp["MAE_increase_years"], height=0.65,
            color=BLUE, xerr=imp["std"], error_kw={"ecolor": TEXT_2, "elinewidth": 0.8})
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("increase in mean error when the feature is shuffled (years)")
    ax.set_title(f"Feature importance, colour model, top {top} (test set)", loc="left")
    fig.tight_layout()
    save(fig, "fig6_importance.png")


def fig_importance_all(imp, top=15):
    imp = imp.head(top).iloc[::-1]
    group = imp["feature"].str.extract(r"^(pos|tex)_")[0].map(
        {"pos": "position", "tex": "texture"}).fillna("colour")
    colours = group.map({"colour": BLUE, "position": ORANGE, "texture": AQUA})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh([LABELS[f] for f in imp["feature"]], imp["MAE_increase_years"], height=0.65,
            color=colours, xerr=imp["std"], error_kw={"ecolor": TEXT_2, "elinewidth": 0.8})
    for name, c in [("colour", BLUE), ("position", ORANGE), ("texture", AQUA)]:
        ax.bar(0, 0, color=c, label=name)          # legend entries only
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("increase in mean error when the feature is shuffled (years)")
    ax.set_title(f"Feature importance, colour + position + texture model, top {top} (test set)",
                 loc="left")
    fig.tight_layout()
    save(fig, "fig7_importance_all.png")


def main():
    set_seed()
    FIGURES.mkdir(exist_ok=True)
    EXAMPLES_DIR.mkdir(exist_ok=True)
    for oid in EXAMPLES:
        if not (EXAMPLES_DIR / f"{oid}.jpg").exists():
            shutil.copy(IMAGES / f"{oid}.jpg", EXAMPLES_DIR / f"{oid}.jpg")
    feats = pd.read_csv(FEATURES).set_index("objectID")
    meta = pd.read_csv(CLEAN).set_index("objectID")
    data = feats.join(meta[["dateMid", "century"]], how="inner")
    pred = pd.read_csv(PREDICTIONS)
    # Baseline prediction = median year of the training paintings (as in step 4).
    train_median = data.loc[~data.index.isin(pred["objectID"]), "dateMid"].median()

    fig_examples(feats, meta)
    fig_colour_by_century(data)
    fig_model_comparison(pd.read_csv(CV_SCORES))
    fig_predicted_vs_true(pred)
    fig_error_by_century(pred, train_median)
    imp = pd.read_csv(IMPORTANCE)
    fig_importance(imp[imp["features"] == "colour"])
    fig_importance_all(imp[imp["features"] == "colour + position + texture"])


if __name__ == "__main__":
    main()
