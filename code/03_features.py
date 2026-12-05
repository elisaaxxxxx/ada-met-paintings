"""
03_features.py — Stage 3 — Colour features.

Loads data/02_paintings_clean.csv and the images (data/01_images/<objectID>.jpg),
turns each painting into one row of colour numbers, saves data/03_features.csv.

For each painting:
  1. open the image, shrink it so the longest side is SIZE px (helpers.py) (colours barely
     change; the run gets much faster);
  2. cut BORDER of each edge (frames, mounts, museum background);
  3. convert the pixels to CIELAB (L = lightness, a = green->red, b = blue->yellow;
     perceptually uniform) and to HSV (hue, saturation, value);
  4. compute four groups of features:
       A. global stats   mean and std of L, a, b, saturation; contrast (L p95 - p5)
       B. hue histogram  share of pixels in 12 hue slices of 30 degrees, plus the
                         share of near-grey pixels (hue is circular: never averaged)
       C. basic colours  share of pixels named with each of 11 basic colour terms,
                         by simple rules on lightness, chroma and hue (see basic_colour)
       D. colourfulness  Hasler & Suesstrunk (2003), one number

Run:   python3 code/03_features.py      (from the repository root)

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import numpy as np
import pandas as pd
from matplotlib.colors import rgb_to_hsv

from helpers import CLEAN, FEATURES, IMAGES, load_image, set_seed

GREY_S = 0.15       # saturation below this = near-grey (no reliable hue)
DARK_V = 0.15       # value below this = near-black (no reliable hue)
N_HUE = 12          # hue slices of 360 / 12 = 30 degrees

# The 11 basic colour terms (Berlin & Kay 1969), and the rules that name a pixel.
BASIC = ["black", "white", "grey", "red", "orange", "yellow",
         "green", "blue", "purple", "pink", "brown"]
BLACK_L, WHITE_L = 20, 85     # Lab lightness: below = black, above (if colourless) = white
GREY_C = 10                   # Lab chroma below this = colourless (black / grey / white)
BROWN_L = 45                  # red, orange or yellow darker than this = brown
PINK_L = 65                   # red lighter than this = pink
# HSV hue (degrees) where each colour name starts; red wraps round 0.
HUE_NAMES = [(0, "red"), (15, "orange"), (45, "yellow"), (70, "green"),
             (170, "blue"), (260, "purple"), (300, "pink"), (345, "red")]


def load_pixels(path):
    """Open, shrink and trim one image; return its pixels as an (n, 3) array in [0, 1]."""
    return np.asarray(load_image(path), dtype=float).reshape(-1, 3) / 255


def rgb_to_lab(rgb):
    """sRGB in [0, 1] -> CIELAB (D65 white). Standard formulas."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16,
                     500 * (f[:, 0] - f[:, 1]),
                     200 * (f[:, 1] - f[:, 2])], axis=1)


def basic_colour(L, chroma, hue_deg):
    """Name each pixel with one of the 11 basic colours; returns indices into BASIC."""
    starts = np.array([start for start, _ in HUE_NAMES])
    names = np.array([BASIC.index(name) for _, name in HUE_NAMES])
    out = names[np.searchsorted(starts, hue_deg, side="right") - 1]
    warm = np.isin(out, [BASIC.index(c) for c in ("red", "orange", "yellow")])
    out[warm & (L < BROWN_L)] = BASIC.index("brown")
    out[(out == BASIC.index("red")) & (L > PINK_L)] = BASIC.index("pink")
    grey = chroma < GREY_C
    out[grey] = BASIC.index("grey")
    out[grey & (L > WHITE_L)] = BASIC.index("white")
    out[L < BLACK_L] = BASIC.index("black")
    return out


def colour_features(rgb):
    """All colour features of one painting, as a dict."""
    lab = rgb_to_lab(rgb)
    hsv = rgb_to_hsv(rgb)
    L, a, b = lab.T
    h, s, v = hsv.T
    feat = {}

    # A. global stats
    feat.update(L_mean=L.mean(), L_std=L.std(), a_mean=a.mean(), a_std=a.std(),
                b_mean=b.mean(), b_std=b.std(), sat_mean=s.mean(), sat_std=s.std(),
                contrast=np.percentile(L, 95) - np.percentile(L, 5))

    # B. hue histogram (shares of all pixels; the 13 shares sum to 1)
    chromatic = (s >= GREY_S) & (v >= DARK_V)
    counts = np.bincount((h[chromatic] * N_HUE).astype(int) % N_HUE, minlength=N_HUE)
    for k in range(N_HUE):
        feat[f"hue_{k * 360 // N_HUE:03d}"] = counts[k] / len(h)
    feat["hue_grey"] = 1 - chromatic.mean()

    # C. basic colours (the 11 shares sum to 1)
    names = basic_colour(L, np.hypot(a, b), h * 360)
    shares = np.bincount(names, minlength=len(BASIC)) / len(names)
    for name, share in zip(BASIC, shares):
        feat[f"basic_{name}"] = share

    # D. colourfulness (Hasler & Suesstrunk 2003), on 0-255 RGB
    R, G, B = (rgb * 255).T
    rg, yb = R - G, 0.5 * (R + G) - B
    feat["colourfulness"] = (np.hypot(rg.std(), yb.std())
                             + 0.3 * np.hypot(rg.mean(), yb.mean()))
    return feat


def main():
    set_seed()
    paintings = pd.read_csv(CLEAN)
    rows, missing = [], 0
    for n, oid in enumerate(paintings["objectID"], 1):
        path = IMAGES / f"{oid}.jpg"
        if not path.exists():
            missing += 1
            continue
        rows.append({"objectID": oid, **colour_features(load_pixels(path))})
        if n % 500 == 0:
            print(f"  {n}/{len(paintings)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(FEATURES, index=False)
    print(f"{len(table)} paintings, {table.shape[1] - 1} features -> {FEATURES}"
          f"  ({missing} without an image, skipped)")


if __name__ == "__main__":
    main()
