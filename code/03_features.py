"""
03_features.py — Stage 3 — Image features: colour, position, texture.

Loads data/02_paintings_clean.csv and the images (data/01_images/<objectID>.jpg),
turns each painting into one row of numbers, saves data/03_features.csv.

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
     and two groups that describe WHERE the colours are and HOW they are painted:
       E. position (pos_)  mean L, a, b of the top, middle and bottom thirds;
                           centre minus edges, for L and b
       F. texture (tex_)   gradient of lightness (sharp transitions), share of
                           edge pixels, fine detail left after a 3x3 blur, mean
                           lightness spread inside 8x8 blocks, share of flat blocks
     Step 4 compares A-D alone with A-D + E, + F and + E + F.

Paintings left out (listed with the reason in data/03_excluded.csv):
  - no image: the Met gives none, or the download failed;
  - black-and-white photo: 95% of pixels have Lab chroma below BW_CHROMA. The
    photo has no colour, so it says nothing about the palette (old museum photos,
    mostly miniatures and 18th-19th c. works);
  - object on a white background: more than WHITE_BG of the outer band (EDGE_BAND
    of each side) is near-white and colourless. The photo shows the object (frame,
    pendant ring) on a studio background, whose white would count as paint.
  Checked by eye on random samples (Dec 2026). Kept in, the model learned a
  shortcut ("black-and-white photo -> 18th-19th century") instead of colours.

Run:   python3 code/03_features.py      (from the repository root)

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import numpy as np
import pandas as pd
from matplotlib.colors import rgb_to_hsv

from helpers import CLEAN, EXCLUDED, FEATURES, IMAGES, load_image, set_seed

GREY_S = 0.15       # saturation below this = near-grey (no reliable hue)
DARK_V = 0.15       # value below this = near-black (no reliable hue)
N_HUE = 12          # hue slices of 360 / 12 = 30 degrees
EDGE = 10           # Lab lightness change per pixel above this = an edge pixel
BLOCK = 8           # px: side of the blocks for local texture
FLAT = 2            # lightness std below this inside a block = a flat block
BW_CHROMA = 4       # Lab chroma: 95th percentile below this = black-and-white photo
EDGE_BAND = 0.10    # share of height/width on each side checked for a white background
WHITE_BG = 0.5      # share of that band near-white (L > 85, chroma < 8) = studio background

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
    """Open, shrink and trim one image; return its pixels as an (h, w, 3) array in [0, 1]."""
    return np.asarray(load_image(path), dtype=float) / 255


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


def position_features(lab):
    """E. Where the light, red and warm areas are. lab: (h, w, 3) array."""
    h, w, _ = lab.shape
    feat = {}
    thirds = {"top": lab[: h // 3], "middle": lab[h // 3: 2 * h // 3], "bottom": lab[2 * h // 3:]}
    for part, region in thirds.items():
        for k, channel in enumerate("Lab"):
            feat[f"pos_{part}_{channel}"] = region[..., k].mean()
    centre = np.zeros((h, w), dtype=bool)
    centre[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    for k, channel in [(0, "L"), (2, "b")]:
        feat[f"pos_centre_minus_edge_{channel}"] = (lab[..., k][centre].mean()
                                                    - lab[..., k][~centre].mean())
    return feat


def texture_features(L):
    """F. How the paint surface looks in the photo. L: (h, w) lightness array."""
    gy, gx = np.gradient(L)
    grad = np.hypot(gx, gy)
    # 3x3 box blur by averaging the 9 shifted copies (borders: inner pixels only)
    blur = sum(L[1 + dy: L.shape[0] - 1 + dy, 1 + dx: L.shape[1] - 1 + dx]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    fine = L[1:-1, 1:-1] - blur
    hb, wb = L.shape[0] // BLOCK * BLOCK, L.shape[1] // BLOCK * BLOCK
    blocks = L[:hb, :wb].reshape(hb // BLOCK, BLOCK, wb // BLOCK, BLOCK).std(axis=(1, 3))
    return {"tex_gradient": grad.mean(), "tex_edges": (grad > EDGE).mean(),
            "tex_fine_detail": fine.std(), "tex_block_std": blocks.mean(),
            "tex_flat_blocks": (blocks < FLAT).mean()}


def image_features(rgb):
    """All features of one painting. rgb: (h, w, 3) array in [0, 1]."""
    h, w, _ = rgb.shape
    flat = rgb.reshape(-1, 3)
    lab = rgb_to_lab(flat).reshape(h, w, 3)
    return {**colour_features(flat), **position_features(lab),
            **texture_features(lab[..., 0])}


def photo_problem(rgb):
    """Why this photo cannot be used for colour, or None if it can. rgb: (h, w, 3)."""
    h, w, _ = rgb.shape
    lab = rgb_to_lab(rgb.reshape(-1, 3)).reshape(h, w, 3)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    if np.percentile(chroma, 95) < BW_CHROMA:
        return "black-and-white photo"
    dy, dx = round(h * EDGE_BAND), round(w * EDGE_BAND)
    band = np.ones((h, w), dtype=bool)
    band[dy: h - dy, dx: w - dx] = False
    white = (lab[..., 0] > 85) & (chroma < 8)
    if white[band].mean() > WHITE_BG:
        return "object on a white background"
    return None


def main():
    set_seed()
    paintings = pd.read_csv(CLEAN)
    rows, excluded = [], []
    for n, oid in enumerate(paintings["objectID"], 1):
        path = IMAGES / f"{oid}.jpg"
        if not path.exists():
            excluded.append({"objectID": oid, "reason": "no image"})
            continue
        rgb = load_pixels(path)
        problem = photo_problem(rgb)
        if problem:
            excluded.append({"objectID": oid, "reason": problem})
            continue
        rows.append({"objectID": oid, **image_features(rgb)})
        if n % 500 == 0:
            print(f"  {n}/{len(paintings)}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(FEATURES, index=False)
    excluded = pd.DataFrame(excluded)
    excluded.to_csv(EXCLUDED, index=False)
    print(f"{len(table)} paintings, {table.shape[1] - 1} features -> {FEATURES}")
    print(f"{len(excluded)} left out -> {EXCLUDED}:")
    print(excluded["reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
