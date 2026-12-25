# Can the colours of a painting predict when it was painted?

Advanced Data Analytics, HEC Lausanne, autumn 2026 — Elisa Querry

This project turns 5,615 public-domain paintings of the Metropolitan Museum of Art (dated 1000–1950, colour photos only) into colour, position and texture features, and asks machine-learning models to predict the year each was painted, testing on artists the model has never seen. Colour alone cuts the average error from 138 years (always guessing the median year) to 119 years, and adding texture brings it to 115; part of the signal reflects which collection a painting comes from, but colour still helps within European paintings alone.

## Install

```
pip install -r requirements.txt
```

## Run

One command runs everything, from the repository root:

| Version | Command | What it runs | Time |
|---|---|---|---|
| **Quick (recommended)** | `python3 main.py` | steps 4–5: models and figures, from the committed `data/03_features.csv` — no image download | ~1 min |
| Full | `python3 main.py --full` | steps 1–5: downloads the Met data and images again (~1.3 GB), then everything | ~3 h |

The quick version reproduces every number and figure in the paper. The full version
re-creates the data from the Met; their collection changes over time, so its numbers
can differ slightly from the paper.

The steps, if you want to run them one by one (in this order):

| Step | File | Produces | Time |
|---|---|---|---|
| 1 | `python3 code/01_get_data.py --images` | `data/01_paintings_metadata.csv`, `data/01_images/` | ~2–3 h (the Met API allows ~1 request/s) |
| 2 | `python3 code/02_clean.py` | `data/02_paintings_clean.csv` | < 1 min |
| 3 | `python3 code/03_features.py` (needs the images of step 1) | `data/03_features.csv`, `data/03_excluded.csv` (paintings left out, with the reason) | ~1 min (if the images are on a cloud-synced folder that offloads files, e.g. iCloud Desktop, much longer) |
| 4 | `python3 code/04_model.py` | `data/04_cv_scores.csv`, `data/04_test_score.csv`, `data/04_test_predictions.csv`, `data/04_importance.csv`, `data/04_diagnostics.csv`, `data/04_by_century.csv` | < 1 min |
| 5 | `python3 code/05_figures.py` | `figures/` (8 figure files, 4 LaTeX tables) | < 10 s |

Everything runs in the Nuvolos workspace; no other resource is needed. Tested on 25 December 2026: a fresh `git clone` in Nuvolos (Python 3.12, scikit-learn 1.8), `pip install -r requirements.txt` and `python3 main.py` ran all steps to the end.
`requirements.txt` pins the package versions the paper was produced with (scikit-learn 1.7.2). The Nuvolos test above was run before the versions were pinned, with scikit-learn 1.8: the test-set results and diagnostics were identical to the paper, and cross-validation scores differed by up to 2 years, because the newer version assigns artists to folds differently.

## Try it on any painting

`code/predict_date.py` estimates the year of **any photo of a painting**, including one from
outside the Met collection. The image does not need to be added to the data: the script
computes the same 50 features as the paper on it and uses the same model, trained on all
5,615 paintings (~10 s).

1. Save the painting as a `.jpg` or `.png` file anywhere on your computer (e.g. right-click
   the image on a museum website → *Save Image As…*). Keep it outside this folder, so it is
   not committed by mistake (images from other sites are often copyrighted).
2. Crop it to the painted surface: no frame, wall or white background.
3. From the repository root, give the script the path to the file. Put quotes around a path
   with spaces; several images can be given at once:

```
python3 code/predict_date.py ~/Desktop/"Girl with a Pearl Earring.jpeg"
```

Output:

```
Girl with a Pearl Earring.jpeg
  estimated year: about 1677
  likely range (80%): 1530 – 1873
  lightness 24/100 · warmth 7 · colourfulness 45 · fine detail 3.5
```

(Vermeer painted it around 1665.) The range contains the true year for 8 paintings out of
10, checked on artists the model never saw (`python3 code/check_range.py` reproduces this check, ~1 min). Expect an error of about a century on average;
the model knows nothing before 1000 or after about 1950, and warns about black-and-white
photos, for which its estimate is unreliable.

## Figures in the paper

| Paper | File in `figures/` |
|---|---|
| Figure 1 | `fig1_examples.png` |
| Figure 2 | `fig2_colour_by_century.png` |
| Figure 3 | `fig3_model_comparison.png` |
| Figure 4 | `fig4_predicted_vs_true.png` |
| Figure 5 (left, right) | `fig6_importance.png`, `fig7_importance_all.png` |
| Figure 6 | `fig5_error_by_century.png` |
| Figure 7 | `fig8_prediction_spread.png` |
| Tables 1–4 | `tab_cleaning.tex`, `tab_cv.tex`, `tab_test.tex`, `tab_by_century.tex` |

## Data

The Metropolitan Museum of Art Open Access collection, through its public API
(https://metmuseum.github.io/). Licence: Creative Commons Zero (CC0).
The tables made by each step are committed in `data/`. The images (~1 GB) and raw
downloads are not: step 1 downloads them again. The four images shown in figure 1
are committed in `data/examples/`, so step 5 runs without the download.

## Contents

- `paper.pdf` — the research paper
- [Video presentation](https://youtu.be/YdODrGmKcNc) — the recorded presentation, on YouTube
- `main.py` — runs the steps in order (quick or full version)
- `code/` — one file per stage; shared functions in `helpers.py`; `predict_date.py` dates a new image; `check_range.py` checks its range
- `data/` — the data, or the script that fetches it
- `figures/` — every figure in the paper, made by `05_figures.py`
