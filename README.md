# Can the colours of a painting predict when it was painted?

Advanced Data Analytics, HEC Lausanne, autumn 2026 — Elisa Querry

<!-- TODO: two sentences on what the project does and what it finds. -->

## Install

```
pip install -r requirements.txt
```

## Run, in this order (from the repository root)

| Step | File | Produces | Time |
|---|---|---|---|
| 1 | `python3 code/01_get_data.py` (add `--images` for the images) | `data/01_paintings_metadata.csv`, `data/01_images/` | ~3 min (+ images: ~2–3 h) |
| 2 | `python3 code/02_clean.py` | `data/02_paintings_clean.csv` | < 1 min |
| 3 | `python3 code/03_features.py` | `data/03_features.csv` | ~1 min |
| 4 | `python3 code/04_model.py` | `data/04_cv_scores.csv`, `data/04_test_score.csv`, `data/04_test_predictions.csv`, `data/04_importance.csv` | < 1 min |
| 5 | `python3 code/05_figures.py` | `figures/` (6 figures) | < 10 s |

Everything runs in the Nuvolos workspace; no other resource is needed. <!-- TODO: confirm (Requirement 4.24) -->

## Data

The Metropolitan Museum of Art Open Access collection, through its public API
(https://metmuseum.github.io/). Licence: Creative Commons Zero (CC0).
The metadata table is committed in `data/`. The images (~1–2 GB) are not committed:
step 1 downloads them again.

## Contents

- `paper.pdf` — the research paper
- `recording.mp4` — the presentation <!-- or a link, if the file is too large -->
- `code/` — one file per stage; shared functions in `helpers.py`
- `data/` — the data, or the script that fetches it
- `figures/` — every figure in the paper, made by `05_figures.py`
