"""
main.py — Main script: runs the whole project with one command.

Two versions:

  python3 main.py            QUICK (recommended, about 1 minute)
                                Runs steps 4 and 5 only: the models and the figures.
                                They start from data/03_features.csv, which is in the
                                repository, so no image needs to be downloaded.

  python3 main.py --full     FULL (about 3 hours, ~1.3 GB of downloads)
                                Runs steps 1 to 5: downloads the Met metadata and
                                images again, cleans, computes the image features,
                                then the models and the figures. The Met collection
                                changes over time, so the numbers may differ slightly
                                from the paper, which uses the committed data.

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

QUICK = [["code/04_model.py"], ["code/05_figures.py"]]
FULL = [["code/01_get_data.py", "--images"], ["code/02_clean.py"],
        ["code/03_features.py"]] + QUICK

# Files the quick version needs; they are committed in the repository.
NEEDED = ["data/02_paintings_clean.csv", "data/03_features.csv"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true",
                        help="run steps 1-5, downloading the images again (about 3 hours)")
    full = parser.parse_args().full
    os.chdir(ROOT)   # every step uses paths relative to the repository root

    if not full:
        missing = [f for f in NEEDED if not Path(f).exists()]
        if missing:
            sys.exit(f"Missing {', '.join(missing)}: run  python3 main.py --full")

    steps = FULL if full else QUICK
    print(f"{'FULL' if full else 'QUICK'} version: {len(steps)} steps\n")
    start = time.time()
    for n, step in enumerate(steps, 1):
        print(f"=== [{n}/{len(steps)}] python3 {' '.join(step)}", flush=True)
        t = time.time()
        subprocess.run([sys.executable, *step], check=True)   # stops at the first error
        print(f"    done in {time.time() - t:.0f} s\n", flush=True)
    print(f"All steps done in {(time.time() - start) / 60:.1f} min. "
          f"Results in data/04_*.csv, figures in figures/.")


if __name__ == "__main__":
    main()
