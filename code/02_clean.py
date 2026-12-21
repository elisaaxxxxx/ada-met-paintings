"""
02_clean.py — Clean the metadata.

Loads data/01_paintings_metadata.csv (9,070 Open Access paintings, from 01_get_data.py)
and keeps the paintings that suit the question "can a painting's colours predict
when it was painted?".

Rules (chosen 1 Dec 2026):
  1. Flat painted works only: paintings, scrolls, album leaves, miniatures,
     manuscript folios, screens, fans, thangkas. Drawings, prints, photographs
     and decorated objects (snuffboxes, jars, instruments, sculpture...) are
     dropped: their colours are not a painter's palette.
  2. A precise date: the Met's date range (objectEndDate - objectBeginDate)
     is at most MAX_RANGE years.
  3. From MIN_YEAR onwards: earlier centuries have too few paintings to learn from.

The target is the midpoint of the date range. Saves data/02_paintings_clean.csv,
and the number of paintings kept by each rule in data/02_cleaning_steps.csv.

Run:   python3 code/02_clean.py      (from the repository root)

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import pandas as pd

from helpers import CLEAN, CLEANING_STEPS, METADATA, set_seed

MAX_RANGE = 50      # years: widest date range kept
MIN_YEAR = 1000     # earliest date midpoint kept

# Words that mark an object name as *not* a flat painting (matched as whole
# words, case-insensitive, singular or plural). Object names are free text.
NOT_PAINTING = [
    "drawing", "print", "engraving", "lithograph", "photograph", "daguerreotype",   # other media
    "snuffbox", "box", "souvenir", "jar", "pot", "tray", "rack", "bellows", "palette",  # objects
    "statuette", "bust", "relief", "sculpture", "corbel", "plaque", "medallion",      # sculpture
    "pendant", "bead", "necklace", "ornament", "crown", "staff head", "panagiarion", "inrō",
    "harpsichord", "virginal", "organ", "claviorganum", "clavicytherium",               # instruments
    "pistol", "blunderbuss",                                                          # arms
    "coffin", "stela", "stele", "tomb slab", "offering table", "shrine",              # funerary
    "writing tablet", "coverlet", "textile", "shell", "dummy board", "frame", "mosaic",
]

ARTIST_COLS = ["artist", "artistBio", "artistNationality", "artistGender",
               "artistBeginDate", "artistEndDate"]

pd.set_option("display.width", 120)


def tidy_text(df):
    """Collapse line breaks and repeated spaces; empty strings become missing."""
    text_cols = df.select_dtypes("object").columns
    for col in text_cols:
        df[col] = (df[col].str.replace(r"\s+", " ", regex=True).str.strip()
                          .replace("", pd.NA))
    return df


def tidy_multi(value):
    """For several artists the Met joins fields with '|', leaving empty pieces
    such as '|' when a value is blank; '9999' codes an unknown death year.
    Remove both."""
    if pd.isna(value):
        return pd.NA
    parts = [p.strip() for p in str(value).split("|")]
    parts = [p for p in parts if p and p != "9999"]
    return "|".join(parts) if parts else pd.NA


def tidy_artists(df):
    for col in ARTIST_COLS:
        df[col] = df[col].map(tidy_multi)
    df["nArtists"] = df["artist"].str.count(r"\|").add(1).astype("Int64").fillna(0).astype(int)
    return df


def is_flat_painting(df):
    pattern = r"\b(?:" + "|".join(NOT_PAINTING) + r")s?\b"
    return ~df["objectName"].str.lower().str.contains(pattern, regex=True, na=False)


def main():
    set_seed()
    df = pd.read_csv(METADATA)
    print(f"loaded {len(df)} paintings, {df['objectID'].nunique()} unique IDs")

    df = tidy_artists(tidy_text(df))
    print("\nnumber of artists per painting:")
    print(df["nArtists"].value_counts().sort_index().to_string())

    # Rule 1: flat painted works
    flat = is_flat_painting(df)
    print("\ndropped object names (rule 1):")
    print(df.loc[~flat, "objectName"].value_counts().to_string())

    # Rules 2 and 3: a precise date from MIN_YEAR onwards
    df["dateRange"] = df["objectEndDate"] - df["objectBeginDate"]
    df["dateMid"] = (df["objectBeginDate"] + df["objectEndDate"]) / 2
    precise = df["dateRange"].between(0, MAX_RANGE)
    recent = df["dateMid"] >= MIN_YEAR

    steps = pd.DataFrame({
        "rule": ["start", "flat painted works", f"date range <= {MAX_RANGE} years",
                 f"midpoint >= {MIN_YEAR}"],
        "kept": [len(df), flat.sum(), (flat & precise).sum(), (flat & precise & recent).sum()],
    })
    steps["dropped"] = -steps["kept"].diff().fillna(0).astype(int)
    print("\n" + steps.to_string(index=False))
    steps.to_csv(CLEANING_STEPS, index=False)

    clean = df[flat & precise & recent].copy()
    clean["century"] = (clean["dateMid"] // 100 * 100).astype(int)

    main_deps = ["Asian Art", "European Paintings", "The American Wing"]
    dept = clean["department"].where(clean["department"].isin(main_deps), "Other")
    print("\npaintings kept, by century and department:")
    print(pd.crosstab(clean["century"], dept, margins=True).to_string())

    clean = clean.sort_values("objectID")
    out = CLEAN
    clean.to_csv(out, index=False)
    print(f"\nsaved {len(clean)} rows, {clean.shape[1]} columns -> {out}")


if __name__ == "__main__":
    main()
