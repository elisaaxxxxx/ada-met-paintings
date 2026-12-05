"""
01_get_data.py — List every Met painting with an Open Access image.

Reproduces the website search (9,070 results on 1 Dec 2026)
    https://www.metmuseum.org/art/collection/search?material=Paintings&showOnly=openAccess
  1. downloads the Met Open Access CSV (whole collection, ~340 MB) if absent;
  2. lists all paintings with an image (API search, run once per department,
     because one search returns at most 10,000 results);
  3. keeps those the CSV marks as public domain (= Open Access);
  4. saves the table to data/01_paintings_metadata.csv;
  5. with --images: fetches each painting's API record for its image URL
     and downloads the image (web-large size, ~800 px) to data/01_images/.

Data: The Metropolitan Museum of Art Open Access, CC0 licence
      https://metmuseum.github.io/  ·  https://github.com/metmuseum/openaccess

Run:   python3 code/01_get_data.py            (metadata table, ~3 min)
       python3 code/01_get_data.py --images   (+ images, ~1–2 GB, ~2–3 h: the API
                                               allows only ~1 record request per second)
The image step can be stopped and restarted: it skips what is already saved.

Written with Claude (Anthropic) — declare in the appendix (Requirements 5.2, 6.6).
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from helpers import IMAGES as IMG, METADATA as OUT_CSV, RAW

API = "https://collectionapi.metmuseum.org/public/collection"
CSV_URL = "https://media.githubusercontent.com/media/metmuseum/openaccess/master/MetObjects.csv"
MET_CSV = RAW / "MetObjects.csv"              # whole collection (not committed: too large)
OBJECTS_FILE = RAW / "objects.jsonl"          # API records, one JSON per line (cache)
PAUSE = 0.05                                  # pause between search pages
WORKERS = 8                                   # parallel image downloads
API_PAUSE = 0.7                               # s between API record requests: the Met
                                              # answers 403 above ~1-2 requests/s (tested 2 Dec 2026)

COLUMNS = {"Object ID": "objectID", "Title": "title",
           "Artist Display Name": "artist", "Artist Display Bio": "artistBio",
           "Artist Nationality": "artistNationality", "Artist Gender": "artistGender",
           "Artist Begin Date": "artistBeginDate", "Artist End Date": "artistEndDate",
           "Culture": "culture", "Period": "period", "Dynasty": "dynasty",
           "Object Date": "objectDate", "Object Begin Date": "objectBeginDate",
           "Object End Date": "objectEndDate", "Department": "department",
           "Object Name": "objectName", "Classification": "classification",
           "Medium": "medium", "Dimensions": "dimensions", "Country": "country",
           "Region": "region", "City": "city", "Credit Line": "creditLine",
           "AccessionYear": "accessionYear", "Object Number": "accessionNumber",
           "Is Highlight": "isHighlight", "Gallery Number": "galleryNumber",
           "Tags": "tags", "Link Resource": "objectURL"}

session = requests.Session()
session.headers["User-Agent"] = "Student research project (Advanced Data Analytics)"


def get_json(url, params=None, tries=5):
    """GET a JSON page, retrying on network errors and HTTP 429/5xx."""
    for attempt in range(tries):
        try:
            r = session.get(url, params=params, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429, 500, 502, 503, 504):   # 403 = rate limit
                raise requests.HTTPError(r.status_code)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    return None


def download_met_csv():
    """Download the Met Open Access CSV once."""
    if MET_CSV.exists():
        return
    print("downloading MetObjects.csv (~340 MB)...", flush=True)
    with session.get(CSV_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with MET_CSV.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def search_ids(**filters):
    """All object IDs for one search, paging through 500 at a time."""
    ids, offset, limit = [], 0, 500
    while True:
        page = get_json(f"{API}/v1.1/search",
                        {"medium": "Paintings", "hasImages": "true",
                         "offset": offset, "limit": limit, **filters})
        if not page or not page.get("objectIDs"):
            return ids
        ids += page["objectIDs"]
        offset += limit
        time.sleep(PAUSE)
        if offset >= page.get("total", 0):
            return ids


def painting_ids():
    """IDs of all paintings with an image, merged over every department."""
    ids = set()
    for dep in get_json(f"{API}/v1/departments")["departments"]:
        ids.update(search_ids(departmentId=dep["departmentId"]))
    total = get_json(f"{API}/v1.1/search",
                     {"medium": "Paintings", "hasImages": "true", "limit": 1})["total"]
    print(f"search: {len(ids)} paintings with an image (API reports {total})")
    return ids


def build_table(ids):
    """Keep the public-domain paintings; save the metadata table."""
    df = pd.read_csv(MET_CSV, low_memory=False, usecols=list(COLUMNS) + ["Is Public Domain"])
    keep = df["Object ID"].isin(ids) & df["Is Public Domain"].eq(True)
    table = (df.loc[keep, list(COLUMNS)].rename(columns=COLUMNS)
               .drop_duplicates("objectID").sort_values("objectID"))
    for col in ["artistNationality", "artistBeginDate", "artistEndDate", "artistGender"]:
        table[col] = table[col].astype("string").str.strip()   # CSV pads these fields
    table.to_csv(OUT_CSV, index=False)
    print(f"kept {len(table)} open-access paintings -> {OUT_CSV}")
    return table


def fetch_records(ids):
    """Fetch API records (for image URLs) one by one; cache in objects.jsonl."""
    recs = {}
    if OBJECTS_FILE.exists():
        with OBJECTS_FILE.open() as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    recs[rec["objectID"]] = rec
    todo = [i for i in ids if i not in recs]
    print(f"records: {len(ids) - len(todo)} cached, {len(todo)} to fetch")
    with OBJECTS_FILE.open("a") as f:
        for n, oid in enumerate(todo, 1):
            rec = get_json(f"{API}/v1/objects/{oid}")
            time.sleep(API_PAUSE)
            if rec and "objectID" in rec:
                recs[rec["objectID"]] = rec
                f.write(json.dumps(rec) + "\n")
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
                f.flush()
    return recs


def download_images(table):
    """Download each painting's web-large image to data/01_images/<objectID>.jpg."""
    IMG.mkdir(parents=True, exist_ok=True)
    ids = [i for i in table["objectID"] if not (IMG / f"{i}.jpg").exists()]
    recs = fetch_records(ids)
    todo = [(i, recs[i]["primaryImageSmall"]) for i in ids
            if recs.get(i, {}).get("primaryImageSmall")]
    print(f"images: {len(todo)} to download")

    def save(item):
        oid, url = item
        try:
            r = session.get(url, timeout=60)
            if r.ok:
                (IMG / f"{oid}.jpg").write_bytes(r.content)
        except requests.RequestException:
            pass  # missing images are counted below; rerun to retry

    with ThreadPoolExecutor(WORKERS) as pool:
        for n, _ in enumerate(pool.map(save, todo), 1):
            if n % 500 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    missing = [i for i in table["objectID"] if not (IMG / f"{i}.jpg").exists()]
    print(f"images missing after download: {len(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="also download the images")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    download_met_csv()
    table = build_table(painting_ids())
    if args.images:
        download_images(table)
