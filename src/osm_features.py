"""
OpenStreetMap features per H3 hex (resolution 8).

Idea: what is around a hex says something about its cost of living.
Banks, cafes and malls tend to cluster in high-income areas, while small
neighborhood shops and markets are more common in lower-income ones.

Pipeline:
1. Download the Ecuador extract (.osm.pbf) from Geofabrik once.
2. Read it directly with DuckDB (spatial extension, ST_ReadOSM), keeping only
   objects with the tags we care about (amenity, shop, tourism, leisure,
   office, building).
3. Give every object a single point:
   - nodes already have lat/lon;
   - ways (polygons such as buildings or malls) only list node ids, so we use
     the location of their FIRST node. At resolution 8 (~460 m edge) that is
     close enough and much cheaper than computing a real centroid.
4. Map each point to a category and to its H3 cell (res 8).
5. Count per hex, both inside the hex and in its neighborhood
   (the hex + its 6 neighbors), because POIs are sparse and a single hex
   is often empty.

Usage (from the repo root):
    uv run python src/osm_features.py
Output:
    data/processed/osm_features.parquet  (one row per hex_id in train + test)

Note: OSM is today's map, while the pings are from 2019-2023. The kind of
places in a neighborhood changes slowly, so it is a reasonable proxy.
"""

from pathlib import Path
import urllib.request

import duckdb
import h3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PBF_URL = "https://download.geofabrik.de/south-america/ecuador-latest.osm.pbf"
PBF_PATH = ROOT / "data" / "raw" / "osm" / "ecuador-latest.osm.pbf"
POIS_PATH = ROOT / "data" / "processed" / "osm_pois.parquet"
OUT_PATH = ROOT / "data" / "processed" / "osm_features.parquet"
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
TEST_PATH = ROOT / "data" / "raw" / "test.csv"

RESOLUTION = 8

# Category rules, checked in order: the first match wins.
# Each rule is (category, tag key, list of values or None = any value).
CATEGORY_RULES = [
    ("restaurant", "amenity", ["restaurant"]),
    ("fast_food", "amenity", ["fast_food", "food_court"]),
    ("cafe_bar", "amenity", ["cafe", "bar", "pub", "ice_cream", "nightclub"]),
    ("bank", "amenity", ["bank", "atm", "bureau_de_change"]),
    ("pharmacy", "amenity", ["pharmacy"]),
    ("health", "amenity", ["hospital", "clinic", "doctors", "dentist"]),
    ("education", "amenity", ["school", "kindergarten", "university", "college"]),
    ("worship", "amenity", ["place_of_worship"]),
    ("fuel", "amenity", ["fuel"]),
    ("market", "amenity", ["marketplace"]),
    ("supermarket", "shop", ["supermarket"]),
    ("mall", "shop", ["mall", "department_store"]),
    ("small_shop", "shop", ["convenience", "kiosk", "general", "greengrocer",
                            "butcher", "bakery", "variety_store"]),
    ("fashion_beauty", "shop", ["clothes", "shoes", "jewelry", "cosmetics",
                                "beauty", "hairdresser", "optician"]),
    ("other_shop", "shop", None),
    ("hotel", "tourism", ["hotel", "hostel", "guest_house", "apartment", "motel"]),
    ("sport", "leisure", ["fitness_centre", "sports_centre", "swimming_pool",
                          "golf_course"]),
    ("park", "leisure", ["park", "garden", "playground"]),
    ("office", "office", None),
    ("apartments", "building", ["apartments"]),
    ("house", "building", ["house", "detached", "semidetached_house",
                           "terrace", "residential"]),
    ("other_building", "building", None),
]
CATEGORIES = list(dict.fromkeys(rule[0] for rule in CATEGORY_RULES))
TAG_KEYS = sorted({rule[1] for rule in CATEGORY_RULES})

# Groups used for ratio features.
HIGH_END = ["restaurant", "cafe_bar", "bank", "mall", "hotel", "sport",
            "office", "fashion_beauty"]
BASIC = ["small_shop", "market", "fast_food"]
BUILDINGS = ["apartments", "house", "other_building"]


def download_pbf():
    """Download the Ecuador extract once (~200 MB)."""
    if PBF_PATH.exists():
        return
    PBF_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {PBF_URL} ...")
    tmp = PBF_PATH.with_suffix(".part")
    urllib.request.urlretrieve(PBF_URL, tmp)
    tmp.rename(PBF_PATH)


def category_sql():
    """Build a SQL CASE expression that turns tags into one category."""
    lines = []
    for category, key, values in CATEGORY_RULES:
        tag = f"tags['{key}']"
        if values is None:
            condition = f"{tag} IS NOT NULL"
        else:
            quoted = ", ".join(f"'{v}'" for v in values)
            condition = f"{tag} IN ({quoted})"
        lines.append(f"WHEN {condition} THEN '{category}'")
    return "CASE " + " ".join(lines) + " END"


def extract_pois(con):
    """Read the .pbf with DuckDB and save one point per tagged object."""
    if POIS_PATH.exists():
        return
    has_any_tag = " OR ".join(f"tags['{k}'] IS NOT NULL" for k in TAG_KEYS)
    pbf = PBF_PATH.as_posix()
    con.sql(f"""
        CREATE OR REPLACE TABLE tagged AS
        SELECT kind, id, lat, lon, refs[1] AS first_ref, {category_sql()} AS category
        FROM ST_ReadOSM('{pbf}')
        WHERE kind IN ('node', 'way') AND ({has_any_tag})
    """)
    # Ways have no coordinates: look up the location of their first node.
    # Only the nodes we actually need are kept, to save memory.
    con.sql(f"""
        CREATE OR REPLACE TABLE needed_nodes AS
        SELECT id, lat, lon
        FROM ST_ReadOSM('{pbf}')
        WHERE kind = 'node'
          AND id IN (SELECT first_ref FROM tagged WHERE kind = 'way')
    """)
    POIS_PATH.parent.mkdir(parents=True, exist_ok=True)
    con.sql(f"""
        COPY (
            SELECT t.category,
                   COALESCE(t.lat, n.lat) AS lat,
                   COALESCE(t.lon, n.lon) AS lon
            FROM tagged t
            LEFT JOIN needed_nodes n ON t.kind = 'way' AND n.id = t.first_ref
            WHERE t.category IS NOT NULL
              AND COALESCE(t.lat, n.lat) IS NOT NULL
        ) TO '{POIS_PATH.as_posix()}' (FORMAT parquet)
    """)


def build_features(pois, hex_ids):
    """Count POIs per category, inside each hex and in its neighborhood."""
    pois = pois.copy()
    pois["cell"] = [h3.latlng_to_cell(lat, lon, RESOLUTION)
                    for lat, lon in zip(pois["lat"], pois["lon"])]

    # Only the cells we need: every target hex plus its 6 neighbors.
    neighborhood = {hx: h3.grid_disk(hx, 1) for hx in hex_ids}
    needed = set().union(*neighborhood.values())
    counts = (pois[pois["cell"].isin(needed)]
              .groupby(["cell", "category"]).size()
              .unstack(fill_value=0)
              .reindex(columns=CATEGORIES, fill_value=0))

    def sum_cells(cells):
        present = [c for c in cells if c in counts.index]
        if not present:
            return pd.Series(0, index=CATEGORIES)
        return counts.loc[present].sum()

    rows = []
    for hx in hex_ids:
        own = counts.loc[hx] if hx in counts.index else pd.Series(0, index=CATEGORIES)
        near = sum_cells(neighborhood[hx])
        row = {"hex_id": hx}
        row.update({f"osm_{c}": int(own[c]) for c in CATEGORIES})
        row.update({f"osm_nb_{c}": int(near[c]) for c in CATEGORIES})
        rows.append(row)
    feats = pd.DataFrame(rows)

    # Summary and ratio features, computed on the neighborhood (more stable).
    nb = lambda cols: feats[[f"osm_nb_{c}" for c in cols]].sum(axis=1)
    poi_cols = [c for c in CATEGORIES if c not in BUILDINGS]
    feats["osm_nb_total_poi"] = nb(poi_cols)
    feats["osm_nb_total_buildings"] = nb(BUILDINGS)
    # +1 avoids dividing by zero in empty areas.
    feats["osm_nb_high_end_share"] = nb(HIGH_END) / (feats["osm_nb_total_poi"] + 1)
    feats["osm_nb_high_vs_basic"] = (nb(HIGH_END) + 1) / (nb(BASIC) + 1)
    feats["osm_nb_apartment_share"] = (feats["osm_nb_apartments"]
                                       / (feats["osm_nb_total_buildings"] + 1))
    return feats


def main():
    download_pbf()
    con = duckdb.connect()
    con.sql("INSTALL spatial; LOAD spatial;")
    extract_pois(con)
    pois = pd.read_parquet(POIS_PATH)
    print(f"POIs extracted: {len(pois):,}")

    hex_ids = pd.concat([pd.read_csv(TRAIN_PATH)["hex_id"],
                         pd.read_csv(TEST_PATH)["hex_id"]]).unique()
    feats = build_features(pois, hex_ids)
    feats.to_parquet(OUT_PATH, index=False)

    covered = (feats["osm_nb_total_poi"] > 0).mean()
    print(f"Saved {len(feats)} hexes to {OUT_PATH}")
    print(f"Hexes with at least one POI in their neighborhood: {covered:.0%}")


if __name__ == "__main__":
    main()
