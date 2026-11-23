"""
Paths and constants shared by every module and notebook in the project.

Anything that more than one file needs (where the data lives, the H3
resolution, the file names of the processed data) is defined here once.
"""

from pathlib import Path

# This file is src/altscore/config.py, so the project root is three levels up.
ROOT = Path(__file__).resolve().parents[2]

# Folders
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

# Raw files
MOBILITY_PATH = RAW / "mobility_data.parquet"
TRAIN_PATH = RAW / "train.csv"
TEST_PATH = RAW / "test.csv"
OSM_PBF_URL = "https://download.geofabrik.de/south-america/ecuador-latest.osm.pbf"
OSM_PBF_PATH = RAW / "osm" / "ecuador-latest.osm.pbf"

# Processed files (built by data_pipeline.py and osm_features.py)
PINGS_HEX_PATH = PROCESSED / "pings_hex.parquet"
VOLUME_PATH = PROCESSED / "volume_features.parquet"
BEHAVIOR_PATH = PROCESSED / "behavior_features.parquet"
OSM_POIS_PATH = PROCESSED / "osm_pois.parquet"
OSM_FEATURES_PATH = PROCESSED / "osm_features.parquet"

# H3 resolution used for every hex in the project (train.csv / test.csv use it too)
RESOLUTION = 8
