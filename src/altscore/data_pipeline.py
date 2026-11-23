"""
Shared data files used by the notebooks.

Each `ensure_*` function checks whether its file exists, builds it only if it
is missing, and returns its path. Every notebook calls these functions instead
of hardcoding paths, so any notebook can run on its own, in any order, and the
logic that builds each file lives in one place.

Usage from a notebook:
    from altscore.data_pipeline import ensure_pings_hex
    processed_hex_path = ensure_pings_hex()
"""

import duckdb
import pandas as pd

from altscore import osm_features
from altscore.config import (BEHAVIOR_PATH, MOBILITY_PATH, OSM_FEATURES_PATH, OSM_POIS_PATH,
                    PINGS_HEX_PATH, RESOLUTION, TEST_PATH, TRAIN_PATH, VOLUME_PATH)


def _write_atomically(path, build):
    """Build into a temporary file and rename it at the end.

    If a long build is interrupted, no half-written file is left behind that
    the existence check would later mistake for a finished one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    tmp.unlink(missing_ok=True)
    build(tmp.as_posix())
    tmp.replace(path)


def ensure_pings_hex():
    """Pings with their H3 hex (resolution 8). The slowest step: ~13 minutes."""
    if not PINGS_HEX_PATH.exists():
        con = duckdb.connect()
        con.sql("INSTALL h3 FROM community; LOAD h3;")
        _write_atomically(PINGS_HEX_PATH, lambda out: con.sql(f"""
            COPY (SELECT h3_latlng_to_cell_string(lat, lon, {RESOLUTION}) AS hex_id,
                         device_id, timestamp
                  FROM '{MOBILITY_PATH.as_posix()}')
            TO '{out}' (FORMAT parquet)"""))
    return PINGS_HEX_PATH.as_posix()


def ensure_volume_features():
    """Activity per hex: total pings, distinct devices and pings per device."""
    if not VOLUME_PATH.exists():
        pings = ensure_pings_hex()
        con = duckdb.connect()
        _write_atomically(VOLUME_PATH, lambda out: con.sql(f"""
            COPY (SELECT hex_id,
                         COUNT(*) AS pings,
                         COUNT(DISTINCT device_id) AS devices,
                         pings / devices AS pings_per_device
                  FROM '{pings}'
                  GROUP BY hex_id)
            TO '{out}' (FORMAT parquet)"""))
    return VOLUME_PATH.as_posix()


def ensure_osm_features():
    """OSM place counts per hex. The first run downloads the Ecuador map (~200 MB)."""
    if not (OSM_FEATURES_PATH.exists() and OSM_POIS_PATH.exists()):
        osm_features.main()
    return OSM_FEATURES_PATH.as_posix()


def ensure_osm_pois():
    """One point per OSM place, built together with the OSM features."""
    ensure_osm_features()
    return OSM_POIS_PATH.as_posix()


def ensure_behavior_features():
    """Device behavior per hex: activity, returning and frequent visitors, days."""
    if not BEHAVIOR_PATH.exists():
        pings = ensure_pings_hex()
        target_hexes = pd.concat([pd.read_csv(TRAIN_PATH)[["hex_id"]],
                                  pd.read_csv(TEST_PATH)[["hex_id"]]])
        con = duckdb.connect()
        con.register("target_hexes", target_hexes)
        # Total pings per device use every ping; days per device only the target hexes.
        # Ecuador is UTC-5, so timestamps are shifted 5 hours before cutting days.
        _write_atomically(BEHAVIOR_PATH, lambda out: con.sql(f"""
            COPY (
                WITH device_totals AS (
                    SELECT device_id, COUNT(*) AS total_pings
                    FROM '{pings}'
                    GROUP BY device_id
                ),
                hex_device AS (
                    SELECT hex_id, device_id,
                           COUNT(DISTINCT (timestamp - 5 * 3600) // 86400) AS days
                    FROM '{pings}'
                    WHERE hex_id IN (SELECT hex_id FROM target_hexes)
                    GROUP BY hex_id, device_id
                )
                SELECT hd.hex_id,
                       MEDIAN(dt.total_pings) AS device_activity,
                       AVG(CASE WHEN hd.days >= 2 THEN 1 ELSE 0 END) AS returning_share,
                       AVG(CASE WHEN hd.days >= 10 THEN 1 ELSE 0 END) AS frequent_share,
                       MEDIAN(hd.days) AS median_days
                FROM hex_device hd
                JOIN device_totals dt USING (device_id)
                GROUP BY hd.hex_id
            ) TO '{out}' (FORMAT parquet)"""))
    return BEHAVIOR_PATH.as_posix()
