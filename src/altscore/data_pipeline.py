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

import calendar
import datetime

import duckdb
import pandas as pd

from altscore import osm_features
from altscore.config import (BEHAVIOR_PATH, COVID_PATH, DWELL_PATH, TIME_PATH, UTC_OFFSET_SECONDS, MOBILITY_PATH, OSM_FEATURES_PATH, OSM_POIS_PATH,
                    PING_SAMPLE_PATH, PING_SAMPLE_SIZE, PINGS_HEX_PATH, RESOLUTION, SAMPLE_SEED, TEST_PATH, TRAIN_PATH, VOLUME_PATH)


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


def ensure_ping_sample():
    """Fixed random sample of ping coordinates, so the city centers are reproducible."""
    if not PING_SAMPLE_PATH.exists():
        con = duckdb.connect()
        _write_atomically(PING_SAMPLE_PATH, lambda out: con.sql(f"""
            COPY (SELECT lat, lon
                  FROM '{MOBILITY_PATH.as_posix()}'
                  USING SAMPLE reservoir({PING_SAMPLE_SIZE} ROWS) REPEATABLE ({SAMPLE_SEED}))
            TO '{out}' (FORMAT parquet)"""))
    return PING_SAMPLE_PATH.as_posix()


def _target_hexes():
    """Every hex of train and test, one row per hex."""
    return pd.concat([pd.read_csv(TRAIN_PATH)[["hex_id"]],
                      pd.read_csv(TEST_PATH)[["hex_id"]]]).drop_duplicates()


def ensure_time_features():
    """Distinct devices per hex, hour of the day and weekday/weekend (local time).

    Counting distinct devices instead of pings keeps a few overactive devices from
    dominating the profile. Hours and weekdays use Ecuador time (UTC-5), computed with
    integer arithmetic on the unix timestamp (1970-01-01 was a Thursday).
    """
    if not TIME_PATH.exists():
        pings = ensure_pings_hex()
        con = duckdb.connect()
        con.register("target_hexes", _target_hexes())
        _write_atomically(TIME_PATH, lambda out: con.sql(f"""
            COPY (
                WITH local AS (
                    SELECT hex_id, device_id,
                           CAST(timestamp AS BIGINT) - {UTC_OFFSET_SECONDS} AS ts
                    FROM '{pings}'
                    WHERE hex_id IN (SELECT hex_id FROM target_hexes)
                )
                SELECT hex_id,
                       (ts % 86400) // 3600 AS hour,
                       ((ts // 86400) + 3) % 7 >= 5 AS weekend,
                       COUNT(DISTINCT device_id) AS devices
                FROM local
                GROUP BY ALL
            ) TO '{out}' (FORMAT parquet)"""))
    return TIME_PATH.as_posix()


# A visit ends when the device appears in another hex or when the gap between two pings
# in the same hex is longer than this. Dwell time is capped so one forgotten phone does not
# count as a day-long visit.
VISIT_GAP_SECONDS = 3600
DWELL_CAP_SECONDS = 8 * 3600
LONG_VISIT_SECONDS = 1800
DWELL_BUCKETS = 16


def ensure_dwell_features():
    """Visits per hex and how long they last.

    A visit is a run of consecutive pings of one device in the same hex. The window
    functions run on devices split into DWELL_BUCKETS groups, so memory stays low. Each
    group returns sums per hex, which are added up at the end.
    """
    if not DWELL_PATH.exists():
        pings = ensure_pings_hex()
        con = duckdb.connect()
        con.register("target_hexes", _target_hexes())

        def build(out):
            parts = []
            for bucket in range(DWELL_BUCKETS):
                parts.append(con.sql(f"""
                    WITH p AS (
                        SELECT device_id, hex_id, CAST(timestamp AS BIGINT) AS ts
                        FROM '{pings}'
                        WHERE hash(device_id) % {DWELL_BUCKETS} = {bucket}
                    ),
                    marked AS (
                        SELECT *,
                               CASE WHEN hex_id = LAG(hex_id) OVER w
                                         AND ts - LAG(ts) OVER w <= {VISIT_GAP_SECONDS}
                                    THEN 0 ELSE 1 END AS new_visit
                        FROM p
                        WINDOW w AS (PARTITION BY device_id ORDER BY ts)
                    ),
                    numbered AS (
                        SELECT *, SUM(new_visit) OVER (PARTITION BY device_id ORDER BY ts
                                                       ROWS UNBOUNDED PRECEDING) AS visit_id
                        FROM marked
                    ),
                    visits AS (
                        SELECT hex_id, COUNT(*) AS n_pings, MAX(ts) - MIN(ts) AS dwell
                        FROM numbered
                        GROUP BY device_id, visit_id, hex_id
                    )
                    SELECT hex_id,
                           COUNT(*) AS visits,
                           SUM(CASE WHEN n_pings >= 2 THEN 1 ELSE 0 END) AS multi_visits,
                           SUM(CASE WHEN dwell >= {LONG_VISIT_SECONDS} THEN 1 ELSE 0 END) AS long_visits,
                           SUM(LEAST(dwell, {DWELL_CAP_SECONDS})) AS dwell_seconds
                    FROM visits
                    WHERE hex_id IN (SELECT hex_id FROM target_hexes)
                    GROUP BY hex_id""").df())
            totals = pd.concat(parts).groupby("hex_id").sum()
            totals["dwell_mean_min"] = totals["dwell_seconds"] / totals["visits"] / 60
            totals["multi_share"] = totals["multi_visits"] / totals["visits"]
            totals["long_share"] = totals["long_visits"] / totals["visits"]
            (totals[["visits", "dwell_mean_min", "multi_share", "long_share"]]
             .reset_index().to_parquet(out))

        _write_atomically(DWELL_PATH, build)
    return DWELL_PATH.as_posix()


# Windows in Ecuador time. Before: six months of normal activity. During: the strictest
# months of the 2020 lockdown (it began in mid-March).
COVID_BEFORE = ("2019-09-01", "2020-03-01")
COVID_DURING = ("2020-04-01", "2020-06-01")
COVID_MIN_DEVICES = 5


def _epoch(date):
    """Unix seconds of midnight of `date` (YYYY-MM-DD), with no time zone applied."""
    return calendar.timegm(datetime.date.fromisoformat(date).timetuple())


def ensure_covid_features():
    """How a hex's share of devices changed from before to during the 2020 lockdown.

    `covid_ratio` is the share of all devices that were seen in the hex during the
    lockdown divided by the same share before it. Below 1 means the hex lost activity
    relative to the rest of the country. The share removes changes in the size of the
    device panel. Hexes with fewer than COVID_MIN_DEVICES devices before get no value.
    """
    if not COVID_PATH.exists():
        pings = ensure_pings_hex()
        con = duckdb.connect()
        con.register("target_hexes", _target_hexes())
        before = tuple(_epoch(d) for d in COVID_BEFORE)
        during = tuple(_epoch(d) for d in COVID_DURING)

        def build(out):
            local = f"CAST(timestamp AS BIGINT) - {UTC_OFFSET_SECONDS}"
            window = lambda w: f"{local} >= {w[0]} AND {local} < {w[1]}"
            national = con.sql(f"""
                SELECT COUNT(DISTINCT CASE WHEN {window(before)} THEN device_id END) AS n_before,
                       COUNT(DISTINCT CASE WHEN {window(during)} THEN device_id END) AS n_during
                FROM '{pings}'
                WHERE {window((before[0], during[1]))}""").df().iloc[0]
            per_hex = con.sql(f"""
                SELECT hex_id,
                       COUNT(DISTINCT CASE WHEN {window(before)} THEN device_id END) AS dev_before,
                       COUNT(DISTINCT CASE WHEN {window(during)} THEN device_id END) AS dev_during
                FROM '{pings}'
                WHERE hex_id IN (SELECT hex_id FROM target_hexes)
                  AND {window((before[0], during[1]))}
                GROUP BY hex_id""").df()
            per_hex = per_hex[per_hex["dev_before"] >= COVID_MIN_DEVICES].copy()
            per_hex["covid_ratio"] = ((per_hex["dev_during"] / national["n_during"])
                                      / (per_hex["dev_before"] / national["n_before"]))
            per_hex[["hex_id", "covid_ratio"]].to_parquet(out)

        _write_atomically(COVID_PATH, build)
    return COVID_PATH.as_posix()
