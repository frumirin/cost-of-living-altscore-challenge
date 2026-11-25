"""
Ping features per hex used from notebook 07 onward.

The heavy work (reading 340M pings) is done by the `ensure_*` functions in
data_pipeline.py. This module turns their small tables into one row per hex.
"""

import numpy as np
import pandas as pd

# Hours of the day (Ecuador time) that make up each part of the day.
NIGHT = list(range(22, 24)) + list(range(0, 6))
MORNING = list(range(6, 9))
EVENING = list(range(17, 22))


def build_time_features(time_df):
    """When devices are seen in each hex, from `time_features.parquet`.

    - night_share, morning_share, evening_share: fraction of device-hours in each part of
      the day (midday is what is left).
    - hour_entropy: entropy of the 24-hour distribution, from 0 (one hour) to
      ln(24) = 3.18 (active evenly all day).
    - weekend_ratio: device-hours per weekend day divided by device-hours per weekday.
      Above 1 means busier on weekends.
    """
    by_hour = time_df.pivot_table(index="hex_id", columns="hour", values="devices",
                                  aggfunc="sum", fill_value=0).reindex(columns=range(24), fill_value=0)
    total = by_hour.sum(axis=1)
    probs = by_hour.div(total, axis=0)
    entropy = -(probs * np.log(probs.where(probs > 0, 1))).sum(axis=1)

    by_day = time_df.pivot_table(index="hex_id", columns="weekend", values="devices",
                                 aggfunc="sum", fill_value=0).reindex(columns=[False, True], fill_value=0)
    weekend_ratio = (by_day[True] / 2) / (by_day[False] / 5).replace(0, np.nan)

    return pd.DataFrame({
        "night_share": by_hour[NIGHT].sum(axis=1) / total,
        "morning_share": by_hour[MORNING].sum(axis=1) / total,
        "evening_share": by_hour[EVENING].sum(axis=1) / total,
        "hour_entropy": entropy,
        "weekend_ratio": weekend_ratio,
    }).reset_index()
