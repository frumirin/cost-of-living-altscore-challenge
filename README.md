# altscore-cost-of-living

Predicting a cost-of-living score for H3 hexagons in Ecuador from mobile-phone
mobility data and OpenStreetMap, for the AltScore challenge on Kaggle.

## Problem

Each row is an H3 hexagon (resolution 8, about 460 m per edge). `train.csv` has
the target `cost_of_living` (between 0 and 1) for 510 hexes, and `test.csv` has
the 511 hexes to predict. The only data about the hexes is 340 million location
pings from phones (`device_id`, `lat`, `lon`, `timestamp`). I add OpenStreetMap
places as a second source.

Models are compared with 5-fold cross-validation (shuffled, `random_state=42`).
The metric is RMSE, lower is better. The reference is the standard deviation of
the target, 0.1918, which is the error of always predicting the mean.

## Installation

Requires [uv](https://docs.astral.sh/uv/). It installs the Python version in
`.python-version` (3.12) and the locked dependencies, and it installs the
project itself (the `altscore` package in `src/`) in editable mode, so the
notebooks can `import altscore` from anywhere.

```
uv sync
uv run jupyter lab
```

## Data

Put the three raw files in `data/raw/` (not tracked by git):

```
data/raw/mobility_data.parquet   # 340M pings: device_id, lat, lon, timestamp (~3 GB)
data/raw/train.csv               # hex_id, cost_of_living
data/raw/test.csv                # hex_id
```

Everything else is built on demand by the `ensure_*` functions in
`src/altscore/data_pipeline.py`. Each one builds its file only if it is missing, so
notebooks can run on their own and in any order. Files go to `data/processed/`.

| File | Built from | First-run cost |
| --- | --- | --- |
| `pings_hex.parquet` | each ping's H3 hex | about 13 minutes |
| `volume_features.parquet` | pings, devices and pings per device, per hex | under a minute |
| `behavior_features.parquet` | how devices behave in each hex | a few minutes |
| `osm_pois.parquet`, `osm_features.parquet` | OpenStreetMap Ecuador extract | downloads about 200 MB |

DuckDB installs its `h3` (community) and `spatial` extensions the first time
they are used, so the first run needs internet access.

The OSM extract is Geofabrik's `ecuador-latest`, which changes over time. A
fresh download gives slightly different OSM features, so the CV scores below can
move in the third decimal between downloads (03 went from 0.1652 to 0.1661 when
I rebuilt it). Keep `data/raw/osm/ecuador-latest.osm.pbf` if you want to compare
runs.

## Where the project is at

| Notebook | What it does | CV RMSE |
| --- | --- | --- |
| `01_exploration` | Scratch space: look at the data, try ideas | n/a |
| `02_baseline` | Linear regression on ping volume | 0.1918, same as predicting the mean |
| `03_osm_model` | Adds OSM place counts and hex center, gradient boosting | 0.1661 |
| `04_behavior_features` | Adds device-behavior features | 0.1661 to 0.1675, no gain |
| `05_location_features` | Adds nearest city (categorical) and distance to it | 0.1539 (city), 0.1547 (distance + city) |

What I have learned so far:

- Ping volume alone says nothing about cost of living.
- OSM helps, mainly the share of high-end places around a hex
  (`osm_nb_high_end_share`).
- The biggest jump comes from knowing the city, because price levels differ a lot
  between cities. Cost of living looks relative to the area, not absolute: Quito
  and Guayaquil average lower than several smaller cities.
- Behavior features did not help. Only 742 of the 1,021 hexes have any pings.
- Open problems: some cities have 1 or 2 training hexes, and two cities appear
  only in test.

Next: notebook 06.

Each notebook writes its own file to `outputs/` (`submission.csv`,
`submission_osm.csv`, `submission_behavior.csv`, `submission_location.csv`), so
submissions can be compared.

## Project layout

```
notebooks/   01 to 05, one question per notebook
src/altscore/
  config.py             paths and constants shared by everything
  data_pipeline.py      ensure_* functions that build the processed files
  osm_features.py       OSM download and place counts per hex
  location_features.py  wider OSM neighborhood, nearest city and distance
  modeling.py           folds, model parameters, CV, importance, submissions
data/        raw and processed data (not tracked)
outputs/     submission files
```

Notebooks import from the package, for example
`from altscore.modeling import make_folds, gbm`, and take paths from
`altscore.config` (`TRAIN_PATH`, `TEST_PATH`).
