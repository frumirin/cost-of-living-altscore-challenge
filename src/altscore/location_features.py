"""
Location features per hex, used from notebook 05 onward.

- build_ring_features: OSM place counts in a wider neighborhood (rings of hexes
  around each target hex), rebuilt from osm_pois.parquet.
- build_location_features: hex center, nearest city and distance to it.
- fit_city_centers / build_kmeans_city: city centers found with KMeans on a sample of
  pings (notebook 06), instead of the hand-written CITIES.
- build_relative_features: how each hex ranks against the other hexes of its city.
"""

import h3
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from altscore.config import RESOLUTION
from altscore.osm_features import BASIC, BUILDINGS, CATEGORIES, HIGH_END

# Approximate coordinates of the city centers, written by hand.
CITIES = {
    "Quito": (-0.2200, -78.5125),
    "Guayaquil": (-2.1894, -79.8891),
    "Cuenca": (-2.8974, -79.0045),
    "Santo Domingo": (-0.2530, -79.1754),
    "Machala": (-3.2581, -79.9554),
    "Manta": (-0.9677, -80.7089),
    "Portoviejo": (-1.0546, -80.4545),
    "Ambato": (-1.2491, -78.6168),
    "Riobamba": (-1.6710, -78.6483),
    "Loja": (-3.9931, -79.2042),
    "Ibarra": (0.3517, -78.1223),
    "Esmeraldas": (0.9682, -79.6517),
    "Quevedo": (-1.0225, -79.4604),
    "Babahoyo": (-1.8022, -79.5344),
    "Milagro": (-2.1346, -79.5874),
    "Salinas": (-2.2146, -80.9525),
    "Latacunga": (-0.9316, -78.6058),
}
CITY_NAMES = list(CITIES)


def distance_km(lat1, lon1, lat2, lon2):
    """Great-circle (haversine) distance in kilometers."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def build_ring_features(pois, hex_ids, rings=2):
    """OSM counts within `rings` rings of each hex (rings=1 is the hex + 6 neighbors).

    Same categories and summaries as osm_features.py, with the prefix
    `osm_r<rings>_`. Returns one row per hex_id.
    """
    pois = pois.copy()
    pois["cell"] = [h3.latlng_to_cell(lat, lon, RESOLUTION)
                    for lat, lon in zip(pois["lat"], pois["lon"])]
    counts = (pois.groupby(["cell", "category"]).size()
              .unstack(fill_value=0)
              .reindex(columns=CATEGORIES, fill_value=0))

    disks = pd.DataFrame([(hx, cell) for hx in hex_ids for cell in h3.grid_disk(hx, rings)],
                         columns=["hex_id", "cell"])
    near = (disks.merge(counts, left_on="cell", right_index=True, how="left")
                 .groupby("hex_id")[CATEGORIES].sum())

    poi_categories = [c for c in CATEGORIES if c not in BUILDINGS]
    total_poi = near[poi_categories].sum(axis=1)
    total_buildings = near[BUILDINGS].sum(axis=1)
    summary = pd.DataFrame({
        "total_poi": total_poi,
        "total_buildings": total_buildings,
        "high_end_share": near[HIGH_END].sum(axis=1) / (total_poi + 1),
        "high_vs_basic": (near[HIGH_END].sum(axis=1) + 1) / (near[BASIC].sum(axis=1) + 1),
        "apartment_share": near["apartments"] / (total_buildings + 1),
    })
    return (pd.concat([near, summary], axis=1)
              .add_prefix(f"osm_r{rings}_")
              .reset_index())


def build_location_features(hex_ids):
    """Hex center (lat, lon), nearest city (index in CITY_NAMES) and distance to it in km."""
    centers = [h3.cell_to_latlng(hx) for hx in hex_ids]
    location = pd.DataFrame({"hex_id": hex_ids,
                             "lat": [c[0] for c in centers],
                             "lon": [c[1] for c in centers]})
    distances = np.column_stack([distance_km(location["lat"], location["lon"], lat, lon)
                                 for lat, lon in CITIES.values()])
    location["city_dist_km"] = distances.min(axis=1)
    location["city"] = distances.argmin(axis=1)
    return location


def fit_city_centers(sample, k, seed=42):
    """KMeans on the ping coordinates; returns the k centers as an array of (lat, lon)."""
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(sample[["lat", "lon"]])
    return km.cluster_centers_


def build_kmeans_city(hex_ids, centers):
    """Index of the nearest KMeans center for each hex, in a column named `kcity_<k>`."""
    centers = np.asarray(centers)
    centers_lat, centers_lon = centers[:, 0], centers[:, 1]
    points = [h3.cell_to_latlng(hx) for hx in hex_ids]
    lat = np.array([p[0] for p in points])
    lon = np.array([p[1] for p in points])
    distances = np.column_stack([distance_km(lat, lon, la, lo)
                                 for la, lo in zip(centers_lat, centers_lon)])
    return pd.DataFrame({"hex_id": hex_ids,
                         f"kcity_{len(centers)}": distances.argmin(axis=1)})


def build_relative_features(df, cols, city_col="city"):
    """Each column relative to the hexes of the same city.

    `rel_pct_<col>` is the percentile of the hex inside its city (0 to 1, and 1.0 for a
    city with a single hex). `rel_diff_<col>` is the value minus the city mean. `df` should
    hold every hex (train and test), since no target is used.
    """
    by_city = df.groupby(city_col)[cols]
    pct = by_city.rank(pct=True).add_prefix("rel_pct_")
    diff = (df[cols] - by_city.transform("mean")).add_prefix("rel_diff_")
    return pd.concat([df[["hex_id"]], pct, diff], axis=1)
