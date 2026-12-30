"""Assumption-led factory and shipping scenario calculations.

These are planning estimates, not measured shipment outcomes or ML predictions.
Factory assignments and coordinates are working assumptions from a public
portfolio example and must be verified with Nassau Candy before operational use.
"""

import math
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MAPPING_PATH = BASE_DIR / "data" / "product_factory_mapping.csv"
LOCATIONS_PATH = BASE_DIR / "data" / "factory_locations.csv"

# Representative city centres for broad regions; not exact customer addresses.
REGION_CENTERS = {
    "Atlantic": {"label": "Philadelphia (Atlantic proxy)", "lat": 39.9526, "lon": -75.1652},
    "Interior": {"label": "Chicago (Interior proxy)", "lat": 41.8781, "lon": -87.6298},
    "Gulf": {"label": "Houston (Gulf proxy)", "lat": 29.7604, "lon": -95.3698},
    "Pacific": {"label": "Los Angeles (Pacific proxy)", "lat": 34.0522, "lon": -118.2437},
}

# Illustrative additional handling buffers, in days. These are scenario inputs,
# not carrier service guarantees or learned values.
SHIP_MODE_BUFFERS = {
    "Same Day": 0.25,
    "First Class": 0.75,
    "Second Class": 1.25,
    "Standard Class": 2.0,
}


def load_factory_reference():
    mapping = pd.read_csv(MAPPING_PATH)
    locations = pd.read_csv(LOCATIONS_PATH)
    return dict(zip(mapping["Product Name"].astype(str), mapping["Factory"].astype(str))), locations


def haversine_miles(lat1, lon1, lat2, lon2):
    radius_miles = 3958.7613
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_miles * math.asin(math.sqrt(a))


def estimate_factory_options(
    destination_region,
    ship_mode,
    locations,
    average_miles_per_day=500,
    road_distance_factor=1.25,
):
    """Rank candidate factory points by transparent distance-based transit proxy."""
    if destination_region not in REGION_CENTERS:
        raise ValueError(f"Unknown region: {destination_region}")
    if ship_mode not in SHIP_MODE_BUFFERS:
        raise ValueError(f"Unknown ship mode: {ship_mode}")
    if average_miles_per_day <= 0:
        raise ValueError("Average miles per day must be positive.")
    if road_distance_factor < 1:
        raise ValueError("Road distance factor must be at least 1.0.")

    destination = REGION_CENTERS[destination_region]
    buffer_days = SHIP_MODE_BUFFERS[ship_mode]
    result = locations.copy()
    result["Straight-Line Miles"] = result.apply(
        lambda row: haversine_miles(
            float(row["Latitude"]),
            float(row["Longitude"]),
            destination["lat"],
            destination["lon"],
        ),
        axis=1,
    )
    result["Planning Road Miles"] = result["Straight-Line Miles"] * road_distance_factor
    result["Estimated Transit Days"] = (
        result["Planning Road Miles"] / average_miles_per_day + buffer_days
    )
    result = result.sort_values("Estimated Transit Days").reset_index(drop=True)
    result["Rank"] = result.index + 1
    return result
