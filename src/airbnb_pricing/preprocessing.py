"""Data preprocessing helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "realSum"
DROP_COLUMNS = ["room_shared", "room_private", "attr_index", "rest_index"]
CATEGORICAL_COLUMNS = ["room_type", "week_time", "city"]
SCALING_COLUMNS = [
    "person_capacity",
    "cleanliness_rating",
    "guest_satisfaction_overall",
    "bedrooms",
    "dist",
    "metro_dist",
    "attr_index_norm",
    "rest_index_norm",
    "Haversine Distance",
]


@dataclass
class PreprocessingArtifacts:
    """Artifacts produced during preprocessing."""

    features: pd.DataFrame
    target: pd.Series
    scaler: StandardScaler
    stratify_labels: pd.Series


def prepare_dataset(
    raw_data: pd.DataFrame,
    *,
    reference_point: Tuple[float, float] = (0.0, 0.0),
    scaler: StandardScaler | None = None,
) -> PreprocessingArtifacts:
    """Transform raw Airbnb listings into a model-ready feature matrix."""
    df = raw_data.copy()
    df.drop(columns=DROP_COLUMNS, errors="ignore", inplace=True)

    target = df[TARGET_COLUMN].copy()
    features = df.drop(columns=[TARGET_COLUMN])

    features["host_is_superhost"] = features["host_is_superhost"].astype(int)
    features["Haversine Distance"] = compute_haversine_distance(
        features["lng"], features["lat"], reference_point=reference_point
    )
    features.drop(columns=["lng", "lat"], inplace=True)

    scaler = scaler or StandardScaler()
    numeric_to_scale = [col for col in SCALING_COLUMNS if col in features.columns]
    scaled_array = scaler.fit_transform(features[numeric_to_scale])
    scaled_df = pd.DataFrame(
        scaled_array, columns=numeric_to_scale, index=features.index
    )

    non_scaled = features.drop(columns=numeric_to_scale)
    encoded_cats = pd.get_dummies(
        non_scaled[CATEGORICAL_COLUMNS], drop_first=True, dtype=int
    )
    non_scaled = non_scaled.drop(columns=CATEGORICAL_COLUMNS)

    final_features = pd.concat([scaled_df, non_scaled, encoded_cats], axis=1)
    return PreprocessingArtifacts(
        features=final_features,
        target=target,
        scaler=scaler,
        stratify_labels=raw_data["week_time"].copy(),
    )


def compute_haversine_distance(
    lng: Iterable[float],
    lat: Iterable[float],
    *,
    reference_point: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Compute Haversine distance from a reference point."""
    ref_lng, ref_lat = map(math.radians, reference_point)
    lng_rad = np.radians(np.asarray(lng, dtype=float))
    lat_rad = np.radians(np.asarray(lat, dtype=float))

    delta_lng = lng_rad - ref_lng
    delta_lat = lat_rad - ref_lat

    a = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat_rad) * math.cos(ref_lat) * np.sin(delta_lng / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    earth_radius_km = 6371.0
    return earth_radius_km * c
