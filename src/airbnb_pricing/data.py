"""Utilities for loading Airbnb pricing datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import pandas as pd

# Cities represented in the raw CSV exports.
CITY_NAMES: List[str] = [
    "amsterdam",
    "athens",
    "barcelona",
    "berlin",
    "budapest",
    "lisbon",
    "london",
    "paris",
    "rome",
    "vienna",
]


def load_city_data(data_dir: Path, city: str) -> pd.DataFrame:
    """Load weekday and weekend data for a single city.

    Args:
        data_dir: Directory containing the CSV files.
        city: City name (lowercase, matching the filenames).

    Returns:
        Combined dataframe with an added ``week_time`` and ``city`` column.

    Raises:
        FileNotFoundError: If either of the required CSV files is missing.
    """
    weekday_path = data_dir / f"{city}_weekdays.csv"
    weekend_path = data_dir / f"{city}_weekends.csv"

    weekday_df = _read_csv(weekday_path)
    weekend_df = _read_csv(weekend_path)

    return combine_city_datasets(weekday_df, weekend_df, city)


def combine_city_datasets(
    weekday_df: pd.DataFrame, weekend_df: pd.DataFrame, city: str
) -> pd.DataFrame:
    """Merge weekday and weekend data while annotating the origin."""
    weekday_with_label = weekday_df.copy()
    weekday_with_label["week_time"] = "weekdays"

    weekend_with_label = weekend_df.copy()
    weekend_with_label["week_time"] = "weekends"

    merged = pd.concat([weekday_with_label, weekend_with_label], ignore_index=True)
    merged.drop(columns=["Unnamed: 0"], errors="ignore", inplace=True)
    merged["city"] = city
    return merged


def load_all_cities(data_dir: Path, cities: Iterable[str] | None = None) -> pd.DataFrame:
    """Load and combine all configured cities into a single dataframe."""
    city_list = list(cities) if cities is not None else CITY_NAMES
    frames = [load_city_data(data_dir, city) for city in city_list]
    return pd.concat(frames, ignore_index=True)


def _read_csv(path: Path) -> pd.DataFrame:
    """Read CSV data while providing a helpful error if the file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Expected dataset at {path!s}")
    return pd.read_csv(path)

