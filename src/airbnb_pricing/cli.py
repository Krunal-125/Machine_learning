"""Command-line interface for running the training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional

from .pipeline import run_training_pipeline


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Airbnb pricing training pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing city CSV files (default: ./data)",
    )
    parser.add_argument(
        "--cities",
        nargs="*",
        help="Optional subset of cities to include (default: all available cities).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of data used for testing (default: 0.2).",
    )
    parser.add_argument(
        "--reference-lng",
        type=float,
        default=0.0,
        help="Reference longitude for Haversine distance (default: 0.0).",
    )
    parser.add_argument(
        "--reference-lat",
        type=float,
        default=0.0,
        help="Reference latitude for Haversine distance (default: 0.0).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    results = run_training_pipeline(
        args.data_dir,
        cities=args.cities,
        reference_point=(args.reference_lng, args.reference_lat),
        test_size=args.test_size,
    )

    summary = results["summary"]
    print("Model evaluation summary:")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    knn_model = results["models"].get("KNeighbors")
    if knn_model is not None and hasattr(knn_model, "n_neighbors"):
        print(f"\nBest KNeighborsRegressor uses n_neighbors={knn_model.n_neighbors}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
