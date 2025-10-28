"""High-level pipeline orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from . import data
from .modeling import ModelPerformance, evaluate_models, train_default_models
from .preprocessing import PreprocessingArtifacts, prepare_dataset


def build_dataset(
    data_dir: Path | str,
    *,
    cities: Optional[Iterable[str]] = None,
    reference_point: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[pd.DataFrame, PreprocessingArtifacts]:
    """Load raw CSV data and produce model-ready features."""
    base_path = Path(data_dir)
    raw_data = data.load_all_cities(base_path, cities=cities)
    artifacts = prepare_dataset(raw_data, reference_point=reference_point)
    return raw_data, artifacts


def run_training_pipeline(
    data_dir: Path | str,
    *,
    cities: Optional[Iterable[str]] = None,
    reference_point: Tuple[float, float] = (0.0, 0.0),
    test_size: float = 0.2,
    random_state: int = 200,
) -> Dict[str, object]:
    """Execute the end-to-end training workflow."""
    raw_data, artifacts = build_dataset(
        data_dir, cities=cities, reference_point=reference_point
    )

    X_train, X_test, y_train, y_test = train_test_split(
        artifacts.features,
        artifacts.target,
        test_size=test_size,
        random_state=random_state,
        stratify=artifacts.stratify_labels,
    )

    models = train_default_models(X_train, y_train)
    performances, summary = evaluate_models(models, X_train, y_train, X_test, y_test)

    return {
        "raw_data": raw_data,
        "artifacts": artifacts,
        "models": models,
        "performances": performances,
        "summary": summary,
    }

