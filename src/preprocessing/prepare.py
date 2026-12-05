"""End-to-end, repeatable Task 5 preparation and artifact persistence."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data.feature_schema import (
    EXCLUDED_COLUMNS,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    select_X_y,
)
from src.features.engineering import ENGINEERED_FEATURE_COLUMNS, engineer_features
from src.preprocessing.pipeline import fit_transform_split
from src.preprocessing.split import RANDOM_STATE, TEST_SIZE, split_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without changing it."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _class_distribution(y: pd.Series) -> dict[str, dict[str, float | int]]:
    counts = y.value_counts().sort_index()
    total = len(y)
    return {
        str(int(label)): {
            "count": int(count),
            "percentage": float(count / total * 100.0),
        }
        for label, count in counts.items()
    }


def create_prepared_artifacts(
    raw_csv_path: Path = RAW_CSV_PATH,
    output_directory: Path = PROCESSED_DIR,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Create the split, training-fitted preprocessor, arrays, and manifest.

    The six C4 predictors are the primary prepared schema. Task 4 engineered
    features are calculated and schema-checked as optional later ablation
    candidates, but are not included automatically in the baseline matrix.
    """

    raw_csv_path = Path(raw_csv_path)
    output_directory = Path(output_directory)
    source_hash_before = sha256_file(raw_csv_path)
    raw = pd.read_csv(raw_csv_path)
    raw_snapshot = raw.copy(deep=True)

    X, y = select_X_y(raw)
    engineered_candidates = engineer_features(X)
    expected_candidate_columns = (*PREDICTOR_COLUMNS, *ENGINEERED_FEATURE_COLUMNS)
    if tuple(engineered_candidates.columns) != expected_candidate_columns:
        raise RuntimeError("Task 4 engineered candidate schema does not match its report.")
    if set(EXCLUDED_COLUMNS).intersection(engineered_candidates.columns):
        raise RuntimeError("An excluded column entered the engineered candidate frame.")
    if TARGET_COLUMN in engineered_candidates.columns:
        raise RuntimeError("The target entered the engineered candidate frame.")

    # Keep the raw C4-approved six-column schema as the baseline model input.
    split = split_dataset(
        X,
        y,
        raw["UDI"].copy(deep=True),
        test_size=test_size,
        random_state=random_state,
    )
    transformed = fit_transform_split(split)

    source_hash_after = sha256_file(raw_csv_path)
    if source_hash_before != source_hash_after:
        raise RuntimeError("Raw CSV hash changed during preparation.")
    pd.testing.assert_frame_equal(raw, raw_snapshot)

    output_directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_directory / "train.npz",
        X=transformed.X_train,
        y=split.y_train.to_numpy(dtype=np.int64),
        sample_ids=split.train_sample_ids.to_numpy(),
        feature_names=np.asarray(transformed.feature_names, dtype=str),
    )
    np.savez_compressed(
        output_directory / "test.npz",
        X=transformed.X_test,
        y=split.y_test.to_numpy(dtype=np.int64),
        sample_ids=split.test_sample_ids.to_numpy(),
        feature_names=np.asarray(transformed.feature_names, dtype=str),
    )
    joblib.dump(transformed.preprocessor, output_directory / "preprocessor.joblib")

    train_counts = split.y_train.value_counts().sort_index()
    test_counts = split.y_test.value_counts().sort_index()
    majority_accuracy = float((y == 0).mean())
    manifest: dict[str, Any] = {
        "dataset": "AI4I 2020 Predictive Maintenance Dataset",
        "source_csv": str(raw_csv_path.relative_to(PROJECT_ROOT)),
        "source_sha256": source_hash_before,
        "row_count": int(len(raw)),
        "raw_column_count": int(raw.shape[1]),
        "predictors": list(PREDICTOR_COLUMNS),
        "target": TARGET_COLUMN,
        "excluded_columns_and_reasons": EXCLUDED_COLUMNS,
        "optional_task4_candidate_features_not_in_baseline": list(
            ENGINEERED_FEATURE_COLUMNS
        ),
        "split": {
            "test_size": float(test_size),
            "random_state": int(random_state),
            "stratified_by": TARGET_COLUMN,
            "train_rows": int(len(split.X_train)),
            "test_rows": int(len(split.X_test)),
            "overlap_sample_ids": 0,
            "train_class_counts": {str(int(k)): int(v) for k, v in train_counts.items()},
            "test_class_counts": {str(int(k)): int(v) for k, v in test_counts.items()},
            "train_class_percentages": _class_distribution(split.y_train),
            "test_class_percentages": _class_distribution(split.y_test),
        },
        "preprocessing": {
            "fit_rows": int(transformed.preprocessor.named_steps["preprocessor"]
                             .named_transformers_["numeric"]
                             .named_steps["scale"].n_samples_seen_),
            "numeric_transform": "StandardScaler, fitted on training rows only",
            "categorical_transform": "OneHotEncoder(handle_unknown='ignore') fitted on training rows only",
            "categorical_columns": ["Type"],
            "numeric_columns": list(PREDICTOR_COLUMNS[1:]),
            "imputation": "None; source data is complete and input validation rejects missing values",
            "transformed_feature_names": list(transformed.feature_names),
            "transformed_feature_count": int(len(transformed.feature_names)),
            "train_array_shape": list(transformed.X_train.shape),
            "test_array_shape": list(transformed.X_test.shape),
        },
        "target_distribution": _class_distribution(y),
        "normal_only_accuracy_baseline": majority_accuracy,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "artifacts": ["train.npz", "test.npz", "preprocessor.joblib"],
        "warning": "Do not use test labels or test performance to fit or select preprocessing/model choices.",
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
