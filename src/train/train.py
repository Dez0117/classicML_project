from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.preprocessing import build_preprocessor, build_training_frame, infer_feature_schema
from src.common.registry import ModelRegistry, ModelStatus
from src.train.deploy import trigger_inference_reload
from src.train.evaluate import compute_classification_metrics

logger = get_logger(__name__)


@dataclass
class TrainingBundle:
    model_version: str | None
    algorithm: str
    target_column: str
    feature_columns: list[str]
    pipeline: Pipeline
    metrics: dict[str, float]
    dataset_info: dict[str, Any]


def _build_algorithm_factories(random_seed: int) -> dict[str, callable]:
    return {
        "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=random_seed),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            random_state=random_seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=random_seed),
        "xgboost": lambda: XGBClassifier(
            random_state=random_seed,
            eval_metric="logloss",
            n_estimators=200,
            max_depth=4,
        ),
        "lightgbm": lambda: LGBMClassifier(random_state=random_seed, n_estimators=200, verbose=-1),
        "catboost": lambda: CatBoostClassifier(
            random_seed=random_seed,
            verbose=False,
            allow_writing_files=False,
        ),
    }


def build_pipeline(algorithm: str, random_seed: int, schema: Any) -> Pipeline:
    factories = _build_algorithm_factories(random_seed)
    if algorithm not in factories:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Supported: {sorted(factories)}")
    estimator: ClassifierMixin = factories[algorithm]()
    preprocessor = build_preprocessor(schema)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Train a ClassicML model and register it locally")
    parser.add_argument("--dataset-path", default=str(settings.train_dataset_path))
    parser.add_argument("--target-column", default=settings.train_target_column)
    parser.add_argument("--algorithm", default=settings.train_algorithm)
    parser.add_argument("--threshold", type=float, default=settings.train_metric_threshold)
    return parser.parse_args()


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    logger.info("Loading training dataset path=%s", dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    frame = pd.read_csv(dataset_path)
    if frame.empty:
        raise ValueError("Dataset is empty")
    logger.info("Loaded dataset rows=%s columns=%s", len(frame), list(frame.columns))
    return frame


def train_model(dataset_path: Path, target_column: str, algorithm: str, threshold: float) -> TrainingBundle:
    settings = get_settings()
    frame = load_dataset(dataset_path)
    features, target = build_training_frame(frame, target_column)
    schema = infer_feature_schema(frame, target_column)

    logger.info("Splitting dataset target_column=%s algorithm=%s", target_column, algorithm)
    x_train_full, x_test, y_train_full, y_test = train_test_split(
        features,
        target,
        test_size=settings.train_test_size,
        random_state=settings.random_seed,
        stratify=target,
    )
    validation_ratio = settings.train_validation_size / (1.0 - settings.train_test_size)
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_full,
        y_train_full,
        test_size=validation_ratio,
        random_state=settings.random_seed,
        stratify=y_train_full,
    )

    pipeline = build_pipeline(algorithm, settings.random_seed, schema)
    logger.info("Training model algorithm=%s train_rows=%s validation_rows=%s", algorithm, len(x_train), len(x_validation))
    pipeline.fit(x_train, y_train)

    logger.info("Evaluating validation split algorithm=%s validation_rows=%s", algorithm, len(x_validation))
    validation_pred = pipeline.predict(x_validation)
    validation_proba = pipeline.predict_proba(x_validation) if hasattr(pipeline, "predict_proba") else None
    validation_metrics = compute_classification_metrics(y_validation, validation_pred, validation_proba)

    logger.info("Evaluating holdout test split algorithm=%s test_rows=%s", algorithm, len(x_test))
    test_pred = pipeline.predict(x_test)
    test_proba = pipeline.predict_proba(x_test) if hasattr(pipeline, "predict_proba") else None
    test_metrics = compute_classification_metrics(y_test, test_pred, test_proba)

    metrics = {
        **{f"validation_{name}": value for name, value in validation_metrics.items()},
        **{f"test_{name}": value for name, value in test_metrics.items()},
    }
    logger.info("Computed metrics algorithm=%s metrics=%s", algorithm, metrics)

    dataset_info = {
        "dataset_path": str(dataset_path),
        "target_column": target_column,
        "feature_columns": schema.feature_columns,
        "row_count": int(len(frame)),
        "class_balance": {str(key): int(value) for key, value in target.value_counts().to_dict().items()},
        "threshold": threshold,
    }
    return TrainingBundle(
        model_version=None,
        algorithm=algorithm,
        target_column=target_column,
        feature_columns=schema.feature_columns,
        pipeline=pipeline,
        metrics=metrics,
        dataset_info=dataset_info,
    )


def persist_training_bundle(bundle: TrainingBundle, threshold: float) -> tuple[TrainingBundle, str]:
    registry = ModelRegistry()
    candidate_metadata = registry.register_model(
        model=bundle,
        metrics=bundle.metrics,
        algorithm=bundle.algorithm,
        dataset_info=bundle.dataset_info,
        status=ModelStatus.CANDIDATE,
    )
    bundle.model_version = candidate_metadata.model_version

    validation_metric_value = bundle.metrics.get("validation_roc_auc", 0.0)
    test_metric_value = bundle.metrics.get("test_roc_auc", 0.0)
    logger.info(
        "Validating model version=%s validation_roc_auc=%s test_roc_auc=%s threshold=%s",
        candidate_metadata.model_version,
        validation_metric_value,
        test_metric_value,
        threshold,
    )
    if validation_metric_value < threshold or test_metric_value < threshold:
        registry.set_status(candidate_metadata.model_version, ModelStatus.REJECTED)
        return bundle, ModelStatus.REJECTED.value

    registry.set_production_model(candidate_metadata.model_version, previous_status=ModelStatus.ARCHIVED)
    return bundle, ModelStatus.PRODUCTION.value


def main() -> None:
    args = parse_args()
    settings = get_settings()
    settings.ensure_directories()

    bundle = train_model(
        dataset_path=Path(args.dataset_path),
        target_column=args.target_column,
        algorithm=args.algorithm,
        threshold=args.threshold,
    )
    bundle, status = persist_training_bundle(bundle, args.threshold)
    logger.info("Training completed model_version=%s final_status=%s", bundle.model_version, status)

    if status == ModelStatus.PRODUCTION.value:
        success, detail = trigger_inference_reload()
        if success:
            logger.info("Inference reload completed model_version=%s detail=%s", bundle.model_version, detail)
        else:
            logger.warning("Inference reload failed model_version=%s detail=%s", bundle.model_version, detail)
