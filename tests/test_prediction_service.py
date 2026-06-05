from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common.preprocessing import build_preprocessor, infer_feature_schema
from src.common.registry import ModelRegistry, ModelStatus
from src.inference.service import PredictionService
from src.train.train import TrainingBundle


def test_prediction_service_uses_registered_production_model(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [0, 1, 0, 1],
            "feature_b": ["x", "x", "y", "y"],
            "target": [0, 1, 0, 1],
        }
    )
    schema = infer_feature_schema(frame, "target")
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )
    pipeline.fit(frame.drop(columns=["target"]), frame["target"])

    bundle = TrainingBundle(
        model_version=None,
        algorithm="logistic_regression",
        target_column="target",
        feature_columns=schema.feature_columns,
        pipeline=pipeline,
        metrics={"roc_auc": 1.0},
        dataset_info={"dataset": "dummy"},
    )

    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    metadata = registry.register_model(
        model=bundle,
        metrics=bundle.metrics,
        algorithm=bundle.algorithm,
        dataset_info=bundle.dataset_info,
        status=ModelStatus.CANDIDATE,
    )
    bundle.model_version = metadata.model_version
    registry.set_production_model(metadata.model_version)

    service = PredictionService(registry=registry)
    service.load_latest_production_model()
    predictions, probabilities = service.predict(
        [
            {"feature_a": 0, "feature_b": "x"},
            {"feature_a": 1, "feature_b": "y"},
        ]
    )

    assert predictions == [0, 1]
    assert probabilities is not None
    assert len(probabilities) == 2
    probability_frame = pd.DataFrame(
        [
            {"feature_a": 0, "feature_b": "x"},
            {"feature_a": 1, "feature_b": "y"},
        ]
    )
    raw_probabilities = pipeline.predict_proba(probability_frame)
    expected_probabilities = [
        float(raw_probabilities[index, list(pipeline.classes_).index(prediction)])
        for index, prediction in enumerate(predictions)
    ]
    assert probabilities == expected_probabilities


def test_prediction_service_rejects_rows_with_missing_features(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [0, 1, 0, 1],
            "feature_b": ["x", "x", "y", "y"],
            "target": [0, 1, 0, 1],
        }
    )
    schema = infer_feature_schema(frame, "target")
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )
    pipeline.fit(frame.drop(columns=["target"]), frame["target"])

    bundle = TrainingBundle(
        model_version=None,
        algorithm="logistic_regression",
        target_column="target",
        feature_columns=schema.feature_columns,
        pipeline=pipeline,
        metrics={"roc_auc": 1.0},
        dataset_info={"dataset": "dummy"},
    )

    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    metadata = registry.register_model(
        model=bundle,
        metrics=bundle.metrics,
        algorithm=bundle.algorithm,
        dataset_info=bundle.dataset_info,
        status=ModelStatus.PRODUCTION,
    )
    bundle.model_version = metadata.model_version

    service = PredictionService(registry=registry)
    service.load_latest_production_model()

    try:
        service.predict([{"feature_a": 0}])
    except ValueError as exc:
        assert "missing required feature columns" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing feature columns")


def test_prediction_service_rejects_rows_with_unexpected_features(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "feature_a": [0, 1, 0, 1],
            "feature_b": ["x", "x", "y", "y"],
            "target": [0, 1, 0, 1],
        }
    )
    schema = infer_feature_schema(frame, "target")
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(schema)),
            ("model", LogisticRegression(max_iter=200)),
        ]
    )
    pipeline.fit(frame.drop(columns=["target"]), frame["target"])

    bundle = TrainingBundle(
        model_version=None,
        algorithm="logistic_regression",
        target_column="target",
        feature_columns=schema.feature_columns,
        pipeline=pipeline,
        metrics={"roc_auc": 1.0},
        dataset_info={"dataset": "dummy"},
    )

    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    metadata = registry.register_model(
        model=bundle,
        metrics=bundle.metrics,
        algorithm=bundle.algorithm,
        dataset_info=bundle.dataset_info,
        status=ModelStatus.PRODUCTION,
    )
    bundle.model_version = metadata.model_version

    service = PredictionService(registry=registry)
    service.load_latest_production_model()

    try:
        service.predict([{"feature_a": 0, "feature_b": "x", "unexpected": 1}])
    except ValueError as exc:
        assert "unexpected feature columns" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unexpected feature columns")
