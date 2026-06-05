from __future__ import annotations

from pathlib import Path

from src.common.registry import ModelRegistry, ModelStatus
from src.train.train import TrainingBundle, persist_training_bundle


class DummyPipeline:
    pass


def build_bundle() -> TrainingBundle:
    return TrainingBundle(
        model_version=None,
        algorithm="logistic_regression",
        target_column="target",
        feature_columns=["feature_a", "feature_b"],
        pipeline=DummyPipeline(),
        metrics={
            "validation_roc_auc": 0.95,
            "test_roc_auc": 0.95,
        },
        dataset_info={"dataset": "dummy"},
    )


def test_persist_training_bundle_rejects_candidate_when_test_metric_is_below_threshold(tmp_path: Path, monkeypatch) -> None:
    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    monkeypatch.setattr("src.train.train.ModelRegistry", lambda: registry)

    bundle = build_bundle()
    bundle.metrics["test_roc_auc"] = 0.89

    persisted_bundle, status = persist_training_bundle(bundle, threshold=0.93)

    assert status == ModelStatus.REJECTED.value
    assert persisted_bundle.model_version is not None
    assert registry.get_metadata(persisted_bundle.model_version).status == ModelStatus.REJECTED.value


def test_persist_training_bundle_promotes_candidate_when_validation_and_test_metrics_pass(tmp_path: Path, monkeypatch) -> None:
    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    monkeypatch.setattr("src.train.train.ModelRegistry", lambda: registry)

    bundle = build_bundle()

    persisted_bundle, status = persist_training_bundle(bundle, threshold=0.93)

    assert status == ModelStatus.PRODUCTION.value
    assert persisted_bundle.model_version is not None
    assert registry.get_metadata(persisted_bundle.model_version).status == ModelStatus.PRODUCTION.value
