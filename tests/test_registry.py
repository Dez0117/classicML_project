from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.registry import ModelRegistry, ModelStatus


@dataclass
class DummyModel:
    name: str


def test_registry_registers_and_promotes_models(tmp_path: Path) -> None:
    registry = ModelRegistry(artifact_dir=tmp_path / "models", metadata_dir=tmp_path / "metadata")
    metadata_1 = registry.register_model(
        model=DummyModel(name="first"),
        metrics={"roc_auc": 0.9},
        algorithm="hist_gradient_boosting",
        dataset_info={"dataset": "a"},
    )
    metadata_2 = registry.register_model(
        model=DummyModel(name="second"),
        metrics={"roc_auc": 0.95},
        algorithm="random_forest",
        dataset_info={"dataset": "b"},
    )

    registry.set_production_model(metadata_1.model_version)
    registry.set_production_model(metadata_2.model_version)

    latest = registry.get_latest_production_model()
    assert latest is not None
    assert latest.model_version == metadata_2.model_version
    assert registry.get_metadata(metadata_1.model_version).status == ModelStatus.ARCHIVED.value

