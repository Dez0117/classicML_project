from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.common.logging import get_logger
from src.common.preprocessing import ensure_expected_columns, normalize_frame, to_python_scalars
from src.common.registry import ModelRegistry
from src.train.train import TrainingBundle

logger = get_logger(__name__)


class ModelNotAvailableError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    version: str
    bundle: TrainingBundle


class PredictionService:
    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self.registry = registry or ModelRegistry()
        self.loaded_model: LoadedModel | None = None

    def load_latest_production_model(self) -> LoadedModel:
        metadata = self.registry.get_latest_production_model()
        if metadata is None:
            raise ModelNotAvailableError("No production model available in registry")
        bundle = self.registry.load_model(metadata.model_version)
        loaded = LoadedModel(version=metadata.model_version, bundle=bundle)
        self.loaded_model = loaded
        logger.info("Loaded production model version=%s algorithm=%s", loaded.version, loaded.bundle.algorithm)
        return loaded

    def predict(self, rows: list[dict[str, Any]]) -> tuple[list[Any], list[float] | None]:
        if self.loaded_model is None:
            raise ModelNotAvailableError("No model loaded in inference service")

        logger.info("Running prediction model_version=%s row_count=%s", self.loaded_model.version, len(rows))
        frame = normalize_frame(pd.DataFrame(rows))
        features = ensure_expected_columns(frame, self.loaded_model.bundle.feature_columns)

        try:
            predictions = to_python_scalars(self.loaded_model.bundle.pipeline.predict(features).tolist())
            probabilities = None
            if hasattr(self.loaded_model.bundle.pipeline, "predict_proba"):
                raw_probabilities = self.loaded_model.bundle.pipeline.predict_proba(features)
                probabilities = [float(value) for value in raw_probabilities[:, 1]]
            return predictions, probabilities
        except ValueError:
            logger.exception("Preprocessing failed during prediction")
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Prediction failed unexpectedly")
            raise RuntimeError("Prediction failed") from exc

