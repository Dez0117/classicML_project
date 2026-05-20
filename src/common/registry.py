from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib

from src.common.config import get_settings
from src.common.logging import get_logger

logger = get_logger(__name__)


class ModelStatus(StrEnum):
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    PRODUCTION = "production"
    REJECTED = "rejected"
    ARCHIVED = "archived"


@dataclass
class ModelMetadata:
    model_version: str
    path: str
    created_at: str
    metrics: dict[str, float]
    algorithm: str
    dataset_info: dict[str, Any]
    status: str


class ModelRegistry:
    def __init__(self, artifact_dir: Path | None = None, metadata_dir: Path | None = None) -> None:
        settings = get_settings()
        self.artifact_dir = artifact_dir or settings.model_artifact_dir
        self.metadata_dir = metadata_dir or settings.model_metadata_dir
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def register_model(
        self,
        *,
        model: Any,
        metrics: dict[str, float],
        algorithm: str,
        dataset_info: dict[str, Any],
        status: ModelStatus = ModelStatus.CANDIDATE,
    ) -> ModelMetadata:
        version = self._next_version()
        artifact_path = self.artifact_dir / f"{version}.joblib"
        metadata_path = self.metadata_dir / f"{version}.json"

        logger.info("Registering model version=%s status=%s artifact=%s", version, status.value, artifact_path)
        joblib.dump(model, artifact_path)
        metadata = ModelMetadata(
            model_version=version,
            path=str(artifact_path),
            created_at=datetime.now(UTC).isoformat(),
            metrics=metrics,
            algorithm=algorithm,
            dataset_info=dataset_info,
            status=status.value,
        )
        metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")
        return metadata

    def get_metadata(self, version: str) -> ModelMetadata:
        metadata_path = self.metadata_dir / f"{version}.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata for version '{version}' not found")
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        return ModelMetadata(**data)

    def list_versions(self) -> list[ModelMetadata]:
        versions = [self.get_metadata(path.stem) for path in sorted(self.metadata_dir.glob("v*.json"))]
        return sorted(versions, key=lambda item: item.created_at)

    def get_latest_production_model(self) -> ModelMetadata | None:
        versions = [metadata for metadata in self.list_versions() if metadata.status == ModelStatus.PRODUCTION.value]
        return versions[-1] if versions else None

    def load_model(self, version: str) -> Any:
        metadata = self.get_metadata(version)
        artifact_path = Path(metadata.path)
        if not artifact_path.exists():
            raise FileNotFoundError(f"Artifact for version '{version}' not found: {artifact_path}")
        logger.info("Loading model version=%s artifact=%s", version, artifact_path)
        return joblib.load(artifact_path)

    def set_status(self, version: str, status: ModelStatus) -> ModelMetadata:
        logger.info("Updating model version=%s status=%s", version, status.value)
        metadata = self.get_metadata(version)
        metadata.status = status.value
        self._write_metadata(metadata)
        return metadata

    def set_production_model(self, version: str, previous_status: ModelStatus = ModelStatus.ARCHIVED) -> ModelMetadata:
        current_production = self.get_latest_production_model()
        if current_production and current_production.model_version != version:
            self.set_status(current_production.model_version, previous_status)
        return self.set_status(version, ModelStatus.PRODUCTION)

    def _next_version(self) -> str:
        existing = [path.stem for path in self.metadata_dir.glob("v*.json")]
        next_number = max((int(version[1:]) for version in existing), default=0) + 1
        return f"v{next_number:04d}"

    def _write_metadata(self, metadata: ModelMetadata) -> None:
        metadata_path = self.metadata_dir / f"{metadata.model_version}.json"
        metadata_path.write_text(json.dumps(asdict(metadata), indent=2), encoding="utf-8")

