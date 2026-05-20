from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="classicml-project", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    raw_data_dir: Path = Field(default=Path("data/raw"), alias="RAW_DATA_DIR")
    processed_data_dir: Path = Field(default=Path("data/processed"), alias="PROCESSED_DATA_DIR")
    sample_dataset_path: Path = Field(default=Path("data/samples/breast_cancer_sample.csv"), alias="SAMPLE_DATASET_PATH")
    train_dataset_path: Path = Field(default=Path("data/samples/breast_cancer_sample.csv"), alias="TRAIN_DATASET_PATH")
    train_target_column: str = Field(default="target", alias="TRAIN_TARGET_COLUMN")
    uploaded_dataset_dir: Path = Field(default=Path("data/raw/uploads"), alias="UPLOADED_DATASET_DIR")

    model_registry_dir: Path = Field(default=Path("model_registry"), alias="MODEL_REGISTRY_DIR")
    model_artifact_dir: Path = Field(default=Path("model_registry/models"), alias="MODEL_ARTIFACT_DIR")
    model_metadata_dir: Path = Field(default=Path("model_registry/metadata"), alias="MODEL_METADATA_DIR")

    inference_host: str = Field(default="0.0.0.0", alias="INFERENCE_HOST")
    inference_port: int = Field(default=8000, alias="INFERENCE_PORT")
    inference_base_url: str = Field(default="http://inference:8000", alias="INFERENCE_BASE_URL")
    inference_reload_url: str = Field(default="http://inference:8000/reload-model", alias="INFERENCE_RELOAD_URL")

    ui_host: str = Field(default="0.0.0.0", alias="UI_HOST")
    ui_port: int = Field(default=8501, alias="UI_PORT")

    train_algorithm: str = Field(default="hist_gradient_boosting", alias="TRAIN_ALGORITHM")
    train_metric_threshold: float = Field(default=0.93, alias="TRAIN_METRIC_THRESHOLD")
    train_test_size: float = Field(default=0.2, alias="TRAIN_TEST_SIZE")
    train_validation_size: float = Field(default=0.2, alias="TRAIN_VALIDATION_SIZE")
    random_seed: int = Field(default=42, alias="RANDOM_SEED")

    docker_project_dir: Path = Field(default=Path("/app"), alias="DOCKER_PROJECT_DIR")
    docker_compose_file: str = Field(default="docker-compose.yml", alias="DOCKER_COMPOSE_FILE")

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.uploaded_dataset_dir,
            self.model_registry_dir,
            self.model_artifact_dir,
            self.model_metadata_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

