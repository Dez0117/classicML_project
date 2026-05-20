from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class FeatureSchema:
    numeric_features: list[str]
    categorical_features: list[str]

    @property
    def feature_columns(self) -> list[str]:
        return [*self.numeric_features, *self.categorical_features]


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    return normalized


def infer_feature_schema(frame: pd.DataFrame, target_column: str) -> FeatureSchema:
    feature_frame = normalize_frame(frame).drop(columns=[target_column])
    numeric_features = feature_frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_features = [column for column in feature_frame.columns if column not in numeric_features]
    return FeatureSchema(numeric_features=numeric_features, categorical_features=categorical_features)


def build_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, schema.numeric_features),
            ("categorical", categorical_pipeline, schema.categorical_features),
        ],
        remainder="drop",
    )


def build_training_frame(frame: pd.DataFrame, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    normalized = normalize_frame(frame)
    if target_column not in normalized.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset")
    features = normalized.drop(columns=[target_column])
    target = normalized[target_column]
    return features, target


def ensure_expected_columns(frame: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    normalized = normalize_frame(frame)
    missing = [column for column in expected_columns if column not in normalized.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    return normalized[expected_columns]


def to_python_scalars(values: list[Any]) -> list[Any]:
    return [value.item() if hasattr(value, "item") else value for value in values]

