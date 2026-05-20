from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1)

    @field_validator("rows")
    @classmethod
    def validate_rows(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            raise ValueError("rows must not be empty")
        if any(not row for row in rows):
            raise ValueError("each row must contain at least one feature")
        return rows


class PredictResponse(BaseModel):
    model_version: str
    algorithm: str
    predictions: list[Any]
    probabilities: list[float] | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ReloadResponse(BaseModel):
    status: str
    model_version: str


class ErrorResponse(BaseModel):
    detail: str

