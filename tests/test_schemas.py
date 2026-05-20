from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.inference.schemas import PredictRequest


def test_predict_request_requires_non_empty_rows() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(rows=[])


def test_predict_request_rejects_empty_row() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(rows=[{}])

