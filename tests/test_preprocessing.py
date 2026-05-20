from __future__ import annotations

import pandas as pd

from src.common.preprocessing import build_preprocessor, build_training_frame, infer_feature_schema


def test_preprocessor_handles_numeric_and_categorical_features() -> None:
    frame = pd.DataFrame(
        {
            "age": [30, 41, None],
            "city": ["Moscow", None, "Berlin"],
            "target": [1, 0, 1],
        }
    )

    features, _ = build_training_frame(frame, "target")
    schema = infer_feature_schema(frame, "target")
    transformed = build_preprocessor(schema).fit_transform(features)

    assert transformed.shape[0] == 3
    assert "age" in schema.numeric_features
    assert "city" in schema.categorical_features

