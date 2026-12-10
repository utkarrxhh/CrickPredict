"""Generate V2 features in memory for the train and validation partitions."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from crickpredict.features.advanced import AdvancedFeatureEngine
from crickpredict.features.inference import KEYS, METADATA, calendar_dates
from crickpredict.features.role_history import (
    DELIVERY_COLUMNS, INNINGS_COLUMNS, STATS_COLUMNS, RoleHistoryBuilder,
)


DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def build_matrix(data=DATA):
    schema = json.loads((data / "final_feature_schema.json").read_text())
    original_columns = schema["feature_columns"]
    numeric_columns = schema["numeric_features"]
    if (len(numeric_columns) != 112 or len(set(numeric_columns)) != 112
            or len(original_columns) != 120
            or set(original_columns) != set(METADATA) | set(numeric_columns)):
        raise ValueError("Unexpected original feature schema")

    split = pd.read_parquet(
        data / "match_temporal_split.parquet", columns=["match_id", "match_date", "split"],
    )
    if split["match_id"].isna().any() or split["match_id"].duplicated().any():
        raise ValueError("Invalid match split manifest keys")
    expected = split.loc[split["split"].isin(["train", "validation"])].copy()
    expected["match_id"] = expected["match_id"].astype("string")
    dates = calendar_dates(expected["match_date"])
    if (expected["split"].value_counts().to_dict() != {"train": 950, "validation": 145}
            or not dates[expected["split"].eq("train")].dt.year.le(2022).all()
            or not dates[expected["split"].eq("validation")].dt.year.isin([2023, 2024]).all()):
        raise ValueError("Unexpected development match scope")
    expected["match_date"] = dates
    allowed = set(expected["match_id"])

    def load(name, columns):
        frame = pd.read_parquet(
            data / f"{name}.parquet", columns=columns,
            filters=[("match_id", "in", sorted(allowed))],
        )
        if not set(frame["match_id"]) <= allowed:
            raise ValueError(f"Unexpected match scope in {name}")
        return frame

    builder = RoleHistoryBuilder(allowed)
    history = builder.build(
        load("deliveries", DELIVERY_COLUMNS),
        load("innings", INNINGS_COLUMNS),
        load("player_match_stats", STATS_COLUMNS),
    )
    original = load("player_match_feature_matrix", original_columns).reset_index(drop=True)
    expected_dates = expected.set_index("match_id")["match_date"]
    for frame in (history, original):
        if set(frame["match_id"]) != allowed or not calendar_dates(frame["match_date"]).eq(
            frame["match_id"].map(expected_dates)
        ).all():
            raise ValueError("Match/date coverage differs from the development manifest")

    original_keys = pd.MultiIndex.from_frame(original[KEYS].astype("string"))
    history_keys = pd.MultiIndex.from_frame(history[KEYS])
    if not original_keys.is_unique or not original_keys.sort_values().equals(history_keys.sort_values()):
        raise ValueError("Original matrix and role history player-match keys differ")

    engine = AdvancedFeatureEngine(history)
    if set(original_columns) & set(engine.numeric_features):
        raise ValueError("V2 columns overlap the original matrix")
    advanced = engine.generate(original[METADATA])
    if not pd.MultiIndex.from_frame(advanced[KEYS]).equals(original_keys):
        raise RuntimeError("V2 output changed candidate alignment")
    matrix = pd.concat([original, advanced[list(engine.numeric_features)]], axis=1)
    pd.testing.assert_frame_equal(matrix[original_columns], original, check_exact=True)
    return matrix, builder.diagnostics


if __name__ == "__main__":
    started = perf_counter()
    matrix, reconstruction = build_matrix()
    advanced = matrix[list(AdvancedFeatureEngine.numeric_features)]
    schema = json.loads((DATA / "final_feature_schema.json").read_text())
    original = matrix[schema["numeric_features"]]
    print(json.dumps({
        "matrix_shape": matrix.shape,
        "advanced_shape": advanced.shape,
        "original_numeric_missing_cells": int(original.isna().sum().sum()),
        "original_numeric_infinities": int(np.isinf(original.to_numpy(dtype=float)).sum()),
        "advanced_missing_cells": int(advanced.isna().sum().sum()),
        "all_advanced_missing_except_count_rows": int(advanced.drop(
            columns="v2_eligible_matches"
        ).isna().all(axis=1).sum()),
        "advanced_missing_by_feature": advanced.isna().sum().to_dict(),
        "advanced_infinities": int(np.isinf(advanced.to_numpy()).sum()),
        "reconstruction": reconstruction,
        "seconds": round(perf_counter() - started, 3),
    }, indent=2))
