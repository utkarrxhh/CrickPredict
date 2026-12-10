"""Publish the development-only V2 dataset and its feature contract once."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from crickpredict.features.advanced import NUMERIC_FEATURES
from crickpredict.features.inference import METADATA
from crickpredict.features.role_history import DELIVERY_COLUMNS, INNINGS_COLUMNS, STATS_COLUMNS
from scripts.build_advanced_feature_matrix import DATA, build_matrix

GROUPS = {
    "V2-A": list(NUMERIC_FEATURES[:12]),
    "V2-B": list(NUMERIC_FEATURES[12:26]),
    "V2-C": list(NUMERIC_FEATURES[26:40]),
    "V2-D": list(NUMERIC_FEATURES[40:]),
}
MATRIX_NAME = "player_match_advanced_features_v2.parquet"
SCHEMA_NAME = "advanced_feature_schema_v2.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scoped_fingerprints(data, matrix, original):
    ids = sorted(matrix["match_id"].astype(str).unique())
    sources = {
        "deliveries.parquet": DELIVERY_COLUMNS,
        "innings.parquet": INNINGS_COLUMNS,
        "player_match_stats.parquet": STATS_COLUMNS,
        "match_temporal_split.parquet": ["match_id", "match_date", "split"],
    }
    result = {"final_feature_schema.json": {"sha256_file": digest(data / "final_feature_schema.json")}}
    for name, columns in sources.items():
        match_ids = list(map(int, ids)) if name == "match_temporal_split.parquet" else ids
        frame = pd.read_parquet(data / name, columns=columns, filters=[("match_id", "in", match_ids)])
        result[name] = fingerprint_frame(frame)
    result["player_match_feature_matrix.parquet"] = fingerprint_frame(matrix[original["feature_columns"]])
    return result


def fingerprint_frame(frame):
    row_hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy(dtype="<u8")
    header = json.dumps([(name, str(dtype)) for name, dtype in frame.dtypes.items()])
    return {
        "rows": len(frame),
        "sha256_pandas_row_hashes": hashlib.sha256(header.encode() + row_hashes.tobytes()).hexdigest(),
    }


def publish(data=DATA):
    matrix_path, schema_path = (data / name for name in (MATRIX_NAME, SCHEMA_NAME))
    for path in (matrix_path, schema_path):
        if os.path.lexists(path):
            raise FileExistsError(path)
    matrix, diagnostics = build_matrix(data)
    original = json.loads((data / "final_feature_schema.json").read_text())
    numeric = [*original["numeric_features"], *NUMERIC_FEATURES]
    if matrix.shape != (24538, 168) or len(set(numeric)) != 160:
        raise ValueError("Unexpected V2 dimensions")
    if np.isinf(matrix[numeric].to_numpy(dtype=float)).any():
        raise ValueError("Infinite V2 matrix values")
    schema = {
        "version": 2, "rows": len(matrix), "total_columns": matrix.shape[1],
        "metadata_columns": METADATA, "feature_columns": list(matrix),
        "numeric_features": numeric,
        "feature_groups": {"V1": original["numeric_features"], **GROUPS},
        "temporal_rules": {
            "partitions": {"train": "through 2022", "selection": 2023, "evaluation": 2024},
            "match_counts": {"train": 950, "validation": 145},
            "history": "Strictly earlier calendar dates. Same-day and future records excluded.",
            "eligibility": "Historical roster_listed OR participated_regular.",
            "regular_play": "Exclude super overs. Zero-indexed bowling bands 0–5, 6–14, 15–19.",
            "recent_window": "Last five distinct eligible dates, including all matches on those dates.",
            "ew_half_life_days": [30, 120],
        },
        "missing_value_semantics": {
            "cold_start": "Zero eligible matches, all other advanced values missing.",
            "conditional_features": "Missing with no applicable observations or zero denominator.",
            "dispersion": "Sample standard deviation, missing with fewer than two observations.",
            "observed_entry": "Openers and simultaneous entrants receive midpoint positions. Top-four boundary ties are unknown.",
            "zero": "A measured absence of activity or a zero rate on defined support.",
        },
        "reconstruction": diagnostics,
        "source_fingerprints": scoped_fingerprints(data, matrix, original),
        "fingerprint_scope": "Row hashes cover projected development rows in read order. Source schema uses file SHA-256.",
    }
    # Same filesystem so publication is atomic per file and cannot overwrite.
    with tempfile.TemporaryDirectory(prefix=".v2-staging-", dir=data) as directory:
        staged_matrix = Path(directory) / MATRIX_NAME
        matrix.to_parquet(staged_matrix, index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staged_matrix), matrix, check_exact=True)
        schema["matrix_sha256"] = digest(staged_matrix)
        staged_schema = Path(directory) / SCHEMA_NAME
        staged_schema.write_text(json.dumps(schema, indent=2, allow_nan=False) + "\n")
        os.link(staged_matrix, matrix_path)
        try:
            os.link(staged_schema, schema_path)
        except OSError:
            matrix_path.unlink()
            raise
    return matrix.shape


if __name__ == "__main__":
    print("Published V2 matrix:", publish())
