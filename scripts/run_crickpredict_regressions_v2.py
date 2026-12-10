"""Run the full suite with legacy Parquet reads restricted to development scope."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {
    "player_match_stats.parquet", "player_match_feature_matrix.parquet",
    "player_match_targets.parquet", "player_match_fantasy_points.parquet",
    "deliveries.parquet", "innings.parquet", "matches.parquet",
}


def main():
    reader = pd.read_parquet
    manifest = reader(ROOT / "data/processed/match_temporal_split.parquet", columns=["match_id", "split"])
    allowed = set(manifest.loc[manifest["split"].isin(["train", "validation"]), "match_id"].astype(str))

    def scoped_read(path, *args, **kwargs):
        name = Path(path).name
        if name in PROTECTED:
            filters = kwargs.get("filters")
            if not filters:
                if name != "player_match_stats.parquet":
                    raise ValueError(f"Unscoped performance read of {name}")
                filters = [("match_id", "in", sorted(allowed))]
                kwargs["filters"] = filters
            for field, operation, value in filters:
                ids = value if operation == "in" else [value]
                if field != "match_id" or operation not in {"in", "="} or not set(map(str, ids)) <= allowed:
                    raise ValueError(f"Out-of-scope predicate for {name}")
        return reader(path, *args, **kwargs)

    with patch.object(pd, "read_parquet", scoped_read):
        return pytest.main(["-p", "no:cacheprovider", "-q", str(ROOT / "tests")])


if __name__ == "__main__":
    raise SystemExit(main())
