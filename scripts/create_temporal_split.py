from pathlib import Path
import json

import pandas as pd

BASE = Path("data/processed")

EXPECTED_MATCHES = {
    "train": 950,
    "validation": 145,
    "test": 148,
}

def normalise_keys(df, name):
    df = df.copy()
    df["match_id"] = pd.to_numeric(
        df["match_id"], errors="raise"
    ).astype("int64")
    df["player_id"] = df["player_id"].astype("string").str.strip()

    if df[["match_id", "player_id"]].isna().any().any():
        raise ValueError(f"Null player-match key in {name}")

    if df.duplicated(["match_id", "player_id"]).any():
        raise ValueError(f"Duplicate player-match key in {name}")

    return df

print("\n========== TEMPORAL SPLIT BUILDER ==========")

matches = pd.read_parquet(BASE / "matches.parquet")
features = pd.read_parquet(
    BASE / "player_match_feature_matrix.parquet"
)
targets = pd.read_parquet(
    BASE / "player_match_targets.parquet"
)
fantasy = pd.read_parquet(
    BASE / "player_match_fantasy_points.parquet"
)
eligibility = pd.read_parquet(
    BASE / "player_match_eligibility.parquet"
)

print("\n1. NORMALISING AND VALIDATING SOURCE KEYS")

for name, frame in [
    ("features", features),
    ("targets", targets),
    ("fantasy points", fantasy),
    ("eligibility", eligibility),
]:
    frame["match_id"] = pd.to_numeric(
        frame["match_id"], errors="raise"
    ).astype("int64")
    frame["player_id"] = frame["player_id"].astype("string").str.strip()

    if frame[["match_id", "player_id"]].isna().any().any():
        raise SystemExit(f"Null key in {name}")

    if frame.duplicated(["match_id", "player_id"]).any():
        raise SystemExit(f"Duplicate key in {name}")

def key_set(df):
    return set(
        map(
            tuple,
            df[["match_id", "player_id"]].itertuples(
                index=False, name=None
            )
        )
    )

reference_keys = key_set(features)

for name, frame in [
    ("targets", targets),
    ("fantasy points", fantasy),
    ("eligibility", eligibility),
]:
    if key_set(frame) != reference_keys:
        raise SystemExit(
            f"Feature/{name} key mismatch. Split creation stopped."
        )

matches["match_id"] = pd.to_numeric(
    matches["match_id"], errors="raise"
).astype("int64")

matches["match_date"] = pd.to_datetime(
    matches["match_date"], errors="raise"
)

if matches["match_id"].duplicated().any():
    raise SystemExit("Duplicate match IDs in matches table.")

if len(matches) != 1243:
    raise SystemExit(f"Unexpected match count: {len(matches)}")

print("Feature keys: PASSED")
print("Target keys: PASSED")
print("Fantasy point keys: PASSED")
print("Eligibility keys: PASSED")

print("\n2. ASSIGNING MATCH-LEVEL SPLITS")

manifest = matches[
    ["match_id", "match_date", "season"]
].copy()

manifest["calendar_year"] = manifest["match_date"].dt.year

manifest["split"] = None

manifest.loc[
    manifest["calendar_year"] <= 2022,
    "split"
] = "train"

manifest.loc[
    manifest["calendar_year"].isin([2023, 2024]),
    "split"
] = "validation"

manifest.loc[
    manifest["calendar_year"].isin([2025, 2026]),
    "split"
] = "test"

if manifest["split"].isna().any():
    unassigned = manifest.loc[
        manifest["split"].isna(),
        ["match_id", "match_date", "season"]
    ]
    raise SystemExit(
        "Some matches have no split assignment:\n"
        + unassigned.to_string(index=False)
    )

match_counts = (
    manifest["split"].value_counts().to_dict()
)

if match_counts != EXPECTED_MATCHES:
    raise SystemExit(
        f"Unexpected match split counts: {match_counts}"
    )

date_ranges = {}

for split in ["train", "validation", "test"]:
    subset = manifest[manifest["split"] == split]

    date_ranges[split] = {
        "first_match": str(subset["match_date"].min().date()),
        "last_match": str(subset["match_date"].max().date()),
    }

print("Match counts:", match_counts)
print("Date ranges:", json.dumps(date_ranges, indent=2))

ordered = ["train", "validation", "test"]

for earlier, later in zip(ordered, ordered[1:]):
    earlier_max = manifest.loc[
        manifest["split"] == earlier, "match_date"
    ].max()

    later_min = manifest.loc[
        manifest["split"] == later, "match_date"
    ].min()

    if earlier_max >= later_min:
        raise SystemExit(
            f"Chronological boundary failure: {earlier} / {later}"
        )

print("Chronological match boundaries: PASSED")

print("\n3. BUILDING PLAYER-MATCH SPLIT MANIFEST")

player_split = features[
    ["match_id", "player_id"]
].merge(
    manifest[
        ["match_id", "match_date", "season", "calendar_year", "split"]
    ],
    on="match_id",
    how="left",
    validate="many_to_one",
)

player_split = player_split.merge(
    eligibility[
        [
            "match_id",
            "player_id",
            "fantasy_eligible_candidate",
            "non_roster_participant",
        ]
    ],
    on=["match_id", "player_id"],
    how="left",
    validate="one_to_one",
)

if len(player_split) != 28106:
    raise SystemExit(
        f"Unexpected player-match split size: {len(player_split)}"
    )

if player_split["split"].isna().any():
    raise SystemExit("Player-match record received no split.")

if player_split["fantasy_eligible_candidate"].isna().any():
    raise SystemExit("Missing fantasy eligibility flag.")

if player_split.duplicated(
    ["match_id", "player_id"]
).any():
    raise SystemExit("Duplicate player-match split records.")

split_counts = (
    player_split["split"].value_counts().to_dict()
)

eligible_counts = (
    player_split[
        player_split["fantasy_eligible_candidate"].astype(bool)
    ]["split"].value_counts().to_dict()
)

ineligible_counts = (
    player_split[
        ~player_split["fantasy_eligible_candidate"].astype(bool)
    ]["split"].value_counts().to_dict()
)

print("Player-match records:", len(player_split))
print("Player-match split counts:", split_counts)
print("Eligible records by split:", eligible_counts)
print("Ineligible records by split:", ineligible_counts)

print("\n4. SAVING SPLIT MANIFESTS")

manifest_path = BASE / "match_temporal_split.parquet"
player_path = BASE / "player_match_temporal_split.parquet"

manifest = manifest.sort_values(
    ["match_date", "match_id"]
).reset_index(drop=True)

player_split = player_split.sort_values(
    ["match_date", "match_id", "player_id"]
).reset_index(drop=True)

manifest.to_parquet(manifest_path, index=False)
player_split.to_parquet(player_path, index=False)

manifest_check = pd.read_parquet(manifest_path)
player_check = pd.read_parquet(player_path)

if len(manifest_check) != 1243:
    raise SystemExit("Match manifest round-trip failed.")

if len(player_check) != 28106:
    raise SystemExit("Player manifest round-trip failed.")

print("Match manifest round-trip: PASSED")
print("Player-match manifest round-trip: PASSED")

print("\n5. SAVING QUALITY REPORT")

report = {
    "status": "BUILT_PENDING_INDEPENDENT_VERIFICATION",
    "strategy": "chronological calendar-year split",
    "train_rule": "calendar_year <= 2022",
    "validation_rule": "calendar_year in [2023, 2024]",
    "test_rule": "calendar_year in [2025, 2026]",
    "total_matches": len(manifest),
    "total_player_match_records": len(player_split),
    "match_counts": {
        key: int(value)
        for key, value in match_counts.items()
    },
    "player_match_counts": {
        key: int(value)
        for key, value in split_counts.items()
    },
    "eligible_player_match_counts": {
        key: int(value)
        for key, value in eligible_counts.items()
    },
    "ineligible_player_match_counts": {
        key: int(value)
        for key, value in ineligible_counts.items()
    },
    "date_ranges": date_ranges,
    "no_random_row_split": True,
    "all_players_in_a_match_share_one_split": True,
    "feature_history_policy": (
        "Use strictly prior match dates only. Historical observations "
        "before each match may be used; same-match and future observations "
        "must not enter features."
    ),
    "files": {
        "match_manifest": str(manifest_path),
        "player_match_manifest": str(player_path),
    },
}

(BASE / "temporal_split_quality_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("\n========== TEMPORAL SPLIT BUILD COMPLETE ==========")
print("Matches:", len(manifest))
print("Player-match records:", len(player_split))
print("Train matches:", match_counts["train"])
print("Validation matches:", match_counts["validation"])
print("Test matches:", match_counts["test"])
print("Status: BUILT; INDEPENDENT VERIFICATION REQUIRED")
