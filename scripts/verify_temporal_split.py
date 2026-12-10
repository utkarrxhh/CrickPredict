from pathlib import Path
import json

import pandas as pd

BASE = Path("data/processed")

print("\n========== INDEPENDENT TEMPORAL SPLIT AUDIT ==========")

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

manifest = pd.read_parquet(
    BASE / "match_temporal_split.parquet"
)
player_split = pd.read_parquet(
    BASE / "player_match_temporal_split.parquet"
)

report_path = BASE / "temporal_split_quality_report.json"
report = json.loads(report_path.read_text(encoding="utf-8"))

KEYS = ["match_id", "player_id"]

def norm_match_id(df):
    result = df.copy()
    result["match_id"] = pd.to_numeric(
        result["match_id"], errors="raise"
    ).astype("int64")
    return result

def norm_player_keys(df):
    result = norm_match_id(df)
    result["player_id"] = result["player_id"].astype("string").str.strip()
    return result

def key_set(df):
    return set(
        map(
            tuple,
            df[KEYS].itertuples(index=False, name=None)
        )
    )

matches = norm_match_id(matches)
features = norm_player_keys(features)
targets = norm_player_keys(targets)
fantasy = norm_player_keys(fantasy)
eligibility = norm_player_keys(eligibility)
player_split = norm_player_keys(player_split)
manifest = norm_match_id(manifest)

print("\n1. INDEPENDENT MATCH SPLIT RECONSTRUCTION")

matches["match_date"] = pd.to_datetime(
    matches["match_date"], errors="raise"
)

expected = matches[
    ["match_id", "match_date", "season"]
].copy()

expected["calendar_year"] = expected["match_date"].dt.year
expected["split"] = None

expected.loc[
    expected["calendar_year"] <= 2022, "split"
] = "train"

expected.loc[
    expected["calendar_year"].isin([2023, 2024]), "split"
] = "validation"

expected.loc[
    expected["calendar_year"].isin([2025, 2026]), "split"
] = "test"

if expected["split"].isna().any():
    raise SystemExit("Independent split leaves some matches unassigned.")

expected = expected.sort_values("match_id").reset_index(drop=True)
actual = manifest.sort_values("match_id").reset_index(drop=True)

if len(actual) != len(expected):
    raise SystemExit("Match manifest row count mismatch.")

if set(actual["match_id"]) != set(expected["match_id"]):
    raise SystemExit("Match manifest ID coverage mismatch.")

comparison = actual.merge(
    expected,
    on="match_id",
    how="outer",
    suffixes=("_actual", "_expected"),
    validate="one_to_one",
    indicator=True,
)

if not comparison["_merge"].eq("both").all():
    raise SystemExit("Match manifest coverage mismatch.")

for field in [
    "match_date",
    "season",
    "calendar_year",
    "split",
]:
    a = comparison[f"{field}_actual"].astype(str)
    b = comparison[f"{field}_expected"].astype(str)

    if not a.eq(b).all():
        raise SystemExit(
            f"Independent match split mismatch in {field}"
        )

print("Independent match assignment: PASSED")

expected_counts = {
    "train": 950,
    "validation": 145,
    "test": 148,
}

actual_counts = manifest["split"].value_counts().to_dict()

if actual_counts != expected_counts:
    raise SystemExit(f"Match split counts mismatch: {actual_counts}")

print("Match counts:", actual_counts)
print("Season/date assignments: PASSED")

print("\n2. CHRONOLOGICAL BOUNDARY CHECK")

date_ranges = {}

for split in ["train", "validation", "test"]:
    subset = manifest[manifest["split"] == split]
    first = pd.to_datetime(subset["match_date"]).min()
    last = pd.to_datetime(subset["match_date"]).max()

    date_ranges[split] = (first, last)

if not (
    date_ranges["train"][1] < date_ranges["validation"][0]
    and date_ranges["validation"][1] < date_ranges["test"][0]
):
    raise SystemExit("Chronological date boundaries overlap.")

print("Train ends before validation: PASSED")
print("Validation ends before test: PASSED")

print("\n3. PLAYER-MATCH KEY AND SPLIT VALIDATION")

for name, frame in [
    ("targets", targets),
    ("fantasy points", fantasy),
    ("eligibility", eligibility),
]:
    if key_set(frame) != key_set(features):
        raise SystemExit(f"Feature/{name} key mismatch.")

if key_set(player_split) != key_set(features):
    raise SystemExit("Player split manifest key mismatch.")

if player_split.duplicated(KEYS).any():
    raise SystemExit("Duplicate player-match split key.")

expected_player = features[KEYS].merge(
    manifest[
        ["match_id", "match_date", "season", "calendar_year", "split"]
    ],
    on="match_id",
    how="left",
    validate="many_to_one",
)

expected_player = expected_player.merge(
    eligibility[
        KEYS + [
            "fantasy_eligible_candidate",
            "non_roster_participant",
        ]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one",
)

comparison = player_split.merge(
    expected_player,
    on=KEYS,
    how="outer",
    suffixes=("_actual", "_expected"),
    validate="one_to_one",
    indicator=True,
)

if not comparison["_merge"].eq("both").all():
    raise SystemExit("Player manifest coverage mismatch.")

for field in [
    "match_date",
    "season",
    "calendar_year",
    "split",
    "fantasy_eligible_candidate",
    "non_roster_participant",
]:
    a = comparison[f"{field}_actual"].astype(str)
    b = comparison[f"{field}_expected"].astype(str)

    if not a.eq(b).all():
        raise SystemExit(
            f"Player-match split assignment mismatch: {field}"
        )

print("Player-match key coverage: PASSED")
print("Each player inherits the match split: PASSED")
print("All target/fantasy/eligibility keys: PASSED")

print("\n4. PER-MATCH SPLIT CONSISTENCY")

counts_per_match = (
    player_split.groupby("match_id")["split"]
    .nunique()
)

if not counts_per_match.eq(1).all():
    raise SystemExit("Players from one match span multiple splits.")

print("No match appears in multiple splits: PASSED")

print("\n5. ELIGIBILITY COUNTS BY SPLIT")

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

print("Eligible records:", eligible_counts)
print("Ineligible records:", ineligible_counts)

print("\n6. SAVED REPORT VALIDATION")

if report["total_matches"] != 1243:
    raise SystemExit("Report match count mismatch.")

if report["total_player_match_records"] != 28106:
    raise SystemExit("Report player-match count mismatch.")

if report["match_counts"] != expected_counts:
    raise SystemExit("Report match split counts mismatch.")

report["status"] = "INDEPENDENTLY_VERIFIED"
report["independent_verification"] = {
    "status": "PASSED",
    "match_assignments_reconstructed": True,
    "chronological_boundaries": True,
    "player_match_key_matching": True,
    "all_match_players_share_split": True,
    "target_fantasy_eligibility_key_matching": True,
}

report["verified_eligible_player_match_counts"] = {
    key: int(value)
    for key, value in eligible_counts.items()
}

report["verified_ineligible_player_match_counts"] = {
    key: int(value)
    for key, value in ineligible_counts.items()
}

report_path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8",
)

print("Report status update: PASSED")

print("\n========== ALL TEMPORAL SPLIT CHECKS PASSED ==========")
print("Matches:", len(manifest))
print("Player-match records:", len(player_split))
print("Train matches:", expected_counts["train"])
print("Validation matches:", expected_counts["validation"])
print("Test matches:", expected_counts["test"])
print("FINAL STATUS: INDEPENDENTLY VERIFIED")
