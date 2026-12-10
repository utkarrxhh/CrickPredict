"""Historical batting-entry and bowling-workload reconstruction.

This module produces historical observations, NOT pre-match
predictors. Current-match observations must never be used
as inputs when predicting that same match.

Bowling phases are conventional fixed over bands, not
certified mandatory powerplay classifications.

Observed batting-entry positions are not official scorecard
batting-order positions.
"""

import numpy as np
import pandas as pd


KEYS = ["match_id", "player_id"]

INNINGS_KEYS = [
    "match_id",
    "innings_number"
]

DELIVERY_KEYS = INNINGS_KEYS + [
    "delivery_sequence"
]

DELIVERY_COLUMNS = DELIVERY_KEYS + [
    "over_number",
    "batter_id",
    "non_striker_id",
    "bowler_id",
    "legal_delivery",
]

INNINGS_COLUMNS = INNINGS_KEYS + [
    "super_over",
]

STATS_COLUMNS = KEYS + [
    "player_name",
    "match_date",
    "season",
    "venue",
    "team",
    "opponent",
    "roster_listed",
    "participated_regular",
    "has_batted",
    "has_bowled",
    "batting_runs",
    "balls_faced",
    "fours",
    "sixes",
    "wickets_credited",
    "bowling_runs_conceded",
    "legal_balls_bowled",
    "bowling_dot_balls",
    "catches",
    "stumpings",
]

ROLE_COLUMNS = [
    "observed_batting_entries",
    "observed_batting_position",
    "observed_opening",
    "observed_top4",
    "batting_entry_ambiguous",
    "observed_bowling_deliveries",
    "reconstructed_legal_balls",
    "early_legal_balls",
    "middle_legal_balls",
    "late_legal_balls",
    "early_bowling_share",
    "middle_bowling_share",
    "late_bowling_share",
    "history_eligible",
]

COUNT_COLUMNS = [
    "observed_batting_entries",
    "observed_bowling_deliveries",
    "reconstructed_legal_balls",
    "early_legal_balls",
    "middle_legal_balls",
    "late_legal_balls",
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


def copy_required(frame, columns, label):

    require(
        isinstance(frame, pd.DataFrame),
        f"{label}: expected DataFrame"
    )

    require(
        frame.columns.is_unique,
        f"{label}: duplicate columns"
    )

    missing = set(columns) - set(frame.columns)

    require(
        not missing,
        f"{label}: missing columns {sorted(missing)}"
    )

    return frame[columns].copy()


def normalize_identifiers(frame, columns, label):

    for col in columns:

        require(
            frame[col].notna().all(),
            f"{label}: missing identifier {col}"
        )

        frame[col] = frame[col].astype("string")

        require(
            frame[col].str.strip().ne("").all(),
            f"{label}: empty identifier {col}"
        )


def validate_integer_column(frame, col):

    values = pd.to_numeric(
        frame[col],
        errors="raise"
    ).to_numpy(
        dtype=float,
        na_value=np.nan
    )

    require(
        np.isfinite(values).all(),
        f"Non-finite integer column: {col}"
    )

    require(
        (values == np.floor(values)).all(),
        f"Non-integer values: {col}"
    )

    require(
        (values >= 0).all(),
        f"Negative values: {col}"
    )

    frame[col] = values.astype(np.int64)


def validate_boolean_column(frame, col):

    require(
        pd.api.types.is_bool_dtype(frame[col]),
        f"Expected boolean column: {col}"
    )

    require(
        frame[col].notna().all(),
        f"Missing boolean values: {col}"
    )


def validate_unique(frame, keys, label):

    require(
        not frame.duplicated(keys).any(),
        f"{label}: duplicate keys {keys}"
    )


def safe_ratio(numerator, denominator):

    numerator = np.asarray(
        numerator, dtype=float
    )

    denominator = np.asarray(
        denominator, dtype=float
    )

    return np.divide(
        numerator,
        denominator,
        out=np.full(
            numerator.shape,
            np.nan,
            dtype=float
        ),
        where=denominator > 0
    )


class RoleHistoryBuilder:
    """Build historical role observations without writing files.

    An explicit allowed match-ID collection is mandatory.

    All input tables must be restricted to that collection
    before reconstruction. Unexpected matches are rejected,
    never silently filtered.
    """

    def __init__(self, allowed_match_ids):

        require(
            allowed_match_ids is not None,
            "Explicit temporal scope required"
        )

        require(
            not isinstance(allowed_match_ids, str),
            "Expected a collection of match IDs"
        )

        ids = pd.Series(
            list(allowed_match_ids),
            dtype="string"
        )

        require(
            not ids.empty,
            "Empty temporal scope"
        )

        require(
            ids.notna().all(),
            "Missing allowed match ID"
        )

        require(
            ids.str.strip().ne("").all(),
            "Empty allowed match ID"
        )

        self.allowed_match_ids = frozenset(
            ids.tolist()
        )

        self._diagnostics = None

    @property
    def diagnostics(self):

        if self._diagnostics is None:
            return {}

        return self._diagnostics.copy()

    def _validate_scope(self, frame, label):

        unexpected = (
            set(frame["match_id"])
            - self.allowed_match_ids
        )

        require(
            not unexpected,
            f"{label}: out-of-scope matches "
            f"{sorted(unexpected)[:10]}"
        )

    def _prepare_inputs(
        self,
        deliveries,
        innings,
        player_stats
    ):

        d = copy_required(
            deliveries,
            DELIVERY_COLUMNS,
            "Deliveries"
        )

        i = copy_required(
            innings,
            INNINGS_COLUMNS,
            "Innings"
        )

        s = copy_required(
            player_stats,
            STATS_COLUMNS,
            "Player statistics"
        )

        normalize_identifiers(
            d,
            [
                "match_id",
                "batter_id",
                "non_striker_id",
                "bowler_id"
            ],
            "Deliveries"
        )

        normalize_identifiers(
            i,
            ["match_id"],
            "Innings"
        )

        normalize_identifiers(
            s,
            KEYS,
            "Player statistics"
        )

        for label, frame in [
            ("Deliveries", d),
            ("Innings", i),
            ("Player statistics", s)
        ]:

            self._validate_scope(
                frame, label
            )

        for col in [
            "innings_number",
            "delivery_sequence",
            "over_number"
        ]:

            validate_integer_column(d, col)

        validate_integer_column(
            i, "innings_number"
        )

        require(
            d["innings_number"].ge(1).all()
            and i["innings_number"].ge(1).all(),
            "Invalid innings numbering"
        )

        require(
            d["delivery_sequence"].ge(1).all(),
            "Invalid delivery sequence"
        )

        validate_boolean_column(
            d, "legal_delivery"
        )

        validate_boolean_column(
            i, "super_over"
        )

        for col in [
            "roster_listed",
            "participated_regular",
            "has_batted",
            "has_bowled"
        ]:

            validate_boolean_column(s, col)

        for col in [
            "batting_runs",
            "balls_faced",
            "fours",
            "sixes",
            "wickets_credited",
            "bowling_runs_conceded",
            "legal_balls_bowled",
            "bowling_dot_balls",
            "catches",
            "stumpings"
        ]:

            validate_integer_column(s, col)

        validate_unique(
            d, DELIVERY_KEYS, "Deliveries"
        )

        validate_unique(
            i, INNINGS_KEYS, "Innings"
        )

        validate_unique(
            s, KEYS, "Player statistics"
        )

        dates = pd.to_datetime(
            s["match_date"],
            errors="raise"
        )

        require(
            dates.notna().all(),
            "Missing historical match dates"
        )

        require(
            dates.dt.tz is None,
            "Timezone-aware historical dates prohibited"
        )

        require(
            dates.eq(dates.dt.normalize()).all(),
            "Expected historical calendar dates"
        )

        s["match_date"] = dates

        require(
            s.groupby("match_id")["match_date"]
            .nunique().le(1).all(),
            "Inconsistent match dates"
        )

        require(
            d["batter_id"].ne(
                d["non_striker_id"]
            ).all(),
            "Identical batter and non-striker IDs"
        )

        return d, i, s

    def _regular_deliveries(self, deliveries, innings):

        joined = deliveries.merge(
            innings,
            on=INNINGS_KEYS,
            how="left",
            validate="many_to_one",
            indicator=True
        )

        require(
            joined["_merge"].eq("both").all(),
            "Deliveries without innings records"
        )

        regular = joined.loc[
            ~joined["super_over"]
        ].drop(
            columns=["_merge", "super_over"]
        ).copy()

        require(
            regular["over_number"]
            .between(0, 19).all(),
            "Regular innings outside supported over bands"
        )

        regular = regular.sort_values(
            DELIVERY_KEYS
        ).reset_index(drop=True)

        first = regular.groupby(
            INNINGS_KEYS,
            sort=False
        ).head(1)

        require(
            first["over_number"].eq(0).all(),
            "Regular innings missing initial over"
        )

        require(
            first["delivery_sequence"].eq(1).all(),
            "Regular innings missing initial delivery"
        )

        return regular

    def _batting_entries(self, regular):

        striker = regular[
            DELIVERY_KEYS + ["batter_id"]
        ].rename(
            columns={"batter_id": "player_id"}
        )

        non_striker = regular[
            DELIVERY_KEYS + ["non_striker_id"]
        ].rename(
            columns={"non_striker_id": "player_id"}
        )

        events = pd.concat(
            [striker, non_striker],
            ignore_index=True
        )

        entries = events.groupby(
            INNINGS_KEYS + ["player_id"],
            as_index=False,
            sort=False
        )["delivery_sequence"].min()

        entries = entries.rename(
            columns={
                "delivery_sequence":
                    "first_observed_delivery"
            }
        )

        entries["entry_position"] = (
            entries.groupby(
                INNINGS_KEYS
            )["first_observed_delivery"]
            .rank(method="average")
        )

        entries["opening"] = (
            entries["first_observed_delivery"].eq(1)
        )

        entries["entry_tie_size"] = (
            entries.groupby(
                INNINGS_KEYS
                + ["first_observed_delivery"]
            )["player_id"]
            .transform("size")
        )

        entries["ambiguous"] = (
            entries["entry_tie_size"].gt(1)
        )

        # The opening pair shares positions 1 and 2.
        # Other simultaneous entrants receive the
        # midpoint of their tied observed positions.
        #
        # Top-four status is left unknown when a tie
        # spans the fourth-position boundary.

        lower = (
            entries["entry_position"]
            - (entries["entry_tie_size"] - 1) / 2
        )

        upper = (
            entries["entry_position"]
            + (entries["entry_tie_size"] - 1) / 2
        )

        entries["top4"] = np.select(
            [
                upper.le(4),
                lower.gt(4)
            ],
            [
                1.0,
                0.0
            ],
            default=np.nan
        )

        counts = entries.groupby(
            INNINGS_KEYS
        ).size()

        require(
            counts.between(2, 11).all(),
            "Unsupported observed batting-entry count"
        )

        opening_counts = entries.groupby(
            INNINGS_KEYS
        )["opening"].sum()

        require(
            opening_counts.eq(2).all(),
            "Invalid opening-pair reconstruction"
        )

        require(
            entries.loc[
                entries["opening"],
                "entry_position"
            ].eq(1.5).all(),
            "Opening-position ambiguity handling failed"
        )

        return entries

    def _batting_summary(self, entries):

        return entries.groupby(
            KEYS,
            as_index=False
        ).agg(
            observed_batting_entries=(
                "entry_position", "size"
            ),
            observed_batting_position=(
                "entry_position", "mean"
            ),
            observed_opening=(
                "opening", "max"
            ),
            observed_top4=(
                "top4", "max"
            ),
            batting_entry_ambiguous=(
                "ambiguous", "max"
            )
        )

    def _bowling_summary(self, regular):

        frame = regular[
            [
                "match_id",
                "bowler_id",
                "over_number",
                "legal_delivery"
            ]
        ].rename(
            columns={
                "bowler_id": "player_id"
            }
        ).copy()

        frame["early_legal_balls"] = (
            frame["legal_delivery"]
            & frame["over_number"].lt(6)
        ).astype(np.int64)

        frame["middle_legal_balls"] = (
            frame["legal_delivery"]
            & frame["over_number"].between(6, 14)
        ).astype(np.int64)

        frame["late_legal_balls"] = (
            frame["legal_delivery"]
            & frame["over_number"].ge(15)
        ).astype(np.int64)

        return frame.groupby(
            KEYS,
            as_index=False
        ).agg(
            observed_bowling_deliveries=(
                "legal_delivery", "size"
            ),
            reconstructed_legal_balls=(
                "legal_delivery", "sum"
            ),
            early_legal_balls=(
                "early_legal_balls", "sum"
            ),
            middle_legal_balls=(
                "middle_legal_balls", "sum"
            ),
            late_legal_balls=(
                "late_legal_balls", "sum"
            )
        )

    def _verify_participant_coverage(
        self,
        player_stats,
        observed,
        label
    ):

        alignment = observed[KEYS].merge(
            player_stats[KEYS],
            on=KEYS,
            how="left",
            validate="one_to_one",
            indicator=True
        )

        require(
            alignment["_merge"].eq("both").all(),
            f"{label}: missing player-match statistics"
        )

    def build(
        self,
        deliveries,
        innings,
        player_stats
    ):
        """Return reconstructed historical player-match observations."""

        self._diagnostics = None

        d, i, s = self._prepare_inputs(
            deliveries,
            innings,
            player_stats
        )

        regular = self._regular_deliveries(
            d, i
        )

        entries = self._batting_entries(
            regular
        )

        batting = self._batting_summary(
            entries
        )

        bowling = self._bowling_summary(
            regular
        )

        self._verify_participant_coverage(
            s, batting, "Batting"
        )

        self._verify_participant_coverage(
            s, bowling, "Bowling"
        )

        result = s.merge(
            batting,
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False
        ).merge(
            bowling,
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False
        )

        for col in COUNT_COLUMNS:

            result[col] = (
                result[col]
                .fillna(0)
                .astype(np.int64)
            )

        for col in [
            "observed_opening",
            "batting_entry_ambiguous"
        ]:

            result[col] = (
                result[col]
                .astype("boolean")
                .fillna(False)
                .astype(bool)
            )

        no_entry = (
            result["observed_batting_entries"].eq(0)
        )

        result.loc[
            no_entry, "observed_top4"
        ] = 0.0

        phase_total = result[
            [
                "early_legal_balls",
                "middle_legal_balls",
                "late_legal_balls"
            ]
        ].sum(axis=1)

        require(
            phase_total.eq(
                result["reconstructed_legal_balls"]
            ).all(),
            "Over-band workload conservation failed"
        )

        require(
            result["reconstructed_legal_balls"].eq(
                result["legal_balls_bowled"]
            ).all(),
            "Reconstructed bowling workload mismatch"
        )

        require(
            result[
                "observed_bowling_deliveries"
            ].ge(
                result["reconstructed_legal_balls"]
            ).all(),
            "Legal balls exceed observed deliveries"
        )

        require(
            int(
                result[
                    "reconstructed_legal_balls"
                ].sum()
            ) == int(
                regular["legal_delivery"].sum()
            ),
            "Global legal-ball conservation failed"
        )

        for band in ["early", "middle", "late"]:

            result[f"{band}_bowling_share"] = (
                safe_ratio(
                    result[f"{band}_legal_balls"],
                    result["reconstructed_legal_balls"]
                )
            )

        result["history_eligible"] = (
            result["roster_listed"]
            | result["participated_regular"]
        )

        require(
            result.loc[
                no_entry,
                "observed_batting_position"
            ].isna().all(),
            "Unobserved batting position must remain missing"
        )

        require(
            len(result) == len(s),
            "Historical player-match coverage mismatch"
        )

        require(
            result[KEYS].reset_index(drop=True).equals(
                s[KEYS].reset_index(drop=True)
            ),
            "Historical candidate order changed"
        )

        validate_unique(
            result, KEYS, "Role history"
        )

        self._validate_scope(
            result, "Role history"
        )

        regular_innings_count = len(
            regular[INNINGS_KEYS].drop_duplicates()
        )

        self._diagnostics = {
            "input_deliveries": len(d),
            "regular_deliveries": len(regular),
            "super_over_deliveries_excluded":
                len(d) - len(regular),
            "regular_innings": regular_innings_count,
            "opening_pairs": regular_innings_count,
            "observed_batting_entries": len(entries),
            "ambiguous_nonopening_entries": int(
                (
                    entries["ambiguous"]
                    & ~entries["opening"]
                ).sum()
            ),
            "player_match_rows": len(result),
            "bowling_workload_comparisons": len(result),
            "bowling_workload_mismatches": 0,
            "early_legal_balls": int(
                result["early_legal_balls"].sum()
            ),
            "middle_legal_balls": int(
                result["middle_legal_balls"].sum()
            ),
            "late_legal_balls": int(
                result["late_legal_balls"].sum()
            ),
        }

        return result[
            STATS_COLUMNS + ROLE_COLUMNS
        ].reset_index(drop=True)
