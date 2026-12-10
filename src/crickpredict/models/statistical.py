"""Read-only statistical performance prediction.

The recent-form mapping and calculation function are extracted
from the fingerprint-verified original baseline training script.

Global means are recovered from the existing training metrics.
These are retrospective baseline estimates, not calibrated
participation probabilities or complete fantasy-point forecasts.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


def fail(message):
    raise ValueError(message)


# Original training source SHA256:
# e33c9b7b6b35b2a7aa726c329c7b9e3c99ac76d08f087df8cc49164f06245897

TARGETS = {
    "target_batting_runs": ("runs_mean_last_5", "direct"),
    "target_balls_faced": ("balls_faced_last_5", "per_appearance"),
    "target_fours": ("fours_last_5", "per_appearance"),
    "target_sixes": ("sixes_last_5", "per_appearance"),
    "target_wickets": ("wickets_last_5", "per_appearance"),
    "target_bowling_runs": ("bowling_runs_last_5", "per_appearance"),
    "target_legal_balls": ("legal_balls_bowled_last_5", "per_appearance"),
    "target_bowling_dot_balls": ("dot_balls_last_5", "per_appearance"),
    "target_catches": ("catches_last_5", "per_appearance"),
}


def recent_form_prediction(frame, target, global_mean):
    feature, mode = TARGETS[target]

    values = pd.to_numeric(
        frame[feature], errors="coerce"
    ).to_numpy(dtype=float)

    if mode == "direct":
        predictions = values.copy()

    elif mode == "per_appearance":
        appearances = pd.to_numeric(
            frame["matches_in_last_5"], errors="coerce"
        ).to_numpy(dtype=float)

        predictions = np.divide(
            values,
            appearances,
            out=np.full(len(frame), np.nan, dtype=float),
            where=appearances > 0,
        )

    else:
        fail(f"Unknown recent-form mode for {target}: {mode}")

    predictions[~np.isfinite(predictions)] = global_mean

    return np.maximum(predictions, 0.0)

METHODS = ("global_mean", "recent_form")

KEYS = ["match_id", "player_id"]

OUTPUT_METADATA = [
    "match_id",
    "player_id",
    "player_name",
    "match_date",
    "team",
    "opponent",
    "venue",
]


def select_values(values, allowed, label):

    if values is None:
        return tuple(allowed)

    if isinstance(values, str):
        values = (values,)
    else:
        values = tuple(values)

    if not values:
        raise ValueError(f"Empty {label} selection")

    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {label} selection")

    unknown = set(values) - set(allowed)

    if unknown:
        raise ValueError(
            f"Unknown {label}: {sorted(unknown)}"
        )

    return values


class StatisticalPredictor:
    """Generate original global-mean and recent-form predictions."""

    def __init__(
        self,
        artifact_directory,
        targets=None,
        methods=None,
    ):

        self.targets = select_values(
            targets, TARGETS, "target"
        )

        self.methods = select_values(
            methods, METHODS, "method"
        )

        self.artifact_directory = Path(
            artifact_directory
        ).resolve()

        self._global_means = self._load_training_means()

    def _load_training_means(self):

        directory = (
            self.artifact_directory / "baseline_models"
        )

        metadata = json.loads(
            (directory / "baseline_metadata.json").read_text()
        )

        if metadata.get("training_rows") != 20900:
            raise ValueError(
                "Unexpected original training record count"
            )

        if metadata.get("validation_rows") != 3467:
            raise ValueError(
                "Unexpected original validation record count"
            )

        if metadata.get("final_test_labels_loaded") is not False:
            raise ValueError(
                "Original holdout protection metadata invalid"
            )

        if set(metadata.get("targets", [])) != set(TARGETS):
            raise ValueError(
                "Baseline metadata target mismatch"
            )

        metrics = pd.read_csv(
            directory / "baseline_metrics.csv",
            usecols=["target", "baseline", "train_mean"],
            float_precision="round_trip"
        )

        if (
            len(metrics) != 27
            or set(metrics["target"]) != set(TARGETS)
            or metrics.duplicated(
                ["target", "baseline"]
            ).any()
        ):
            raise ValueError(
                "Unexpected baseline metrics schema"
            )

        means = {}

        for target in TARGETS:

            rows = metrics.loc[
                metrics["target"].eq(target)
            ]

            if (
                len(rows) != 3
                or set(rows["baseline"]) != {
                    "global_mean",
                    "recent_form",
                    "hist_gradient_boosting"
                }
            ):
                raise ValueError(
                    f"Missing baseline metrics: {target}"
                )

            values = rows[
                "train_mean"
            ].to_numpy(dtype=float)

            if (
                not np.isfinite(values).all()
                or (values < 0).any()
                or not np.all(values == values[0])
            ):
                raise ValueError(
                    f"Inconsistent training mean: {target}"
                )

            means[target] = float(values[0])

        return means

    @property
    def global_means(self):

        return self._global_means.copy()

    @property
    def prediction_columns(self):

        return [
            f"{target}_{method}"
            for target in self.targets
            for method in self.methods
        ]

    def _validate_features(self, features):

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if not features.columns.is_unique:
            raise ValueError("Duplicate feature columns")

        if any(
            str(col).startswith("target_")
            for col in features.columns
        ):
            raise ValueError(
                "Target columns prohibited"
            )

        required = set(KEYS)

        if "recent_form" in self.methods:

            required.update(
                TARGETS[target][0]
                for target in self.targets
            )

            if any(
                TARGETS[target][1] == "per_appearance"
                for target in self.targets
            ):
                required.add("matches_in_last_5")

        missing = required - set(features.columns)

        if missing:
            raise ValueError(
                f"Missing required features: {sorted(missing)}"
            )

        keys = features[KEYS].copy()

        if keys.isna().any().any():
            raise ValueError("Missing candidate keys")

        for col in KEYS:

            keys[col] = keys[col].astype("string")

            if keys[col].str.strip().eq("").any():
                raise ValueError("Empty candidate key")

        if keys.duplicated(KEYS).any():
            raise ValueError("Duplicate candidate keys")

        for col in required - set(KEYS):

            values = pd.to_numeric(
                features[col],
                errors="raise"
            ).to_numpy(
                dtype=float,
                na_value=np.nan
            )

            if np.isinf(values).any():
                raise ValueError(
                    f"Infinite feature values: {col}"
                )

            if (values < 0).any():
                raise ValueError(
                    f"Negative historical aggregate: {col}"
                )

            if col == "matches_in_last_5":

                finite = values[np.isfinite(values)]

                if (
                    (finite > 5).any()
                    or (finite != np.floor(finite)).any()
                ):
                    raise ValueError(
                        "Invalid recent appearance count"
                    )

        return keys

    def predict(self, features):
        """Return statistical estimates in original candidate order."""

        keys = self._validate_features(features)

        columns = [
            col for col in OUTPUT_METADATA
            if col in features.columns
        ]

        result = features[
            columns
        ].copy().reset_index(drop=True)

        for col in KEYS:
            result[col] = keys[col].reset_index(drop=True)

        outputs = {}

        for target in self.targets:

            global_mean = self._global_means[target]

            for method in self.methods:

                if method == "global_mean":

                    values = np.full(
                        len(features),
                        global_mean,
                        dtype=float
                    )

                else:

                    values = recent_form_prediction(
                        features,
                        target,
                        global_mean
                    )

                values = np.asarray(
                    values,
                    dtype=float
                )

                if values.shape != (len(features),):
                    raise RuntimeError(
                        "Statistical output shape mismatch"
                    )

                if (
                    not np.isfinite(values).all()
                    or (values < 0).any()
                ):
                    raise RuntimeError(
                        "Invalid statistical prediction"
                    )

                outputs[f"{target}_{method}"] = values

        output = pd.DataFrame(
            outputs,
            columns=self.prediction_columns
        )

        result = pd.concat(
            [result, output],
            axis=1
        )

        if len(result) != len(features):
            raise RuntimeError(
                "Statistical candidate coverage mismatch"
            )

        return result
