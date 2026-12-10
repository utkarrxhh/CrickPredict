"""Apply existing fitted preprocessing without fitting new objects."""

import numpy as np
import pandas as pd


KEYS = ["match_id", "player_id"]

CATEGORICAL = [
    "venue",
    "team",
    "opponent",
]

ENCODED_FEATURE_COUNT = 181


class ModelInputContract:
    """Validated input contract shared by HGB and XGBoost."""

    def __init__(self, schema):

        self.numeric_features = tuple(
            schema["numeric_features"]
        )

        if (
            len(self.numeric_features) != 112
            or len(set(self.numeric_features)) != 112
        ):
            raise ValueError(
                "Expected exactly 112 unique numeric features"
            )

        self.numeric_predictors = (
            self.numeric_features + ("match_year",)
        )

        self.categorical_predictors = tuple(CATEGORICAL)

        self.predictor_columns = (
            self.numeric_predictors
            + self.categorical_predictors
        )

        if len(set(self.predictor_columns)) != 116:
            raise ValueError(
                "Invalid model predictor schema"
            )

    def prepare(self, features):
        """Create raw model inputs without modifying the caller."""

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame")

        if not features.columns.is_unique:
            raise ValueError(
                "Duplicate feature columns"
            )

        if any(
            str(col).startswith("target_")
            for col in features.columns
        ):
            raise ValueError(
                "Target columns prohibited in prediction inputs"
            )

        required = (
            KEYS
            + ["match_date"]
            + list(self.numeric_features)
            + CATEGORICAL
        )

        missing = set(required) - set(features.columns)

        if missing:
            raise ValueError(
                f"Missing prediction columns: {sorted(missing)}"
            )

        frame = features[required].copy()

        if frame[KEYS].isna().any().any():
            raise ValueError("Missing candidate keys")

        for col in KEYS:

            frame[col] = frame[col].astype("string")

            if frame[col].str.strip().eq("").any():
                raise ValueError("Empty candidate key")

        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate candidate keys")

        dates = pd.to_datetime(
            frame["match_date"], errors="raise"
        )

        if dates.isna().any():
            raise ValueError("Missing prediction dates")

        if dates.dt.tz is not None:
            raise ValueError(
                "Timezone-aware match dates prohibited"
            )

        if not dates.eq(dates.dt.normalize()).all():
            raise ValueError(
                "Expected calendar dates without time components"
            )

        frame["match_year"] = dates.dt.year.astype("float64")

        for col in self.numeric_features:

            if not (
                pd.api.types.is_numeric_dtype(frame[col])
                or pd.api.types.is_bool_dtype(frame[col])
            ):
                raise ValueError(
                    f"Non-numeric predictor: {col}"
                )

        values = frame[
            list(self.numeric_predictors)
        ].to_numpy(dtype=np.float64, na_value=np.nan)

        if np.isinf(values).any():
            raise ValueError(
                "Infinite numerical predictor values"
            )

        for col in CATEGORICAL:

            if frame[col].isna().any():
                raise ValueError(
                    f"Missing categorical predictor: {col}"
                )

            if not frame[col].map(
                lambda value: isinstance(value, str)
            ).all():
                raise ValueError(
                    f"Expected string category: {col}"
                )

            if frame[col].str.strip().eq("").any():
                raise ValueError(
                    f"Empty categorical predictor: {col}"
                )

        return frame[list(self.predictor_columns)]

    def validate_preprocessor(self, preprocessor):

        expected = list(self.predictor_columns)

        actual = list(
            getattr(preprocessor, "feature_names_in_", [])
        )

        if actual != expected:
            raise ValueError(
                "Fitted preprocessor feature contract mismatch"
            )

        names = preprocessor.get_feature_names_out()

        if len(names) != ENCODED_FEATURE_COUNT:
            raise ValueError(
                "Unexpected encoded feature count"
            )

    def transform(self, preprocessor, prepared):
        """Transform using the fitted training-time encoder."""

        self.validate_preprocessor(preprocessor)

        if list(prepared.columns) != list(
            self.predictor_columns
        ):
            raise ValueError(
                "Prepared predictor order mismatch"
            )

        if prepared.empty:
            return np.empty(
                (0, ENCODED_FEATURE_COUNT),
                dtype=np.float32
            )

        encoded = np.asarray(
            preprocessor.transform(prepared),
            dtype=np.float32
        )

        expected_shape = (
            len(prepared),
            ENCODED_FEATURE_COUNT
        )

        if encoded.shape != expected_shape:
            raise ValueError(
                f"Unexpected encoded shape: {encoded.shape}"
            )

        if np.isinf(encoded).any():
            raise ValueError(
                "Infinite transformed predictor values"
            )

        # NaN values are intentionally preserved.
        return encoded
