# Dependency and deployment readiness

## Verified local environment

The tested environment is Python 3.13 on Apple Silicon with the project's pinned `requirements.txt`. Core runtime packages are Streamlit, Altair, pandas, PyArrow, NumPy, scikit-learn, XGBoost, SciPy, joblib, threadpoolctl and Pillow. SciPy provides HiGHS MILP. `pip check` found no broken requirements in the local environment. The app uses local Parquet and trusted fitted artifacts, and needs neither credentials nor a paid API. Local HTTP, browser rendering and the corrected pilot workflow were tested.

The existing requirements are a full local-workspace lock with Mac-specific and development packages. Generate and test a target-platform runtime lock before deploying on Linux. Preserve artifact-library versions and verify model fingerprints when moving bundles. Joblib models require a trusted source because loading serialized objects can execute code.

## Git staging plan

The inspected `main` branch has no commits and the working tree consists of untracked project files. Stage an explicit allowlist after review.

| Stage after review | Keep out of the first commit |
|---|---|
| Original and versioned Markdown docs and attribution | Raw and processed data, SQLite, archive ZIP and local caches |
| `src/crickpredict/`, the current `scripts/` implementations and relevant configs | Duplicate `scripts 2/` and `scripts 3/`, backup artifacts and generated benchmarks |
| Versioned `app/` source, CSS and logo, targeted tests and small illustrative fixtures | `.venv/`, actual `.env` files, credentials and private logs |
| Frozen manifest and aggregate final report, after reviewing project and data redistribution terms | Saved model binaries and registered identity files until licensing and distribution decisions are made |

The existing ignore file already covers processed datasets and environment files. It does not cover every archive and experimental artifact. Review staged files individually. The processed directory is approximately 117 MB, and the aggregate final evaluation bundle is approximately 84 KB.

## Deployment checklist

1. Prepare an explicit artifact bundle with the frozen fantasy models, preprocessors, calibration and required Parquet tables, and document how operators obtain it.
2. Pin working native wheels for the target OS and architecture, then verify the model digests and run the regression and browser smoke tests there.
3. Confirm redistribution terms for data, register entries, models and illustrative contest assets. Publish attribution with any approved release.
4. Measure memory and cold-start latency under the intended concurrency. Streamlit caches read-only model resources per process, and uploaded candidate drafts remain in the user's session.
5. Set network, auth and upload policy before any shared deployment. The current launch command binds only to loopback. Hosting, public release and a fresh-machine data bootstrap were outside this local verification.
