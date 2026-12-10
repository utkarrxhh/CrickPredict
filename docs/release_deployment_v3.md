# Deployment readiness

## Verified locally

The deployable entry point is `deploy/streamlit_app.py`. It uses paths relative to the checkout and can run from a clean directory once the exact runtime bundle has been provisioned. The portable test generated the MI–RCB XI and rendered the frozen report with no `PYTHONPATH` override. A single AppTest process peaked at **451.5 MiB RSS on Apple Silicon**. This is a local process measurement without a browser or concurrent sessions and does not establish memory use on a Linux host.

The compact archive is **996,696 bytes compressed** and contains **1,923,737 member bytes before ZIP compression**, excluding the small internal bundle manifest. The scope is 1,095 development matches. It contains no holdout outcome rows. [Archive member manifest and checksums](../release/runtime-v3.json)

| Runtime group | Bytes |
|---|---:|
| Projected Parquet, six files | 874,840 |
| Final feature schema | 7,920 |
| Frozen fantasy models and preprocessor, three files | 853,191 |
| Fantasy manifest, scoring contract, uncertainty and development metrics | 28,926 |
| V2 and final aggregate reports plus frozen final manifest | 137,017 |
| Original data and registry notices | 21,843 |

The full research checkout, including frozen evaluation inputs and prior-generation artifacts, is separate from this compact bundle. Runtime bundle construction is deterministic with the verified toolchain and does not re-fit, reserialize, or alter model files.

## Community Cloud candidate configuration

- Select Python **3.13**, point the platform at `deploy/streamlit_app.py`, and use the colocated `deploy/requirements.txt`. This prevents the original Mac-oriented workspace lock from being used. Root `packages.txt` specifies Linux OpenMP support. An optional Streamlit theme configuration is provided at `deploy/streamlit-config.example.toml`. [Community Cloud dependency rules](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [Python settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- On Linux, the lock selects **XGBoost CPU 3.4.1** to avoid the GPU/NCCL payload. The Linux CPU wheel and PyArrow 26.0.1 x86-64 wheel target glibc 2.28+. SciPy 1.18.1 provides CPython 3.13 Linux wheels and HiGHS MILP. Streamlit 1.68.0 is platform-neutral. A Linux boot, model deserialization and full pilot smoke are still required. Do not swap versions to fix a model-load issue without validating the frozen results. [XGBoost CPU wheels](https://pypi.org/project/xgboost-cpu/) · [SciPy wheels](https://pypi.org/project/scipy/1.18.1/) · [PyArrow wheels](https://pypi.org/project/pyarrow/) · [Streamlit wheels](https://pypi.org/project/streamlit/)
- Have the operator configure `CRICKPREDICT_BUNDLE_URL` and `CRICKPREDICT_BUNDLE_SHA256` in the host’s secrets settings after artifact distribution approval. Use a direct HTTPS URL without redirects and an independently verified checksum. The application shows a setup message if no bundle is provisioned and suppresses remote URL details in setup errors. Treat serialized artifacts as trusted inputs only. [Community Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- Host filesystem storage is ephemeral. Bootstrap is repeatable after recycle, and the hosted entry point holds uploaded squad references in the current session. Persistent local squad files remain a feature of the native dashboard. Use an external authorized store if future requirements need durable hosted uploads. [Streamlit filesystem limits](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)
- Streamlit publishes approximate resource limits and notes that allocations may change. A 451.5 MiB single-process Mac smoke is encouraging for free hosting. Before claiming deployment readiness, measure cold-start and concurrent-session memory on the chosen Linux host. [Community Cloud resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)

No public deployment, artifact upload, or publication is included in this preparation. Required approvals are source-code licensing, distribution of the derived data/models, and provisioning of a trusted runtime archive location. A target-platform compatibility run remains outstanding.
