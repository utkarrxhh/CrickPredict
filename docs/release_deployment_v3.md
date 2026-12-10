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
- On Linux, the lock selects **XGBoost CPU 3.4.1** to avoid the GPU/NCCL payload. The Linux CPU wheel and PyArrow 26.0.1 x86-64 wheel target glibc 2.28+. SciPy 1.18.1 provides CPython 3.13 Linux wheels and HiGHS MILP. Streamlit 1.68.0 is platform-neutral. Linux AMD64 boot, deserialization, and pilot smoke passed locally under Rosetta. Native Community Cloud validation remains pending. Do not swap versions to fix a model-load issue without validating the frozen results. [XGBoost CPU wheels](https://pypi.org/project/xgboost-cpu/) · [SciPy wheels](https://pypi.org/project/scipy/1.18.1/) · [PyArrow wheels](https://pypi.org/project/pyarrow/) · [Streamlit wheels](https://pypi.org/project/streamlit/)
- Configure `CRICKPREDICT_BUNDLE_URL` after publication is separately directed and the release asset passes the delivery checks below. The checksum is pinned in the repository manifest. See the Phase 7 deployment configuration below. [Community Cloud secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- Host filesystem storage is ephemeral. Bootstrap is repeatable after recycle, and the hosted entry point holds uploaded squad references in the current session. Persistent local squad files remain a feature of the native dashboard. Use an external authorized store if future requirements need durable hosted uploads. [Streamlit filesystem limits](https://docs.streamlit.io/develop/concepts/connections/connecting-to-data)
- Streamlit publishes approximate resource limits and notes that allocations may change. A 451.5 MiB single-process Mac smoke is encouraging for free hosting. Before claiming deployment readiness, measure cold-start and concurrent-session memory on the chosen Linux host. [Community Cloud resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)

No public deployment, artifact upload, or publication is included in this preparation. Source-code licensing and owner authorization for the exact runtime archive are recorded. Local Linux AMD64 validation under Rosetta is complete. Provisioning the runtime asset and validating native Community Cloud remain outstanding.

## Phase 7 deployment branch

The hosted entry point uses a checksum-versioned runtime cache local to the checkout. It verifies the pinned archive and all 20 installed payload files in `release/runtime-v3.json` before serving the dashboard. The older `bundle_v3` CLI still supports local research installation. Use the hosted smoke command below for the deployment branch.

The 1,095 development match scope applies to match-indexed tables. The player identity file is a two-column projection with 816 entries, including 74 IDs absent from development player-match statistics. See the [runtime distribution notice](runtime_distribution_notice_v3.md) for the recorded owner authorization and third-party terms. The runtime remains private pending separate publication direction.

After separate publication direction, the deployment branch expects the exact reviewed archive at `https://github.com/utkarrxhh/CrickPredict/releases/download/v3.0.1/crickpredict-v3-runtime.zip`. Configure that exact URL as the top-level `CRICKPREDICT_BUNDLE_URL` entry in Streamlit Advanced Settings. The entry point also accepts the same process environment variable, which takes precedence. The checksum comes from the committed runtime manifest. The GitHub asset URL is reserved in code and has not been provisioned. The downloader allows up to three HTTPS redirects to explicitly approved GitHub asset hosts and imposes a 30-second overall deadline. A public asset needs no runtime credentials.

### Reproduce the Linux smoke

Run the following only in an authorized Linux test environment with a compatible container runtime. Building the image installs the existing pins inside the test image. Use a clean source checkout as the build context, and keep the private archive outside that context. Root `.dockerignore` limits the build to smoke inputs and excludes runtime caches, archives, model binaries, datasets, and secrets, including within allowed source directories.

```sh
docker build --platform linux/amd64 -f deploy/Dockerfile.smoke -t crickpredict-smoke .
docker run --rm --platform linux/amd64 --memory=768m --cpus=2 \
  --mount "type=bind,src=/absolute/path/to/the/private-runtime.zip,dst=/runtime.zip,readonly" \
  crickpredict-smoke
```

The smoke exercises the frozen models and preprocessor through the hosted prediction path, checks PyArrow/Zstd, and reports provisioning, first-render and peak RSS measurements. It verifies an independent AppTest session starts without the first session's lineup or squad reference. For simultaneous browser sessions, provision the bundle inside the test container and expose Streamlit on host loopback:

```sh
docker run --rm --platform linux/amd64 --memory=768m --cpus=2 \
  -p 127.0.0.1:8501:8501 \
  --mount "type=bind,src=/absolute/path/to/the/private-runtime.zip,dst=/runtime.zip,readonly" \
  crickpredict-smoke sh -c 'python -m deploy.runtime_v3 install /runtime.zip && python -m streamlit run deploy/streamlit_app.py --server.address=0.0.0.0'
```
Open two independent browser contexts, upload a distinct squad in each, run the MI–RCB pilot simultaneously, and verify session isolation, correct results and peak container memory. Recheck cold start, warm reruns and recovery after an interrupted download on the target host. Container measurements do not establish Community Cloud's allocation or latency.

## Linux test scope

The first compact-runtime Linux run had 105 passes, one V1 preservation fixture failure, and one frozen-source test deselection. The test selectors covered hosted integrity and download controls, scoring rules, synthetic role history, the V1/V2 dashboards, and V3 squad handling, all 45 franchise pairings, and prediction and optimizer workflows. The separate hosted smoke ran the published entry point using only the pinned bundle.

These two tests require research inputs. Their assertions remain part of the full research regression suite.

- `tests/test_dashboard_v1.py::test_real_pipeline_scoring_modes_and_preservation` fingerprints `advanced_feature_schema_v2.json` and `artifacts/optimizer_v1/synthetic_validation.json` before running the predictor. The compact archive omits both. The hosted predictor reads `final_feature_schema.json` and constructs advanced features from scoped role history. Neither research file is referenced by the hosted app, runtime code, or feature engines.
- `tests/test_ipl_squads_v3.py::test_frozen_evaluation_artifacts_remain_intact` verifies original research artifacts and source-file metadata. A compact runtime contains projected development tables and the aggregate frozen report. Its fingerprint checks cover the pinned runtime files.

The final Rosetta-translated Linux AMD64 rerun passed 106 tests, including all 14 hosted-runtime tests, with the two research test IDs explicitly deselected. The independent macOS research suite passed 216 tests, including both preservation tests. The compact-only hosted smoke visited every dashboard view and produced 22 MI–RCB predictions, an optimal XI with objective 693.722528457642, and 3,542 frozen eligible observations. These local results do not establish native Community Cloud performance.

## Release and native acceptance

Run these steps from the isolated publication checkout only after separate publication approval. Set `ARCHIVE` to the absolute local path of the approved ZIP before starting. The commands use the existing `origin` and release the deployment branch without changing `main` or `v3.0.0`.

```sh
set -eu
set -o pipefail
: "${ARCHIVE:?Set ARCHIVE to the absolute approved ZIP path}"
repo=utkarrxhh/CrickPredict
branch=deployment/v3.0.1
tag=v3.0.1
asset=crickpredict-v3-runtime.zip
sha=bc285ab88fdd0d005e5b2193db56c2e3185b441d6aa8cc9be48cf3839195f04a
url="https://github.com/$repo/releases/download/$tag/$asset"
notice=docs/runtime_distribution_notice_v3.md

test "$(git branch --show-current)" = "$branch"
test "$(git remote get-url origin)" = "https://github.com/$repo.git"
test "$(git remote get-url --push origin)" = "https://github.com/$repo.git"
test "$(gh api user --jq .login)" = utkarrxhh
git -c user.useConfigOnly=true var GIT_AUTHOR_IDENT >/dev/null
git diff --cached --quiet
test "$(wc -c < "$ARCHIVE")" -eq 996696
printf '%s  %s\n' "$sha" "$ARCHIVE" | shasum -a 256 -c -

git add -- .dockerignore .gitignore .streamlit/config.toml README_V3.md \
  app/crickpredict_dashboard_v1.py app/crickpredict_dashboard_v2.py \
  app/crickpredict_dashboard_v3.py app/dashboard_data_v1.py app/dashboard_data_v3.py \
  app/runtime_paths.py deploy/Dockerfile.smoke deploy/bundle_v3.py deploy/runtime_v3.py \
  deploy/smoke_v3.py deploy/streamlit_app.py docs/release_deployment_v3.md \
  docs/runtime_distribution_notice_v3.md tests/test_hosted_runtime_v3.py
test "$(git diff --cached --name-only | wc -l)" -eq 18
git diff --cached --check
git diff --cached --name-status
git commit -m "Harden CrickPredict v3.0.1 deployment"
git push -u origin "HEAD:refs/heads/$branch"
git tag -a "$tag" -m "CrickPredict v3.0.1"
git push origin "refs/tags/$tag:refs/tags/$tag"

release_tmp="$(mktemp -d)"
cp "$ARCHIVE" "$release_tmp/$asset"
printf '%s  %s\n' "$sha" "$release_tmp/$asset" | shasum -a 256 -c -
gh release create "$tag" --repo "$repo" --verify-tag --draft \
  --title "CrickPredict v3.0.1" --notes-file "$notice"
gh release upload "$tag" --repo "$repo" "$release_tmp/$asset" "$notice" LICENSE
gh release edit "$tag" --repo "$repo" --draft=false

# Independently fetch anonymously. Emit only redirect hostnames, never signed URLs.
curl --fail --silent --show-error --location --max-redirs 3 --max-time 30 \
  --max-filesize 996696 --proto '=https' --proto-redir '=https' \
  --dump-header - --output "$release_tmp/downloaded.zip" "$url" |
  python3.13 -c 'import sys; from urllib.parse import urlsplit; print("Redirect hosts:", [urlsplit(line.split(":",1)[1].strip()).hostname for line in sys.stdin if line.lower().startswith("location:")])'
test "$(wc -c < "$release_tmp/downloaded.zip")" -eq 996696
printf '%s  %s\n' "$sha" "$release_tmp/downloaded.zip" | shasum -a 256 -c -

# Force the real restricted HTTPS downloader to use a fresh runtime cache.
mkdir "$release_tmp/checkout"
git archive "$tag" | tar -xf - -C "$release_tmp/checkout"
(
  cd "$release_tmp/checkout"
  python3.13 -B -c 'from deploy.runtime_v3 import ASSET_URL, ensure_runtime; result = ensure_runtime(ASSET_URL); assert result is not None; print("Hosted HTTPS bootstrap verified:", result.name)'
)
```

In [Streamlit Community Cloud](https://share.streamlit.io), choose **Create app** and enter repository `utkarrxhh/CrickPredict`, branch `deployment/v3.0.1`, and main file `deploy/streamlit_app.py`. In **Advanced settings**, choose Python **3.13** and paste this top-level configuration into **Secrets**. The asset is public and requires no token.

```toml
CRICKPREDICT_BUNDLE_URL = "https://github.com/utkarrxhh/CrickPredict/releases/download/v3.0.1/crickpredict-v3-runtime.zip"
```

After deployment, use the actual assigned app URL for the HTTP health check. A successful health response confirms the HTTP server is up. The browser checks confirm the app has initialized the runtime.

```sh
: "${APP_URL:?Set APP_URL to the assigned HTTPS app URL without a trailing slash}"
curl --fail --silent --show-error --max-time 30 "$APP_URL/_stcore/health"
```

1. Open the app after a cold start. Confirm there is no runtime setup error and that Cricsheet credit, ODC-By 1.0, and the illustrative-data disclosure are visible. Record first-render latency and inspect the logs.
2. Load the MI–RCB example and run optimization. Check **22 predictions**, **11 selected players**, distinct captain and vice-captain in the XI, and **693.72** displayed projected points. In **Model Analytics**, check **3,542** frozen eligible observations.
3. Use two separate browser profiles. Upload different synthetic squad CSVs at the same time, confirm each import, run both optimizations, clear one reference, and confirm the other remains. Record both response times and check operator logs and any available memory metrics for resource-limit events.
4. Reboot through **Manage app** and repeat cold-start and pilot checks. Accept native Community Cloud only after the real delivery, restart, and two-session checks pass.
