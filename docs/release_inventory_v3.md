# Public repository inventory and staging proposal

The local Git repository is on `main` with no commits and no configured remote. The release work is untracked. Use the exhaustive [public file list](../release/public-files-v3.txt) when staging is explicitly approved.

| Area | Proposed treatment |
|---|---|
| Application | Track versioned V1–V3 dashboards and adapters, custom style and logo assets, and the separate hosted entry point. |
| Core features and ML | Track `src/crickpredict/features/`, `models/`, and the fantasy scoring, prediction, squad, and optimizer modules. |
| Training and evaluation | Track canonical scripts and tests, including the frozen walk-forward runner, development model experiments, scope guards, and versioned settings. Review historical repair scripts before running them. |
| Required runtime data | Six projected development-only Parquet files, a feature schema, frozen direct-fantasy models/preprocessor/scoring settings, and minimal aggregate reports. Distribute only through an approved separate runtime bundle after reviewing rights. |
| Documentation and reviewable results | Track the GitHub landing README, full V3 README, architecture and methodology docs, selected aggregate reports, licensing notices, and seven screenshots. |
| Redundant and generated material | Keep `scripts 2/`, `scripts 3/`, backup scripts, preview archives, backup model directories, and benchmark predictions outside Git. |
| Large local state | Exclude about 108 MiB of raw data, 117 MiB of processed data, 13 MiB of model/experiment artifacts except explicit aggregate JSON, and the approximately 703 MiB virtual environment. These are local allocated sizes. |
| Private inputs | Exclude real environment files, secrets, signed URLs, private reference snapshots, caches, notebooks, logs, and local scratch files. |

## Proposed directory structure

```text
.github/README.md           GitHub landing page
README_V3.md                 Technical overview and setup
app/                         Versioned dashboard and UI assets
src/crickpredict/            Feature engines, predictors and optimizer
scripts/                     Canonical research and verification scripts
deploy/                      Runtime pins, bundle tooling and hosted entry point
configs/                     Scoring snapshot and illustrative contest settings
artifacts/                   Selected aggregate JSON only
data/reference/              Register attribution text only
tests/                       Regression tests and labelled fixtures
docs/screenshots_v3/          Seven portfolio captures
docs/                        Methodology, release, licensing and deployment notes
release/                     Exact staging allowlist and runtime metadata
```

Do not use a broad `git add .`. The current ignore file does not protect every artifact, private upload, archive or credential location. The [exclusion list](../release/public-exclusions-v3.txt) describes the paths and file classes to leave local. The allowlist was screened for common credential signatures and absolute home-directory paths. This screening is a complement to the human review before publication. Seven browser screenshots were reviewed for local paths, credentials and private input data.

## Publication commands after approval

After approving a source-code license and checking the public file and artifact rights, create an empty GitHub repository under your account. Replace the example username below. If an approved license file is created, explicitly add that file to the allowlist as part of the same approval.

```bash
git status --short
git add --pathspec-from-file=release/public-files-v3.txt
git diff --cached --check
git diff --cached --stat
git diff --cached --name-only
git commit -m "Prepare CrickPredict V3 portfolio release"
git remote add origin https://github.com/YOUR_GITHUB_USER/crickpredict.git
git push -u origin main
```

The source repository and a hosted app are separate release decisions. Source publication does not require uploading the private model/data archive. A hosted app needs an approved artifact location and a Linux compatibility check. [Deployment readiness](release_deployment_v3.md)
