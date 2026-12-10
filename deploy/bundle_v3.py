"""Build or verify/install a private, development-only CrickPredict runtime bundle."""

import argparse
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = "data/processed/"
FANTASY = "artifacts/fantasy_v1/"
TABLE_NAMES = ("match_temporal_split", "players", "matches", "deliveries", "innings", "player_match_stats")
FIXED_FILES = (
    PROCESSED + "final_feature_schema.json",
    *(FANTASY + name for name in (
        "primary.joblib", "non_bowler.joblib", "preprocessor.joblib", "manifest.json",
        "evaluation.json", "scoring_contract.json", "uncertainty.json",
    )),
    "artifacts/v2_experiments/evaluation.json",
    "artifacts/final_evaluation_v1/manifest.json",
    "artifacts/final_evaluation_v1/evaluation.json",
)
NOTICES = {
    "data/attribution/cricsheet_ipl_LICENSE.txt": "data/raw/ipl_json/LICENSE.txt",
    "data/attribution/cricsheet_ipl_source.txt": "data/raw/CRICSHEET_SOURCE.txt",
    "data/attribution/cricsheet_register_ATTRIBUTION.md": "data/reference/cricsheet_register/ATTRIBUTION.md",
}
APP_FILES = (*FIXED_FILES, *(f"{PROCESSED}{name}.parquet" for name in TABLE_NAMES))
BUNDLE_FILES = frozenset((*APP_FILES, *NOTICES))
DESCRIPTION = "bundle_manifest.json"
MAX_ARCHIVE = 32 * 1024**2
MAX_CONTENT = 64 * 1024**2
FROZEN = {
    FANTASY + "primary.joblib": "d204fe49d0e7c81346837b5bfd029f95b80ce5cdf01fad19014a5919c18a53f5",
    FANTASY + "non_bowler.joblib": "d13b9f081f5b3358c45be1b279420669059dc99dcd22d7ef7f848e94ad5520f7",
    FANTASY + "preprocessor.joblib": "59f6f110f68dd89b453fa69a803fd931b193658c4506a6b0b38a1fcd5cd61d01",
    FANTASY + "uncertainty.json": "dfea9877788ceec470c149fc2da8aaaf74065aa61265f247656daeb38993247e",
    "artifacts/final_evaluation_v1/manifest.json": "297294a2dfac905a0d1ff6f86a84a8ac47c904aebc3de55b3bebe536ec76a9b8",
    "artifacts/final_evaluation_v1/evaluation.json": "a6b36123c88a137ca8ba14108d00abad8be4a48148eb6b037f8877523cda595a",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _frozen_check(files):
    manifest_name = "artifacts/final_evaluation_v1/manifest.json"
    report_name = "artifacts/final_evaluation_v1/evaluation.json"
    for path, expected in FROZEN.items():
        if sha256(files[path]).hexdigest() != expected:
            raise ValueError(f"Unexpected frozen artifact fingerprint: {path}")
    manifest = json.loads(files[manifest_name])
    for path in set(FIXED_FILES) & set(manifest["artifact_sha256"]):
        if sha256(files[path]).hexdigest() != manifest["artifact_sha256"][path]:
            raise ValueError(f"Artifact differs from the frozen manifest: {path}")
    report = json.loads(files[report_name])
    if report["frozen_manifest_sha256"] != FROZEN[manifest_name] or report["matches"] != 148:
        raise ValueError("Aggregate evaluation report does not reference the frozen protocol")


def ready(root=ROOT):
    root = Path(root)
    if not all((root / name).is_file() for name in APP_FILES):
        return False
    _frozen_check({path: (root / path).read_bytes() for path in FIXED_FILES})
    return True


def _table_bytes(root):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from app.dashboard_data_v1 import FORM_COLUMNS
    from crickpredict.features.inference import HISTORY_COLUMNS, METADATA
    from crickpredict.features.role_history import DELIVERY_COLUMNS, INNINGS_COLUMNS, STATS_COLUMNS

    data = root / PROCESSED
    manifest = pq.read_table(data / "match_temporal_split.parquet", columns=["match_id", "split"])
    train_val = manifest.filter(pc.is_in(manifest["split"], value_set=pa.array(["train", "validation"])))
    ids = sorted(map(str, train_val["match_id"].to_pylist()))
    if len(ids) != 1095 or len(set(ids)) != len(ids):
        raise ValueError("Unexpected development match scope")
    tables = {"match_temporal_split": train_val}
    projections = {
        "players": ["player_id", "canonical_name"],
        "matches": ["match_id", "team_1", "team_2", "venue", "match_date"],
        "deliveries": DELIVERY_COLUMNS,
        "innings": INNINGS_COLUMNS,
        "player_match_stats": list(dict.fromkeys([*HISTORY_COLUMNS, *STATS_COLUMNS, *FORM_COLUMNS, *METADATA])),
    }
    for name, columns in projections.items():
        kwargs = {"filters": [("match_id", "in", ids)]} if name != "players" else {}
        tables[name] = pq.read_table(data / f"{name}.parquet", columns=columns, **kwargs)
        if name != "players" and set(tables[name]["match_id"].to_pylist()) != set(ids):
            raise ValueError(f"Unexpected development coverage in {name}")
    result = {}
    for name, table in tables.items():
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="zstd")
        result[PROCESSED + name + ".parquet"] = sink.getvalue().to_pybytes()
    return result


def pack(destination, root=ROOT):
    root, destination = Path(root), Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    files = {name: (root / name).read_bytes() for name in FIXED_FILES}
    _frozen_check(files)
    files.update({name: (root / source).read_bytes() for name, source in NOTICES.items()})
    files.update(_table_bytes(root))
    manifest = {
        "format": 1, "scope": "CrickPredict V3 interactive runtime, 1095 development matches only",
        "files": {name: {"bytes": len(content), "sha256": sha256(content).hexdigest()}
                  for name, content in sorted(files.items())},
    }
    files[DESCRIPTION] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    with ZipFile(destination, "x") as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=6)
    return manifest


def install(archive_path, expected_sha256, root=ROOT):
    root, archive_path = Path(root).resolve(), Path(archive_path)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""):
        raise ValueError("Supply a trusted SHA-256 for the runtime archive")
    if archive_path.stat().st_size > MAX_ARCHIVE or digest(archive_path) != expected_sha256.lower():
        raise ValueError("Invalid runtime archive size or SHA-256")
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != BUNDLE_FILES | {DESCRIPTION}:
            raise ValueError("Runtime archive members do not match the release allowlist")
        if sum(entry.file_size for entry in archive.infolist()) > MAX_CONTENT:
            raise ValueError("Runtime archive exceeds the unpacked size limit")
        declared = json.loads(archive.read(DESCRIPTION))
        if declared["format"] != 1 or set(declared["files"]) != BUNDLE_FILES:
            raise ValueError("Runtime archive manifest format is invalid")
        files = {name: archive.read(name) for name in BUNDLE_FILES}
    for name, content in files.items():
        expected = {"sha256": sha256(content).hexdigest(), "bytes": len(content)}
        if declared["files"][name] != expected:
            raise ValueError(f"Runtime archive member fingerprint differs: {name}")
    _frozen_check(files)
    for name in files:
        destination = root / name
        if destination.resolve() != destination:
            raise ValueError(f"Refusing a symlinked destination: {name}")
        if destination.exists() and digest(destination) != declared["files"][name]["sha256"]:
            raise FileExistsError(f"Existing file differs: {name}")
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".crickpredict-runtime-", dir=root) as temporary:
        for name, content in sorted(files.items()):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(temporary) / "member"
            staged.write_bytes(content)
            try:
                os.link(staged, destination)
            except FileExistsError:
                if destination.is_symlink() or digest(destination) != declared["files"][name]["sha256"]:
                    raise
            finally:
                staged.unlink()
    return declared


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Use a direct HTTPS runtime bundle URL")


def install_from_https(url, expected_sha256, root=ROOT):
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a direct HTTPS runtime bundle URL")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""):
        raise ValueError("Supply a trusted SHA-256 for the runtime archive")
    with TemporaryDirectory(prefix="crickpredict-download-") as directory:
        artifact = Path(directory) / "runtime.zip"
        with build_opener(NoRedirect).open(url, timeout=20) as response, artifact.open("xb") as stream:
            total = 0
            while chunk := response.read(256 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE:
                    raise ValueError("Remote runtime archive exceeds the size limit")
                stream.write(chunk)
        return install(artifact, expected_sha256, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Source or destination checkout")
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("pack", "install"):
        command = subparsers.add_parser(action)
        command.add_argument("archive", type=Path)
        if action == "install":
            command.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "pack":
        manifest = pack(args.archive, args.root)
        print(f"Archive SHA-256: {digest(args.archive)}")
    else:
        manifest = install(args.archive, args.sha256, args.root)
    print(f'{len(manifest["files"])} members, {sum(entry["bytes"] for entry in manifest["files"].values()):,} unpacked bytes')


if __name__ == "__main__":
    main()
