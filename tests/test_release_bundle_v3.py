"""Private artifact bootstrap contract and frozen source preservation."""

import json
from zipfile import ZipFile

import pandas as pd
import pytest

from deploy.bundle_v3 import APP_FILES, DESCRIPTION, ROOT, digest, install, pack, ready


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    path = tmp_path_factory.mktemp("bundle") / "runtime.zip"
    pack(path, ROOT)
    return path


def test_bundle_is_deterministic_and_excludes_holdout(archive, tmp_path):
    duplicate = tmp_path / "second.zip"
    pack(duplicate, ROOT)
    assert digest(duplicate) == digest(archive)
    checkout = tmp_path / "checkout"
    assert not ready(checkout)
    payload = install(archive, digest(archive), checkout)
    assert ready(checkout)
    assert len(payload["files"]) == 20
    assert all((checkout / name).is_file() for name in APP_FILES)
    data = checkout / "data/processed"
    scope = pd.read_parquet(data / "match_temporal_split.parquet")
    assert len(scope) == 1095 and set(scope["split"]) == {"train", "validation"}
    assert not (data / "player_match_fantasy_points.parquet").exists()
    model = checkout / "artifacts/fantasy_v1/primary.joblib"
    signature = digest(model), model.stat().st_mtime_ns
    install(archive, digest(archive), checkout)
    assert (digest(model), model.stat().st_mtime_ns) == signature


def test_wrong_checksum_and_nonmatching_existing_file_fail_closed(archive, tmp_path):
    checkout = tmp_path / "checkout"
    with pytest.raises(ValueError, match="SHA-256"):
        install(archive, "0" * 64, checkout)
    assert not checkout.exists()
    model = checkout / "artifacts/fantasy_v1/primary.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"another model")
    with pytest.raises(FileExistsError, match="Existing file differs"):
        install(archive, digest(archive), checkout)
    assert model.read_bytes() == b"another model"
    assert not (checkout / "data").exists()


def test_extra_archive_member_and_forged_artifact_are_rejected(archive, tmp_path):
    checkout = tmp_path / "checkout"
    extra = tmp_path / "extra.zip"
    with ZipFile(archive) as source, ZipFile(extra, "x") as copy:
        for member in source.namelist():
            copy.writestr(member, source.read(member))
        copy.writestr("../outside.txt", "unexpected")
    with pytest.raises(ValueError, match="members"):
        install(extra, digest(extra), checkout)

    changed = tmp_path / "changed.zip"
    with ZipFile(archive) as source, ZipFile(changed, "x") as copy:
        manifest = json.loads(source.read(DESCRIPTION))
        for member in source.namelist():
            content = source.read(member)
            if member.endswith("primary.joblib"):
                content = b"replacement"
            copy.writestr(member, content)
    assert manifest["format"] == 1
    with pytest.raises(ValueError, match="member fingerprint"):
        install(changed, digest(changed), checkout)
    assert not checkout.exists()
    assert not (tmp_path / "outside.txt").exists()
