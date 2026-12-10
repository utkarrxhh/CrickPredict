"""Verify hosted runtime integrity, recovery and download limits."""

from concurrent.futures import ProcessPoolExecutor
from http.client import IncompleteRead
from io import BytesIO
import multiprocessing
from pathlib import Path
import subprocess
import sys
from urllib.request import Request
from zipfile import ZipFile, ZipInfo

import pytest

from deploy import runtime_v3 as runtime
from deploy.bundle_v3 import digest, read_archive


@pytest.fixture(scope="module")
def archive():
    import os

    path = os.environ.get("CRICKPREDICT_TEST_ARCHIVE")
    if not path:
        pytest.skip("Set CRICKPREDICT_TEST_ARCHIVE to the pinned private release candidate")
    return Path(path)


def test_install_requires_full_verified_inventory(archive, tmp_path):
    published = runtime.ensure_runtime(archive=archive, cache=tmp_path)
    assert published.name == digest(archive)
    same_size = bytearray((published / "data/processed/deliveries.parquet").read_bytes())
    same_size[0] ^= 1
    for name, content in (
        ("data/processed/deliveries.parquet", same_size),
        ("artifacts/fantasy_v1/primary.joblib", None),
        ("data/processed/unexpected.txt", b"extra"),
    ):
        path = published / name
        if content is None:
            path.unlink()
        else:
            path.write_bytes(content)
        assert runtime.ensure_runtime(cache=tmp_path) is None
        assert runtime.ensure_runtime(archive=archive, cache=tmp_path) == published
    assert not (published / "data/processed/unexpected.txt").exists()


def test_bad_archive_checksum(archive, tmp_path):
    path = tmp_path / "changed.zip"
    with archive.open("rb") as stream:
        stream.seek(1)
        path.write_bytes(b"!" + stream.read())
    with pytest.raises(ValueError, match="SHA-256"):
        runtime.ensure_runtime(cache=tmp_path, archive=path)
    assert not (tmp_path / digest(archive)).exists()


@pytest.mark.parametrize("malformed", ["extra", "traversal", "symlink"])
def test_bad_archive_members(archive, tmp_path, malformed):
    path = tmp_path / "unsafe.zip"
    with ZipFile(archive) as source, ZipFile(path, "x") as destination:
        for name in source.namelist():
            entry = name
            if malformed == "symlink" and name.endswith("primary.joblib"):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o120777 << 16
            destination.writestr(entry, source.read(name))
        if malformed != "symlink":
            destination.writestr("extra.txt" if malformed == "extra" else "../outside.txt", "extra")
    with pytest.raises(ValueError, match="members|non-regular"):
        read_archive(path, digest(path))


def test_installed_symlink_is_rejected_without_touching_target(archive, tmp_path):
    destination = runtime.ensure_runtime(cache=tmp_path, archive=archive)
    target = tmp_path / "untouched"
    target.write_bytes(b"preserve")
    member = destination / "data/processed/players.parquet"
    member.unlink()
    member.symlink_to(target)
    assert runtime.ensure_runtime(cache=tmp_path) is None
    runtime.ensure_runtime(cache=tmp_path, archive=archive)
    assert not member.is_symlink() and target.read_bytes() == b"preserve"
    link = tmp_path / "cache-link"
    link.symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match="private"):
        runtime.ensure_runtime(cache=link)


def test_missing_config_retry_and_partial_download(archive, tmp_path, monkeypatch):
    checksum = digest(archive)
    cache = tmp_path / "cache"
    assert runtime.ensure_runtime(cache=cache) is None
    partial = cache / f".{checksum}-interrupted"
    partial.mkdir()
    (partial / "download.zip").write_bytes(b"partial")

    def interrupted(url, destination):
        destination.write_bytes(b"partial")
        raise IncompleteRead(b"partial")

    monkeypatch.setattr(runtime, "download_with_deadline", interrupted)
    with pytest.raises(IncompleteRead):
        runtime.ensure_runtime(runtime.ASSET_URL, cache=cache)
    assert not (cache / checksum).exists()
    assert not list(cache.glob(f".{checksum}-*"))

    def valid(url, destination):
        destination.write_bytes(archive.read_bytes())

    monkeypatch.setattr(runtime, "download_with_deadline", valid)
    assert runtime.ensure_runtime(runtime.ASSET_URL, cache=cache) == cache / checksum


def _install(cache, archive):
    return runtime.ensure_runtime(cache=cache, archive=archive)


def test_concurrent_initialization(archive, tmp_path):
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(_install, tmp_path, archive) for _ in range(8)]
        paths = {job.result(timeout=30) for job in futures}
    assert paths == {tmp_path / digest(archive)}
    assert {p.name for p in tmp_path.iterdir()} == {".lock", digest(archive)}


def test_url_and_redirect_allowlist_and_limit():
    with pytest.raises(ValueError, match="Unapproved"):
        runtime.asset_url("https://github.com/elsewhere")
    for url in (
        "http://release-assets.githubusercontent.com/file",
        "https://release-assets.githubusercontent.com.example.invalid/file",
        "https://user@release-assets.githubusercontent.com/file",
        "https://release-assets.githubusercontent.com:8443/file",
        "https://github.com/elsewhere",
    ):
        with pytest.raises(ValueError, match="Unapproved"):
            runtime.AssetRedirects().redirect_request(Request(runtime.ASSET_URL), None, 302, "", {}, url)
    handler = runtime.AssetRedirects()
    allowed = "https://release-assets.githubusercontent.com/file?signature=value"
    for _ in range(runtime.MAX_REDIRECTS):
        assert handler.redirect_request(Request(runtime.ASSET_URL), None, 302, "", {}, allowed).full_url == allowed
    with pytest.raises(ValueError, match="limit"):
        handler.redirect_request(Request(runtime.ASSET_URL), None, 302, "", {}, allowed)


@pytest.mark.parametrize("body,header,error", [
    (b"too many", {}, "size limit"),
    (b"x", {}, "ended"),
    (b"abc", {"Content-Length": "4"}, "download size"),
])
def test_download_rejects_wrong_sizes(tmp_path, monkeypatch, body, header, error):
    class Response(BytesIO):
        status = 200
        headers = header

    class Opener:
        def open(self, url, timeout):
            assert url == runtime.ASSET_URL
            assert timeout == runtime.READ_SECONDS
            return Response(body)

    monkeypatch.setattr(runtime, "build_opener", lambda handler: Opener())
    with pytest.raises(ValueError, match=error):
        runtime.download_asset(runtime.ASSET_URL, tmp_path / "archive.zip", 3)


def test_download_worker_has_real_overall_deadline(tmp_path, monkeypatch):
    run = subprocess.run

    def slow_worker(command, **kwargs):
        assert kwargs["timeout"] == runtime.DOWNLOAD_SECONDS
        return run([sys.executable, "-c", "import time; time.sleep(10)"], timeout=kwargs["timeout"])

    monkeypatch.setattr(runtime, "DOWNLOAD_SECONDS", 0.1)
    monkeypatch.setattr(runtime.subprocess, "run", slow_worker)
    with pytest.raises(subprocess.TimeoutExpired):
        runtime.download_with_deadline(runtime.ASSET_URL, tmp_path / "archive.zip")


def test_operator_url_from_streamlit_secrets_or_environment(monkeypatch, tmp_path):
    from deploy import streamlit_app
    from streamlit import config
    from streamlit.runtime.secrets import Secrets

    key = "CRICKPREDICT_BUNDLE_URL"
    settings = tmp_path / "secrets.toml"
    monkeypatch.setenv(key, "")
    monkeypatch.delenv(key)
    get_option = config.get_option
    monkeypatch.setattr(config, "get_option",
                        lambda name: [str(settings)] if name == "secrets.files" else get_option(name))
    monkeypatch.setattr(streamlit_app.st, "secrets", Secrets())
    monkeypatch.setattr(streamlit_app, "ensure_runtime", lambda url: url)
    assert streamlit_app.bootstrap() is None

    settings.write_text(f'{key} = "{runtime.ASSET_URL}"\n')
    assert streamlit_app.bootstrap() == runtime.ASSET_URL
    monkeypatch.setenv(key, "https://example.invalid/wrong-asset")
    assert streamlit_app.bootstrap() == "https://example.invalid/wrong-asset"
