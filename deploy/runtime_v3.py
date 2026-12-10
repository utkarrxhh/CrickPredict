"""Install the pinned hosted runtime as one verified, versioned directory."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from deploy.bundle_v3 import BUNDLE_FILES, ROOT, digest, read_archive

MANIFEST = ROOT / "release/runtime-v3.json"
CACHE = ROOT / ".crickpredict-runtime"
ASSET_URL = (
    "https://github.com/utkarrxhh/CrickPredict/releases/download/"
    "v3.0.1/crickpredict-v3-runtime.zip"
)
ASSET_HOSTS = frozenset({"release-assets.githubusercontent.com", "objects.githubusercontent.com"})
MAX_REDIRECTS = 3
DOWNLOAD_SECONDS = 30
READ_SECONDS = 5


def asset_url(url, *, redirect=False):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
            or parsed.port not in (None, 443) or parsed.fragment
            or (parsed.hostname not in ASSET_HOSTS if redirect else url != ASSET_URL)):
        raise ValueError("Unapproved runtime asset location")
    return url


class AssetRedirects(HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.remaining = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        asset_url(newurl, redirect=True)
        if self.remaining <= 0:
            raise ValueError("Runtime asset redirect limit exceeded")
        self.remaining -= 1
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_asset(url, destination, expected_bytes):
    opener = build_opener(AssetRedirects())
    with opener.open(asset_url(url), timeout=READ_SECONDS) as response:
        if response.status != 200:
            raise ValueError("Unexpected runtime download response")
        content_length = response.headers.get("Content-Length")
        if content_length is not None and int(content_length) != expected_bytes:
            raise ValueError("Unexpected runtime download size")
        with destination.open("xb") as stream:
            remaining = expected_bytes
            while chunk := response.read(min(64 * 1024, remaining + 1)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Runtime download exceeds its exact size limit")
                stream.write(chunk)
            if remaining:
                raise ValueError("Runtime download ended before the expected size")


def download_with_deadline(url, destination):
    # The worker deadline also bounds DNS, TLS, redirects and slow responses.
    subprocess.run(
        [sys.executable, "-B", "-m", "deploy.runtime_v3", "download", asset_url(url), str(destination)],
        cwd=ROOT, timeout=DOWNLOAD_SECONDS, check=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def inventory_matches(root, expected):
    if root.is_symlink() or not root.is_dir():
        return False
    directories = {p.as_posix() for name in expected for p in Path(name).parents if p != Path(".")}
    seen = set()
    for folder, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            path = Path(folder) / name
            if path.is_symlink() or path.relative_to(root).as_posix() not in directories:
                return False
        for name in files:
            path = Path(folder) / name
            relative = path.relative_to(root).as_posix()
            entry = expected.get(relative)
            info = path.lstat()
            if (entry is None or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size != entry["bytes"] or digest(path) != entry["sha256"]):
                return False
            seen.add(relative)
    return seen == expected.keys()


@contextmanager
def cache_lock(cache):
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700 or cache.resolve() != cache.absolute()):
        raise ValueError("Runtime cache must be a private, unsymlinked directory")
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(cache / ".lock", flags, 0o600), "rb+") as lock:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise ValueError("Invalid runtime lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def ensure_runtime(url=None, *, cache=CACHE, archive=None):
    """Return an entirely verified runtime, or None while provisioning is disabled."""
    if url is not None:
        asset_url(url)
    manifest = json.loads(MANIFEST.read_bytes())
    expected = manifest["files"]
    if expected.keys() != BUNDLE_FILES:
        raise ValueError("Pinned runtime inventory differs from the application contract")
    checksum = manifest["archive"]["sha256"]
    version = cache / checksum
    prefix = f".{checksum}-"
    with cache_lock(cache):
        for stale in cache.glob(prefix + "*"):
            if stale.is_symlink() or not stale.is_dir():
                raise ValueError("Invalid runtime staging directory")
            shutil.rmtree(stale)
        if inventory_matches(version, expected):
            return version
        if url is None and archive is None:
            return None
        with TemporaryDirectory(prefix=prefix, dir=cache) as temporary:
            stage = Path(temporary)
            if archive is None:
                archive = stage / "download.zip"
                download_with_deadline(url, archive)
            if archive.stat().st_size != manifest["archive"]["bytes"]:
                raise ValueError("Invalid pinned runtime archive size")
            declared, files = read_archive(archive, checksum)
            if any(declared[key] != manifest[key] for key in ("format", "scope", "files")):
                raise ValueError("Archive differs from the pinned manifest")
            payload = stage / "payload"
            for name, content in files.items():
                target = payload / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(content)
            if not inventory_matches(payload, expected):
                raise ValueError("Staged runtime verification failed")
            if os.path.lexists(version):
                version.rename(stage / "previous")
            payload.rename(version)
            return version


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="Provision the exact pinned local archive")
    install.add_argument("archive", type=Path)
    worker = commands.add_parser("download")
    worker.add_argument("url")
    worker.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "install":
        print(ensure_runtime(archive=args.archive))
    else:
        expected_bytes = json.loads(MANIFEST.read_bytes())["archive"]["bytes"]
        download_asset(args.url, args.destination, expected_bytes)


if __name__ == "__main__":
    main()
