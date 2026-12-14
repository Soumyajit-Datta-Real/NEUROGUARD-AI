"""Streaming download helpers with SHA-256 verification."""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

from app.datasets.errors import ChecksumError, DatasetError

USER_AGENT = "NEUROGUARD-AI/0.1 (research EEG downloader)"
CHUNK_SIZE = 1024 * 1024


def sha256_of(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse a SHA256SUMS file. Lines that do not hold a checksum are skipped."""
    checksums: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        digest = parts[0].lower()
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            continue
        path = parts[-1]
        if path.startswith("*"):
            path = path[1:]
        if path.startswith("./"):
            path = path[2:]
        if path:
            checksums[path] = digest
    return checksums


def fetch_bytes(url: str, timeout: float = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.URLError as exc:
        raise DatasetError(f"Could not download {url}: {exc.reason}") from exc


def fetch_text(url: str, timeout: float = 120) -> str:
    return fetch_bytes(url, timeout=timeout).decode("utf-8", errors="replace")


def download_file(
    url: str,
    destination: Path,
    *,
    expected_sha256: str,
    timeout: float = 120,
    attempts: int = 3,
    retry_delay: float = 2.0,
) -> tuple[int, str]:
    """Stream one file, verify its checksum, then move it into place.

    A network error is retried a few times. A checksum mismatch never is.
    """
    last_error: DatasetError | None = None
    for attempt in range(max(1, attempts)):
        try:
            return _download_once(
                url, destination, expected_sha256=expected_sha256, timeout=timeout
            )
        except ChecksumError:
            raise
        except DatasetError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(retry_delay * (attempt + 1))
    raise last_error or DatasetError(f"Could not download {url}.")


def _download_once(
    url: str, destination: Path, *, expected_sha256: str, timeout: float
) -> tuple[int, str]:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    part.unlink(missing_ok=True)

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as handle:
            while chunk := response.read(CHUNK_SIZE):
                size += len(chunk)
                digest.update(chunk)
                handle.write(chunk)
        actual = digest.hexdigest()
        if size == 0:
            raise DatasetError(f"{url} returned an empty file.")
        if actual != expected_sha256.lower():
            raise ChecksumError(
                f"Checksum mismatch for {destination.name}: got {actual}, "
                f"expected {expected_sha256}."
            )
        part.replace(destination)
        return size, actual
    except urllib.error.URLError as exc:
        raise DatasetError(f"Could not download {url}: {exc.reason}") from exc
    finally:
        part.unlink(missing_ok=True)
