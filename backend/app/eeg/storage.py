"""Secure storage for uploaded EEG files.

The client filename is never used as a path. Each recording gets its own folder
named by its generated id, and the file keeps a cleaned copy of its original
name for display only.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

ALLOWED_EXTENSIONS = {".edf", ".csv"}
CHUNK_SIZE = 1024 * 1024

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


class UploadRejected(Exception):
    """Upload refused before or during writing. Carries a user-facing reason."""

    def __init__(self, reason: str, status_code: int = 422) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


@dataclass(frozen=True)
class StoredFile:
    recording_id: str
    path: Path
    original_filename: str
    extension: str
    size_bytes: int
    sha256: str


def safe_filename(name: str) -> str:
    """Keep a readable name for display, never a usable path."""
    cleaned = _UNSAFE.sub("_", Path(name).name).strip("._")
    return cleaned[:120] or "recording"


def check_extension(filename: str) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UploadRejected(
            f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed}.",
            status_code=415,
        )
    return extension


async def store_upload(
    upload: UploadFile,
    *,
    upload_root: Path,
    max_bytes: int,
) -> StoredFile:
    """Stream the upload to disk while hashing it and enforcing the size limit.

    A partial file is deleted when the limit is hit, so a rejected upload never
    leaves data behind.
    """
    original = upload.filename or "recording"
    extension = check_extension(original)
    recording_id = str(uuid.uuid4())

    directory = upload_root / recording_id
    directory.mkdir(parents=True, exist_ok=False)
    # The extension is appended once; keep the stem only to avoid "name.edf.edf".
    stem = safe_filename(Path(original).stem)
    target = directory / f"{stem}{extension}"

    digest = hashlib.sha256()
    size = 0
    try:
        with target.open("wb") as handle:
            while chunk := await upload.read(CHUNK_SIZE):
                size += len(chunk)
                if size > max_bytes:
                    raise UploadRejected(
                        f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.",
                        status_code=413,
                    )
                digest.update(chunk)
                handle.write(chunk)
        if size == 0:
            raise UploadRejected("File is empty.", status_code=422)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    finally:
        await upload.close()

    return StoredFile(
        recording_id=recording_id,
        path=target,
        original_filename=safe_filename(original),
        extension=extension,
        size_bytes=size,
        sha256=digest.hexdigest(),
    )


def delete_stored(recording_id: str, upload_root: Path) -> None:
    """Remove a recording folder. Safe to call twice."""
    shutil.rmtree(upload_root / recording_id, ignore_errors=True)
