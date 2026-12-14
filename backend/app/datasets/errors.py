"""Shared errors for dataset download and verification."""

from __future__ import annotations


class DatasetError(Exception):
    """The dataset request cannot continue. Carries a user-facing reason."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class ChecksumError(DatasetError):
    """A file does not match its recorded SHA-256 checksum."""
