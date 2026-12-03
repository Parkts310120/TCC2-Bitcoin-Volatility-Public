from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected_hex: str) -> None:
    expected = expected_hex.strip().lower()
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"checksum mismatch for {Path(path).name}: expected {expected}, got {actual}"
        )
