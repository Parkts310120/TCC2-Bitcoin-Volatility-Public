import hashlib
from pathlib import Path

import pytest

from tcc2.integrity import sha256_file, verify_sha256


def test_sha256_file_matches_hashlib(tmp_path: Path):
    p = tmp_path / 'sample.csv'
    p.write_bytes(b'abc\n123\n')
    expected = hashlib.sha256(b'abc\n123\n').hexdigest()
    assert sha256_file(p) == expected


def test_verify_sha256_accepts_matching_digest(tmp_path: Path):
    p = tmp_path / 'sample.zip'
    p.write_bytes(b'archive-bytes')
    expected = hashlib.sha256(b'archive-bytes').hexdigest()
    verify_sha256(p, expected)


def test_verify_sha256_rejects_mismatch(tmp_path: Path):
    p = tmp_path / 'sample.zip'
    p.write_bytes(b'archive-bytes')
    with pytest.raises(ValueError, match='checksum'):
        verify_sha256(p, '0' * 64)
