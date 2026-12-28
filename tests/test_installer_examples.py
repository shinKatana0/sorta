"""Regression checks for signed example removal in Windows staging."""
from pathlib import Path

import pytest

from scripts.build_installer import omit_demo_faces, sanitize_grass_example


def test_clean_sample_is_unchanged(tmp_path: Path) -> None:
    sanitize_grass_example(tmp_path)
    source = tmp_path / "skimage/data/_fetchers.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"def grass(): return None")
    sanitize_grass_example(tmp_path)
    assert source.read_bytes() == b"def grass(): return None"


def test_unreviewed_sample_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "skimage/data/_fetchers.py"
    source.parent.mkdir(parents=True)
    original = b'    >>> url = "https://example.wixmp.com/synthetic"'
    source.write_bytes(original)
    with pytest.raises(ValueError, match="Review"):
        sanitize_grass_example(tmp_path)
    assert source.read_bytes() == original


def test_demo_filter_rejects_changed_bytes(tmp_path: Path) -> None:
    image = tmp_path / "insightface/data/images/t1.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"synthetic")
    record = tmp_path / "insightface-1.0.1.dist-info/RECORD"
    record.parent.mkdir()
    record.write_bytes(b"insightface/data/images/t1.jpg,sha256=changed,9\n")
    before = record.read_bytes()
    with pytest.raises(ValueError, match="Review"):
        omit_demo_faces(tmp_path)
    assert record.read_bytes() == before
    assert image.read_bytes() == b"synthetic"


def test_unrelated_files_are_untouched(tmp_path: Path) -> None:
    image = tmp_path / "t1.jpg"
    image.write_bytes(b"synthetic")
    omit_demo_faces(tmp_path)
    omit_demo_faces(tmp_path)
    assert image.read_bytes() == b"synthetic"
