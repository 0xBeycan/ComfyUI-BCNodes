"""Caption Audit's fingerprint (pipelines/caption_audit/audit.py dir_fingerprint), no ComfyUI: it follows every
file the audit reads, as caption_audit's scan_dir reads them: the captions and images of `directory`, the images
of `images_dir`, dot-files left out, and with `recursive` the subfolders but not the dot-folders.
"""

import os

import pytest

pytest.importorskip("caption_audit")


@pytest.fixture
def audit(bcnodes):
    return bcnodes["pipelines.caption_audit.audit"]


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    (root / "a.png").write_bytes(b"png")
    (root / "a.txt").write_text("ohwx woman, red scarf", encoding="utf-8")
    return root


def test_an_uncaptioned_image_changes_the_fingerprint(audit, dataset):
    before = audit.dir_fingerprint(str(dataset))
    (dataset / "b.png").write_bytes(b"png")
    assert audit.dir_fingerprint(str(dataset)) != before


def test_a_removed_image_changes_the_fingerprint(audit, dataset):
    before = audit.dir_fingerprint(str(dataset))
    os.remove(dataset / "a.png")
    assert audit.dir_fingerprint(str(dataset)) != before


def test_an_image_under_images_dir_changes_the_fingerprint(audit, dataset, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    before = audit.dir_fingerprint(str(dataset), images_dir=str(images))
    (images / "a.jpg").write_bytes(b"jpg")
    assert audit.dir_fingerprint(str(dataset), images_dir=str(images)) != before


def test_files_the_audit_does_not_read_leave_the_fingerprint(audit, dataset, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    before = audit.dir_fingerprint(str(dataset), recursive=True, images_dir=str(images))
    (dataset / "notes.json").write_text("{}", encoding="utf-8")
    (dataset / ".hidden.png").write_bytes(b"png")
    (images / "c.txt").write_text("a caption beside the images is not read", encoding="utf-8")
    (dataset / ".cache").mkdir()
    (dataset / ".cache" / "d.png").write_bytes(b"png")
    assert audit.dir_fingerprint(str(dataset), recursive=True, images_dir=str(images)) == before


def test_recursive_reads_the_subfolders(audit, dataset):
    (dataset / "sub").mkdir()
    flat, deep = audit.dir_fingerprint(str(dataset)), audit.dir_fingerprint(str(dataset), recursive=True)
    (dataset / "sub" / "e.png").write_bytes(b"png")
    assert audit.dir_fingerprint(str(dataset)) == flat
    assert audit.dir_fingerprint(str(dataset), recursive=True) != deep
