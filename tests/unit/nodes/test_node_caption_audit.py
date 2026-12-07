"""Caption Audit's node (nodes/caption_audit.py), the dataset under a root opened by BC_CAPTION_ROOTS:

  - IS_CHANGED follows the images too, images_dir's included, so a cached card is never stale;
  - an audit that fails draws the error card with critical 1; an unexpected error leaves its traceback in the
    console, a user error (a path, a threshold) one warning line.
The node's other checks are in tests/unit/nodes/test_node_empty_inputs.py; the fingerprint is
tests/unit/pipelines/test_pipe_caption_audit.py.
"""

import logging

import pytest

pytest.importorskip("caption_audit")

AUDIT_KW = dict(trigger="ohwx", class_words="", fuse="", critical_threshold=0.85, warn_threshold=0.60,
                info_threshold=0.35, ngram_max=3, no_stopwords=False, recursive=False, table_rows=12)


@pytest.fixture
def ca(bcnodes, comfy_folders):
    """The node module, ComfyUI's folders (its temp folder, where the card goes) in tmp_path."""
    return bcnodes["caption_audit"]


@pytest.fixture
def dataset(tmp_path, monkeypatch, bcnodes):
    monkeypatch.setenv(bcnodes["pipelines.caption_audit.audit"].ROOTS_ENV, str(tmp_path))
    root = tmp_path / "set"
    root.mkdir()
    for stem in ("a", "b"):
        (root / f"{stem}.png").write_bytes(b"png")
        (root / f"{stem}.txt").write_text("ohwx woman, red scarf, studio", encoding="utf-8")
    return root


def test_is_changed_follows_images_dir(ca, dataset, tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    before = ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False, images_dir=str(images))
    assert ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False, images_dir=str(images)) == before
    (images / "c.png").write_bytes(b"png")
    assert ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False, images_dir=str(images)) != before


def test_is_changed_follows_an_uncaptioned_image(ca, dataset):
    before = ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False)
    (dataset / "c.png").write_bytes(b"png")
    assert ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False) != before


def test_is_changed_on_a_rejected_images_dir_is_stable(ca, dataset):
    outside = "/definitely/not/under/a/root"
    value = ca.CaptionAudit.IS_CHANGED(directory=str(dataset), recursive=False, images_dir=outside)
    assert value.startswith("rejected:") and value == ca.CaptionAudit.IS_CHANGED(
        directory=str(dataset), recursive=False, images_dir=outside)


def test_an_unexpected_error_keeps_its_traceback(ca, bcnodes, dataset, monkeypatch, caplog):
    def broken(directory, args):
        raise TypeError("a renamed report key")

    monkeypatch.setattr(bcnodes["pipelines.caption_audit.audit"], "run_audit", broken)
    with caplog.at_level(logging.WARNING):
        out = ca.CaptionAudit().audit(str(dataset), **AUDIT_KW)
    assert out["result"][3] == 1 and "a renamed report key" in out["result"][1]
    [record] = [r for r in caplog.records if "Caption Audit" in r.getMessage()]
    assert record.levelno == logging.ERROR and record.exc_info and record.exc_info[0] is TypeError


def test_a_user_error_is_one_warning_line(ca, dataset, caplog):
    with caplog.at_level(logging.WARNING):
        out = ca.CaptionAudit().audit(str(dataset), **dict(AUDIT_KW, warn_threshold=0.9))
    assert out["result"][3] == 1
    [record] = [r for r in caplog.records if "Caption Audit" in r.getMessage()]
    assert record.levelno == logging.WARNING and not record.exc_info
    assert "warn_threshold <= critical_threshold" in record.getMessage()
