"""libs/files.py walk_once: os.walk top-down with links followed, each real folder walked once (a link
back up the tree or a second link to a folder ends there), subfolders in sorted order, pruning honoured.

latest_counter: a counter that has grown past its width (img-1000 at 3 digits) is read whole, for each
layout; the delimiter is the one Save Image writes, an empty one included; a name that only starts with
the file name (another series) is not counted."""

import os

import pytest


@pytest.fixture
def files(bcnodes):
    return bcnodes["libs.files"]


def walked(files, root):
    return [os.path.relpath(dirpath, root) for dirpath, _dirnames, _filenames in files.walk_once(str(root))]


def test_walk_follows_links_once_and_ends_on_a_loop(files, tmp_path):
    root = tmp_path / "root"
    (root / "a" / "inner").mkdir(parents=True)
    (root / "b").mkdir()
    (tmp_path / "elsewhere" / "deep").mkdir(parents=True)
    os.symlink(tmp_path / "elsewhere", root / "c")  # a linked folder is walked
    os.symlink(root, root / "a" / "back")  # a loop back to the top: skipped
    os.symlink(tmp_path / "elsewhere", root / "d")  # a second link to the same folder: skipped
    j = os.path.join
    assert walked(files, root) == [".", "a", j("a", "inner"), "b", "c", j("c", "deep")]


def test_pruned_folders_are_skipped(files, tmp_path):
    (tmp_path / "keep" / "x").mkdir(parents=True)
    (tmp_path / "skip" / "y").mkdir(parents=True)
    order = []
    for dirpath, dirnames, _filenames in files.walk_once(str(tmp_path)):
        order.append(os.path.relpath(dirpath, tmp_path))
        dirnames[:] = [d for d in dirnames if d != "skip"]
    assert order == [".", "keep", os.path.join("keep", "x")]


def test_missing_root_walks_nothing(files, tmp_path):
    assert walked(files, tmp_path / "missing") == []


def touch(folder, *names):
    for name in names:
        (folder / name).write_bytes(b"")


@pytest.mark.parametrize("filename, position, names", [
    ("img", "last", ("img-999.png", "img-1000.png")),
    ("img", "first", ("999-img.png", "1000-img.png")),
    ("", "last", ("999.png", "1000.png")),
])
def test_a_counter_past_its_width_is_read_whole(files, tmp_path, filename, position, names):
    touch(tmp_path, *names)
    assert files.latest_counter(tmp_path, filename, 3, position, ".png", "-") == 1001


def test_an_empty_delimiter_is_read(files, tmp_path):
    touch(tmp_path, "0001ComfyUI-euler.webp", "0002ComfyUI-euler.webp")
    assert files.latest_counter(tmp_path, "ComfyUI-euler", 4, "first", ".webp", "") == 3
    touch(tmp_path, "img0004.webp")
    assert files.latest_counter(tmp_path, "img", 4, "last", ".webp", "") == 5


def test_another_series_is_not_counted(files, tmp_path):
    touch(tmp_path, "img-0002.webp", "img-2024-0009.webp", "img-0007.png")
    assert files.latest_counter(tmp_path, "img", 4, "last", ".webp", "-") == 3
