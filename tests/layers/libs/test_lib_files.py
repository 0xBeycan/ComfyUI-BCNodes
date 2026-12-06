"""libs/files.py walk_once: os.walk top-down with links followed, each real folder walked once (a link
back up the tree or a second link to a folder ends there), subfolders in sorted order, pruning honoured.

latest_counter: a counter that has grown past its width (img-1000 at 3 digits) is read whole, for each
layout; the delimiter is the one Save Image writes, an empty one included; a name that only starts with
the file name (another series) is not counted.

inside: a path is inside a folder as the file system resolves both (links followed, `..` resolved): an
absolute path elsewhere, `..` steps and a link that lead out are outside; a folder that is itself a link
holds what lies under its target."""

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


def test_inside_reads_both_paths_as_the_file_system_resolves_them(files, tmp_path):
    base = tmp_path / "output"
    (base / "set").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", base / "out_link")  # leads out
    os.symlink(base / "set", base / "in_link")  # stays inside
    os.symlink(tmp_path / "elsewhere" / "x.png", base / "dangling.png")  # a file link to a file not there yet
    os.symlink(base, tmp_path / "output_link")  # the folder itself reached through a link
    j = os.path.join
    for path in (str(base), j(base, "set"), j(base, "new", "deeper", "x.png"), j(base, "in_link", "x.png"),
                 j(base, "a", "..", "b")):
        assert files.inside(path, str(base)), path
    for path in (str(tmp_path), j(tmp_path, "elsewhere"), j(base, "..", "elsewhere"), j(base, "out_link"),
                 j(base, "out_link", "x.png"), j(base, "dangling.png"), "/", j(base, "set", "..", "..", "x")):
        assert not files.inside(path, str(base)), path
    assert files.inside(j(tmp_path, "output_link", "set", "x.png"), str(base))
    assert files.inside(j(base, "set", "x.png"), str(tmp_path / "output_link"))
