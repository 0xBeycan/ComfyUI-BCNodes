"""libs/files.py walk_once: os.walk top-down with links followed, each real folder walked once (a link
back up the tree or a second link to a folder ends there), subfolders in sorted order, pruning honoured.

latest_counter: a counter that has grown past its width (img-1000 at 3 digits) is read whole, for each
layout; the delimiter is the one Save Image writes, an empty one included; a name that only starts with
the file name (another series) is not counted.

inside: a path is inside a folder as the file system resolves both (links followed, `..` resolved): an
absolute path elsewhere, `..` steps and a link that lead out are outside; a folder that is itself a link
holds what lies under its target. A UNC path on another share than the folder (Windows) is outside before
anything resolves it: resolving opens it, and opening a share signs in to its host.

check_in_roots: a path inside any of the roots passes as it is; one outside them is the caller's message, which
names the path as given: nothing in an error tells where a link outside the roots leads. check_in_output and
check_in_folder (a link in the folder that leads out, the first of several) say the same, in their own words.

comfy_roots: ComfyUI's root, input, output, temp and user folders, each resolved, a folder two of them share
named once. comfy_path: a relative path a workflow names starts at ComfyUI's base directory (--base-directory), never at
the process's working directory; an absolute one is kept, "" is the base directory."""

import os
import re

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


def test_comfy_roots_are_comfyuis_folders_resolved_once(files, comfy_folders, monkeypatch):
    import folder_paths

    moved = comfy_folders / "moved"  # a folder a command-line flag put outside ComfyUI's root
    moved.mkdir()
    os.symlink(moved, comfy_folders / "moved_link")
    # where --input-directory and --output-directory put them (folder_paths.set_input_directory and the like)
    monkeypatch.setattr(folder_paths, "input_directory", str(comfy_folders / "moved_link"))
    monkeypatch.setattr(folder_paths, "output_directory", str(moved))  # the same real folder: named once
    real = os.path.realpath
    assert files.comfy_roots() == [real(folder_paths.base_path), real(moved), real(comfy_folders / "temp"),
                                   real(comfy_folders / "user")]
    assert files.data_roots() == [real(moved), real(comfy_folders / "temp")]  # neither the root nor user/


def test_a_relative_path_starts_at_comfyuis_base_directory_never_the_working_directory(files, tmp_path, monkeypatch):
    import folder_paths

    base, cwd = tmp_path / "base", tmp_path / "process_cwd"
    cwd.mkdir()
    monkeypatch.setattr(folder_paths, "base_path", str(base))  # --base-directory
    monkeypatch.chdir(cwd)
    assert files.comfy_base() == str(base)
    assert files.comfy_path(os.path.join("output", "set")) == os.path.join(str(base), "output", "set")
    assert files.comfy_path(str(tmp_path / "x.cube")) == str(tmp_path / "x.cube")
    assert files.comfy_path("") == str(base)


def test_check_in_folder_names_the_first_file_that_is_a_link_out(files, tmp_path):
    folder, elsewhere = tmp_path / "folder", tmp_path / "elsewhere"
    folder.mkdir()
    elsewhere.mkdir()
    (folder / "real.json").write_text("{}", encoding="utf-8")
    os.symlink(folder / "real.json", folder / "in_link.json")  # stays inside
    os.symlink(elsewhere / "planted", folder / "out.json.tmp")  # leads out, to a file not there yet
    files.check_in_folder((str(folder / "real.json"), str(folder / "in_link.json"), str(folder / "new.json")),
                          str(folder), "Node: the file")
    with pytest.raises(ValueError, match="^" + re.escape(f"Node: the file {folder / 'out.json.tmp'} is a link that "
                                                         f"leads out of its folder {folder}. Remove the link.") + "$"):
        files.check_in_folder((str(folder / "real.json"), str(folder / "out.json.tmp")), str(folder), "Node: the file")


def test_check_in_roots_names_the_path_as_given_never_where_it_leads(files, tmp_path):
    root, hidden = tmp_path / "root", tmp_path / "hidden_target"
    (root / "sub").mkdir(parents=True)
    hidden.mkdir()
    os.symlink(hidden, root / "link_out")
    path = str(root / "sub" / "x.cube")
    assert files.check_in_roots(path, [str(tmp_path / "other"), str(root)], "never raised") == path
    for path in (str(root / "link_out" / "x.cube"), str(root / ".." / "elsewhere" / "x.cube"), "/"):
        with pytest.raises(ValueError) as refused:
            files.check_in_roots(path, [str(tmp_path / "other"), str(root)], f"Node: {path} is outside")
        assert str(refused.value) == f"Node: {path} is outside"
    linked = str(root / "link_out" / "x.png")
    with pytest.raises(ValueError, match="^" + re.escape(f"Node: {linked} is outside ComfyUI's output directory "
                                                         f"({root});")) as refused:
        files.check_in_output(linked, str(root), "Node")
    assert "hidden_target" not in str(refused.value)


def test_inside_never_resolves_a_path_on_another_share(files, monkeypatch):
    """Windows' realpath opens the path, and opening \\\\host\\share connects to that host and signs in with the
    user's credentials: a UNC path on another share than the folder is outside before it is resolved. A path on a
    drive letter, or on the folder's own share, is resolved as before. Windows' path module (ntpath), its realpath
    recording what it resolves."""
    import ntpath
    import types

    resolved = []

    def realpath(path, **kwargs):
        resolved.append(path)
        return ntpath.abspath(path)

    path_module = types.SimpleNamespace(realpath=realpath, abspath=ntpath.abspath, splitdrive=ntpath.splitdrive,
                                        normcase=ntpath.normcase, commonpath=ntpath.commonpath)
    monkeypatch.setattr(files, "os", types.SimpleNamespace(path=path_module))
    base = "C:\\ComfyUI"
    for path in ("\\\\host\\share\\x.cube", "//host/share/x.cube", "\\\\?\\UNC\\host\\share\\x.cube",
                 "\\\\.\\pipe\\x"):
        assert not files.inside(path, base), path
    assert resolved == [base] * 4  # the folder only: no share was opened
    assert files.inside("C:\\ComfyUI\\input\\x.cube", base) and not files.inside("C:\\x.cube", base)
    assert files.inside("\\\\host\\share\\comfy\\x", "\\\\host\\share\\comfy")  # the folder's own share
