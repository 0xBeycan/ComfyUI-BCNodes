"""Caption Audit's fingerprint (pipelines/caption_audit/audit.py dir_fingerprint), no ComfyUI: it follows every
file the audit reads, as caption_audit's scan_dir reads them: the captions and images of `directory`, the images
of `images_dir`, dot-files left out, and with `recursive` the subfolders but not the dot-folders.

run_audit reads a caption only inside the allowed roots, as the file system resolves it: a caption that is a link
leading out of them stops the audit, naming it, before any caption is read. resolve_dir refuses a folder outside them.
The roots are ComfyUI's input, output and temp folders and the ones BC_CAPTION_ROOTS names: the rest of the ComfyUI
folder (its root, user/, models/, custom_nodes/) is outside.
Both name the path as given, never where a link leads. A relative folder, and an empty one, start at ComfyUI's base
directory (--base-directory), never at the process's working directory.
"""

import os
import re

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


# --- the captions the audit reads stay inside the allowed roots ----------------------------------------


def test_a_caption_that_is_a_link_out_of_the_roots_stops_the_audit(audit, tmp_path, monkeypatch):
    root, elsewhere = tmp_path / "root", tmp_path / "elsewhere"
    dataset = root / "set"
    (dataset / "sub").mkdir(parents=True)
    elsewhere.mkdir()
    (elsewhere / "private.txt").write_text("ohwx private words", encoding="utf-8")
    (dataset / "a.txt").write_text("ohwx woman, red scarf", encoding="utf-8")
    (root / "shared.txt").write_text("ohwx woman, studio", encoding="utf-8")
    os.symlink(root / "shared.txt", dataset / "b.txt")  # a link that stays inside the roots is read
    os.symlink(elsewhere / "private.txt", dataset / "sub" / "c.txt")
    monkeypatch.setenv(audit.ROOTS_ENV, str(root))
    directory = audit.resolve_dir(str(dataset))
    assert audit.run_audit(directory, audit.build_args(directory, trigger="ohwx"))["summary"]  # flat: sub/ not read
    caption = os.path.join(directory, "sub", "c.txt")
    with pytest.raises(ValueError, match="^" + re.escape(f"{caption} is a link that leads out of the folders this node "
                                                         "may read (")) as refused:
        audit.run_audit(directory, audit.build_args(directory, trigger="ohwx", recursive=True))
    assert "private" not in str(refused.value)  # never where the link leads
    monkeypatch.setenv(audit.ROOTS_ENV, os.pathsep.join((str(root), str(elsewhere))))  # the root opened by the host
    assert audit.run_audit(directory, audit.build_args(directory, trigger="ohwx", recursive=True))["summary"]


def test_a_folder_outside_the_roots_is_named_as_given(audit, tmp_path, monkeypatch):
    root, hidden = tmp_path / "root", tmp_path / "hidden_target"
    root.mkdir()
    hidden.mkdir()
    os.symlink(hidden, root / "link_out")
    monkeypatch.setenv(audit.ROOTS_ENV, str(root))
    for given in (str(root / "link_out"), str(root / ".." / "hidden_target")):
        with pytest.raises(ValueError, match="^" + re.escape(f"{given} is outside the folders this node may read (")
                           ) as refused:
            audit.resolve_dir(given)
        assert "hidden_target" not in str(refused.value).replace(given, "")
    assert audit.resolve_dir(f"  {root / 'sub' / '..'} ") == os.path.realpath(root)


def test_a_relative_folder_starts_at_comfyuis_base_directory_not_the_working_directory(audit, comfy_folders, tmp_path,
                                                                                         monkeypatch):
    """A server started with --base-directory from another folder (a container's install folder) reads output/set
    under its base directory, where the output folder is; the working directory's output/set is not read."""
    import folder_paths

    monkeypatch.setattr(folder_paths, "base_path", str(comfy_folders))
    dataset = comfy_folders / "output" / "set"
    dataset.mkdir()
    cwd = tmp_path / "process_cwd"
    (cwd / "output" / "set").mkdir(parents=True)  # same name under the working directory, outside ComfyUI's folders
    monkeypatch.chdir(cwd)
    assert audit.resolve_dir(os.path.join("output", "set")) == os.path.realpath(dataset)


def test_only_input_output_and_temp_are_read_in_comfyuis_folder(audit, comfy_folders, monkeypatch):
    import folder_paths

    monkeypatch.setattr(folder_paths, "base_path", str(comfy_folders))
    monkeypatch.delenv(audit.ROOTS_ENV, raising=False)
    for name in ("input", "output", "temp"):
        assert audit.resolve_dir(f"{name}/set") == os.path.realpath(comfy_folders / name / "set")
    for given in ("", ".", "user", "user/default", "models", "custom_nodes/pack", "input/../user"):
        with pytest.raises(ValueError, match="is outside the folders this node may read"):
            audit.resolve_dir(given)
