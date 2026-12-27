"""The PostFx flows (pipelines/postfx.py) with postfx's own catalogs and a stand-in for its processing, ComfyUI's
folders in a temporary folder:

  - apply_look, core's mask semantics: no mask, or LoadImage's placeholder for an image without alpha (a zero
    64x64 mask on an image of another size), is the whole image, silently; any other all-zero mask selects
    nothing, so the look goes nowhere (the image comes back unchanged, with a console line); a mask with white
    limits the look to it, a frame whose mask is empty in a batch stays unchanged;
  - signature_sheet: the contact sheet goes through a lossless PNG file, never a JPEG;
  - the LUT a look names is read only from a .cube file luts/ lists (a link the host put there followed) or a file
    inside luts/, ComfyUI's folders or postfx's own themes, as the file system resolves it. A look is a dict an API
    prompt can give any POSTFX_LOOK input as a literal, so apply_look checks its LUT before postfx reads it; lut_look
    checks lut_path before it looks for the file (a missing file elsewhere is not told). Refusals name the path as
    given, never where a link leads. A relative path starts at ComfyUI's base directory (--base-directory), never at
    the process's working directory, and postfx is handed that file;
  - a widget value that names a file (theme, condition, the sheet's category, lut) is one of its list, linked too:
    ComfyUI checks a value against the list only when it is typed in, so a link (a String primitive through Any
    Switch) could bring a path, which postfx would load. Refused before anything is loaded or listed.
"""

import logging
import os
import re

import numpy as np
import pytest
import torch

postfx = pytest.importorskip("postfx")


@pytest.fixture
def fx(bcnodes):
    return bcnodes["pipelines.postfx"]


@pytest.fixture
def halved(monkeypatch):
    """postfx.process as a stand-in: every pixel halved."""
    monkeypatch.setattr(postfx, "process", lambda src, look, cond, strength, seed: src * 0.5)


def apply(fx, image, mask):
    return fx.apply_look(image, "none", "neutral", 1.0, 0, "fixed", fx.neutral_look(), mask)[0]


def test_loadimages_placeholder_is_no_mask_without_a_warning(fx, halved, caplog):
    image = torch.full((1, 128, 96, 3), 0.8)
    with caplog.at_level(logging.WARNING):
        out = apply(fx, image, torch.zeros(1, 64, 64))
    assert torch.allclose(out, image * 0.5) and not caplog.records


def test_no_mask_is_the_whole_image(fx, halved, caplog):
    image = torch.full((2, 16, 12, 3), 0.8)
    with caplog.at_level(logging.INFO):
        out = apply(fx, image, None)
    assert torch.allclose(out, image * 0.5) and not caplog.records


@pytest.mark.parametrize("shape", [(1, 128, 96), (2, 128, 96), (1, 64, 64)])
def test_a_mask_that_selects_nothing_applies_the_look_nowhere(fx, halved, caplog, shape):
    # (1, 64, 64) on a 64x64 image is a real mask of the image's size, not LoadImage's placeholder
    image = torch.full((2,) + shape[1:] + (3,), 0.8)
    with caplog.at_level(logging.INFO):
        out = apply(fx, image, torch.zeros(shape))
    assert torch.equal(out, image)
    assert f"PostFx Apply: the mask selects nothing (all zero, {'x'.join(map(str, shape))})" in caplog.text
    assert "applied nowhere" in caplog.text


def test_a_frame_whose_mask_is_empty_stays_unchanged(fx, halved):
    image = torch.full((2, 8, 8, 3), 0.8)
    mask = torch.zeros(2, 8, 8)
    mask[1] = 1.0
    out = apply(fx, image, mask)
    assert torch.allclose(out[0], image[0]) and torch.allclose(out[1], image[1] * 0.5)


def test_a_mask_limits_the_look(fx, halved, caplog):
    image = torch.full((1, 8, 8, 3), 0.8)
    mask = torch.zeros(1, 8, 8)
    mask[:, :, 4:] = 1.0
    with caplog.at_level(logging.WARNING):
        out = apply(fx, image, mask)
    assert torch.allclose(out[:, :, :4], image[:, :, :4]) and torch.allclose(out[:, :, 4:], image[:, :, 4:] * 0.5)
    assert not caplog.records


def test_the_contact_sheet_goes_through_a_png(fx, monkeypatch):
    import postfx.sheet
    from PIL import Image

    paths = []

    def build_contact_sheet(src, out_path, **kwargs):
        paths.append(out_path)
        Image.fromarray((src * 255).round().astype(np.uint8)).save(out_path)

    monkeypatch.setattr(postfx.sheet, "build_contact_sheet", build_contact_sheet)
    image = torch.rand(1, 16, 24, 3)
    (sheet,) = fx.signature_sheet(image, "signature", "neutral", 1.0, 5)
    [path] = paths
    assert path.endswith(".png") and not os.path.exists(path)
    assert torch.equal(sheet, (image * 255).round() / 255)  # lossless: the 8-bit frame back exactly


# --- the LUT file: read only from luts/, ComfyUI's folders or postfx's themes ----------------------------


def cube(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("LUT_3D_SIZE 2\n" + "0 0 0\n" * 8, encoding="utf-8")
    return path


@pytest.fixture
def luts(fx, tmp_path, monkeypatch):
    """The pack's luts/ folder, outside ComfyUI's folders as in a pack linked into custom_nodes/."""
    monkeypatch.setattr(fx, "LUTS_DIR", str(tmp_path / "luts"))
    return tmp_path / "luts"


def lut_file(fx, lut="none", lut_path=""):
    return fx.lut_look(lut, 1.0, lut_path, None)[0]["lut"]["file"]


def test_a_lut_from_luts_or_comfyuis_folders_is_read(fx, luts, comfy_folders, tmp_path):
    in_luts = cube(luts / "film" / "a.cube")
    in_comfy = cube(comfy_folders / "output" / "lut_b.cube")
    assert lut_file(fx, lut_path=str(in_luts)) == str(in_luts)
    assert lut_file(fx, lut_path=f"  {in_comfy}\n") == str(in_comfy)
    cube(luts / "c.cube")
    assert lut_file(fx, lut="c.cube") == os.path.join(str(luts), "c.cube")
    # a link the host put into luts/: listed, so the dropdown and lut_path both follow it
    os.symlink(cube(tmp_path / "elsewhere" / "x.cube"), luts / "linked.cube")
    assert lut_file(fx, lut="linked.cube") == lut_file(fx, lut_path=str(luts / "linked.cube")) == str(luts / "linked.cube")


def test_a_lut_path_outside_them_stops_before_it_is_read(fx, luts, comfy_folders, tmp_path):
    outside = cube(tmp_path / "elsewhere" / "x.cube")
    luts.mkdir()
    os.symlink(outside.parent, comfy_folders / "output" / "lut_link_out")
    os.symlink(outside, luts / "film_link.cube")
    (luts / "film").mkdir()
    os.symlink(outside, luts / "film" / "deeper.cube")  # a link below luts/ is not one the lut list shows
    for path in (outside, luts / ".." / "elsewhere" / "x.cube", tmp_path / "elsewhere" / "missing.cube",
                 comfy_folders / "output" / "lut_link_out" / "x.cube", luts / "film" / "deeper.cube"):
        with pytest.raises(ValueError, match="^" + re.escape(f"PostFx LUT: lut_path {str(path)!r} is outside the "
                                                             "folders a LUT is read from (")) as refused:
            lut_file(fx, lut_path=str(path))
        assert "elsewhere" not in str(refused.value).replace(str(path), "")  # never where a link leads


def test_a_relative_lut_starts_at_comfyuis_base_directory_not_the_working_directory(fx, luts, comfy_folders, tmp_path,
                                                                                      monkeypatch):
    """A server started with --base-directory from another folder: output/warm.cube is the one under the base
    directory, for lut_path and for a look's literal LUT, and postfx reads that one."""
    import folder_paths

    monkeypatch.setattr(folder_paths, "base_path", str(comfy_folders))
    in_base = cube(comfy_folders / "output" / "warm.cube")
    cwd = tmp_path / "process_cwd"
    cube(cwd / "output" / "warm.cube")  # same name under the working directory, outside ComfyUI's folders
    monkeypatch.chdir(cwd)
    relative = os.path.join("output", "warm.cube")
    assert lut_file(fx, lut_path=relative) == str(in_base)
    read = []
    monkeypatch.setattr(postfx, "process", lambda src, look, cond, strength, seed: read.append(look["lut"]["file"]) or src)
    look = look_with_lut(fx, relative)
    fx.apply_look(torch.full((1, 4, 4, 3), 0.5), "none", "neutral", 1.0, 0, "fixed", look, None)
    assert read == [str(in_base)] and look["lut"]["file"] == relative  # the look connected is left as it is


def test_a_lut_not_in_the_list_stops_the_lut_node(fx, luts, tmp_path):
    """A lut that comes over a link (core's String primitive through Any Switch) is not checked by ComfyUI."""
    cube(luts / "a.cube")
    outside = cube(tmp_path / "elsewhere" / "x.cube")
    for lut in (os.path.join("..", "elsewhere", "x.cube"), str(outside), "b.cube", os.path.join("..", "luts", "a.cube")):
        with pytest.raises(ValueError, match="^" + re.escape(f"PostFx LUT: lut {lut!r} is not in its list (none, a.cube)")):
            lut_file(fx, lut=lut)


def look_with_lut(fx, file):
    look = fx.neutral_look()
    look["lut"] = {"file": file, "intensity": 1.0}
    return look


def test_a_looks_lut_outside_them_stops_apply_before_it_is_read(fx, luts, tmp_path, monkeypatch):
    """ComfyUI passes a JSON literal on a POSTFX_LOOK input through to the node: an API prompt can hand PostFx Apply
    (or PostFx LUT / Custom Look, which pass the look on) a look whose LUT is any file. postfx.process reads it, so
    apply_look checks it first; a file number (open(3) reads a descriptor) is refused too."""
    outside = cube(tmp_path / "elsewhere" / "x.cube")
    processed = []
    monkeypatch.setattr(postfx, "process", lambda *args: processed.append(args))
    image = torch.full((1, 4, 4, 3), 0.5)
    for file in (str(outside), str(luts / ".." / "elsewhere" / "x.cube")):
        for look in (look_with_lut(fx, file), fx.lut_look("none", 1.0, "", look_with_lut(fx, file))[0],
                     fx.custom_look(0.2, 0, 0, 0, 0, 1, 0, 1.5, 0, 0, 0, look_with_lut(fx, file))[0]):
            with pytest.raises(ValueError, match="^" + re.escape(f"PostFx Apply: the look's LUT {file!r} is outside the "
                                                                 "folders a LUT is read from (")):
                fx.apply_look(image, "none", "neutral", 1.0, 0, "fixed", look, None)
    for file in (3, ["x.cube"]):
        with pytest.raises(ValueError, match="^" + re.escape(f"PostFx Apply: the look's LUT {file!r} is not a path")):
            fx.apply_look(image, "none", "neutral", 1.0, 0, "fixed", look_with_lut(fx, file), None)
    assert processed == []


def test_apply_reads_a_lut_from_luts_comfyuis_folders_or_postfxs_themes(fx, luts, comfy_folders, tmp_path, halved):
    cube(luts / "a.cube")
    os.symlink(cube(tmp_path / "elsewhere" / "x.cube"), luts / "linked.cube")
    in_comfy = cube(comfy_folders / "output" / "lut_c.cube")
    image = torch.full((1, 4, 4, 3), 0.8)
    looks = [fx.lut_look("a.cube", 1.0, "", None)[0], fx.lut_look("linked.cube", 1.0, "", None)[0],
             fx.lut_look("none", 1.0, str(luts / "linked.cube"), None)[0], fx.lut_look("none", 1.0, str(in_comfy), None)[0],
             look_with_lut(fx, "")]
    for look in looks:
        assert torch.allclose(fx.apply_look(image, "none", "neutral", 1.0, 0, "fixed", look, None)[0], image * 0.5)
    assert "luts/punch_overlay" in fx.theme_names()  # a theme on a LUT postfx ships, outside ComfyUI's folders
    assert torch.allclose(fx.apply_look(image, "luts/punch_overlay", "neutral", 1.0, 0, "fixed", None, None)[0],
                          image * 0.5)


# --- a widget that names a file takes only a value of its list, linked too -------------------------------


@pytest.fixture
def planted(tmp_path, monkeypatch):
    """A YAML file outside every folder the nodes read, as a theme or condition name points to it; the working
    directory holds it too (a theme name is looked for there)."""
    (tmp_path / "secrets").mkdir()
    for path in (tmp_path / "secrets" / "creds.yaml", tmp_path / "creds.yaml"):
        path.write_text("aws_secret_access_key: x\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "secrets"


def test_a_theme_or_condition_not_in_its_list_is_never_loaded(fx, bcnodes, planted, halved):
    image = torch.full((1, 4, 4, 3), 0.5)
    yaml = str(planted / "creds.yaml")
    for theme in (yaml, "creds.yaml", "nowhere/creds.yaml", "portra_400"):
        for call in (lambda: fx.apply_look(image, theme, "neutral", 1.0, 0, "fixed", None, None),
                     lambda: bcnodes["postfx"].PostFxTheme().load(theme)):
            with pytest.raises(ValueError, match=r"^PostFx (Apply|Theme): theme " + re.escape(f"{theme!r} is not in its "
                                                                                              "list (")) as refused:
                call()
            assert "aws_secret_access_key" not in str(refused.value)
    for condition in (yaml, "creds.yaml"):
        with pytest.raises(ValueError, match="^" + re.escape(f"PostFx Apply: condition {condition!r} is not in its list "
                                                             "(neutral, ")):
            fx.apply_look(image, "none", condition, 1.0, 0, "fixed", fx.neutral_look(), None)


def test_a_sheet_category_or_condition_not_in_its_list_lists_nothing(fx, planted, monkeypatch):
    import postfx.sheet

    built = []
    monkeypatch.setattr(postfx.sheet, "build_contact_sheet", lambda *args, **kwargs: built.append(kwargs))
    image = torch.rand(1, 8, 8, 3)
    for category in (str(planted), os.path.join("..", "..", "secrets"), "luts"):
        with pytest.raises(ValueError, match="^" + re.escape(f"PostFx Signature Sheet: category {category!r} is not in "
                                                             "its list (signature, experimental, all)")):
            fx.signature_sheet(image, category, "neutral", 1.0, 5)
    with pytest.raises(ValueError, match="^" + re.escape(f"PostFx Signature Sheet: condition {str(planted / 'creds.yaml')!r} "
                                                         "is not in its list (neutral, ")):
        fx.signature_sheet(image, "signature", str(planted / "creds.yaml"), 1.0, 5)
    assert built == []


# --- postfx's sensor grain: a batch runs as a clip -------------------------------------------------------------------

def sensor_residuals(fx, batch_seed, frames=6):
    """The grain apply_look adds to a flat mid-grey batch with postfx's phone_video theme (its grain only), luma."""
    image = torch.full((frames, 96, 128, 3), 0.46)
    out = fx.apply_look(image, "sensor/04_phone_video", "neutral", 1.0, 11, batch_seed, None, None)[0]
    return [((out[i] - image[i]).numpy() @ postfx.ops.LUMA).ravel() for i in range(frames)]


def test_the_sensor_themes_are_listed(fx):
    assert {"sensor/01_phone_clean", "sensor/02_phone_indoor", "sensor/03_phone_low_light",
            "sensor/04_phone_video"} <= set(fx.theme_names())


def test_a_sensor_grain_drifts_across_an_increment_batch(fx):
    res = sensor_residuals(fx, "increment")
    rho = fx.builtin_theme("sensor/04_phone_video", "test")["grain"]["rho"]
    stds = np.array([r.std() for r in res])
    assert stds.min() > 0 and np.allclose(stds, stds[0], rtol=0.1)       # the level stays
    corr = [np.corrcoef(a, b)[0, 1] for a, b in zip(res, res[1:])]
    assert np.mean(corr) == pytest.approx(rho, abs=0.03)                 # neither boiling (0) nor stuck (1)


def test_a_sensor_grain_stays_frozen_on_a_fixed_batch(fx):
    res = sensor_residuals(fx, "fixed", frames=3)
    assert all(np.array_equal(res[0], r) for r in res[1:])


def test_custom_look_grain_replaces_a_sensor_grain_with_film(fx):
    look = fx.builtin_theme("sensor/01_phone_clean", "test")
    grain = fx.custom_look(0, 0, 0, 0, 0, 1, 0.02, 1.5, 0, 0, 0, look)[0]["grain"]
    assert grain["kind"] == "film" and grain["luma"] == 0.02
    assert fx.custom_look(0, 0, 0, 0, 0, 1, 0.0, 1.5, 0, 0, 0, look)[0]["grain"]["kind"] == "sensor"
