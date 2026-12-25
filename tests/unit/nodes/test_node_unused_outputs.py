"""Unused heavy outputs return empty (nodes/common.py), node by node and the handler alone:

- which outputs are heavy: a whole-batch IMAGE / MASK the node makes. Pass-throughs (Social Media
  Export's images, Join Image Lists) and one-image outputs (badges, cards, sheets) are not, and a
  node with one output (not an output node) runs only when that output is linked, so it declares
  none;
- the on_prompt handler's stamp, a stale stamp overwritten, the feature off (stamp removed, a
  console line) when another pack's handler runs after it, still on when the handler after it is
  a stamping one (ComfyUI-BCVideoNodes'), the pack named from its module;
- the startup hook: the stamping handlers moved to the end of the list (both groups in their own
  order), idempotent, at once when the server has started already;
- the node side: no stamp -> every output full; a link the stamp missed -> full and a warning;
- per node: each unlinked heavy output is a new 0-frame tensor of the full output's dtype and
  trailing shape, every other output equals the full run's, and where the output is a step of its
  own the step does not run (Image Resize's frames, Image Scale By Aspect Ratio's fits, BiRefNet's
  composite and mask image, SeedVR2 Resize's two resizes, Skin Texture's texture, Detailer's sampling, Dual
  Sampler's decodes, VAE DeGrid's removed grid);
  Face Detailer computes both (its mask reads the detailed image) and drops the unlinked one at return.

The full run is the same node call without a stamp. The handler and the startup hook run on the real PromptServer
(prompt_server: comfy_runtime's, with an on_prompt handler list and an aiohttp app of its own for the test), its app
started as ComfyUI's main.py starts it (start_server). The runtime behaviour through ComfyUI's executor is in
tests/unit/nodes/test_node_unused_outputs_executor.py and tests/execution/test_unused_outputs.py.
"""

import logging
import sys
import types

import pytest
import torch
from test_node_krea2_sampler import sampler_fixture  # noqa: F401  (registers the fixture `sampler`, for the Krea 2 Sampler case)

NODE = "7"
HEAVY = {
    "BC_ImageResize": ("IMAGE", "mask"),
    "BC_ImageScaleByAspectRatio": ("image", "mask"),
    "BC_BiRefNetRemoveBackground": ("IMAGE", "MASK", "MASK_IMAGE"),
    "BC_SeedVR2Resize": ("image", "reference"),
    "BC_SkinTexture": ("image", "skin_mask"),
    "BC_SAM3Detect": ("masks",),
    "BC_Detailer": ("image", "mask"),
    "BC_FaceDetailer": ("image", "mask"),
    "BC_DualSampler": ("first_image", "second_image"),
    "BC_VAEDeGrid": ("image", "removed_grid"),
    "BC_KreaTwoStageSampler": ("stage1_image", "final_image"),
    "BC_KreaThreeStageSampler": ("stage1_image", "final_image"),
    "BC_PoseDetection": ("pose_images",),
    "BC_Krea2Sampler": ("image", "positive", "negative"),
}


@pytest.fixture
def common(bcnodes):
    return bcnodes["nodes.common"]


@pytest.fixture
def mappings(bcnodes):
    found = {}
    for name, module in bcnodes.items():
        found.update(getattr(module, "NODE_CLASS_MAPPINGS", {}))
    return found


def graph(common, cls, linked=(), stamp=True, links=None):
    """The PROMPT graph node NODE of `cls` gets: its stamp lists `linked` (no stamp with `stamp`
    False), and a consumer links each output name of `links` (default: `linked`)."""
    inputs = {common.STAMP: ",".join(sorted(linked))} if stamp else {}
    prompt = {NODE: {"class_type": cls.__name__, "inputs": inputs}}
    for i, name in enumerate(linked if links is None else links):
        prompt[f"c{i}"] = {"class_type": "Consumer", "inputs": {"x": [NODE, cls.RETURN_NAMES.index(name)]}}
    return prompt


def hidden(common, cls, linked=(), **kwargs):
    """The node function's hidden inputs (LINK_INPUTS) for `graph(...)`."""
    values = {"PROMPT": graph(common, cls, linked, **kwargs), "UNIQUE_ID": NODE}
    return {name: values[kind] for name, kind in common.LINK_INPUTS.items()}


def emptied(out, full):
    """`out` is the drop of `full`: a 0-frame tensor of its dtype and trailing shape, owning its
    (empty) storage."""
    return (isinstance(out, torch.Tensor) and out.shape == (0, *full.shape[1:]) and out.dtype == full.dtype
            and out._base is None)


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    return a == b


def check_outputs(cls, out, full, unlinked):
    """Every heavy output of `unlinked` dropped, every other output what the full run returned."""
    assert len(out) == len(full) == len(cls.RETURN_NAMES)
    for name, a, b in zip(cls.RETURN_NAMES, out, full):
        assert emptied(a, b) if name in unlinked else same(a, b), name


def spy(monkeypatch, module, name):
    """Records the arguments of each call of `module.name` and calls through."""
    real = getattr(module, name)
    seen = []

    def recorded(*args, **kwargs):
        seen.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, recorded)
    return seen


# --- which outputs are heavy ---------------------------------------------------------------------

def test_the_heavy_outputs_and_their_hidden_inputs(common, mappings):
    assert set(HEAVY) <= set(mappings)
    for key, cls in mappings.items():
        heavy = getattr(cls, "HEAVY_OUTPUTS", ())
        assert heavy == HEAVY.get(key, ()), key
        if not heavy:
            continue
        # a CONDITIONING output is heavy when it needs an encode of its own (Krea 2 Sampler's)
        assert all(cls.RETURN_TYPES[cls.RETURN_NAMES.index(name)] in ("IMAGE", "MASK", "CONDITIONING")
                   for name in heavy), key
        # a node that runs only when one of its outputs is linked needs a second output to drop one
        assert len(cls.RETURN_NAMES) > 1 or getattr(cls, "OUTPUT_NODE", False), key
        assert cls.INPUT_TYPES()["hidden"] == common.LINK_INPUTS, key


def test_the_pass_through_outputs_are_the_inputs(bcnodes):
    images = [torch.rand(1, 8, 8, 3), torch.rand(2, 8, 8, 3)]
    joined, _ = bcnodes["lists"].JoinImageLists().join_lists(In1=[images[0]], In2=[images[1]])
    assert joined[0] is images[0] and joined[1] is images[1]


# --- the on_prompt handler -------------------------------------------------------------------------

def trigger(server, prompt, client_id="client"):
    """`prompt` through the server's on_prompt handlers, as POST /prompt hands it to them -> the prompt they give."""
    return server.trigger_on_prompt({"prompt": prompt, "client_id": client_id})["prompt"]


def a_prompt():
    """Image Resize "1" with its IMAGE linked (mask not), BiRefNet "2" with MASK and MASK_IMAGE
    linked, MaskGrow "3" (no heavy output)."""
    return {
        "1": {"class_type": "BC_ImageResize", "inputs": {"width": 32}},
        "2": {"class_type": "BC_BiRefNetRemoveBackground", "inputs": {"image": ["1", 0]}},
        "3": {"class_type": "BC_MaskGrow", "inputs": {"mask": ["2", 1]}},
        "4": {"class_type": "Other", "inputs": {"a": ["2", 2], "b": ["1", 1], "c": ["3", 0]}},
    }


@pytest.fixture
def server(common, mappings, prompt_server):
    prompt_server.add_on_prompt_handler(common.LinkStamp(mappings, prompt_server))
    return prompt_server


def stamps(common, prompt):
    return {node_id: node["inputs"].get(common.STAMP) for node_id, node in prompt.items()}


def test_the_handler_stamps_the_linked_heavy_outputs(common, server, caplog):
    caplog.set_level(logging.WARNING)
    assert stamps(common, trigger(server, a_prompt())) == {"1": "IMAGE", "2": "MASK,MASK_IMAGE", "3": None, "4": None}
    assert caplog.text == ""


def test_the_handler_overwrites_a_stale_stamp(common, server):
    prompt = a_prompt()
    prompt["1"]["inputs"][common.STAMP] = "IMAGE,mask"
    assert stamps(common, trigger(server, prompt))["1"] == "IMAGE"


def test_the_handler_leaves_other_payloads_alone(server):
    handler = server.on_prompt_handlers[0]
    for json_data in ({}, {"prompt": None}, {"prompt": {"1": "not a node"}}, None):
        assert handler(json_data) == json_data


def another_pack_handler(json_data):
    return json_data


def test_another_packs_handler_after_ours_turns_it_off_and_says_so(common, server, caplog):
    server.add_on_prompt_handler(another_pack_handler)
    prompt = a_prompt()
    prompt["1"]["inputs"][common.STAMP] = ""  # a stamp left from an earlier run goes too
    caplog.set_level(logging.WARNING)
    assert stamps(common, trigger(server, prompt, client_id="abc")) == {"1": None, "2": None, "3": None, "4": None}
    assert [r.getMessage() for r in caplog.records] == [
        "BCNodes: RAM saving of unused outputs is off for this run: test_node_unused_outputs changes the prompt after it."]


class BCVideoNodesStamp:
    """ComfyUI-BCVideoNodes' handler, as marked there."""
    bc_link_stamp = True

    def __call__(self, json_data):
        return json_data


def test_a_handler_before_ours_and_a_stamping_handler_after_it_keep_it_on(common, server, caplog):
    server.on_prompt_handlers.insert(0, another_pack_handler)
    server.add_on_prompt_handler(BCVideoNodesStamp())
    caplog.set_level(logging.WARNING)
    assert stamps(common, trigger(server, a_prompt()))["1"] == "IMAGE"
    assert caplog.text == ""


def test_the_pack_is_named_by_its_folder(server, monkeypatch, caplog):
    # ComfyUI imports a custom node folder as a module named by its path, dots written as _x_
    name = "/comfy/custom_nodes/some_x_pack"
    module = types.ModuleType(name)
    module.__file__ = "/comfy/custom_nodes/some.pack/__init__.py"
    monkeypatch.setitem(sys.modules, name, module)
    handler = types.FunctionType(another_pack_handler.__code__, {}, "handler")
    handler.__module__ = name + ".hooks"
    server.add_on_prompt_handler(handler)
    caplog.set_level(logging.WARNING)
    trigger(server, a_prompt())
    assert "some.pack changes the prompt" in caplog.records[0].getMessage()
    del module.__file__
    trigger(server, a_prompt())
    assert "some.pack changes the prompt" in caplog.records[1].getMessage()


def test_registration_reads_the_server_from_sys_modules(common, mappings, monkeypatch, caplog, prompt_server):
    import server  # ComfyUI's, in sys.modules

    monkeypatch.delattr(server.PromptServer, "instance", raising=False)  # no PromptServer made: not a running server
    caplog.set_level(logging.INFO)
    assert common.register_link_stamp(mappings) is None
    assert "no ComfyUI server" in caplog.text
    monkeypatch.setattr(server.PromptServer, "instance", prompt_server, raising=False)
    handler = common.register_link_stamp(mappings)
    assert prompt_server.on_prompt_handlers == [handler] and handler.bc_link_stamp is True


def other_pack_handler(json_data):
    return json_data


def test_at_startup_the_stamps_move_after_every_other_handler(common, mappings, monkeypatch, caplog, prompt_server,
                                                             start_server):
    # packs load in folder order: one before ours, ours, BCVideoNodes', two after; then the server starts
    import server

    monkeypatch.setattr(server.PromptServer, "instance", prompt_server, raising=False)
    prompt_server.add_on_prompt_handler(another_pack_handler)
    ours = common.register_link_stamp(mappings)
    theirs = BCVideoNodesStamp()
    prompt_server.add_on_prompt_handler(theirs)
    prompt_server.add_on_prompt_handler(other_pack_handler)
    prompt_server.add_on_prompt_handler(another_pack_handler)
    caplog.set_level(logging.INFO)
    start_server()
    assert prompt_server.on_prompt_handlers == [another_pack_handler, other_pack_handler, another_pack_handler, ours, theirs]
    assert "the link stamps now run after the on_prompt handlers of test_node_unused_outputs" in caplog.text
    caplog.clear()
    assert stamps(common, trigger(prompt_server, a_prompt()))["1"] == "IMAGE"  # on, no warning
    assert "RAM saving" not in caplog.text
    common.stamps_last(prompt_server)  # BCVideoNodes' own startup hook does the same: nothing changes
    assert prompt_server.on_prompt_handlers == [another_pack_handler, other_pack_handler, another_pack_handler, ours, theirs]
    assert caplog.text == ""


def test_a_stamp_registered_after_startup_moves_at_once(common, mappings, monkeypatch, prompt_server, start_server):
    import server

    monkeypatch.setattr(server.PromptServer, "instance", prompt_server, raising=False)
    theirs = BCVideoNodesStamp()
    prompt_server.add_on_prompt_handler(theirs)
    prompt_server.add_on_prompt_handler(another_pack_handler)
    start_server()
    ours = common.register_link_stamp(mappings)
    assert prompt_server.on_prompt_handlers == [another_pack_handler, theirs, ours]


# --- the node side ---------------------------------------------------------------------------------

def test_no_stamp_wants_everything_and_drops_nothing(common, mappings):
    cls = mappings["BC_ImageResize"]
    assert common.heavy_wanted(cls, graph(common, cls, stamp=False), NODE) is None
    assert common.heavy_wanted(cls, None, None) is None
    outputs = (torch.rand(3, 4, 5, 3), 5, 4, torch.rand(3, 4, 5))
    out = common.drop_unlinked_heavy(cls, outputs, None, None)
    assert all(a is b for a, b in zip(out, outputs))


def test_the_stamp_says_what_is_wanted_and_a_missed_link_is_kept(common, mappings, caplog):
    cls = mappings["BC_ImageResize"]
    assert common.heavy_wanted(cls, graph(common, cls, ["mask"]), NODE) == {"mask"}
    caplog.set_level(logging.WARNING)
    assert common.heavy_wanted(cls, graph(common, cls, links=["IMAGE"]), NODE) == {"IMAGE"}
    assert "the prompt links IMAGE, which its link stamp does not list" in caplog.text


def test_an_unlinked_output_is_the_normal_case_and_says_nothing_at_info(common, mappings, caplog):
    """ComfyUI's console shows INFO: a line per heavy node per run for an output nobody connected would be noise.
    The line is there at DEBUG."""
    cls = mappings["BC_ImageResize"]
    caplog.set_level(logging.INFO)
    assert common.heavy_wanted(cls, graph(common, cls, ["IMAGE"]), NODE) == {"IMAGE"}
    assert caplog.text == ""
    caplog.set_level(logging.DEBUG)
    common.heavy_wanted(cls, graph(common, cls, ["IMAGE"]), NODE)
    assert "mask not linked, returned empty" in caplog.text


def test_a_dropped_output_is_a_new_empty_tensor_of_its_kind(common, mappings):
    cls = mappings["BC_BiRefNetRemoveBackground"]
    full = (torch.rand(3, 4, 5, 4), torch.rand(3, 4, 5).half(), torch.rand(3, 4, 5, 3))
    out = common.drop_unwanted(cls, full, {"MASK"})
    check_outputs(cls, out, full, {"IMAGE", "MASK_IMAGE"})
    assert out[1] is full[1]


# --- each node ---------------------------------------------------------------------------------------

RESIZES = [
    dict(width=24, height=20, upscale_method="bilinear", keep_proportion="stretch", pad_color="0, 0, 0", crop_position="center",
         divisible_by=2),
    dict(width=40, height=40, upscale_method="lanczos", keep_proportion="pad", pad_color="0, 0, 0", crop_position="top",
         divisible_by=8),
    dict(width=32, height=24, upscale_method="area", keep_proportion="pillarbox_blur", pad_color="0, 0, 0",
         crop_position="center", divisible_by=0),
    dict(width=32, height=24, upscale_method="bilinear", keep_proportion="stretch", pad_color="0, 0, 0",
         crop_position="center", divisible_by=0),  # the input's size: passed through
]


@pytest.mark.parametrize("widgets", RESIZES)
@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("linked", [(), ("IMAGE",), ("mask",)])
def test_image_resize_computes_only_linked_outputs(bcnodes, common, monkeypatch, widgets, with_mask, linked):
    cls, rs = bcnodes["image_scale"].ImageResize, bcnodes["libs.resize"]
    image = torch.rand(3, 24, 32, 3)
    mask = torch.rand(3, 12, 16) if with_mask else None  # another size: scaled to the image first
    full = cls().resize(image, mask=mask, **widgets)
    image_frames = spy(monkeypatch, rs, "_resample_image")
    mask_frames = spy(monkeypatch, rs, "_resample_mask")
    out = cls().resize(image, mask=mask, **widgets, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    if "IMAGE" not in linked:
        assert image_frames == []
    if "mask" not in linked:
        assert mask_frames == []


@pytest.mark.parametrize("with_mask", [False, True])
@pytest.mark.parametrize("linked", [(), ("image",), ("mask",)])
def test_image_scale_by_aspect_ratio_computes_only_linked_outputs(bcnodes, common, monkeypatch, with_mask, linked):
    module = bcnodes["image_scale"]
    cls = module.ImageScaleByAspectRatio
    widgets = dict(aspect_ratio="16:9", proportional_width=1, proportional_height=1, fit="letterbox", method="lanczos",
                   round_to_multiple="8", scale_to_side="longest", scale_to_length=40, background_color="#000000")
    image, mask = torch.rand(2, 30, 20, 3), (torch.rand(2, 30, 20) if with_mask else None)
    full = cls().scale(**widgets, image=image, mask=mask)
    fits = spy(monkeypatch, bcnodes["libs.image"], "fit_image")  # the node imports it when it runs
    out = cls().scale(**widgets, image=image, mask=mask, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    # one fit per channel of each frame of each linked output (3 per image frame, 1 per mask frame)
    assert len(fits) == 2 * (3 * ("image" in linked) + ("mask" in linked and with_mask))


@pytest.fixture
def matted(bcnodes, monkeypatch):
    """BiRefNet's matte replaced by a stand-in: the red channel."""
    matting = bcnodes["pipelines.matting"]
    monkeypatch.setattr(matting, "matte", lambda model, rgb: rgb[..., 0].float().cpu())
    return matting


@pytest.mark.parametrize("background", ["Alpha", "Color"])
@pytest.mark.parametrize("linked", [(), ("IMAGE",), ("MASK",), ("MASK_IMAGE",)])
def test_birefnet_builds_only_linked_outputs(bcnodes, common, matted, monkeypatch, background, linked):
    cls = bcnodes["birefnet"].BiRefNetRemoveBackground
    image = torch.rand(3, 16, 12, 3)
    widgets = dict(mask_blur=2, refine_foreground=True, background=background, background_color="#336699")
    full = cls().remove_background(image, "BiRefNet-general", **widgets)
    refined = spy(monkeypatch, bcnodes["libs.mask"], "refine_foreground")
    out = cls().remove_background(image, "BiRefNet-general", **widgets, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    # the composite's edge refinement, one frame at a time, runs on no frame when IMAGE is not linked
    assert [len(args[0]) for args in refined] == ([1, 1, 1] if "IMAGE" in linked else [])


@pytest.mark.parametrize("linked", [(), ("image",), ("reference",)])
def test_seedvr2_resize_runs_only_linked_resizes(bcnodes, common, monkeypatch, linked):
    cls, flow = bcnodes["seedvr2"].SeedVR2Resize, bcnodes["pipelines.seedvr2.resize"]
    image = torch.rand(6, 18, 26, 3)
    widgets = dict(upscale_factor=1.5, downscale_factor=1.0, max_resolution=0, emulate_bf16=False)
    full = cls().resize(image, **widgets)
    resized = spy(monkeypatch, flow, "side_resize")
    out = cls().resize(image, **widgets, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    # the six frames resized for the linked output only; an unlinked one's resize runs on no frame
    assert sum(len(args[0]) for args in resized) == 6 * len(linked)
    assert sum(1 for args in resized if len(args[0]) == 0) == 2 - len(linked)


@pytest.mark.parametrize("linked", [(), ("image",), ("skin_mask",)])
def test_skin_texture_applies_the_texture_only_when_linked(bcnodes, common, monkeypatch, linked):
    cls, flow = bcnodes["skin_texture"].SkinTexture, bcnodes["pipelines.skin_texture"]
    image = torch.rand(2, 24, 16, 3)
    mask = torch.zeros(2, 24, 16)
    mask[:, 4:20, 4:12] = 1.0
    widgets = dict(sam3_model="unused", texture=0.5, detail=0.6, pore_scale=1.0, feather=2, seed=1, threshold=0.5, mask=mask)
    full = cls().run(image, **widgets)
    textured = spy(monkeypatch, flow, "apply_texture")
    out = cls().run(image, **widgets, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    assert len(textured) == 2 * ("image" in linked)  # one frame at a time


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("linked", [(), ("image",), ("removed_grid",)])
def test_vae_degrid_builds_the_removed_grid_only_when_linked(bcnodes, common, monkeypatch, enabled, linked):
    cls, lib = bcnodes["vae_degrid"].VAEDeGrid, bcnodes["libs.degrid"]
    y, x = torch.arange(32)[:, None], torch.arange(40)[None, :]
    image = (0.5 + 0.01 * (1 - 2 * ((x + y) % 2)).float())[None, :, :, None].repeat(2, 1, 1, 3)  # a checkerboard
    widgets = dict(enabled=enabled, mode="manual", limit=0.02, skip_when_clean=True)
    full = cls().run(image, **widgets)
    calls = spy(monkeypatch, lib, "degrid")
    out = cls().run(image, **widgets, **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    assert [args[4] for args in calls] == ([("removed_grid" in linked)] if enabled else [])


DETAILER_WIDGETS = dict(model=None, vae=None, positive=[], negative=[], seed=0, steps=1, cfg=1.0, sampler_name="euler",
                        scheduler="simple", denoise=0.5)


@pytest.mark.parametrize("linked", [(), ("image",), ("mask",)])
def test_detailer_samples_only_when_the_image_is_linked(bcnodes, common, monkeypatch, linked):
    cls, core = bcnodes["detailer"].Detailer, bcnodes["pipelines.detailer.core"]

    def detail(frame, located, model, sampler, s):  # a stand-in pass: paints the region
        crop, region = located
        frame[crop.y0:crop.y1, crop.x0:crop.x1][region] = 0.5

    monkeypatch.setattr(core, "detail", detail)
    monkeypatch.setattr(core, "differential", lambda model: model)
    image = torch.rand(2, 32, 32, 3)
    mask = torch.zeros(1, 32, 32)
    mask[0, 10:18, 10:18] = 1.0
    full = cls().detail(image, mask, **DETAILER_WIDGETS, region_size=256, region_crop_size=512, max_region_size=384)
    sampled = spy(monkeypatch, core, "detail")
    out = cls().detail(image, mask, **DETAILER_WIDGETS, region_size=256, region_crop_size=512, max_region_size=384,
                        **hidden(common, cls, linked))
    check_outputs(cls, out, full, set(cls.HEAVY_OUTPUTS) - set(linked))
    assert len(sampled) == 2 * ("image" in linked)  # one region on each of the two frames


@pytest.mark.parametrize("linked", [(), ("image",), ("mask",)])
def test_face_detailer_drops_the_unlinked_output_at_return(bcnodes, common, monkeypatch, linked):
    cls, flow = bcnodes["detailer"].FaceDetailer, bcnodes["pipelines.detailer.face"]
    runs = []
    monkeypatch.setattr(flow, "run", lambda *args, **kw: runs.append(args) or (torch.rand(1, 8, 8, 3), torch.ones(1, 8, 8)))
    widgets = dict(DETAILER_WIDGETS, face_size=256, face_crop_size=512, max_face_height=384, eye_size=128, eye_crop_size=256,
                   eye_denoise=0.35, sam3_model="unused", threshold=0.5, face=True, eyes=True)
    full = cls().detail(torch.rand(1, 8, 8, 3), **widgets)
    runs.clear()
    out = cls().detail(torch.rand(1, 8, 8, 3), **widgets, **hidden(common, cls, linked))
    assert len(runs) == 1
    assert all(emptied(a, b) for name, a, b in zip(cls.RETURN_NAMES, out, full) if name not in linked)
    assert all(a.shape == b.shape for name, a, b in zip(cls.RETURN_NAMES, out, full) if name in linked)


class DecodeVAE:
    """Dual Sampler's VAE: counts its decodes."""

    output_channels = 3

    def __init__(self):
        self.decodes = 0

    def decode(self, samples):
        self.decodes += 1
        return torch.full((samples.shape[0], samples.shape[-2] * 8, samples.shape[-1] * 8, 3), 0.5)

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def vae_output_dtype(self):
        return torch.float32


@pytest.mark.parametrize("linked", [(), ("first_image",), ("second_image",), ("first_image", "second_image")])
def test_dual_sampler_decodes_only_the_linked_images(bcnodes, common, monkeypatch, linked):
    cls = bcnodes["dual_sampler"].DualSampler
    sampling = bcnodes["libs.sampling"]
    monkeypatch.setattr(sampling, "ksampler", lambda model, seed, *a: {**a[-2], "samples": a[-2]["samples"] + 1})
    widgets = dict(model="m1", model_2="m2", positive=[], negative=[], latent_image={"samples": torch.zeros(1, 16, 4, 6)},
                   seed=0, steps_1=1, cfg_1=1.0, sampler_1="euler", scheduler_1="simple", steps_2=1, cfg_2=1.0,
                   sampler_2="euler", scheduler_2="simple", denoise_2=0.0, upscale_method="bislerp", scale_by=2.0,
                   blend_factor=0.0, pixel_upscale_method="lanczos", second_seed="fixed", dype="disable")
    full = cls().sample(vae=DecodeVAE(), **widgets)
    vae = DecodeVAE()
    out = cls().sample(vae=vae, **widgets, **hidden(common, cls, linked))
    for name, a, b in zip(cls.RETURN_NAMES[:2], out, full):
        assert emptied(a, b) if name not in linked else same(a, b), name
    assert torch.equal(out[2]["samples"], full[2]["samples"])  # the latent (no heavy output) as the full run's
    assert vae.decodes == len(linked)


@pytest.mark.parametrize("linked", [(), ("stage1_image",), ("final_image",), ("stage1_image", "final_image")])
def test_krea_stage_samplers_decode_only_the_linked_images(bcnodes, common, monkeypatch, linked, model_patcher):
    """carry_leftover: stage 1's x0 run and each decode only for a linked image; the latent as the full run's. The model
    is core's ModelPatcher with Krea 2's latent format (Wan 2.1's, 8 px per cell)."""
    import comfy.latent_formats

    flow = bcnodes["pipelines.krea2_stages"]
    model = model_patcher(latent_format=comfy.latent_formats.Wan21())
    monkeypatch.setattr(flow, "schedule", lambda stage, shape: torch.linspace(1, 0, stage.steps + 1))
    runs = []
    # a sampler run adds 1, the x0 run (euler) 10: stage 2 continues stage 1's latent, not the x0
    monkeypatch.setattr(flow, "run", lambda stage, seed, pos, neg, latent, sigmas, off: runs.append(stage.sampler) or
                        {**latent, "samples": latent["samples"] + (10 if stage.sampler == "euler" else 1)})
    cls = bcnodes["krea2_stages"].KreaTwoStageSampler
    args = (model, model, [], [], {"samples": torch.zeros(1, 16, 4, 6)}, 0, 25.0, 8, 4.0, "dpmpp_2m", "simple", 8, 1.0,
            "dpmpp_2m", "simple", 0, 0, "bislerp")
    full = cls().sample(*args, vae=DecodeVAE())
    assert runs == ["dpmpp_2m", "euler", "dpmpp_2m"]  # stage 1, its x0 run, stage 2
    runs.clear()
    vae = DecodeVAE()
    # a new latent object: the same latent would reuse the full run's stage 1 and its x0 (the node's reuse)
    args = (*args[:4], {"samples": torch.zeros(1, 16, 4, 6)}, *args[5:])
    out = cls().sample(*args, vae=vae, **hidden(common, cls, linked))
    for name, a, b in zip(cls.RETURN_NAMES[1:], out[1:], full[1:]):
        assert emptied(a, b) if name not in linked else same(a, b), name
    assert torch.equal(out[0]["samples"], full[0]["samples"])  # the latent (no heavy output) as the full run's
    assert vae.decodes == len(linked)
    assert runs == ["dpmpp_2m"] + ["euler"] * ("stage1_image" in linked) + ["dpmpp_2m"]


@pytest.mark.parametrize("linked", [(), ("pose_images",)])
@pytest.mark.parametrize("pose_model", ["ViTPose-H", "Sapiens2 0.4b bf16"])
def test_pose_detection_draws_the_pose_images_only_when_linked(bcnodes, common, monkeypatch, linked, pose_model):
    from _pose_fakes import FakeDetector, FakePose, frames
    from _pose_fakes import same as same_pose
    from _sapiens2_fakes import FakeSapiens2

    cls, flow, loader = bcnodes["pose"].PoseDetection, bcnodes["pipelines.pose"], bcnodes["models.pose.loader"]
    monkeypatch.setattr(flow, "_to_device", lambda *models: None)
    monkeypatch.setattr(loader, "load_pose_models",
                        lambda detector=True: (FakeDetector() if detector else None, FakePose()))
    monkeypatch.setattr(loader, "load_pose_estimator", lambda name: FakeSapiens2())
    full = cls().detect(frames(), -1, -1, True, 0.5, pose_model=pose_model)
    drawn = spy(monkeypatch, flow, "draw")
    out = cls().detect(frames(), -1, -1, True, 0.5, pose_model=pose_model, **hidden(common, cls, linked))
    # pose_data holds AAPoseMeta objects and arrays: compared field by field
    assert emptied(out[0], full[0]) if not linked else same(out[0], full[0])
    assert same_pose(out[1:], full[1:])
    assert len(drawn) == len(linked)


@pytest.mark.parametrize("cfg", [1.0, 4.5])
@pytest.mark.parametrize("linked", [(), ("image",), ("positive",), ("negative",), ("image", "positive", "negative")])
def test_krea2_sampler_decodes_and_encodes_only_what_is_linked(sampler, common, linked, cfg):
    # pose and style on, the control to the end (control_end 1: no second stage needs it): the detailer's positive
    # (style only) is an encode of its own, run only when positive is linked, or negative below cfg 2 (the positive
    # zeroed out); image is not decoded when not linked
    from test_node_krea2_sampler import POSITIVE, images, run

    control_image, style_image = images()
    cls = sampler.Krea2Sampler
    full = run(sampler, "pose", True, cfg, control_image=control_image, style_image=style_image, control_end=1.0)[1]
    for seen in sampler.calls.values():
        seen.clear()
    out = run(sampler, "pose", True, cfg, control_image=control_image, style_image=style_image, control_end=1.0,
              **hidden(common, cls, linked))[1]
    calls = sampler.calls
    assert emptied(out[0], full[0]) if "image" not in linked else same(out[0], full[0])
    assert len(calls["decode"]) == len(calls["degrid"]) == ("image" in linked)
    assert torch.equal(out[1]["samples"], full[1]["samples"]) and sampler.state[out[2]].patches == sampler.state[full[2]].patches
    encoded = [c for c in calls["encode"] if c[1] == POSITIVE]
    assert len(encoded) == 1 + ("positive" in linked or (cfg < 2 and "negative" in linked))
    for index, name in ((3, "positive"), (4, "negative")):
        if name in linked:
            assert torch.equal(out[index][0][0], full[index][0][0]), name
            assert out[index][0][1]["images"] == full[index][0][1]["images"], name
        else:
            assert out[index] == [], name
