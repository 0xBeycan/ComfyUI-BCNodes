"""models/krea2/identity_edit.py, Krea 2 Edit Model Patch's references on core's Krea 2 forward, against the original
(tests/_krea2edit_original.py, lbouaraba/comfyui-krea2edit v2.0.0) on small random tensors, on core's padding, with
core's forward replaced by a recording executor (core's own forward against the original's forward is checked in
tests/unit/nodes/test_node_krea2_identity_edit_runtime.py):

  - fit_latent: the original's _fit_src (centre crop to the target's aspect, bilinear), with the crop's box inside
    the box the source already shows;
  - reference_ids: the original's positions (_imgids or _imgids_offset, then _place_refs) for one and two references,
    every placement, from 0 and stride 1 at the centre (half-token offsets included);
  - Bias: the original's _ref_attn_bias on [text | refs | target], its rows and columns put in core's order
    [text | target | refs], with and without a mask on the last reference; a mask over a cropped reference is cropped
    with it (the original stretched the whole mask over the crop);
  - Edit: the references handed to core with the method "index", each fitted to the target's padded size unless
    native, its first latent repeated for a batch of another size (said once when it holds several), a reference with
    one latent per latent of the batch paired with them in every chunk core batches (cond, uncond), a 5-D one as
    frames, padded by replicate; a boost mask that selects no token of its reference an error; their
    positions written by its post_input patch (the target's kept), after the caller's own post_input patches; the
    Bias only with a boost; the caller's options unchanged; an error for reference latents in the conditioning and
    for Krea 2 Ostris Edit's kv_cache wrapper;
  - call_sizes: the sizes Edit hands core;
  - Prepare: core's memory estimate (restated) with each reference's latent once per latent of the estimate's batch
    (5-D included), beside the conditioning's own reference latents, growing with one and two references; the model's
    own memory_required back after the run (also after an error), another override chained and put back; a warning
    at each run whose latent side the patch does not divide.
"""

import logging
import math
import types

import pytest
import torch

ALIGNED, BESIDE, BAG = "aligned (trained)", "beside (right of target)", "bag of features"


@pytest.fixture
def orig(krea2edit_original):
    return krea2edit_original


@pytest.fixture
def ie(bcnodes, krea2edit_original):
    return bcnodes["models.krea2.identity_edit"]


@pytest.mark.parametrize("src_hw, hw", [((12, 16), (10, 10)), ((7, 13), (12, 8)), ((20, 9), (8, 14)),
                                        ((9, 9), (12, 16))])
def test_fit_latent_is_the_originals(ie, orig, src_hw, hw):
    src = torch.randn(2, 16, *src_hw, generator=torch.Generator().manual_seed(0))
    got, box = ie.fit_latent(src, ie.FULL, *hw)
    assert got.dtype == torch.float32 and torch.equal(got, orig._fit_src(src, *hw))
    y0, x0, ch, cw = ie.centre_crop(*src_hw, *hw)
    assert box == pytest.approx((y0 / src_hw[0], x0 / src_hw[1], ch / src_hw[0], cw / src_hw[1]))
    inner = ie.fit_latent(src, (0.25, 0.0, 0.5, 1.0), *hw)[1]
    assert inner == pytest.approx((0.25 + 0.5 * box[0], box[1], 0.5 * box[2], box[3]))


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("positions", [[ALIGNED], [BESIDE], [BAG], [ALIGNED, BESIDE], [BESIDE, BESIDE],
                                       [BAG, ALIGNED], [BESIDE, BAG]])
def test_reference_ids_are_the_originals(ie, orig, native, positions):
    grid_h, grid_w = 6, 8
    grids = [(5, 7)] if len(positions) == 1 else [(6, 8), (3, 6)]
    got = ie.reference_ids(grids, grid_h, grid_w, native, positions)
    if native:
        want = [orig._imgids_offset(1, i, gh, gw, grid_h, grid_w, "cpu") for i, (gh, gw) in enumerate(grids, 1)]
    else:
        want = [orig._imgids(1, i, gh, gw, "cpu") for i, (gh, gw) in enumerate(grids, 1)]
    want = orig._place_refs(want, positions, grid_h, grid_w)
    assert len(got) == len(want) and all(torch.equal(g, w[0]) for g, w in zip(got, want))
    if native and positions == [ALIGNED]:
        assert float(got[0][0, 1]) == 0.5 and float(got[0][0, 2]) == 0.5  # the odd gap: half a token each side


def test_an_unknown_position_is_an_error(ie):
    with pytest.raises(ValueError, match="unknown reference position 'left'"):
        ie.reference_ids([(2, 2)], 2, 2, False, ["left"])


@pytest.mark.parametrize("boosts", [[2.5], [1.0, 3.0], [0.5, 1.0], [0.0, 4.0]])
@pytest.mark.parametrize("masked", [False, True])
def test_the_bias_is_the_originals_in_cores_order(ie, orig, boosts, masked):
    text, target = 5, 24
    grids = [(4, 6), (3, 5)][:len(boosts)]
    lengths = [h * w for h, w in grids]
    mask = (torch.rand(1, 40, 52, generator=torch.Generator().manual_seed(1)) > 0.5).float() if masked else None
    want = orig._ref_attn_bias(boosts, mask, text, lengths, target, grids, "cpu", torch.float32)
    columns = [ie.boosted_columns(g, ie.FULL, mask if i == len(grids) - 1 else None) for i, g in enumerate(grids)]
    got = ie.Bias(boosts, columns, target, lengths).build(text + target + sum(lengths), "cpu", torch.float32)
    refs = range(text + target, text + target + sum(lengths))
    order = [*range(text), *refs, *range(text, text + target)]  # the original's [text | refs | target] in core's order
    assert torch.equal(got[..., order, :][..., order], want)


def test_a_mask_is_cropped_with_its_reference(ie):
    mask = torch.zeros(1, 40, 40)
    mask[:, :20] = 1.0  # the top half
    top = (0.0, 0.0, 0.5, 1.0)  # a reference showing the top half of its source
    assert torch.equal(ie.boosted_columns((4, 8), top, mask), torch.arange(32))
    assert torch.equal(ie.boosted_columns((4, 8), ie.FULL, mask), torch.arange(16))


def test_the_bias_patch_builds_once_and_adds_to_a_mask(ie):
    bias = ie.Bias([2.0], [torch.arange(2)], 3, [4])
    q = torch.zeros(1, 2, 9, 4, dtype=torch.bfloat16)
    first = bias(q, q, q, attn_mask=None)["attn_mask"]
    assert first.shape == (1, 1, 9, 9) and first.dtype == torch.bfloat16
    assert torch.equal(first[0, 0, 2:5, 5:7], torch.full((3, 2), math.log(2.0)).bfloat16())
    assert int((first != 0).sum()) == 6
    other = torch.ones(1, 1, 9, 9, dtype=torch.bfloat16)
    assert torch.equal(bias(q, q, q, attn_mask=other)["attn_mask"], other + first)


class Executor:
    """core's forward as Edit calls it: SingleStreamDiT (patch 2) as class_obj; records each call."""

    def __init__(self):
        self.class_obj = types.SimpleNamespace(patch=2)
        self.calls = []

    def __call__(self, x, timesteps, context, attention_mask, ref_latents, transformer_options, **kwargs):
        self.calls.append(dict(x=x, ref_latents=ref_latents, options=transformer_options, kwargs=kwargs))
        return x


def settings(ie, refs, native=False, position=ALIGNED, position_a=ALIGNED, boost=1.0, boost_a=1.0, mask=None):
    return ie.Settings(lambda h, w: refs, lambda h, w: [tuple(r.latent.shape[-2:]) for r in refs], native, position,
                       position_a, boost, boost_a, mask)


def post_input(ie, call, target):
    """The call's post_input patches run on core's ids: the target's grid, then each reference's from 0."""
    img_ids = torch.cat([torch.full((2, target, 3), -1.0)]
                        + [torch.zeros(2, r.shape[-2] * r.shape[-1] // 4, 3) for r in call["ref_latents"]], dim=1)
    args = {"img_ids": img_ids}
    for p in call["options"]["patches"]["post_input"]:
        args = p(args)
    return args["img_ids"]


def test_latent_references_are_fitted_and_placed_as_the_original(ie, orig):
    g = torch.Generator().manual_seed(2)
    scene, person = torch.randn(1, 16, 12, 16, generator=g), torch.randn(1, 16, 1, 7, 9, generator=g)
    x = torch.randn(2, 16, 9, 13, generator=g)  # odd: the target pads to 10 x 14 (5 x 7 tokens)
    run = Executor()
    keep = lambda args: args  # a post_input patch of the caller's
    options = {"patches": {"post_input": [keep]}, "other": 1}
    edit = ie.Edit(settings(ie, [ie.Reference(scene), ie.Reference(person)], position=BESIDE))
    out = edit(run, x, torch.ones(2), torch.zeros(2, 3, 8), None, None, options, ref_latents_method="index_timestep_zero",
               other_kwarg=7)
    assert out is x and len(run.calls) == 1
    call = run.calls[0]
    assert call["kwargs"] == {"ref_latents_method": "index", "other_kwarg": 7}
    want = [orig._fit_src(scene.expand(2, -1, -1, -1), 10, 14), orig._fit_src(person[:, :, 0].expand(2, -1, -1, -1), 10, 14)]
    assert all(torch.equal(r, w) for r, w in zip(call["ref_latents"], want))
    assert options == {"patches": {"post_input": [keep]}, "other": 1}  # the caller's options unchanged
    assert call["options"]["other"] == 1 and call["options"]["patches"]["post_input"][0] is keep
    assert "attn1_patch" not in call["options"]["patches"]
    ids = post_input(ie, call, 35)
    refs = orig._place_refs([orig._imgids(2, 1, 5, 7, "cpu"), orig._imgids(2, 2, 5, 7, "cpu")], [ALIGNED, BESIDE], 5, 7)
    assert torch.equal(ids, torch.cat([torch.full((2, 35, 3), -1.0)] + refs, dim=1))


def test_native_references_keep_their_size_and_pad_by_replicate(ie, orig):
    g = torch.Generator().manual_seed(3)
    ref = torch.randn(1, 16, 7, 9, generator=g)  # a fit reference smaller than the target, odd sides
    x = torch.randn(1, 16, 1, 12, 16, generator=g)  # 5-D, one frame
    run = Executor()
    ie.Edit(settings(ie, [ie.Reference(ref)], native=True, boost=2.0))(run, x, torch.ones(1), torch.zeros(1, 3, 8))
    call = run.calls[0]
    want = torch.nn.functional.pad(ref, (0, 1, 0, 1), mode="replicate")
    assert len(call["ref_latents"]) == 1 and torch.equal(call["ref_latents"][0], want)
    ids = post_input(ie, call, 48)
    assert torch.equal(ids[:, 48:], orig._imgids_offset(2, 1, 4, 5, 6, 8, "cpu"))
    bias = call["options"]["patches"]["attn1_patch"]
    assert len(bias) == 1 and isinstance(bias[0], ie.Bias) and bias[0].boosts == [2.0] and bias[0].lengths == [20]


def test_reference_frames_pair_with_the_latents_whatever_cores_batching(ie, caplog):
    """Core runs cond and uncond in one call when memory allows (cond_or_uncond names the chunks, each the whole
    latent batch): a reference with one latent per latent of the batch gives latent i its own in every chunk; one with
    another count gives every latent its first, with a console line once."""
    ref = torch.stack([torch.full((16, 4, 4), 1.0), torch.full((16, 4, 4), 2.0)])
    edit = ie.Edit(settings(ie, [ie.Reference(ref)]))

    def rows(batch, cond_or_uncond):
        run = Executor()
        edit(run, torch.zeros(batch, 16, 4, 4), torch.ones(batch), torch.zeros(batch, 3, 8), None, None,
             {"cond_or_uncond": cond_or_uncond})
        return [float(r[0, 0, 0]) for r in run.calls[0]["ref_latents"][0]]

    assert rows(4, [0, 1]) == [1.0, 2.0, 1.0, 2.0]  # two latents, cond and uncond in one call
    assert rows(2, [0]) == [1.0, 2.0]  # the same two latents, a chunk per call
    assert caplog.records == []
    with caplog.at_level(logging.INFO):
        assert rows(2, [0, 1]) == [1.0, 1.0]  # one latent: cond and uncond get the same reference latent
        assert rows(1, [0]) == [1.0]
    assert caplog.messages == ["[BCNodes] Krea 2 Edit Model Patch: a reference holds 2 latents and the batch 1: every "
                               "latent gets the reference's first. Give the reference one latent, or one per latent."]


def test_the_reference_count_warning_comes_once_per_sampler_run(ie, caplog):
    """The Edit lives in the patched model ComfyUI caches: a run queued again (only the seed changed) reuses it, and
    Prepare, at the start of each run, lets it warn again."""
    edit = ie.Edit(settings(ie, [ie.Reference(torch.zeros(2, 16, 4, 4))]))
    run = ie.Prepare(edit)
    model = types.SimpleNamespace(model=Real())

    def sample(model, noise_shape, conds, **kwargs):
        for _ in range(2):  # two steps of one run
            edit(Executor(), torch.zeros(1, 16, 4, 4), torch.ones(1), torch.zeros(1, 3, 8), None, None, {})

    with caplog.at_level(logging.WARNING):
        run(sample, model, (1, 16, 4, 4), {})
        run(sample, model, (1, 16, 4, 4), {})
    assert [m.startswith("[BCNodes] Krea 2 Edit Model Patch: a reference holds 2 latents") for m in caplog.messages] == [
        True, True]


def test_a_boost_mask_that_selects_no_token_is_an_error(ie):
    """ref_boost_mask over a part of the source the reference does not show (here its left eighth, the reference
    the middle half): the boost would change nothing."""
    mask = torch.zeros(1, 40, 80)
    mask[:, :, :10] = 1.0
    ref = ie.Reference(torch.zeros(1, 16, 4, 4), (0.0, 0.25, 1.0, 0.5))
    with pytest.raises(ValueError, match=r"^Krea 2 Edit Model Patch: ref_boost_mask selects no token of the last "
                                         r"reference: its region is empty, covers no token by more than half, or is "
                                         r"outside the part of the source the reference shows \(top 0\.00, left 0\.25, "
                                         r"height 1\.00, width 0\.50 of the source\), so ref_boost 2 would change "
                                         r"nothing\. Move or grow the mask, or change fit_mode\.$"):
        ie.Edit(settings(ie, [ref], boost=2.0, mask=mask))(Executor(), torch.zeros(1, 16, 4, 4), torch.ones(1),
                                                           torch.zeros(1, 3, 8))
    mask[:, :, 20:40] = 1.0  # the left half of what it shows: boosted there
    run = Executor()
    ie.Edit(settings(ie, [ref], boost=2.0, mask=mask))(run, torch.zeros(1, 16, 4, 4), torch.ones(1), torch.zeros(1, 3, 8))
    assert run.calls[0]["options"]["patches"]["attn1_patch"][0].columns[0].numel() > 0


def test_reference_latents_in_the_conditioning_are_an_error(ie):
    edit = ie.Edit(settings(ie, [ie.Reference(torch.zeros(1, 16, 4, 4))]))
    with pytest.raises(ValueError, match="the conditioning carries reference latents"):
        edit(Executor(), torch.zeros(1, 16, 4, 4), torch.ones(1), torch.zeros(1, 3, 8), None, [torch.zeros(1, 16, 4, 4)])


def test_the_ostris_kv_cache_on_the_same_model_is_an_error(ie, bcnodes):
    key = bcnodes["models.krea2.edit"].WRAPPER_KEY
    options = {"wrappers": {"diffusion_model": {key: [object()]}}}
    edit = ie.Edit(settings(ie, [ie.Reference(torch.zeros(1, 16, 4, 4))]))
    with pytest.raises(ValueError, match="Krea 2 Ostris Edit Model Patch's kv_cache"):
        edit(Executor(), torch.zeros(1, 16, 4, 4), torch.ones(1), torch.zeros(1, 3, 8), None, None, options)


@pytest.mark.parametrize("native, sources, x_shape", [
    (False, [(12, 16), (6, 9)], (1, 16, 12, 16)),
    (False, [(7, 9)], (2, 16, 11, 15)),           # the target padded to 12 x 16
    (True, [(7, 9), (12, 16)], (1, 16, 1, 12, 16)),
    (True, [(5, 5)], (1, 16, 9, 13)),
])
def test_call_sizes_are_the_sizes_edit_hands_core(ie, native, sources, x_shape):
    refs = [ie.Reference(torch.randn(1, 16, *hw)) for hw in sources]
    run = Executor()
    ie.Edit(settings(ie, refs, native=native))(run, torch.randn(*x_shape), torch.ones(1), torch.zeros(1, 3, 8))
    handed = [tuple(r.shape[-2:]) for r in run.calls[0]["ref_latents"]]
    assert ie.call_sizes(sources, native, *x_shape[-2:], 2) == handed


class Real:
    """comfy.model_base.Krea2 as Prepare reads it: the patch size, and memory_required as core's area sum (the noisy
    latent and the "ref_latents" shapes, each shape[0] x its sizes after the channels)."""

    def __init__(self):
        self.diffusion_model = types.SimpleNamespace(patch=2)
        self.seen = []

    def memory_required(self, input_shape, cond_shapes={}):
        self.seen.append(cond_shapes)
        return sum(s[0] * math.prod(s[2:]) for s in [input_shape, *cond_shapes.get("ref_latents", [])])


def estimate(model, noise_shape, conds, **kwargs):
    """core's _prepare_sampling as far as the estimate: the batch twice with the conds' shapes, once without."""
    real = model.model
    return (real.memory_required([noise_shape[0] * 2, *noise_shape[1:]], cond_shapes=conds),
            real.memory_required([noise_shape[0], *noise_shape[1:]]), kwargs)


def prepare(ie, refs, native=False):
    return ie.Prepare(ie.Edit(settings(ie, [ie.Reference(torch.zeros(1, 16, *hw)) for hw in refs], native=native)))


def test_prepare_counts_the_references_in_the_estimate(ie):
    model = types.SimpleNamespace(model=Real())
    conds = {"ref_latents": [[1, 16, 10]]}  # the conditioning's own (core's shape for a ReferenceLatent)
    run = prepare(ie, [(12, 16), (6, 9)])
    full, minimum, kwargs = run(estimate, model, (1, 16, 12, 16), conds, force_offload=False)
    assert kwargs == {"force_offload": False} and conds == {"ref_latents": [[1, 16, 10]]}
    assert model.model.seen[0]["ref_latents"] == [[1, 16, 10], [2, 16, 12, 16], [2, 16, 12, 16]]
    assert (full, minimum) == (2 * 192 + 10 + 2 * 2 * 192, 192 + 2 * 192)
    native = prepare(ie, [(7, 9)], native=True)(estimate, model, (1, 16, 1, 12, 16), {})
    assert model.model.seen[-1]["ref_latents"] == [[1, 16, 8, 10]]  # 5-D: once per latent and frame
    assert native[:2] == (2 * 192 + 2 * 80, 192 + 80)


def test_the_estimate_grows_with_one_and_two_references(ie):
    model = types.SimpleNamespace(model=Real())
    plain = estimate(model, (1, 16, 12, 16), {})[:2]
    one = prepare(ie, [(12, 16)])(estimate, model, (1, 16, 12, 16), {})[:2]
    two = prepare(ie, [(12, 16), (12, 16)])(estimate, model, (1, 16, 12, 16), {})[:2]
    assert plain[0] < one[0] < two[0] and plain[1] < one[1] < two[1]


def test_prepare_puts_the_models_own_estimate_back(ie):
    real = Real()
    model = types.SimpleNamespace(model=real)
    prepare(ie, [(12, 16)])(estimate, model, (1, 16, 12, 16), {})
    assert "memory_required" not in real.__dict__ and real.memory_required([1, 16, 2, 2]) == 4

    def fails(model, *args, **kwargs):
        model.model.memory_required([1, 16, 2, 2])
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError, match="load failed"):
        prepare(ie, [(12, 16)])(fails, model, (1, 16, 12, 16), {})
    assert "memory_required" not in real.__dict__
    other = lambda input_shape, cond_shapes={}: len(cond_shapes.get("ref_latents", []))
    real.memory_required = other  # another pack's override, in place before the run
    assert prepare(ie, [(12, 16), (6, 9)])(estimate, model, (1, 16, 12, 16), {})[:2] == (2, 2)
    assert real.memory_required is other


def test_prepare_warns_at_each_run_whose_latent_side_core_pads(ie, caplog):
    model = types.SimpleNamespace(model=Real())
    with caplog.at_level(logging.WARNING):
        prepare(ie, [(12, 16)])(estimate, model, (1, 16, 12, 16), {})
        assert not caplog.records
        run = prepare(ie, [(12, 16)])
        run(estimate, model, (1, 16, 11, 16), {})
        run(estimate, model, (1, 16, 1, 12, 15), {})
    assert [r.message for r in caplog.records] == [
        "[BCNodes] Krea 2 Edit Model Patch: the output is 128x88 px, a side not a multiple of 16 px: core pads that "
        "side of the latent by wrapping around where the original node repeats the edge, so the output differs from "
        "the original's. Round the size to a multiple of 16 px.",
        "[BCNodes] Krea 2 Edit Model Patch: the output is 120x96 px, a side not a multiple of 16 px: core pads that "
        "side of the latent by wrapping around where the original node repeats the edge, so the output differs from "
        "the original's. Round the size to a multiple of 16 px."]
