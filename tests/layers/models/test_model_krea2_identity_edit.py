"""models/krea2/identity_edit.py, Krea 2 Edit Model Patch's references on core's Krea 2 forward, against the original
(tests/_krea2edit_original.py, lbouaraba/comfyui-krea2edit v2.0.0) on small random tensors, with core's padding
restated and core's forward replaced by a recording executor (core's own forward against the original's forward is
checked in tests/test_runtime.py):

  - fit_latent: the original's _fit_src (centre crop to the target's aspect, bilinear), with the crop's box inside
    the box the source already shows;
  - reference_ids: the original's positions (_imgids or _imgids_offset, then _place_refs) for one and two references,
    every placement, from 0 and stride 1 at the centre (half-token offsets included);
  - Bias: the original's _ref_attn_bias on [text | refs | target], its rows and columns put in core's order
    [text | target | refs], with and without a mask on the last reference; a mask over a cropped reference is cropped
    with it (the original stretched the whole mask over the crop);
  - Edit: the references handed to core with the method "index", each fitted to the target's padded size unless
    native, its first latent repeated for a batch of another size, a 5-D one as frames, padded by replicate; their
    positions written by its post_input patch (the target's kept), after the caller's own post_input patches; the
    Bias only with a boost; the caller's options unchanged; an error for reference latents in the conditioning and
    for Krea 2 Ostris Edit's kv_cache wrapper.
"""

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
    return ie.Settings(lambda h, w: refs, native, position, position_a, boost, boost_a, mask)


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
    keep = lambda args: args  # noqa: E731  (a post_input patch of the caller's)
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
