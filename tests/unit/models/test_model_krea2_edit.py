"""models/krea2/edit.py, the kv_cache reference pass of Krea 2 Ostris Edit Model Patch, on core's RoPE (rope,
apply_rope) and timestep embedding with a stand-in model (core's own forward is checked in
tests/unit/nodes/test_node_krea2_edit_runtime.py):

  - Capture and Append (attn1_patch): RoPE applied in the patch, pe None returned so core does not apply it again;
    Capture keeps (k, v), Append puts the block's cached keys and values after the call's own, in its dtype;
  - precompute: the references packed with index 1, 2, ..., a 5-D reference as (B x T) frames, repeated to the call's
    batch (B x T of a 5-D x), modulated at timestep 0, one Capture per block with its block_index and none of the
    call's other patches;
  - RefKV (DIFFUSION_MODEL): a call without references runs untouched; with references one precompute per fingerprint
    (references equal in content, rebuilt per step, hit the cache; other references or another batch size add an
    entry; the same references on another device too: core's multi-GPU threads share the wrapper), the call run without
    them, Append last among the attn1 patches, the caller's options never changed; with
    `keep` the first `keep` references go to core's own pass (in order) and only the rest are cached, packed from
    index keep + 1 (the fingerprint over the cached ones only); a call with no reference past `keep` runs untouched;
  - Reset (OUTER_SAMPLE): the cache emptied when a run starts and when it ends, also when it fails.
"""

import pytest
import torch


@pytest.fixture
def edit(bcnodes):
    return bcnodes["models.krea2.edit"]


def rope_at(positions, dim=4):
    """Core's RoPE frequencies (comfy.ldm.flux.math.rope) of tokens at `positions`, as a model hands them to
    attention: (1, 1, len(positions), dim / 2, 2, 2). Position 0 is the identity rotation."""
    from comfy.ldm.flux.math import rope

    return rope(positions.float()[None], dim, 10000)[:, None]


def roped(q, k, pe):
    from comfy.ldm.flux.math import apply_rope

    return apply_rope(q, k, pe)


def qkv(L=3, dtype=torch.float32):
    q = torch.randn(1, 2, L, 4, dtype=dtype)
    return q, torch.randn(1, 1, L, 4, dtype=dtype), torch.randn(1, 1, L, 4, dtype=dtype)


def test_capture_ropes_and_keeps_kv(edit):
    q, k, v = qkv()
    pe = rope_at(torch.arange(1, 4))
    rq, rk = roped(q, k, pe)
    assert not torch.equal(rq, q) and not torch.equal(rk, k)  # a rotation that shows
    capture = edit.Capture()
    out = capture(q, k, v, pe=pe, attn_mask=None, extra_options={"block_index": 0})
    assert out["pe"] is None and torch.equal(out["q"], rq) and torch.equal(out["k"], rk) and out["v"] is v
    assert torch.equal(capture.kv[0], rk) and capture.kv[1] is v


def test_append_puts_the_cached_kv_after_the_calls_own(edit):
    q, k, v = qkv(dtype=torch.bfloat16)
    cached = [(torch.full((1, 1, 2, 4), 7.0), torch.full((1, 1, 2, 4), 8.0)),
              (torch.full((1, 1, 5, 4), 9.0), torch.full((1, 1, 5, 4), 10.0))]
    pe = rope_at(torch.arange(1, 4))
    rq, rk = roped(q, k, pe)
    out = edit.Append(cached)(q, k, v, pe=pe, extra_options={"block_index": 1})
    assert out["pe"] is None and torch.equal(out["q"], rq)
    assert out["k"].dtype == torch.bfloat16 and out["k"].shape == (1, 1, 8, 4) and out["v"].shape == (1, 1, 8, 4)
    assert torch.equal(out["k"][:, :, :3], rk) and (out["k"][:, :, 3:] == 9).all()
    assert torch.equal(out["v"][:, :, :3], v) and (out["v"][:, :, 3:] == 10).all()
    plain = edit.Append(cached)(q, k, v, pe=None, extra_options={"block_index": 0})
    assert torch.equal(plain["q"], q) and torch.equal(plain["k"][:, :, :3], k)


class Dit:
    """core's SingleStreamDiT as precompute uses it: process_img (records the reference and its index), first, tmlp,
    tproj, pe_embedder, and blocks that run the attn1 patches they are handed, with RoPE at position 0 (the identity,
    so the keys and values a patch keeps are the block's own)."""

    tdim = 4

    def __init__(self, blocks=3):
        self.packed = []
        self.block_calls = []
        self.blocks = [self.block(i) for i in range(blocks)]

    def process_img(self, ref, index=0):
        self.packed.append((tuple(ref.shape), index, ref.dtype))
        b, c, h, w = ref.shape
        tokens = ref.reshape(b, c, h * w).transpose(1, 2)
        pos = torch.full((b, h * w, 3), float(index))
        return tokens, pos, h, w

    def first(self, x):
        return x

    def tmlp(self, t):
        self.t = t
        return t

    def tproj(self, t):
        return t

    def pe_embedder(self, pos):
        return pos

    def block(self, i):
        def run(h, vec, freqs, mask, transformer_options):
            self.block_calls.append((i, transformer_options))
            for p in transformer_options["patches"]["attn1_patch"]:
                p(h[:, None] * (i + 1), h[:, None], h[:, None] - i, pe=rope_at(torch.zeros(h.shape[1]), h.shape[-1]),
                  extra_options=dict(transformer_options))
            return h + 1
        return run


def test_precompute_packs_the_references_at_timestep_zero(edit):
    dit = Dit()
    x = torch.zeros(2, 4, 6, 6)
    refs = [torch.ones(1, 4, 2, 2), torch.ones(1, 4, 1, 2, 3)]
    other = object()
    options = {"patches": {"attn1_patch": [other], "attn1_output_patch": [other]}, "sample_sigmas": "kept"}
    kv = edit.precompute(dit, x, torch.tensor([0.7, 0.7]), refs, options)
    assert dit.packed == [((2, 4, 2, 2), 1, torch.float32), ((2, 4, 2, 3), 2, torch.float32)]
    assert torch.equal(dit.t, torch.tensor([1.0, 1.0, 0.0, 0.0]).expand(2, 1, 4))  # core's embedding of 0: cos, sin
    assert [i for i, _ in dit.block_calls] == [0, 1, 2] and len(kv) == 3
    for i, opts in dit.block_calls:
        assert opts["block_index"] == i and opts["sample_sigmas"] == "kept"
        assert list(opts["patches"]) == ["attn1_patch"] and len(opts["patches"]["attn1_patch"]) == 1
    # block i gets the previous blocks' output (+1 each); its k is that, its v that - i
    assert kv[2][0].shape == (2, 1, 4 + 6, 4) and (kv[2][0] == 1 + 2).all() and (kv[2][1] == 3 - 2).all()
    assert options == {"patches": {"attn1_patch": [other], "attn1_output_patch": [other]}, "sample_sigmas": "kept"}


def test_precompute_batches_a_5d_call_by_frames(edit):
    dit = Dit(blocks=1)
    edit.precompute(dit, torch.zeros(1, 4, 3, 6, 6), torch.tensor([0.5]), [torch.ones(1, 4, 2, 2)], {})
    assert dit.packed == [((3, 4, 2, 2), 1, torch.float32)]


class Executor:
    def __init__(self):
        self.class_obj = "dit"
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "out"


@pytest.fixture
def counted(edit, monkeypatch):
    calls = []

    def precompute(dit, x, timesteps, ref_latents, transformer_options, first_index=1):
        calls.append((dit, [r.clone() for r in ref_latents], first_index))
        return [(f"k{len(calls)}", f"v{len(calls)}")]

    monkeypatch.setattr(edit, "precompute", precompute)
    return calls


def test_refkv_without_references_runs_untouched(edit, counted):
    ex, options = Executor(), {"patches": {}}
    x, t, ctx = torch.zeros(1, 4, 4, 4), torch.tensor([0.5]), torch.zeros(1, 3, 8)
    for refs in (None, []):
        assert edit.RefKV(edit.Cache())(ex, x, t, ctx, None, refs, options, ref_latents_method="m") == "out"
        args, kwargs = ex.calls[-1]
        assert args[4] is refs and args[5] is options and kwargs == {"ref_latents_method": "m"}
    assert counted == []


def test_refkv_caches_per_fingerprint(edit, counted):
    cache, ex = edit.Cache(), Executor()
    first = object()
    options = {"patches": {"attn1_patch": [first]}, "block_index": 9}
    x, ctx = torch.zeros(1, 4, 4, 4), torch.zeros(1, 3, 8)
    wrapper = edit.RefKV(cache)

    def step(refs, sigma, batch_x=x):
        wrapper(ex, batch_x, torch.tensor([sigma]), ctx, None, refs, options, ref_latents_method="index_timestep_zero")
        return ex.calls[-1]

    ref = torch.arange(32.0).reshape(1, 2, 4, 4)
    for sigma in (1.0, 0.6, 0.2):  # core rebuilds the reference tensors each step
        args, kwargs = step([ref.clone()], sigma)
    assert len(counted) == 1 and counted[0][0] == "dit" and len(cache.kv) == 1
    assert args[4] is None and kwargs == {"ref_latents_method": "index_timestep_zero"}
    patches = args[5]["patches"]["attn1_patch"]
    assert patches[0] is first and isinstance(patches[1], edit.Append) and patches[1].kv == [("k1", "v1")]
    assert args[5]["block_index"] == 9 and options == {"patches": {"attn1_patch": [first]}, "block_index": 9}

    step([ref + 1], 0.2)
    step([ref.clone(), ref.clone()], 0.2)
    step([ref.clone()], 0.2, batch_x=torch.zeros(2, 4, 4, 4))
    step([ref.clone()], 0.1)
    assert len(counted) == 4 and len(cache.kv) == 4


def test_refkv_caches_per_device(edit, counted):
    """Core's multi-GPU sampling runs the same wrapper on each device's thread, with that device's model: each device
    precomputes its own keys and values and gets only its own."""
    cache, ex = edit.Cache(), Executor()
    ref, ctx = torch.arange(32.0).reshape(1, 2, 4, 4), torch.zeros(1, 3, 8)
    wrapper = edit.RefKV(cache)
    for device in ("cpu", "meta", "cpu", "meta"):
        wrapper(ex, torch.zeros(1, 4, 4, 4, device=device), torch.tensor([0.5]), ctx, None, [ref.clone()], {})
    assert len(counted) == 2 and len(cache.kv) == 2
    assert [args[5]["patches"]["attn1_patch"][-1].kv for args, _ in ex.calls] == [[("k1", "v1")], [("k2", "v2")]] * 2


def test_refkv_keep_leaves_the_first_references_to_core(edit, counted):
    cache, ex = edit.Cache(), Executor()
    x, ctx = torch.zeros(1, 4, 4, 4), torch.zeros(1, 3, 8)
    style, pose = torch.full((1, 2, 4, 4), 3.0), torch.full((1, 2, 4, 4), 5.0)
    wrapper = edit.RefKV(cache, keep=1)
    for sigma in (1.0, 0.5):
        wrapper(ex, x, torch.tensor([sigma]), ctx, None, [style.clone(), pose.clone()], {},
                ref_latents_method="index_timestep_zero")
        args, kwargs = ex.calls[-1]
        assert len(args[4]) == 1 and torch.equal(args[4][0], style)
        assert isinstance(args[5]["patches"]["attn1_patch"][-1], edit.Append)
    # one precompute, of the pose map alone, packed from index 2
    ((dit, refs, first_index),) = counted
    assert dit == "dit" and len(refs) == 1 and torch.equal(refs[0], pose) and first_index == 2
    assert len(cache.kv) == 1
    # another style image with the same pose map: the cache entry holds
    wrapper(ex, x, torch.tensor([0.2]), ctx, None, [style + 1, pose.clone()], {})
    assert len(counted) == 1
    # nothing past keep: untouched
    options = {"patches": {}}
    wrapper(ex, x, torch.tensor([0.2]), ctx, None, [style], options)
    args, _ = ex.calls[-1]
    assert args[4] == [style] and args[5] is options and len(counted) == 1


def test_precompute_from_another_index(edit):
    dit = Dit(blocks=1)
    edit.precompute(dit, torch.zeros(1, 4, 6, 6), torch.tensor([0.5]), [torch.ones(1, 4, 2, 2)], {}, 3)
    assert [index for _, index, _ in dit.packed] == [3]


def test_reset_empties_the_cache_around_a_run(edit):
    cache = edit.Cache()
    cache.kv["old"] = "stale"
    seen = []

    def run(*args, **kwargs):
        seen.append(dict(cache.kv))
        cache.kv["new"] = "kv"
        return (args, kwargs)

    assert edit.Reset(cache)(run, 1, 2, seed=3) == ((1, 2), {"seed": 3})
    assert seen == [{}] and cache.kv == {}

    def fail(*args, **kwargs):
        cache.kv["new"] = "kv"
        raise RuntimeError("the sampler failed")

    with pytest.raises(RuntimeError, match="the sampler failed"):
        edit.Reset(cache)(fail)
    assert cache.kv == {}
