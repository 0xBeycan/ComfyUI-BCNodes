"""libs/sage_attention.py: the override's layouts against a reference with ComfyUI's attention
contract, every reason a call goes to the original attention, the kernel error and NaN paths, the
chain to an override the model already had, the once / verbose logs, the per-run summary, and
`resolve` / `probe` up to the GPU (the package, its version, the compute capability, the test call), and
the check the node makes once per session with the error it stops with (`checked`, `failure_message`);
nan_guard's one check per model call (`apply_model`) and the Triton cache folder (`triton_cache_folder`:
TRITON_CACHE_DIR when set, else ComfyUI's user folder) set for the kernel's own calls only (`kernel_call`); LSE calls (`attend_with_lse`): the output and its LSE against a
hand-written reference, key groups combined by their LSE equal to one call, and the same reasons,
checks and counts as a plain call.

The kernel is a stand-in: SDPA on CPU with SageAttention's signature (tensor_layout, sm_scale), in an
Active whose device type is "cpu", so the kernel path runs here; the real kernels are measured on a
GPU by tests/compare_sage_attention.py.
"""

import dataclasses
import logging
import os
import sys
import types

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def sa(bcnodes):
    return bcnodes["libs.sage_attention"]


def sdpa_kernel(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, return_lse=False, **kwargs):
    """SageAttention's call signature over torch SDPA; with return_lse also the float32 natural-log
    logsumexp of q·k·sm_scale over the keys, (B, H, N), as the official kernels return it."""
    if tensor_layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=sm_scale).to(q.dtype)
    out = out.transpose(1, 2) if tensor_layout == "NHD" else out
    if not return_lse:
        return out
    scale = q.shape[-1] ** -0.5 if sm_scale is None else sm_scale
    return out, torch.logsumexp(q.float() @ k.float().transpose(-2, -1) * scale, dim=-1)


def hnd_kernel(q, k, v, is_causal=False, **kwargs):
    """sageattn3's call signature: (B, H, N, D) only, no layout, no scale."""
    assert "tensor_layout" not in kwargs and "sm_scale" not in kwargs
    return sdpa_kernel(q, k, v)


def reference(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    """ComfyUI's attention contract (its attention_pytorch), in float32: HND in with skip_reshape,
    else (B, N, H*D); HND out with skip_output_reshape, else (B, N, H*D)."""
    if skip_reshape:
        b, _, _, d = q.shape
    else:
        b, _, inner = q.shape
        d = inner // heads
        q, k, v = (t.reshape(b, -1, heads, d).transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=kwargs.get("scale")).to(q.dtype)
    return out if skip_output_reshape else out.transpose(1, 2).reshape(b, -1, heads * d)


def active(sa, mode=None, call=sdpa_kernel, device_type="cpu"):
    kernel = sa.KERNELS[mode or sa.AUTO]
    return sa.Active(kernel, "stand-in", call, kernel.arguments("per_thread"), "CPU", (8, 6), "2.2.0", device_type=device_type)


def qkv(skip_reshape, heads=4, d=64, n=96, kv_n=96, b=2, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(0)
    if skip_reshape:
        shapes = ((b, heads, n, d), (b, heads, kv_n, d), (b, heads, kv_n, d))
    else:
        shapes = ((b, n, heads * d), (b, kv_n, heads * d), (b, kv_n, heads * d))
    return tuple(torch.randn(s, generator=g).to(dtype) for s in shapes)


@pytest.mark.parametrize("skip_reshape", [False, True])
@pytest.mark.parametrize("skip_output_reshape", [False, True])
@pytest.mark.parametrize("kv_n", [96, 40])  # self-attention, and cross-attention with a shorter context
def test_layouts_match_comfy_attention(sa, skip_reshape, skip_output_reshape, kv_n):
    q, k, v = qkv(skip_reshape, kv_n=kv_n)
    override = sa.SageOverride(active(sa), None, True, False)
    out = override(reference, q, k, v, 4, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                   transformer_options={})
    want = reference(q, k, v, 4, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape)
    assert out.shape == want.shape and out.dtype == want.dtype
    torch.testing.assert_close(out, want, atol=2e-2, rtol=2e-2)
    assert (override.stats.sage, override.stats.fallbacks) == (1, {})


def test_scale_reaches_the_kernel(sa):
    q, k, v = qkv(True)
    out = sa.SageOverride(active(sa), None, True, False)(reference, q, k, v, 4, skip_reshape=True, scale=0.5)
    torch.testing.assert_close(out, reference(q, k, v, 4, skip_reshape=True, scale=0.5), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("skip_reshape", [False, True])
def test_an_hnd_only_kernel_gets_hnd(sa, skip_reshape):
    q, k, v = qkv(skip_reshape)
    override = sa.SageOverride(active(sa, "sageattn3 (experimental)", hnd_kernel), None, True, False)
    out = override(reference, q, k, v, 4, skip_reshape=skip_reshape)
    torch.testing.assert_close(out, reference(q, k, v, 4, skip_reshape=skip_reshape), atol=2e-2, rtol=2e-2)
    assert override.stats.sage == 1


def declined_cases():
    """(name, mode, device_type, the call's q k v, keyword arguments, the reason)."""
    hnd = qkv(True)
    nhd = qkv(False)
    return [
        ("low precision off", None, "cpu", nhd, {"low_precision_attention": False}, "low_precision_attention=False"),
        ("mask", None, "cpu", nhd, {"mask": torch.zeros(2, 1, 96)}, "mask"),
        ("fp32 attention precision", None, "cpu", nhd, {"attn_precision": torch.float32}, "attn_precision float32"),
        ("gqa", None, "cpu", nhd, {"enable_gqa": True}, "enable_gqa"),
        ("not on the kernel's device", None, "cuda", nhd, {}, "not on CUDA"),
        ("float32", None, "cpu", tuple(t.float() for t in nhd), {}, "dtype float32"),
        ("mixed dtypes", None, "cpu", (nhd[0], nhd[1].half(), nhd[2]), {}, "mixed dtypes"),
        ("head_dim over 128", None, "cpu", qkv(True, heads=2, d=256), {"skip_reshape": True}, "head_dim 256"),
        ("custom scale, sageattn3", "sageattn3 (experimental)", "cpu", hnd, {"skip_reshape": True, "scale": 0.1}, "custom scale"),
    ]


@pytest.mark.parametrize("case", declined_cases(), ids=lambda c: c[0])
def test_each_declined_call_runs_the_original_with_its_arguments(sa, case):
    _, mode, device_type, (q, k, v), kwargs, reason = case
    kernel_calls, seen = [], []

    def kernel(*args, **kw):
        kernel_calls.append(1)
        return sdpa_kernel(*args, **kw)

    def func(*args, **kw):
        seen.append((args, kw))
        return "original"

    override = sa.SageOverride(active(sa, mode, kernel, device_type), None, True, False)
    assert override(func, q, k, v, 2 if reason == "head_dim 256" else 4, transformer_options={}, **kwargs) == "original"
    assert kernel_calls == [] and override.stats.fallbacks == {reason: 1} and override.stats.sage == 0
    args, kw = seen[0]
    assert args[0] is q and args[1] is k and args[2] is v and kw["transformer_options"] == {}
    for name, value in kwargs.items():
        assert kw[name] is value


def test_a_kernel_error_runs_the_original_and_is_a_warning(sa, caplog):
    def broken(*args, **kw):
        raise RuntimeError("no kernel image is available for execution on the device")

    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=broken), None, True, False)
    with caplog.at_level(logging.INFO):
        out = override(reference, q, k, v, 4)
    assert torch.equal(out, reference(q, k, v, 4))
    assert override.stats.fallbacks == {"kernel error RuntimeError": 1}
    record = caplog.records[-1]
    assert record.levelno == logging.WARNING and "no kernel image" in record.getMessage()


def test_nan_guard_recomputes_a_non_finite_output(sa):
    def poisoned(*args, **kw):
        out = sdpa_kernel(*args, **kw)
        out.view(-1)[0] = float("nan")
        return out

    q, k, v = qkv(False)
    guarded = sa.SageOverride(active(sa, call=poisoned), None, True, False)
    out = guarded(reference, q, k, v, 4)
    assert torch.isfinite(out).all() and torch.equal(out, reference(q, k, v, 4))
    assert (guarded.stats.sage, guarded.stats.fallbacks) == (0, {"non-finite output": 1})

    unguarded = sa.SageOverride(active(sa, call=poisoned), None, False, False)
    assert torch.isnan(unguarded(reference, q, k, v, 4)).any() and unguarded.stats.sage == 1


def test_a_declined_call_goes_to_the_override_the_model_had(sa):
    calls = []

    def previous(func, q, k, v, heads, **kw):
        calls.append(kw["mask"])
        return func(q, k, v, heads, **kw)

    q, k, v = qkv(False)
    mask = torch.zeros(2, 1, 96)
    override = sa.SageOverride(active(sa), previous, True, False)
    assert override(lambda *a, **kw: "core", q, k, v, 4, mask=mask) == "core"
    assert calls == [mask]
    override(reference, q, k, v, 4)  # a call the kernel takes never reaches `previous`
    assert len(calls) == 1 and override.stats.sage == 1


@pytest.mark.parametrize("verbose, lines", [(False, 1), (True, 3)])
def test_once_logs_a_reason_once_per_run_verbose_every_call(sa, caplog, verbose, lines):
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, verbose)
    with caplog.at_level(logging.INFO):
        for _ in range(3):
            override(reference, q, k, v, 4, mask=torch.zeros(2, 1, 96))
        assert len([r for r in caplog.records if ": mask" in r.getMessage()]) == lines
        override.end_run()
        caplog.clear()
        override(reference, q, k, v, 4, mask=torch.zeros(2, 1, 96))  # a new run logs the reason again
        assert len([r for r in caplog.records if ": mask" in r.getMessage()]) == 1


def test_run_summary_counts_each_path_and_reason(sa, caplog):
    """The run's end says how many calls ran the kernel and how many the original attention, by
    reason; a run where every call fell back (as a mask on every Qwen call would) is a warning."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)
    with caplog.at_level(logging.INFO):
        override.start_run()
        assert caplog.records[-1].getMessage() == (
            "[BCNodes] Patch Sage Attention: stand-in [pv_accum_dtype=fp32, smooth_k=True, qk_quant_gran=per_thread] "
            "on CPU (sm_86), sageattention 2.2.0, nan_guard on")
        for _ in range(2):
            override(reference, q, k, v, 4)
        for _ in range(3):
            override(reference, q, k, v, 4, mask=torch.zeros(2, 1, 96))
        override(reference, q, k, v, 4, low_precision_attention=False)
        override.end_run()
        summary = caplog.records[-1]
        assert summary.levelno == logging.INFO and summary.getMessage() == (
            "[BCNodes] Patch Sage Attention: run summary: 6 attention calls, 2 ran stand-in, 4 ran the original "
            "attention (mask: 3, low_precision_attention=False: 1)")

        override.start_run()
        for _ in range(5):
            override(reference, q, k, v, 4, mask=torch.zeros(2, 1, 96))
        override.end_run()
        summary = caplog.records[-1]
        assert summary.levelno == logging.WARNING and summary.getMessage() == (
            "[BCNodes] Patch Sage Attention: run summary: 5 attention calls, 0 ran stand-in, 5 ran the original "
            "attention (mask: 5)")
    assert (override.stats.sage, override.stats.fallbacks) == (0, {})


def test_modes_are_the_static_combo(sa):
    assert sa.MODES == ("disabled", "auto", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton",
                        "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn3 (experimental)")


def test_kernel_arguments_follow_the_official_code(sa):
    k = sa.KERNELS
    assert k["sageattn_qk_int8_pv_fp16_cuda"].arguments("per_thread") == {"pv_accum_dtype": "fp32", "smooth_k": True, "qk_quant_gran": "per_thread"}
    assert k["sageattn_qk_int8_pv_fp16_cuda"].arguments("per_warp")["qk_quant_gran"] == "per_warp"
    assert k["sageattn_qk_int8_pv_fp8_cuda"].arguments("per_thread")["pv_accum_dtype"] == "fp32+fp32"
    assert k["sageattn_qk_int8_pv_fp8_cuda++"].arguments("per_warp") == {"pv_accum_dtype": "fp32+fp16", "smooth_k": True, "qk_quant_gran": "per_warp"}
    assert k["sageattn_qk_int8_pv_fp16_triton"].arguments(None) == {"smooth_k": True}
    assert k["sageattn3 (experimental)"].arguments(None) == {"per_block_mean": True}
    assert (12, 0) not in k["sageattn_qk_int8_pv_fp16_triton"].capabilities
    assert (8, 6) not in k["sageattn_qk_int8_pv_fp8_cuda"].capabilities
    # the integer width each kernel indexes in: CUDA uint32, Triton int32, sageattn3 not read
    assert {mode: kernel.index_bits for mode, kernel in k.items()} == {
        "sageattn_qk_int8_pv_fp16_cuda": 32, "sageattn_qk_int8_pv_fp16_triton": 31, "sageattn_qk_int8_pv_fp8_cuda": 32,
        "sageattn_qk_int8_pv_fp8_cuda++": 32, "sageattn3 (experimental)": None}
    assert sa.QUANTS == ("auto", "per_thread", "per_warp")


def test_max_offset_is_the_last_elements_offset(sa):
    fused = torch.zeros(2, 10, 3 * 4 * 8)  # (B, N, 3 * H * D): q, k, v as views, as a fused QKV projection gives
    q, k, v = fused.chunk(3, dim=-1)
    assert sa.max_offset(q, k, v) == 1 * 10 * 96 + 9 * 96 + 31  # batch, token and channel strides of the buffer
    contiguous = torch.zeros(2, 10, 32)
    assert sa.max_offset(contiguous) == contiguous.numel() - 1
    assert sa.max_offset(contiguous, q) == sa.max_offset(q)


def recording(calls):
    def kernel(*args, **kw):
        calls.append(kw.get("qk_quant_gran"))
        return sdpa_kernel(*args, **kw)
    return kernel


@pytest.mark.parametrize("offset, ran, summary", [
    (2**31 - 1, "per_thread", "1 ran stand-in, 0 ran"),
    (2**31, "per_warp", "1 ran stand-in (1 of them per_warp: offsets past 2**31), 0 ran"),
    (2**32 - 1, "per_warp", "1 ran stand-in (1 of them per_warp: offsets past 2**31), 0 ran"),
])
def test_per_thread_past_int32_offsets_runs_per_warp(sa, monkeypatch, caplog, offset, ran, summary):
    """thu-ml/SageAttention#386: per_thread's Triton quantization indexes in int32 and corrupts the
    output silently from 2**31 on; such a call runs per_warp (CUDA, uint32), counted and logged."""
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: offset)
    calls = []
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=recording(calls)), None, True, False)
    with caplog.at_level(logging.INFO):
        out = override(reference, q, k, v, 4)
        assert summary in override.stats.summary("stand-in")
        override(reference, q, k, v, 4)  # the second call is counted, not logged again
    torch.testing.assert_close(out, reference(q, k, v, 4), atol=2e-2, rtol=2e-2)
    assert calls == [ran, ran] and override.active.kwargs["qk_quant_gran"] == "per_thread"
    lines = [r.getMessage() for r in caplog.records if "per_warp for q" in r.getMessage()]
    assert lines == ([] if ran == "per_thread" else [
        "[BCNodes] Patch Sage Attention: per_warp for q (2, 96, 256) bfloat16: offsets past 2**31, where per_thread's "
        "Triton quantization wraps (thu-ml/SageAttention#386); logged once per run, counted in the run summary"])


@pytest.mark.parametrize("mode, quant, offset, reason", [
    (None, "per_thread", 2**32, "offsets past 2**32"),  # CUDA kernels index in uint32
    (None, "per_warp", 2**32, "offsets past 2**32"),
    ("sageattn_qk_int8_pv_fp16_triton", None, 2**31, "offsets past 2**31"),  # Triton in int32
])
def test_offsets_past_the_kernels_indexing_run_the_original(sa, monkeypatch, mode, quant, offset, reason):
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: offset)
    calls = []
    kernel = sa.KERNELS[mode or sa.AUTO]
    a = sa.Active(kernel, "stand-in", recording(calls), kernel.arguments(quant), "CPU", (8, 6), "2.2.0", device_type="cpu")
    q, k, v = qkv(False)
    override = sa.SageOverride(a, None, True, False)
    assert override(lambda *args, **kw: "original", q, k, v, 4) == "original"
    assert calls == [] and override.stats.fallbacks == {reason: 1}


def test_per_warp_and_sageattn3_are_not_switched(sa, monkeypatch):
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: 2**31)
    calls = []
    kernel = sa.KERNELS[sa.AUTO]
    per_warp = sa.Active(kernel, "stand-in", recording(calls), kernel.arguments("per_warp"), "CPU", (8, 6), "2.2.0", device_type="cpu")
    q, k, v = qkv(False)
    override = sa.SageOverride(per_warp, None, True, False)
    override(reference, q, k, v, 4)
    assert calls == ["per_warp"] and override.stats.per_warp == 0 and override.per_warp is None
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: 2**40)  # sageattn3's indexing is not claimed
    hnd = sa.SageOverride(active(sa, "sageattn3 (experimental)", hnd_kernel), None, True, False)
    hnd(reference, *qkv(True), 4, skip_reshape=True)
    assert hnd.stats.sage == 1 and hnd.stats.fallbacks == {}


@pytest.fixture
def fake_gpu(sa, monkeypatch):
    """An importable `sageattention` 2.2.0 and a CUDA device of the capability set in `gpu`."""
    module = types.ModuleType("sageattention")
    for name in ("sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton", "sageattn_qk_int8_pv_fp8_cuda"):
        setattr(module, name, sdpa_kernel)
    monkeypatch.setitem(sys.modules, "sageattention", module)
    monkeypatch.setattr(sa, "_installed", lambda package: "2.2.0" if package == "sageattention" else None)
    gpu = {"capability": (12, 0), "name": "NVIDIA RTX PRO 4500 Blackwell"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: gpu["capability"])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: gpu["name"])
    monkeypatch.setattr(sa, "probe", lambda active, device: None)
    return gpu


def test_resolve_auto_is_the_fp16_cuda_kernel_with_per_thread(sa, fake_gpu):
    got = sa.resolve("auto", "auto", torch.device("cuda", 0))
    assert got.kernel.mode == "sageattn_qk_int8_pv_fp16_cuda" and got.label == "auto (sageattn_qk_int8_pv_fp16_cuda)"
    assert got.kwargs == {"pv_accum_dtype": "fp32", "smooth_k": True, "qk_quant_gran": "per_thread"}
    assert got.describe() == ("auto (sageattn_qk_int8_pv_fp16_cuda) [pv_accum_dtype=fp32, smooth_k=True, qk_quant_gran=per_thread] "
                              "on NVIDIA RTX PRO 4500 Blackwell (sm_120), sageattention 2.2.0")


def test_resolve_quant_order(sa, fake_gpu, monkeypatch):
    """auto: per_thread, then per_warp when per_thread's test call fails (the reason in the kernel
    line); a quantization named in qk_quant is the only one tried; a kernel without qk_quant_gran
    is probed once, without it."""
    probed = []

    def probe(active, device):
        gran = active.kwargs.get("qk_quant_gran")
        probed.append(gran)
        return "its test call on GPU failed (RuntimeError: boom)" if gran == "per_thread" else None

    monkeypatch.setattr(sa, "probe", probe)
    cuda = torch.device("cuda", 0)
    got = sa.resolve("auto", "auto", cuda)
    assert probed == ["per_thread", "per_warp"] and got.kwargs["qk_quant_gran"] == "per_warp"
    assert got.describe().endswith("sageattention 2.2.0 (per_thread refused: its test call on GPU failed (RuntimeError: boom))")
    probed.clear()
    assert sa.resolve("sageattn_qk_int8_pv_fp8_cuda", "per_warp", cuda).note == "" and probed == ["per_warp"]
    probed.clear()
    assert sa.resolve("auto", "per_thread", cuda) == (
        "auto (sageattn_qk_int8_pv_fp16_cuda): per_thread refused: its test call on GPU failed (RuntimeError: boom)")
    assert probed == ["per_thread"]
    fake_gpu.update(capability=(8, 6), name="NVIDIA GeForce RTX 3090")
    probed.clear()
    got = sa.resolve("sageattn_qk_int8_pv_fp16_triton", "per_thread", cuda)
    assert probed == [None] and got.kwargs == {"smooth_k": True}


def test_resolve_refuses_what_cannot_run(sa, fake_gpu, monkeypatch):
    cuda = torch.device("cuda", 0)
    assert sa.resolve("sageattn_qk_int8_pv_fp16_triton", "auto", cuda) == (
        "sageattn_qk_int8_pv_fp16_triton: does not run on NVIDIA RTX PRO 4500 Blackwell (sm_120); "
        "it runs on sm_80, sm_86, sm_89, sm_90, sm_100")
    fake_gpu.update(capability=(7, 5), name="Tesla T4")
    assert sa.resolve("auto", "auto", cuda).startswith("auto (sageattn_qk_int8_pv_fp16_cuda): does not run on Tesla T4 (sm_75)")
    assert sa.resolve("auto", "auto", torch.device("cpu")) == "auto (sageattn_qk_int8_pv_fp16_cuda): the model runs on cpu, not on a CUDA GPU"
    assert sa.resolve("sageattn3 (experimental)", "auto", cuda) == "sageattn3 (experimental): sageattn3 is not installed"
    monkeypatch.setattr(sa, "_installed", lambda package: "1.0.6")
    assert "1.x release" in sa.resolve("auto", "auto", cuda)
    monkeypatch.setattr(sa, "_installed", lambda package: None)
    assert sa.resolve("auto", "auto", cuda) == "auto (sageattn_qk_int8_pv_fp16_cuda): sageattention is not installed"


def test_resolve_names_a_kernel_the_package_lacks(sa, fake_gpu, monkeypatch):
    monkeypatch.delattr(sys.modules["sageattention"], "sageattn_qk_int8_pv_fp8_cuda")
    got = sa.resolve("sageattn_qk_int8_pv_fp8_cuda", "auto", torch.device("cuda", 0))
    assert got.startswith("sageattn_qk_int8_pv_fp8_cuda: sageattention 2.2.0 has no usable sageattn_qk_int8_pv_fp8_cuda (AttributeError")


def test_resolve_refuses_a_failed_test_call(sa, fake_gpu, monkeypatch):
    monkeypatch.setattr(sa, "probe", lambda active, device: "its test call on GPU failed (RuntimeError: boom)")
    assert sa.resolve("auto", "auto", torch.device("cuda", 0)) == (
        "auto (sageattn_qk_int8_pv_fp16_cuda): per_thread refused: its test call on GPU failed (RuntimeError: boom); "
        "per_warp refused: its test call on GPU failed (RuntimeError: boom)")
    fake_gpu.update(capability=(8, 6), name="NVIDIA GeForce RTX 3090")
    assert sa.resolve("sageattn_qk_int8_pv_fp16_triton", "auto", torch.device("cuda", 0)) == (
        "sageattn_qk_int8_pv_fp16_triton: its test call on GPU failed (RuntimeError: boom)")


def test_probe_runs_one_call_and_checks_it(sa):
    cpu = torch.device("cpu")
    assert sa.probe(active(sa), cpu) is None

    def raises(*args, **kw):
        raise RuntimeError("boom")

    def nan(*args, **kw):
        return torch.full_like(args[0], float("nan"))

    def wrong_shape(*args, **kw):
        return args[0][:, :1]

    def garbage(q, k, v, **kw):  # runs, finite, right shape, wrong values
        return v

    assert sa.probe(active(sa, call=raises), cpu) == "its test call on CPU failed (RuntimeError: boom)"
    assert sa.probe(active(sa, call=nan), cpu) == "its test call on CPU returned non-finite values"
    assert sa.probe(active(sa, call=wrong_shape), cpu) == "its test call on CPU returned shape (1, 1, 256, 128) for (1, 2, 256, 128)"
    got = sa.probe(active(sa, call=garbage), cpu)
    assert got.startswith("its test call on CPU is off from torch SDPA (cosine 0.") and got.endswith(", under 0.98)")


def test_failure_message_says_what_to_change(sa, fake_gpu, monkeypatch, bcnodes):
    head = "[BCNodes] Patch Sage Attention: why."
    assert sa.failure_message("why", "auto", torch.device("cpu")) == (
        f"{head} SageAttention runs on CUDA GPUs only: set mode to disabled for this model.")
    fake_gpu["capability"] = (8, 0)  # the fp8 kernels are built for 8.9 and newer
    assert sa.failure_message("why", "sageattn_qk_int8_pv_fp8_cuda", "cuda:0") == (
        f"{head} Set mode to a kernel this GPU runs (the Modes table in docs/guide/model.md), or to disabled.")
    fake_gpu["capability"] = (12, 0)
    assert sa.failure_message("why", "sageattn3 (experimental)", "cuda:0").startswith(
        f"{head} sageattn3 is built from SageAttention's sageattention3_blackwell/")
    seen = []
    monkeypatch.setattr(bcnodes["libs.sage_wheels"], "install_advice", lambda capability: seen.append(capability) or ["advice"])
    assert sa.failure_message("why", "auto", "cuda:0") == f"{head}\nadvice" and seen == ["12.0"]


def test_checked_resolves_once_per_session(sa, monkeypatch):
    monkeypatch.setattr(sa, "_CHECKED", {})
    calls, active = [], object()  # resolve's Active; a str is its reason
    monkeypatch.setattr(sa, "resolve", lambda mode, quant, device, cache: calls.append((mode, cache)) or ("no" if mode == "auto" else active))
    monkeypatch.setattr(sa, "failure_message", lambda reason, mode, device: f"stop: {reason}")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="^stop: no$"):
            sa.checked("auto", "auto", "cuda:0")
        assert sa.checked("sageattn_qk_int8_pv_fp16_cuda", "auto", "cuda:0") is active
    assert calls == [("auto", None), ("sageattn_qk_int8_pv_fp16_cuda", None)]
    assert sa.checked("sageattn_qk_int8_pv_fp16_cuda", "auto", "cuda:0", "/cache") is active  # another folder, another check
    assert calls[-1] == ("sageattn_qk_int8_pv_fp16_cuda", "/cache")


# nan_guard per model call: SageOverride.apply_model, the model's APPLY_MODEL wrapper.

def every_nth(n, value):
    """A kernel that puts `value` into the first element of every n-th output it gives (the n-th, 2n-th, ...)."""
    calls = []

    def kernel(*args, **kw):
        calls.append(1)
        out = sdpa_kernel(*args, **kw)
        if len(calls) % n == 0:
            out.view(-1)[0] = value
        return out
    return kernel


def model_call(override, q, k, v, calls=3, after=None):
    """One model call through the wrapper, its input first as ComfyUI's APPLY_MODEL passes x: `calls` attention
    calls; -> (its output, how many times the model ran)."""
    runs = []

    def executor(x):
        runs.append(1)
        out = torch.stack([override(reference, q, k, v, 4) for _ in range(calls)])
        return out if after is None else after(out)
    return override.apply_model(executor, q), len(runs)


@pytest.fixture
def isfinite_calls(monkeypatch):
    """How many times torch.isfinite ran: each is one GPU sync in nan_guard's checks."""
    calls = []
    real = torch.isfinite
    monkeypatch.setattr(torch, "isfinite", lambda t: calls.append(1) or real(t))
    return calls


def test_a_model_call_is_checked_once_not_per_attention_call(sa, isfinite_calls):
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)
    out, runs = model_call(override, q, k, v, calls=5)
    assert runs == 1 and len(isfinite_calls) == 1
    assert (override.stats.sage, override.stats.fallbacks, override.stats.reruns) == (5, {}, 0)
    assert (override.in_model_call, override.pending, override.each_call) == (False, None, False)
    override(reference, q, k, v, 4)  # a call outside a model call is checked on its own
    assert len(isfinite_calls) == 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_model_call_runs_again_with_each_call_checked(sa, caplog, value):
    """The third attention call of each model call gives a NaN / inf: the model call's result and
    counts are dropped, it runs again with that call on the original attention, and the rest of the
    run checks each call."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=every_nth(3, value)), None, True, False)
    with caplog.at_level(logging.INFO):
        override.start_run()
        out, runs = model_call(override, q, k, v)
        assert runs == 2 and torch.isfinite(out).all()
        assert torch.equal(out[2], reference(q, k, v, 4))  # the poisoned call ran the original attention
        assert (override.stats.sage, override.stats.fallbacks, override.stats.reruns) == (2, {"non-finite output": 1}, 1)
        assert override.each_call
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings[0] == ("[BCNodes] Patch Sage Attention: a NaN or inf in this model call's attention: it runs again "
                               "with each attention call checked, and so does the rest of this run")
        out, runs = model_call(override, q, k, v)  # the run's next model call: checked call by call, run once
        assert runs == 1 and torch.isfinite(out).all()
        assert (override.stats.sage, override.stats.fallbacks, override.stats.reruns) == (4, {"non-finite output": 2}, 1)
        override.end_run()
        assert caplog.records[-1].getMessage() == (
            "[BCNodes] Patch Sage Attention: run summary: 6 attention calls, 4 ran stand-in, 2 ran the original "
            "attention (non-finite output: 2); 1 model call ran again with each attention call checked (non-finite output)")
    assert not override.each_call  # the next run starts deferred again


def test_a_model_call_still_non_finite_after_the_rerun_is_not_sages(sa, caplog):
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=every_nth(3, float("nan"))), None, True, False)
    with caplog.at_level(logging.WARNING):
        out, runs = model_call(override, q, k, v, after=lambda out: out * float("nan"))
    assert runs == 2 and torch.isnan(out).all()
    assert caplog.records[-1].getMessage() == (
        "[BCNodes] Patch Sage Attention: the model call still gives a NaN or inf with each attention call checked: "
        "it does not come from SageAttention")


def test_a_model_call_that_raises_leaves_nothing_pending(sa):
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)

    def executor():
        override(reference, q, k, v, 4)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        override.apply_model(executor)
    assert (override.in_model_call, override.pending) == (False, None)


def test_the_model_calls_sum_is_allocated_before_the_model_and_added_to_in_place(sa):
    """A model whose forward compiles its allocations (ComfyUI's malloc graph) takes back each block's allocations
    at the block's end: the sum the attention calls of different blocks share is allocated by the wrapper, before
    the model runs, on its input's device, and never replaced."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)
    seen = []

    def executor(x):
        seen.append(override.pending)
        for _ in range(3):
            override(reference, q, k, v, 4)
            seen.append(override.pending)
        return torch.zeros(1)

    override.apply_model(executor, q)
    first = seen[0]
    assert first is not None and first.dtype == torch.float32 and first.shape == () and first.device == q.device
    assert all(s is first for s in seen) and first.item() != 0.0  # one tensor, the outputs' sums added into it
    assert (override.in_model_call, override.pending) == (False, None)


def test_a_model_call_without_a_tensor_checks_each_attention_call(sa, isfinite_calls):
    """No tensor among the wrapper's arguments: no device to allocate the sum on before the model runs, so each
    call is checked on its own; none allocates a sum inside the model."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)

    def executor():
        assert override.pending is None
        return torch.stack([override(reference, q, k, v, 4) for _ in range(3)])

    override.apply_model(executor)
    assert len(isfinite_calls) == 3 and override.stats.sage == 3


def test_the_check_sums_in_fp32_so_large_fp16_outputs_pass(sa):
    """An fp16 output of finite values whose fp16 sum would overflow is not taken for a NaN or inf."""
    def large(q, k, v, **kw):
        return torch.full_like(sdpa_kernel(q, k, v, **kw), 60000.0)

    q, k, v = qkv(False, dtype=torch.float16)
    assert torch.isinf(torch.full((2, 96, 256), 60000.0, dtype=torch.float16).sum())
    override = sa.SageOverride(active(sa, call=large), None, True, False)
    override(reference, q, k, v, 4)
    model_call(override, q, k, v)
    assert (override.stats.sage, override.stats.fallbacks, override.stats.reruns) == (4, {}, 0)


# The Triton cache folder: the node's Triton code compiles there, during its own calls only.

def env_at_call(seen, raises=False):
    def kernel(*args, **kw):
        seen.append(os.environ.get("TRITON_CACHE_DIR"))
        if raises:
            raise RuntimeError("boom")
        return sdpa_kernel(*args, **kw)
    return kernel


@pytest.mark.parametrize("before", [None, "/theirs"])
def test_kernel_call_sets_the_triton_cache_for_its_call_only(sa, monkeypatch, before):
    if before is None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("TRITON_CACHE_DIR", before)
    q, k, v = qkv(True)
    seen = []
    a = dataclasses.replace(active(sa, call=env_at_call(seen)), triton_cache="/cache")
    sa.kernel_call(a, q, k, v, "HND", None)
    assert seen == ["/cache"] and os.environ.get("TRITON_CACHE_DIR") == before
    with pytest.raises(RuntimeError, match="boom"):
        sa.kernel_call(dataclasses.replace(a, call=env_at_call(seen, raises=True)), q, k, v, "HND", None)
    assert seen[-1] == "/cache" and os.environ.get("TRITON_CACHE_DIR") == before
    # no Triton code in the call (per_warp's CUDA quantization), or no folder: the environment is left alone
    per_warp = dataclasses.replace(a, kwargs=dict(a.kwargs, qk_quant_gran="per_warp"))
    sa.kernel_call(per_warp, q, k, v, "HND", None)
    sa.kernel_call(dataclasses.replace(a, triton_cache=None), q, k, v, "HND", None)
    assert seen[-2:] == [before, before]


def test_which_calls_run_triton_code_and_the_kernel_line(sa):
    a = dataclasses.replace(active(sa), triton_cache="/cache")  # per_thread
    assert a.uses_triton and a.describe().endswith("sageattention 2.2.0, Triton cache /cache")
    per_warp = dataclasses.replace(a, kwargs=dict(a.kwargs, qk_quant_gran="per_warp"))
    assert not per_warp.uses_triton and per_warp.describe().endswith("sageattention 2.2.0")
    triton = sa.KERNELS["sageattn_qk_int8_pv_fp16_triton"]
    assert dataclasses.replace(a, kernel=triton, kwargs=triton.arguments(None)).uses_triton
    assert not dataclasses.replace(a, triton_cache=None).describe().endswith("/cache")


@pytest.mark.parametrize("env", ["/workspace/triton", None, ""])
def test_the_triton_cache_folder_is_triton_cache_dir_when_set_else_the_user_folder(sa, comfy_folders, monkeypatch, env):
    """triton_cache on, for Patch Sage Attention and Kandinsky Image Upscale: the folder TRITON_CACHE_DIR names, as
    Triton reads it, when it is set; unset or empty (no folder), ComfyUI's user/BCNodes/triton_cache."""
    if env is None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("TRITON_CACHE_DIR", env)
    assert sa.triton_cache_folder() == (env or os.path.join(comfy_folders, "user", "BCNodes", "triton_cache"))


def test_resolve_carries_the_triton_cache_into_the_test_call(sa, fake_gpu, monkeypatch):
    probed = []
    monkeypatch.setattr(sa, "probe", lambda active, device: probed.append(active.triton_cache))
    got = sa.resolve("auto", "auto", torch.device("cuda", 0), "/cache")
    assert got.triton_cache == "/cache" and probed == ["/cache"]


# LSE calls: SageOverride.attend_with_lse, for a caller that combines key groups by their log-sum-exp.

def lse_reference(q, k, v, heads, skip_reshape, scale=None, bias=None):
    """attend_with_lse's contract written out in float32: q, k, v as (B, H, N, D); logits q·k·scale
    (scale 1 / sqrt(head_dim) by default), plus `bias`, one value per key; lse = max + log(sum(exp(
    logits - max))) over the keys, (B, H, N); out = exp(logits - lse)·v in float32, the heads split in
    the call's token layout ((B, H, N, D) with skip_reshape, else (B, N, H, D))."""
    if not skip_reshape:
        b, _, inner = q.shape
        q, k, v = (t.reshape(b, -1, heads, inner // heads).transpose(1, 2) for t in (q, k, v))
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    logits = (q.float() @ k.float().transpose(-2, -1)) * scale
    if bias is not None:
        logits = logits + bias
    top = logits.amax(dim=-1, keepdim=True)
    lse = top + (logits - top).exp().sum(dim=-1, keepdim=True).log()
    out = (logits - lse).exp() @ v.float()
    return (out if skip_reshape else out.transpose(1, 2)), lse.squeeze(-1)


def test_lse_support_follows_the_official_code(sa):
    """sageattention/core.py's fp16 CUDA, fp8 CUDA and Triton functions take return_lse;
    sageattn3_blackwell takes it in **kwargs and returns its output alone."""
    assert {mode: kernel.supports_lse for mode, kernel in sa.KERNELS.items()} == {
        "sageattn_qk_int8_pv_fp16_cuda": True, "sageattn_qk_int8_pv_fp16_triton": True, "sageattn_qk_int8_pv_fp8_cuda": True,
        "sageattn_qk_int8_pv_fp8_cuda++": True, "sageattn3 (experimental)": False}


@pytest.mark.parametrize("skip_reshape", [False, True])
@pytest.mark.parametrize("scale", [None, 0.05])
@pytest.mark.parametrize("kv_n", [96, 40])
def test_attend_with_lse_gives_the_output_and_its_lse(sa, skip_reshape, scale, kv_n):
    q, k, v = qkv(skip_reshape, kv_n=kv_n)
    override = sa.SageOverride(active(sa), None, True, False)
    kwargs = {} if scale is None else {"scale": scale}
    out, lse = override.attend_with_lse(q, k, v, 4, skip_reshape=skip_reshape, transformer_options={}, **kwargs)
    want_out, want_lse = lse_reference(q, k, v, 4, skip_reshape, scale)
    assert out.shape == want_out.shape == ((2, 4, 96, 64) if skip_reshape else (2, 96, 4, 64)) and out.dtype == q.dtype
    assert lse.shape == (2, 4, 96) and lse.dtype == torch.float32
    torch.testing.assert_close(out.float(), want_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, want_lse, atol=1e-5, rtol=1e-5)
    assert (override.stats.sage, override.stats.lse, override.stats.fallbacks) == (0, 1, {})


@pytest.mark.parametrize("skip_reshape", [False, True])
@pytest.mark.parametrize("bias", [0.0, -1.3])
def test_key_groups_combined_by_their_lse_equal_one_call(sa, skip_reshape, bias):
    """The contract the caller relies on: the keys split into two groups, one LSE call each, the second
    group's LSE plus a logit bias, combined in float32 (lse = logaddexp of the groups' LSEs, out = the
    groups' outputs weighted by exp(group lse - lse)), equal one call over all keys with that bias on
    the second group's keys; fp16 inputs, within fp16's rounding of the groups' outputs."""
    q, k, v = qkv(skip_reshape, dtype=torch.float16)
    tokens = 2 if skip_reshape else 1
    override = sa.SageOverride(active(sa), None, True, False)
    groups = [override.attend_with_lse(q, k_group, v_group, 4, skip_reshape=skip_reshape)
              for k_group, v_group in zip(k.split((40, 56), tokens), v.split((40, 56), tokens))]
    lses = (groups[0][1], groups[1][1] + bias)
    lse = torch.logaddexp(*lses)
    weights = [torch.exp(group_lse - lse) for group_lse in lses]  # (B, H, N)
    out = sum(group_out.float() * (w if skip_reshape else w.transpose(1, 2)).unsqueeze(-1)
              for (group_out, _), w in zip(groups, weights))
    key_bias = torch.zeros(96)
    key_bias[40:] = bias
    want_out, want_lse = lse_reference(q, k, v, 4, skip_reshape, bias=key_bias)
    torch.testing.assert_close(lse, want_lse, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out, want_out, atol=1e-3, rtol=1e-3)
    assert (override.stats.lse, override.stats.fallbacks) == (2, {})


def test_return_lse_reaches_the_kernel_only_when_asked(sa):
    """A plain call's kernel arguments carry no return_lse at all; an LSE call's are the same plus return_lse=True."""
    seen = []

    def kernel(*args, **kw):
        seen.append(kw)
        return sdpa_kernel(*args, **kw)

    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=kernel), None, True, False)
    override(reference, q, k, v, 4)
    override.attend_with_lse(q, k, v, 4)
    assert "return_lse" not in seen[0] and seen[1] == {**seen[0], "return_lse": True}


@pytest.mark.parametrize("case", [c for c in declined_cases() if c[1] != "sageattn3 (experimental)"],  # sageattn3: no LSE
                         ids=lambda c: c[0])
def test_attend_with_lse_declines_what_a_plain_call_declines(sa, case):
    _, mode, device_type, (q, k, v), kwargs, reason = case
    kernel_calls = []

    def kernel(*args, **kw):
        kernel_calls.append(1)
        return sdpa_kernel(*args, **kw)

    override = sa.SageOverride(active(sa, mode, kernel, device_type), None, True, False)
    assert override.attend_with_lse(q, k, v, 2 if reason == "head_dim 256" else 4, transformer_options={}, **kwargs) == reason
    assert kernel_calls == [] and override.stats.fallbacks == {reason: 1}
    assert (override.stats.sage, override.stats.lse) == (0, 0)


@pytest.mark.parametrize("mode, quant, offset, reason", [
    (None, "per_thread", 2**32, "offsets past 2**32"),
    (None, "per_warp", 2**32, "offsets past 2**32"),
    ("sageattn_qk_int8_pv_fp16_triton", None, 2**31, "offsets past 2**31"),
])
def test_attend_with_lse_declines_offsets_past_the_kernels_indexing(sa, monkeypatch, mode, quant, offset, reason):
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: offset)
    calls = []
    kernel = sa.KERNELS[mode or sa.AUTO]
    a = sa.Active(kernel, "stand-in", recording(calls), kernel.arguments(quant), "CPU", (8, 6), "2.2.0", device_type="cpu")
    override = sa.SageOverride(a, None, True, False)
    assert override.attend_with_lse(*qkv(False), 4) == reason
    assert calls == [] and override.stats.fallbacks == {reason: 1} and override.stats.lse == 0


def test_a_kernel_without_lse_is_never_called(sa, caplog):
    """sageattn3 gives no LSE: every LSE call goes back to its caller, checked before any other reason
    (a custom scale, which sageattn3 declines too), counted and logged once per run."""
    calls = []

    def kernel(*args, **kw):
        calls.append(1)
        return hnd_kernel(*args, **kw)

    q, k, v = qkv(True)
    override = sa.SageOverride(active(sa, "sageattn3 (experimental)", kernel), None, True, False)
    with caplog.at_level(logging.INFO):
        assert override.attend_with_lse(q, k, v, 4, skip_reshape=True) == "no LSE from this kernel"
        assert override.attend_with_lse(q, k, v, 4, skip_reshape=True, scale=0.1) == "no LSE from this kernel"
    assert calls == [] and override.stats.fallbacks == {"no LSE from this kernel": 2} and override.stats.lse == 0
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(logging.INFO, (
        "[BCNodes] Patch Sage Attention: original attention for q (2, 4, 96, 64) bfloat16: no LSE from this kernel; "
        "logged once per run, counted in the run summary"))]


def test_an_lse_kernel_error_goes_back_to_the_caller_and_is_a_warning(sa, caplog):
    def broken(*args, **kw):
        raise RuntimeError("no kernel image is available for execution on the device")

    override = sa.SageOverride(active(sa, call=broken), None, True, False)
    with caplog.at_level(logging.INFO):
        assert override.attend_with_lse(*qkv(False), 4) == "kernel error RuntimeError"
    assert override.stats.fallbacks == {"kernel error RuntimeError": 1} and override.stats.lse == 0
    record = caplog.records[-1]
    assert record.levelno == logging.WARNING and "no kernel image" in record.getMessage()


def lse_poisoned(where, n=1):
    """A kernel whose every n-th call gives a NaN in its output (`where` "out") or its LSE ("lse")."""
    calls = []

    def kernel(*args, **kw):
        calls.append(1)
        result = sdpa_kernel(*args, **kw)
        if len(calls) % n == 0:
            poisoned = result[0 if where == "out" else 1]
            poisoned[(0,) * poisoned.ndim] = float("nan")
        return result
    return kernel


@pytest.mark.parametrize("where", ["out", "lse"])
def test_nan_guard_checks_an_lse_call_and_its_lse(sa, isfinite_calls, where):
    q, k, v = qkv(False)
    guarded = sa.SageOverride(active(sa, call=lse_poisoned(where)), None, True, False)
    assert guarded.attend_with_lse(q, k, v, 4) == "non-finite output" and len(isfinite_calls) == 1
    assert (guarded.stats.lse, guarded.stats.fallbacks) == (0, {"non-finite output": 1})
    unguarded = sa.SageOverride(active(sa, call=lse_poisoned(where)), None, False, False)
    out, lse = unguarded.attend_with_lse(q, k, v, 4)
    assert torch.isnan(out if where == "out" else lse).any() and unguarded.stats.lse == 1


@pytest.mark.parametrize("where", ["out", "lse"])
def test_a_non_finite_lse_call_runs_its_model_call_again(sa, isfinite_calls, where):
    """Inside a model call an LSE call's sums wait for the call's end; a NaN in the third LSE call's
    output or LSE drops the model call's counts (its LSE calls' too) and runs it again with each
    call checked, that call going back to its caller."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=lse_poisoned(where, 3)), None, True, False)
    runs, results = [], []

    def executor(x):
        runs.append(1)
        results[:] = [override.attend_with_lse(q, k, v, 4) for _ in range(3)]
        return torch.zeros(1)

    override.apply_model(executor, q)
    assert len(runs) == 2 and isinstance(results[0], tuple) and isinstance(results[1], tuple)
    assert results[2] == "non-finite output"
    assert (override.stats.lse, override.stats.fallbacks, override.stats.reruns) == (2, {"non-finite output": 1}, 1)
    assert len(isfinite_calls) == 1 + 3 + 1  # the first pass's total, each call of the rerun, the rerun's output


def test_an_lse_call_past_int32_offsets_runs_per_warp(sa, monkeypatch, caplog):
    """thu-ml/SageAttention#386 holds for LSE calls too: per_thread past 2**31 runs per_warp, counted
    with the plain calls' switches and logged once per run."""
    monkeypatch.setattr(sa, "max_offset", lambda *tensors: 2**31)
    calls = []
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa, call=recording(calls)), None, True, False)
    with caplog.at_level(logging.INFO):
        out, lse = override.attend_with_lse(q, k, v, 4)
        override(reference, q, k, v, 4)
    torch.testing.assert_close(lse, lse_reference(q, k, v, 4, False)[1], atol=1e-5, rtol=1e-5)
    assert calls == ["per_warp", "per_warp"] and override.active.kwargs["qk_quant_gran"] == "per_thread"
    assert (override.stats.sage, override.stats.lse, override.stats.per_warp) == (1, 1, 2)
    assert len([r for r in caplog.records if "per_warp for q" in r.getMessage()]) == 1
    assert override.stats.summary("stand-in") == (
        "[BCNodes] Patch Sage Attention: run summary: 2 attention calls, 2 ran stand-in (1 of them with LSE, key groups "
        "their caller combines; 2 of them per_warp: offsets past 2**31), 0 ran the original attention")


@pytest.mark.parametrize("sage, lse, per_warp, ran", [
    (3, 0, 0, "3 ran k"),
    (3, 0, 1, "3 ran k (1 of them per_warp: offsets past 2**31)"),
    (1, 2, 0, "3 ran k (2 of them with LSE, key groups their caller combines)"),
    (0, 3, 2, "3 ran k (3 of them with LSE, key groups their caller combines; 2 of them per_warp: offsets past 2**31)"),
])
def test_run_summary_lines(sa, sage, lse, per_warp, ran):
    stats = sa.RunStats(False)
    stats.sage, stats.lse, stats.per_warp, stats.fallbacks = sage, lse, per_warp, {"mask": 2}
    assert stats.summary("k") == (
        f"[BCNodes] Patch Sage Attention: run summary: 5 attention calls, {ran}, 2 ran the original attention (mask: 2)")


def test_a_run_of_lse_calls_ran_the_kernel(sa, caplog):
    """The run's end counts LSE calls with the calls that ran the kernel: a run of LSE calls alone is
    no warning; the counts start fresh after it."""
    q, k, v = qkv(False)
    override = sa.SageOverride(active(sa), None, True, False)
    with caplog.at_level(logging.INFO):
        override.start_run()
        for _ in range(2):
            override(reference, q, k, v, 4)
        for _ in range(3):
            override.attend_with_lse(q, k, v, 4)
        override.attend_with_lse(q, k, v, 4, mask=torch.zeros(2, 1, 96))
        override.end_run()
        summary = caplog.records[-1]
        assert summary.levelno == logging.INFO and summary.getMessage() == (
            "[BCNodes] Patch Sage Attention: run summary: 6 attention calls, 5 ran stand-in (3 of them with LSE, key "
            "groups their caller combines), 1 ran the original attention (mask: 1)")
        override.start_run()
        for _ in range(4):
            override.attend_with_lse(q, k, v, 4)
        override.end_run()
        summary = caplog.records[-1]
        assert summary.levelno == logging.INFO and summary.getMessage() == (
            "[BCNodes] Patch Sage Attention: run summary: 4 attention calls, 4 ran stand-in (4 of them with LSE, key "
            "groups their caller combines), 0 ran the original attention")
    assert (override.stats.sage, override.stats.lse, override.stats.fallbacks) == (0, 0, {})
