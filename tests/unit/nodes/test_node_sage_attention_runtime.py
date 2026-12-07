"""Patch Sage Attention on ComfyUI core, in this process (comfy_runtime). No SageAttention kernel runs here (no GPU): the
kernel is a stand-in, torch SDPA with SageAttention's call signature, in an Active whose device type is the one the
tensors are on (the kernel path runs) or another (every call is declined).

Core's entry points, called the way the models call them, reach the override: Qwen-Image's optimized_attention_masked
with (B, H, N, D) and skip_reshape, with and without its text mask; Wan's self-attention with
AttentionTensorContainers; Wan's image cross-attention with low_precision_attention=False; Wan's audio attention with
skip_output_reshape. A call the kernel takes matches core's own attention, a declined one is core's own result.

Through ComfyUI's executor: UNETLoader (a tiny Wan 2.1 T2V, one block) -> Model Compute Dtype bf16 -> Patch Sage
Attention -> KSampler (2 steps, cfg 1: 2 attention calls per step). With the kernel path every call runs the stand-in
and the run summary says so; with every call declined the summary is a warning naming the reason, and the latent is
bit-identical to mode "disabled"; the real check stops the run with the node's error where SageAttention cannot run
(no sageattention, or no CUDA under --cpu), and patches the model where it runs. The node's check (libs/sage_attention
resolve) is replaced by the stand-in with monkeypatch."""

import logging

import pytest

from _prompt import N


def kernel(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=None, **kwargs):
    """The SageAttention kernel's stand-in: torch SDPA with its call signature."""
    import torch.nn.functional as F

    if tensor_layout == "NHD":
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=sm_scale).to(q.dtype)
    return out.transpose(1, 2) if tensor_layout == "NHD" else out


def stand_in(lib, device_type):
    return lib.Active(lib.KERNELS[lib.AUTO], "stand-in", kernel, {}, "CPU", (0, 0), "test", device_type=device_type)


def close(a, b):
    import torch

    return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=2e-2, rtol=2e-2)


@pytest.fixture(scope="module")
def lib(bcnodes):
    return bcnodes["libs.sage_attention"]


@pytest.fixture(scope="module")
def entry_points(lib):
    """Core's entry points called without and with the override -> SimpleNamespace(qwen: [no mask, override] then
    [text mask, override], wan_self, wan_img, wan_audio: [core, override], override)."""
    import types

    import comfy.ldm.modules.attention as attention
    import torch

    override = lib.SageOverride(stand_in(lib, "cpu"), None, True, False)
    patched = {"optimized_attention_override": override}
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 4, 96, 128, dtype=torch.float16) for _ in range(3))  # Qwen: (B, H, N, D)
    text_mask = torch.zeros(1, 1, 96, dtype=torch.float16)
    text_mask[..., 80:] = -65504.0
    qwen = [attention.optimized_attention_masked(q, k, v, 4, mask, transformer_options=to, skip_reshape=True)
            for mask in (None, text_mask) for to in ({}, patched)]
    b, s, n, d = 1, 64, 2, 128
    wq, wk, wv = (torch.randn(b, s, n * d, dtype=torch.float16) for _ in range(3))  # Wan: (B, N, H*D)
    wan_self = [attention.optimized_attention(*(attention.AttentionTensorContainer(t.clone()) for t in (wq, wk, wv)),
                                              heads=n, transformer_options=to) for to in ({}, patched)]
    kimg, vimg = (torch.randn(b, 257, n * d, dtype=torch.float16) for _ in range(2))
    wan_img = [attention.optimized_attention(wq, kimg, vimg, heads=n, transformer_options=to, low_precision_attention=False)
               for to in ({}, patched)]
    aq, ak, av = (torch.randn(4, n, 16, d, dtype=torch.float16) for _ in range(3))
    wan_audio = [attention.optimized_attention(aq, ak, av, heads=n, skip_reshape=True, skip_output_reshape=True,
                                               transformer_options=to) for to in ({}, patched)]
    return types.SimpleNamespace(qwen=qwen, wan_self=wan_self, wan_img=wan_img, wan_audio=wan_audio, override=override)


def test_qwen_image_call_hnd_skip_reshape_runs_the_kernel_and_matches_core_attention(entry_points):
    assert close(entry_points.qwen[0], entry_points.qwen[1]), (entry_points.qwen[0].shape, entry_points.qwen[1].shape)


def test_qwen_image_call_with_its_text_mask_is_core_own_result(entry_points):
    import torch

    assert torch.equal(entry_points.qwen[2], entry_points.qwen[3])


def test_wan_self_attention_attention_tensor_containers_runs_the_kernel_and_matches_core(entry_points):
    assert close(entry_points.wan_self[0], entry_points.wan_self[1])


def test_wan_image_cross_attention_low_precision_attention_false_is_core_own_result(entry_points):
    import torch

    assert torch.equal(entry_points.wan_img[0], entry_points.wan_img[1])


def test_wan_audio_attention_skip_output_reshape_runs_the_kernel_and_matches_core(entry_points):
    assert close(entry_points.wan_audio[0], entry_points.wan_audio[1])


def test_the_entry_points_counted_3_kernel_calls_2_declined(entry_points):
    """The two declined: the mask and low precision."""
    stats = entry_points.override.stats
    assert (stats.sage, stats.fallbacks) == (3, {"mask": 1, "low_precision_attention=False": 1})


@pytest.fixture(scope="module")
def sampled(lib, comfy_runtime, tiny_wan):
    """KSampler on the patched tiny Wan in four modes -> {name: (the latent or None, our console lines with their
    levels, the run's execution errors)}: disabled, the stand-in on the model's device ("ran"), the stand-in on another
    device ("declined"), the real check ("real"); and "other": that other device's type."""
    import comfy.model_management

    kept = tiny_wan("tiny_sage_wan.safetensors")

    def prompt(mode):
        return {
            "1": N("UNETLoader", unet_name="tiny_sage_wan.safetensors", weight_dtype="default"),
            "7": N("ModelComputeDtype", model=["1", 0], dtype="bf16"),  # the kernels take half only; --cpu loads fp32
            "2": N("BC_PatchSageAttention", model=["7", 0], mode=mode, qk_quant="auto", nan_guard=True, log_level="once"),
            "3": N("BCTest_WanCond"),
            "4": N("EmptyHunyuanLatentVideo", width=32, height=32, length=1, batch_size=1),
            "5": N("KSampler", model=["2", 0], seed=0, steps=2, cfg=1.0, sampler_name="euler", scheduler="simple",
                   positive=["3", 0], negative=["3", 0], latent_image=["4", 0], denoise=1.0),
            "6": N("BCTest_KeepLatent", samples=["5", 0]),
        }

    def sample(mode, active=None):
        lines = []

        class Ours(logging.Handler):
            def emit(self, record):
                if record.getMessage().startswith(lib.PREFIX):
                    lines.append((record.levelname, record.getMessage()[len(lib.PREFIX) + 1:]))

        handler, root = Ours(), logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        kept.clear()
        try:
            with pytest.MonkeyPatch.context() as mp:
                if active is not None:
                    mp.setattr(lib, "resolve", lambda mode, quant, device, cache=None: active)
                mp.setattr(lib, "_CHECKED", {})  # the node checks once per session; each sample here checks again
                # with a client id the executor sends its execution_error event to the server
                executor, valid = comfy_runtime.run(prompt(mode), extra_data={"client_id": "test"})
        finally:
            root.removeHandler(handler)
            root.setLevel(level)
        errors = [data.get("exception_message", "") for event, data in executor.server.events if event == "execution_error"]
        ran = valid[0] and executor.success
        return (kept[0] if ran and kept else None), lines, errors

    device = comfy.model_management.get_torch_device().type  # where KSampler runs the model
    other = "cpu" if device == "cuda" else "cuda"
    return {"disabled": sample("disabled"), "ran": sample("auto", stand_in(lib, device)),
            "declined": sample("auto", stand_in(lib, other)), "real": sample("auto"), "other": other}


def test_mode_disabled_samples_no_console_line(sampled):
    base, lines, _ = sampled["disabled"]
    assert base is not None
    assert lines == []


def test_kernel_path_the_run_start_names_the_kernel_its_end_counts_4_kernel_calls(sampled):
    assert sampled["ran"][1] == [("INFO", "stand-in [] on CPU (sm_00), sageattention test, nan_guard on"),
                                 ("INFO", "run summary: 4 attention calls, 4 ran stand-in, 0 ran the original attention")]


def test_kernel_path_the_latent_matches_mode_disabled(sampled):
    ran, base = sampled["ran"][0], sampled["disabled"][0]
    assert ran is not None and base is not None
    assert close(ran, base)


def test_every_call_declined_the_summary_is_a_warning_with_the_reason_and_the_latent_is_bit_identical(sampled):
    """... to mode disabled's."""
    import torch

    declined, lines, _ = sampled["declined"]
    base = sampled["disabled"][0]
    assert lines[-1:] == [("WARNING", "run summary: 4 attention calls, 0 ran stand-in, 4 ran the original attention "
                                      f"(not on {sampled['other'].upper()}: 4)")]
    assert declined is not None and base is not None
    assert torch.equal(declined, base)


def test_the_real_check_stops_the_run_where_sageattention_cannot_run_or_patches_the_model_where_it_runs(lib, sampled):
    """Where SageAttention cannot run (no sageattention, or no CUDA under --cpu) the run stops with the node's error,
    which starts with the reason; where it runs the model is patched and the run completes."""
    import comfy.model_management

    real, lines, errors = sampled["real"]
    expected = lib.resolve("auto", "auto", comfy.model_management.get_torch_device())
    if isinstance(expected, str):
        assert real is None
        assert len(errors) == 1 and errors[0].startswith(f"{lib.PREFIX} {expected}."), errors
    else:
        assert real is not None and errors == [], (errors, lines)
