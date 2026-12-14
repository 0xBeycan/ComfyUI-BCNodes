"""SageAttention for one model, as ComfyUI's attention override (Patch Sage Attention).

ComfyUI's attention entry points (`wrap_attn` in comfy/ldm/modules/attention.py: Qwen-Image, Wan,
LTX, Flux and the rest) call `transformer_options["optimized_attention_override"](func, q, k, v,
heads, mask, attn_precision, skip_reshape, skip_output_reshape, **kwargs)` when a model carries one;
`func` is the attention the call would have run. `SageOverride` runs one SageAttention kernel and
gives every call it cannot take, every call whose kernel raises and (nan_guard on) every call whose
output is not finite back to the original attention: the override that was on the model before
it, else `func`. Layouts follow ComfyUI's own attention: `skip_reshape` hands (B, H, N, D) in (HND),
otherwise (B, N, H*D) (NHD); `skip_output_reshape` asks for (B, H, N, D) back, otherwise (B, N, H*D).

nan_guard checks each kernel output through its fp32 sum, NaN or inf when any element is. Inside a
model call (the node's APPLY_MODEL wrapper, `SageOverride.apply_model`) the sums are added up on the
GPU and checked once at the call's end, one GPU sync per model call; a non-finite total runs the
model call again with each attention call checked, and the rest of the run too. A call outside a
model call is checked on its own.

`SageOverride.attend_with_lse` runs the kernel with `return_lse=True` for a caller that splits one
attention call's keys into groups and combines the groups exactly by their log-sum-exp (ComfyUI-
BCVideoNodes' Wan Animate 2 sampler: a logit bias on one key group without a mask, a per-frame
attention loop fused); the caller finds it on the model's override by duck typing. It gives the
output with the heads split and the (B, H, N) float32 natural-log LSE, or the reason it does not take
the call; the checks, the per_warp switch, nan_guard (the LSE's sum too) and the counts are a plain
call's.

Triton code in a kernel's calls (per_thread's quantization, the Triton kernel) compiles into the
node's cache folder (`triton_cache_folder`: TRITON_CACHE_DIR when it is set, else ComfyUI's
user/BCNodes/triton_cache): `kernel_call` sets TRITON_CACHE_DIR for its call only and puts it back
after, so no other code's Triton kernels move to the user folder.

Kernel facts come from the official code, thu-ml/SageAttention 2.2.0 (`sageattention`) and its
`sageattn3` 1.0.0: the compute capabilities each kernel is built for (setup.py), the arguments of
each function, and the integer width each kernel indexes elements in (the CUDA kernels uint32, the
Triton ones int32). Q·K quantization (`qk_quant_gran`) is the node's `qk_quant`: per_thread (the
finest, quantized by a Triton kernel) or per_warp (quantized by a CUDA kernel); the official dispatch
takes per_warp on sm_120 / sm_121 only because Triton did not run there when it was written (PR
#109). Only torch and the standard library at module level; `sageattention` is imported by
`resolve`.
"""

import dataclasses
import importlib
import logging
import os
from typing import Callable, Optional

import torch

PREFIX = "[BCNodes] Patch Sage Attention:"
AUTO = "sageattn_qk_int8_pv_fp16_cuda"
# The node's APPLY_MODEL wrapper (nan_guard's check per model call) on the model clone.
WRAPPER_KEY = "bcnodes_sage_attention"
TRITON_CACHE_ENV = "TRITON_CACHE_DIR"
# The node's qk_quant: auto takes per_thread when its test call passes, else per_warp.
QUANTS = ("auto", "per_thread", "per_warp")
# per_thread's Triton quantization indexes in int32: element offsets from 2**31 on wrap and corrupt
# the output silently (thu-ml/SageAttention#386, measured on an RTX 5090: cosine 0.94 at 110k tokens).
PER_THREAD_BITS = 31
# The probe's floor against torch SDPA: under every kernel's accuracy (INT8 Q·K >= 0.9992 measured on
# an RTX 5090; SageAttention3's FP4 0.9955 in its paper), far over a broken kernel's.
PROBE_MIN_COSINE = 0.98


@dataclasses.dataclass(frozen=True)
class Kernel:
    """One SageAttention function the node offers, as the official code defines it."""
    mode: str                    # the node's combo value
    package: str                 # distribution and import name
    function: str                # the function in `package`
    capabilities: tuple          # compute capabilities the official build compiles it for
    kwargs: tuple = ()           # fixed keyword arguments, (name, value) pairs
    takes_quant: bool = False    # takes qk_quant_gran (per_thread / per_warp)
    index_bits: Optional[int] = None  # elements indexed in uint32 (32) or int32 (31); None: not read from its code
    hnd_only: bool = False       # takes (B, H, N, D) only, no tensor_layout argument
    max_head_dim: int = 128      # larger head dims raise in the kernel
    takes_scale: bool = True     # takes sm_scale; sageattn3 fixes the scale at 1 / sqrt(head_dim)
    triton: bool = False         # a Triton kernel, compiled on its first call
    supports_lse: bool = True    # return_lse=True gives (o, lse); sageattn3 takes it in **kwargs and gives o alone

    def arguments(self, quant):
        kwargs = dict(self.kwargs)
        if self.takes_quant:
            kwargs["qk_quant_gran"] = quant
        return kwargs


# setup.py's SUPPORTED_ARCHS; the _qattn_sm80 module (the fp16 CUDA kernel) is built for each of them.
_SM80_BUILD = ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (12, 1))
# The _qattn_sm89 module (the fp8 CUDA kernels) is built for 8.9 and newer.
_SM89_BUILD = ((8, 9), (9, 0), (10, 0), (12, 0), (12, 1))
# The official dispatch: "triton kernel is currently not usable on sm120" (and sm121).
_TRITON = ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0))
# sageattn3's setup.py: sm_100a, sm_120a, sm_121a.
_SM100_BUILD = ((10, 0), (12, 0), (12, 1))

# Index widths: csrc/qattn and csrc/fused take uint32 strides and offsets; sageattention/triton
# computes offsets from int32 program ids and aranges.
# LSE: sageattention/core.py's fp16 CUDA, fp8 CUDA and Triton functions take return_lse and return
# (o, lse / 1.44269504 + lse_correction * sm_scale) with smooth_k, the natural-log logsumexp of
# q·k·sm_scale over the keys, [batch, num_qo_heads, qo_len] float32; sageattention3_blackwell/
# sageattn3/api.py's sageattn3_blackwell takes **kwargs and returns o alone.
KERNELS = {k.mode: k for k in (
    Kernel("sageattn_qk_int8_pv_fp16_cuda", "sageattention", "sageattn_qk_int8_pv_fp16_cuda", _SM80_BUILD,
           kwargs=(("pv_accum_dtype", "fp32"), ("smooth_k", True)), takes_quant=True, index_bits=32),
    Kernel("sageattn_qk_int8_pv_fp16_triton", "sageattention", "sageattn_qk_int8_pv_fp16_triton", _TRITON,
           kwargs=(("smooth_k", True),), index_bits=31, triton=True),
    # SageAttention2: fp8 PV accumulated in fp32 into an fp32 buffer
    Kernel("sageattn_qk_int8_pv_fp8_cuda", "sageattention", "sageattn_qk_int8_pv_fp8_cuda", _SM89_BUILD,
           kwargs=(("pv_accum_dtype", "fp32+fp32"), ("smooth_k", True)), takes_quant=True, index_bits=32),
    # SageAttention2++: fp16 accumulation into the fp32 buffer, what the official sageattn picks on sm_89 / sm_12x
    Kernel("sageattn_qk_int8_pv_fp8_cuda++", "sageattention", "sageattn_qk_int8_pv_fp8_cuda", _SM89_BUILD,
           kwargs=(("pv_accum_dtype", "fp32+fp16"), ("smooth_k", True)), takes_quant=True, index_bits=32),
    Kernel("sageattn3 (experimental)", "sageattn3", "sageattn3_blackwell", _SM100_BUILD,
           kwargs=(("per_block_mean", True),), hnd_only=True, max_head_dim=255, takes_scale=False, supports_lse=False),
)}
MODES = ("disabled", "auto") + tuple(KERNELS)


@dataclasses.dataclass(frozen=True)
class Active:
    """The kernel resolved for one device: the function, its arguments, what it was checked on."""
    kernel: Kernel
    label: str                   # the mode as the logs name it ("auto (sageattn_qk_int8_pv_fp16_cuda)")
    call: Callable
    kwargs: dict
    device_name: str
    capability: tuple
    version: str
    device_type: str = "cuda"
    note: str = ""               # why per_thread was refused when auto took per_warp
    triton_cache: Optional[str] = None  # the folder its Triton code compiles into; None: Triton's own

    @property
    def uses_triton(self):
        """Triton code runs in its calls: the Triton kernel, or per_thread's quantization."""
        return self.kernel.triton or self.kwargs.get("qk_quant_gran") == "per_thread"

    def describe(self):
        args = ", ".join(f"{k}={v}" for k, v in self.kwargs.items())
        cache = f", Triton cache {self.triton_cache}" if self.uses_triton and self.triton_cache else ""
        return (f"{self.label} [{args}] on {self.device_name} (sm_{self.capability[0]}{self.capability[1]}), "
                f"{self.kernel.package} {self.version}" + (f" ({self.note})" if self.note else "") + cache)


def _installed(package):
    """The installed version of `package`, None when it is not installed."""
    import importlib.metadata

    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _sm(capabilities):
    return ", ".join(f"sm_{major}{minor}" for major, minor in capabilities)


def resolve(mode, quant, device, triton_cache=None):
    """-> Active, or the reason (a str) the model keeps ComfyUI's attention. `mode` is a kernel
    mode or "auto" (the fp16-PV CUDA kernel, the most accurate one; never triton, fp8 or
    sageattn3); `quant` one of QUANTS, for the kernels that take qk_quant_gran (auto: per_thread,
    then per_warp); `triton_cache` the folder its Triton code compiles into (the test call's too).
    Checks the package, its version, the GPU's compute capability, then runs one small test call on
    the device per quantization tried."""
    kernel = KERNELS[AUTO if mode == "auto" else mode]
    label = f"auto ({kernel.mode})" if mode == "auto" else mode
    version = _installed(kernel.package)
    if version is None:
        return f"{label}: {kernel.package} is not installed"
    if kernel.package == "sageattention" and int(version.split(".", 1)[0]) < 2:
        return (f"{label}: sageattention {version} is a 1.x release (the plain PyPI package, known to give black "
                "images); install a SageAttention 2.2.x wheel built for this torch and CUDA")
    try:
        call = getattr(importlib.import_module(kernel.package), kernel.function)
    except Exception as e:  # a compiled extension fails to import in many ways (missing libs, ABI)
        return f"{label}: {kernel.package} {version} has no usable {kernel.function} ({type(e).__name__}: {e})"
    if device.type != "cuda" or not torch.cuda.is_available():
        return f"{label}: the model runs on {device}, not on a CUDA GPU"
    capability = tuple(torch.cuda.get_device_capability(device))
    name = torch.cuda.get_device_name(device)
    if capability not in kernel.capabilities:
        return f"{label}: does not run on {name} (sm_{capability[0]}{capability[1]}); it runs on {_sm(kernel.capabilities)}"
    if not kernel.takes_quant:
        quants = (None,)
    else:
        quants = ("per_thread", "per_warp") if quant == "auto" else (quant,)
    refused = []
    for gran in quants:
        active = Active(kernel, label, call, kernel.arguments(gran), name, capability, version, note="; ".join(refused),
                        triton_cache=triton_cache)
        reason = probe(active, device)
        if reason is None:
            return active
        refused.append(f"{gran} refused: {reason}" if gran else reason)
    return f"{label}: " + "; ".join(refused)


# Patch Sage Attention's checks, one per (mode, qk_quant, device, Triton cache) per ComfyUI session:
# the Active, or the message the node stops with.
_CHECKED = {}


def checked(mode, quant, device, triton_cache=None):
    """resolve() once per session for these arguments: -> Active, else RuntimeError(failure_message)."""
    key = (mode, quant, str(device), triton_cache)
    if key not in _CHECKED:
        active = resolve(mode, quant, device, triton_cache)
        _CHECKED[key] = failure_message(active, mode, device) if isinstance(active, str) else active
    if isinstance(_CHECKED[key], str):
        raise RuntimeError(_CHECKED[key])
    return _CHECKED[key]


def failure_message(reason, mode, device):
    """The error for `resolve`'s reason: what to change when the mode cannot run on this device, and
    when SageAttention 2.2 is missing, too old, broken or without kernels for this GPU, the
    environment, the prebuilt wheels and the way to install one (libs/sage_wheels.install_advice)."""
    kernel = KERNELS[AUTO if mode == "auto" else mode]
    device = torch.device(device)
    head = f"{PREFIX} {reason}."
    if device.type != "cuda":
        return f"{head} SageAttention runs on CUDA GPUs only: set mode to disabled for this model."
    capability = tuple(torch.cuda.get_device_capability(device)) if torch.cuda.is_available() else None
    if capability is not None and capability not in kernel.capabilities:
        return f"{head} Set mode to a kernel this GPU runs (the Modes table in docs/guide/model.md), or to disabled."
    if kernel.package != "sageattention":
        return (f"{head} sageattn3 is built from SageAttention's sageattention3_blackwell/ (docs/guide/model.md, Install); "
                "or set mode to another kernel.")
    from .sage_wheels import install_advice

    return "\n".join([head] + install_advice("{}.{}".format(*capability) if capability else None))


def probe(active, device):
    """One small call (1, 2, 256, 128) bf16 HND on the device: None when it runs and gives a
    finite output of the right shape within PROBE_MIN_COSINE of torch SDPA, else the reason. A
    wheel without kernels for this GPU, or a kernel that computes garbage on it, fails here, not in
    the middle of a run."""
    gen = torch.Generator(device=device).manual_seed(0)
    q, k, v = (torch.randn(1, 2, 256, 128, device=device, dtype=torch.bfloat16, generator=gen) for _ in range(3))
    try:
        out = kernel_call(active, q, k, v, "HND", None)
    except Exception as e:  # whatever the kernel raises, the model keeps ComfyUI's attention
        return f"its test call on {active.device_name} failed ({type(e).__name__}: {e})"
    if tuple(out.shape) != tuple(q.shape):
        return f"its test call on {active.device_name} returned shape {tuple(out.shape)} for {tuple(q.shape)}"
    if not bool(torch.isfinite(out).all()):
        return f"its test call on {active.device_name} returned non-finite values"
    ref = torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())
    cosine = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    if cosine < PROBE_MIN_COSINE:
        return f"its test call on {active.device_name} is off from torch SDPA (cosine {cosine:.4f}, under {PROBE_MIN_COSINE})"
    return None


def triton_cache_folder():
    """The folder the kernels' Triton code compiles into with triton_cache on (Patch Sage Attention, Kandinsky Image
    Upscale): TRITON_CACHE_DIR's, as Triton reads it, when it is set; else ComfyUI's user/BCNodes/triton_cache. An
    empty TRITON_CACHE_DIR names no folder."""
    from .download import user_file

    return os.environ.get(TRITON_CACHE_ENV) or user_file("triton_cache")


def kernel_call(active, q, k, v, layout, scale, return_lse=False):
    """The kernel on q, k, v already in `layout` ("HND" or "NHD"); with return_lse its (o, lse). When
    its calls run Triton code, TRITON_CACHE_DIR is active.triton_cache for this call only and is put
    back after it (Triton reads it at each compile), so no other Triton kernels compile into that
    folder unless TRITON_CACHE_DIR already named it."""
    if active.triton_cache is None or not active.uses_triton:
        return _kernel(active, q, k, v, layout, scale, return_lse)
    before = os.environ.get(TRITON_CACHE_ENV)
    os.environ[TRITON_CACHE_ENV] = active.triton_cache
    try:
        return _kernel(active, q, k, v, layout, scale, return_lse)
    finally:
        if before is None:
            os.environ.pop(TRITON_CACHE_ENV, None)
        else:
            os.environ[TRITON_CACHE_ENV] = before


def _kernel(active, q, k, v, layout, scale, return_lse):
    kwargs = dict(active.kwargs, return_lse=True) if return_lse else active.kwargs  # return_lse only when asked
    if active.kernel.hnd_only:
        return active.call(q, k, v, is_causal=False, **kwargs)
    return active.call(q, k, v, tensor_layout=layout, is_causal=False, sm_scale=scale, **kwargs)


def max_offset(*tensors):
    """The largest element offset a kernel computes from these tensors' data pointers: the last
    element's, sum((size - 1) * stride). Views into a fused QKV buffer reach it at a third of the
    tokens contiguous tensors need."""
    return max(sum((n - 1) * s for n, s in zip(t.shape, t.stride())) for t in tensors)


def decline(active, q, k, v, heads, mask, attn_precision, skip_reshape, kwargs, offset):
    """Why this call goes to the original attention, None when the kernel takes it. `offset`:
    max_offset(q, k, v)."""
    if kwargs.get("low_precision_attention", True) is False:
        return "low_precision_attention=False"  # core's own flag where sage is known to fail
    if mask is not None:
        return "mask"  # the CUDA kernels take no mask and drop one silently
    if attn_precision == torch.float32:
        return "attn_precision float32"
    if kwargs.get("enable_gqa", False):
        return "enable_gqa"
    if q.device.type != active.device_type:
        return f"not on {active.device_type.upper()}"
    if not q.dtype == k.dtype == v.dtype:
        return "mixed dtypes"
    if q.dtype not in (torch.float16, torch.bfloat16):
        return f"dtype {str(q.dtype).removeprefix('torch.')}"
    head_dim = q.shape[-1] if skip_reshape else q.shape[-1] // heads
    if head_dim > active.kernel.max_head_dim:
        return f"head_dim {head_dim}"
    if not active.kernel.takes_scale and kwargs.get("scale") is not None:
        return "custom scale"
    bits = active.kernel.index_bits
    if bits is not None and offset >= 2**bits:
        return f"offsets past 2**{bits}"  # the kernel's own indexing wraps there
    return None


def attend(active, q, k, v, heads, skip_reshape, skip_output_reshape, scale, return_lse=False):
    """The kernel with ComfyUI's attention layouts in and out. With return_lse the kernel's (o, lse):
    o with the heads split in the call's token layout, (B, H, N, D) with skip_reshape, else (B, N, H, D);
    lse (B, H, N). An hnd_only kernel gives no LSE (supports_lse False), so its transpose never runs then."""
    if skip_reshape:  # (B, H, N, D)
        b, _, _, dim_head = q.shape
        layout = "HND"
    else:  # (B, N, H*D)
        b, _, dim_head = q.shape
        dim_head //= heads
        q, k, v = (t.reshape(b, -1, heads, dim_head) for t in (q, k, v))
        layout = "NHD"
    if active.kernel.hnd_only and layout == "NHD":
        q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        layout = "HND"
    if return_lse:
        return kernel_call(active, q, k, v, layout, scale, return_lse=True)
    out = kernel_call(active, q, k, v, layout, scale)
    if layout == "HND":
        return out if skip_output_reshape else out.transpose(1, 2).reshape(b, -1, heads * dim_head)
    return out.transpose(1, 2) if skip_output_reshape else out.reshape(b, -1, heads * dim_head)


class RunStats:
    """One sampling run's attention calls: how many ran the kernel (plain calls in `sage`, LSE calls
    in `lse`; how many of either per_warp in place of per_thread), how many went to the original
    attention (or an LSE call's caller's) and why, and how many model calls nan_guard ran again. Each
    reason is logged the first time in a run, or on every call (verbose)."""

    def __init__(self, verbose):
        self.verbose = verbose
        self.reset()

    def reset(self):
        self.sage = 0
        self.lse = 0
        self.per_warp = 0
        self.fallbacks = {}
        self.reruns = 0

    def snapshot(self):
        return self.sage, self.lse, self.per_warp, dict(self.fallbacks)

    def restore(self, snapshot):
        """Back to `snapshot`: the calls of a model call whose result was dropped are not counted."""
        self.sage, self.lse, self.per_warp, self.fallbacks = snapshot

    def _log(self, line, count, level):
        if self.verbose or count == 1:
            level(line if self.verbose else line + "; logged once per run, counted in the run summary")

    def ran(self, q, switched, lse=False):
        if lse:
            self.lse += 1
        else:
            self.sage += 1
        if switched:
            self.per_warp += 1
            self._log(f"{PREFIX} per_warp for q {_tensor(q)}: offsets past 2**{PER_THREAD_BITS}, where per_thread's "
                      "Triton quantization wraps (thu-ml/SageAttention#386)", self.per_warp, logging.info)

    def fallback(self, reason, detail, q):
        count = self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1
        problem = reason.startswith("kernel error") or reason == "non-finite output"
        line = f"{PREFIX} original attention for q {_tensor(q)}: {reason}" + (f" ({detail})" if detail else "")
        self._log(line, count, logging.warning if problem else logging.info)

    def summary(self, kernel_label):
        ran = self.sage + self.lse
        total = ran + sum(self.fallbacks.values())
        reasons = ", ".join(f"{reason}: {n}" for reason, n in sorted(self.fallbacks.items(), key=lambda item: -item[1]))
        parts = ([f"{self.lse} of them with LSE, key groups their caller combines"] if self.lse else []) + (
            [f"{self.per_warp} of them per_warp: offsets past 2**{PER_THREAD_BITS}"] if self.per_warp else [])
        notes = f" ({'; '.join(parts)})" if parts else ""
        reruns = (f"; {self.reruns} model call{'s' if self.reruns != 1 else ''} ran again with each attention call "
                  "checked (non-finite output)") if self.reruns else ""
        return (f"{PREFIX} run summary: {total} attention calls, {ran} ran {kernel_label}{notes}, "
                f"{total - ran} ran the original attention" + (f" ({reasons})" if reasons else "") + reruns)


def _tensor(q):
    return f"{tuple(q.shape)} {str(q.dtype).removeprefix('torch.')}"


class SageOverride:
    """ComfyUI's optimized_attention_override for one patched model. `previous` is the override
    the model carried before (None: ComfyUI's own `func`); it gets every call this one declines.
    With nan_guard on, `apply_model` is the model's APPLY_MODEL wrapper. `attend_with_lse` is the
    kernel with its LSE, for a caller that combines key groups (found by duck typing)."""

    def __init__(self, active: Active, previous: Optional[Callable], nan_guard: bool, verbose: bool):
        self.active = active
        self.previous = previous
        self.nan_guard = nan_guard
        self.stats = RunStats(verbose)
        # per_thread's stand-in for a call whose offsets its Triton quantization cannot index
        self.per_warp = (dataclasses.replace(active, kwargs={**active.kwargs, "qk_quant_gran": "per_warp"})
                         if active.kwargs.get("qk_quant_gran") == "per_thread" else None)
        self.in_model_call = False  # inside apply_model: outputs summed into `pending`, checked at its end
        # the fp32 sum of this model call's kernel outputs so far: a scalar apply_model allocates before the model
        # runs, added to in place; None outside a model call, or when the call carries no tensor to place it by
        self.pending = None
        self.each_call = False      # after a non-finite model call: each call checked, to the run's end

    def __call__(self, func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        out = self._kernel_or_reason(q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs)
        if not isinstance(out, str):
            return out
        options = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                       skip_output_reshape=skip_output_reshape, **kwargs)
        if self.previous is not None:
            return self.previous(func, q, k, v, heads, **options)
        return func(q, k, v, heads, **options)

    def attend_with_lse(self, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, **kwargs):
        """The kernel with return_lse=True, for a caller that splits one attention call's keys into
        groups and combines the groups by their log-sum-exp; it finds this method by duck typing.
        Arguments and layouts as __call__ takes them. -> (out, lse), or the reason (a str) the kernel
        does not take the call, counted and logged as __call__'s; the caller then runs its own
        attention. out: q's dtype, the heads split, in the call's token layout ((B, H, N, D) with
        skip_reshape, else (B, N, H, D)); lse: (B, H, N) float32, the natural-log logsumexp of
        q·k·scale over this call's keys (scale: kwargs' scale, else 1 / sqrt(head_dim)), as the
        official kernels return it."""
        if not self.active.kernel.supports_lse:
            reason = "no LSE from this kernel"
            self.stats.fallback(reason, "", q)
            return reason
        return self._kernel_or_reason(q, k, v, heads, mask, attn_precision, skip_reshape, False, kwargs, return_lse=True)

    def _kernel_or_reason(self, q, k, v, heads, mask, attn_precision, skip_reshape, skip_output_reshape, kwargs,
                          return_lse=False):
        """One call on the kernel: attend's result, or the reason (a str, counted and logged) the call
        goes back to its caller's attention. With nan_guard an LSE call's LSE is checked with its output."""
        detail = ""
        offset = max_offset(q, k, v)
        reason = decline(self.active, q, k, v, heads, mask, attn_precision, skip_reshape, kwargs, offset)
        if reason is None:
            switched = self.per_warp is not None and offset >= 2**PER_THREAD_BITS
            active = self.per_warp if switched else self.active
            try:
                result = attend(active, q, k, v, heads, skip_reshape, skip_output_reshape, kwargs.get("scale"), return_lse)
            except Exception as e:  # whatever the kernel raises, this call runs the caller's attention
                reason, detail = f"kernel error {type(e).__name__}", str(e)
            else:
                if self.nan_guard:
                    # fp32: an fp16 output's own sum overflows long before any element does
                    total = (result[0] if return_lse else result).sum(dtype=torch.float32)  # NaN or inf when any element is
                    if return_lse:  # a NaN or inf LSE would poison the caller's combination
                        total = total + result[1].sum(dtype=torch.float32)
                    pending = self.pending if self.in_model_call and not self.each_call else None
                    if pending is not None and pending.device == total.device:  # checked once, at the model call's end
                        pending.add_(total)
                    elif not bool(torch.isfinite(total)):  # checked now: one GPU sync
                        reason = "non-finite output"
                if reason is None:
                    self.stats.ran(q, switched, return_lse)
                    return result
                del result
        self.stats.fallback(reason, detail, q)
        return reason

    def apply_model(self, executor, *args, **kwargs):
        """The model's APPLY_MODEL wrapper (nan_guard on): one GPU sync per model call instead of one per
        attention call. The kernel outputs' sums are added up during the call and checked at its end; a
        NaN or inf drops the call's result and counts and runs it again with each attention call checked
        (a non-finite one runs the original attention), as is every later model call of the run.

        The sum is allocated here, before the model runs, and the attention calls add to it in place: a model whose
        forward compiles its allocations (ComfyUI's comfy.model_prefetch malloc graph, with dynamic VRAM) takes back
        each block's allocations at the block's end, so a tensor allocated in one block and freed in a later one
        aborts the process (cuMemFreeAsync: invalid argument). The model's own output buffer is allocated before
        its graph the same way. A model call with no tensor in its arguments has no device to place the sum on: its
        calls are checked one by one."""
        if self.in_model_call or self.each_call:
            return executor(*args, **kwargs)
        counts = self.stats.snapshot()
        device = next((a.device for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)), None)
        self.in_model_call = True
        self.pending = None if device is None else torch.zeros((), dtype=torch.float32, device=device)
        try:
            out = executor(*args, **kwargs)
            total = self.pending
        finally:
            self.in_model_call, self.pending = False, None
        if total is None or bool(torch.isfinite(total)):
            return out
        del out
        self.stats.restore(counts)
        self.stats.reruns += 1
        self.each_call = True
        logging.warning("%s a NaN or inf in this model call's attention: it runs again with each attention call "
                        "checked, and so does the rest of this run", PREFIX)
        out = executor(*args, **kwargs)
        if isinstance(out, torch.Tensor) and not bool(torch.isfinite(out).all()):
            logging.warning("%s the model call still gives a NaN or inf with each attention call checked: it does "
                            "not come from SageAttention", PREFIX)
        return out

    def start_run(self):
        """A sampling run starts (the patcher's ON_PRE_RUN): the kernel line (once per prompt, libs/run_log.py), fresh
        counts."""
        from .run_log import info_once_per_prompt

        self.stats.reset()
        self.each_call = False
        info_once_per_prompt(f"{PREFIX} {self.active.describe()}, nan_guard {'on' if self.nan_guard else 'off'}")

    def end_run(self):
        """A sampling run ended (the patcher's ON_CLEANUP, also after an error): the summary (a summary the prompt
        has logged already is not logged again), then fresh counts. A warning, every run, when no call ran the
        kernel."""
        from .run_log import info_once_per_prompt

        line = self.stats.summary(self.active.label)
        if self.stats.sage + self.stats.lse == 0:
            logging.warning(line)
        else:
            info_once_per_prompt(line)
        self.stats.reset()
        self.each_call = False
