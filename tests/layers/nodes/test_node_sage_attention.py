"""Patch Sage Attention (nodes/sage_attention.py): the output is always a clone and the input model is
never changed; "disabled" leaves the clone unpatched; a kernel that cannot run stops the workflow with
libs/sage_attention.failure_message, checked once per session; a resolved kernel puts a SageOverride
on the clone's transformer_options, chained to the override the model already had, and the two run
callbacks on the clone only, with nan_guard the APPLY_MODEL wrapper too; the Triton cache folder the
check gets (triton_cache on: TRITON_CACHE_DIR when set, else ComfyUI's user folder; off: none, Triton's
own); a ComfyUI without the
per-model attention override is an error naming the version.

The patcher is a stand-in with ModelPatcher's clone semantics for model_options, callbacks and
wrappers (comfy.utils.deepcopy_list_dict copies dicts and lists, not their leaves); ComfyUI's attention
module and patcher_extension are stubs.
"""

import logging
import os
import sys
import types

import pytest


class Patcher:
    def __init__(self, transformer_options=None):
        self.load_device = "cuda:0"
        self.model_options = {"transformer_options": dict(transformer_options or {})}
        self.callbacks = {}
        self.wrappers = {}

    def clone(self):
        n = Patcher()
        n.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
        n.callbacks = {k: {k1: list(c) for k1, c in v.items()} for k, v in self.callbacks.items()}
        n.wrappers = {k: {k1: list(w) for k1, w in v.items()} for k, v in self.wrappers.items()}
        return n

    def add_callback(self, call_type, callback):
        self.callbacks.setdefault(call_type, {}).setdefault(None, []).append(callback)

    def add_wrapper_with_key(self, wrapper_type, key, wrapper):
        self.wrappers.setdefault(wrapper_type, {}).setdefault(key, []).append(wrapper)

    def remove_wrappers_with_key(self, wrapper_type, key):
        self.wrappers.get(wrapper_type, {}).pop(key, None)


@pytest.fixture
def comfy_api(monkeypatch, comfy_stubs):
    """comfy.ldm.modules.attention with wrap_attn (ComfyUI 0.3.60+) and comfy.patcher_extension."""
    modules = types.ModuleType("comfy.ldm.modules")
    attention = types.ModuleType("comfy.ldm.modules.attention")
    attention.wrap_attn = lambda func: func
    extension = types.ModuleType("comfy.patcher_extension")
    extension.CallbacksMP = types.SimpleNamespace(ON_PRE_RUN="on_pre_run", ON_CLEANUP="on_cleanup")
    extension.WrappersMP = types.SimpleNamespace(APPLY_MODEL="apply_model")
    modules.attention = attention
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules", modules)
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules.attention", attention)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", extension)
    monkeypatch.setattr(sys.modules["comfy.ldm"], "modules", modules, raising=False)
    return attention


@pytest.fixture
def node(bcnodes):
    return bcnodes["sage_attention"].PatchSageAttention()


@pytest.fixture
def sa(bcnodes, monkeypatch):
    """The lib with a fresh per-session check cache, so no test sees another's result."""
    lib = bcnodes["libs.sage_attention"]
    monkeypatch.setattr(lib, "_CHECKED", {})
    return lib


def stand_in(sa):
    kernel = sa.KERNELS[sa.AUTO]
    return sa.Active(kernel, "auto (sageattn_qk_int8_pv_fp16_cuda)", lambda *a, **kw: None, kernel.arguments("per_warp"),
                     "GPU", (12, 0), "2.2.0")


def test_mode_combo_and_defaults(node, sa):
    required = node.INPUT_TYPES()["required"]
    assert list(required) == ["model", "mode", "qk_quant", "nan_guard", "log_level"]
    assert required["mode"][0] == list(sa.MODES) and required["mode"][1]["default"] == "auto"
    assert required["qk_quant"][0] == ["auto", "per_thread", "per_warp"] and required["qk_quant"][1]["default"] == "auto"
    assert required["nan_guard"][1]["default"] is True
    assert required["log_level"][0] == ["once", "verbose"] and required["log_level"][1]["default"] == "once"
    optional = node.INPUT_TYPES()["optional"]  # after the required inputs: saved workflows keep their values
    assert list(optional) == ["triton_cache"] and optional["triton_cache"][0] == "BOOLEAN"
    assert optional["triton_cache"][1]["default"] is True
    assert (node.RETURN_TYPES, node.CATEGORY) == (("MODEL",), "BCNodes/model")


def test_disabled_returns_an_unpatched_clone(node):
    model = Patcher()
    (out,) = node.patch(model, "disabled", "auto", True, "once")
    assert out is not model and "optimized_attention_override" not in out.model_options["transformer_options"]
    assert out.callbacks == {} and out.wrappers == {}


def test_no_model_stops(node):
    """No MODEL (the node before gave none) stops the node naming the input: its output is used, and None there
    would fail the next node."""
    with pytest.raises(ValueError, match=r"^Patch Sage Attention: the model input got no MODEL: it is not connected, or the node feeding it gave none\.$"):
        node.patch(None, "auto", "auto", True, "once")


def test_a_kernel_that_cannot_run_stops_the_workflow_once_checked_per_session(node, sa, comfy_api, monkeypatch):
    calls = []
    monkeypatch.setattr(sa, "resolve", lambda mode, quant, device, cache: calls.append(mode) or "auto (k): sageattention is not installed")
    monkeypatch.setattr(sa, "failure_message", lambda reason, mode, device: f"{reason} | {mode} | {device}")
    model = Patcher()
    for _ in range(2):
        with pytest.raises(RuntimeError) as error:
            node.patch(model, "auto", "auto", True, "once")
        assert str(error.value) == "auto (k): sageattention is not installed | auto | cuda:0"
    assert calls == ["auto"] and model.model_options["transformer_options"] == {}
    with pytest.raises(RuntimeError):
        node.patch(model, "auto", "per_warp", True, "once")  # another qk_quant is another check
    assert calls == ["auto", "auto"]


def test_a_resolved_kernel_patches_the_clone_only(node, sa, comfy_api, comfy_stubs, monkeypatch, caplog):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    seen = []
    monkeypatch.setattr(sa, "resolve", lambda mode, quant, device, cache: seen.append((mode, quant, device, cache)) or stand_in(sa))
    earlier = object()
    model = Patcher({"optimized_attention_override": earlier})
    (out,) = node.patch(model, "auto", "per_warp", False, "verbose")
    override = out.model_options["transformer_options"]["optimized_attention_override"]
    default_cache = os.path.join(comfy_stubs, "user", "BCNodes", "triton_cache")
    assert isinstance(override, sa.SageOverride) and seen == [("auto", "per_warp", "cuda:0", default_cache)]
    assert override.previous is earlier and override.nan_guard is False and override.stats.verbose is True
    assert out.wrappers == {}  # nan_guard off: no wrapper
    assert model.model_options["transformer_options"] == {"optimized_attention_override": earlier} and model.callbacks == {}
    with caplog.at_level(logging.INFO):
        (start,) = out.callbacks["on_pre_run"][None]
        (end,) = out.callbacks["on_cleanup"][None]
        start(out)
        end(out)
    assert [r.getMessage() for r in caplog.records][-2:] == [
        "[BCNodes] Patch Sage Attention: auto (sageattn_qk_int8_pv_fp16_cuda) [pv_accum_dtype=fp32, smooth_k=True, "
        "qk_quant_gran=per_warp] on GPU (sm_120), sageattention 2.2.0, nan_guard off",
        "[BCNodes] Patch Sage Attention: run summary: 0 attention calls, 0 ran auto (sageattn_qk_int8_pv_fp16_cuda), "
        "0 ran the original attention"]


def test_a_comfyui_without_the_override_is_an_error(node, comfy_api, monkeypatch):
    monkeypatch.delattr(comfy_api, "wrap_attn")
    with pytest.raises(RuntimeError, match="ComfyUI 0.3.60 or newer"):
        node.patch(Patcher(), "auto", "auto", True, "once")


def test_nan_guard_puts_the_check_per_model_call_on_the_clone(node, sa, comfy_api, monkeypatch):
    monkeypatch.setattr(sa, "resolve", lambda mode, quant, device, cache: stand_in(sa))
    model = Patcher()
    (out,) = node.patch(model, "auto", "auto", True, "once")
    override = out.model_options["transformer_options"]["optimized_attention_override"]
    assert out.wrappers == {"apply_model": {sa.WRAPPER_KEY: [override.apply_model]}} and model.wrappers == {}
    (again,) = node.patch(out, "auto", "auto", True, "once")  # a second patch replaces the first one's wrapper
    second = again.model_options["transformer_options"]["optimized_attention_override"]
    assert again.wrappers == {"apply_model": {sa.WRAPPER_KEY: [second.apply_model]}} and second.previous is override


@pytest.mark.parametrize("env", [None, "/workspace/triton"])
def test_the_triton_cache_folder_the_check_gets(node, sa, comfy_api, comfy_stubs, monkeypatch, env):
    """On: TRITON_CACHE_DIR when it is set, else ComfyUI's user/BCNodes/triton_cache; off: none, Triton's own."""
    if env is None:
        monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("TRITON_CACHE_DIR", env)
    seen = []
    monkeypatch.setattr(sa, "resolve", lambda mode, quant, device, cache: seen.append(cache) or stand_in(sa))
    node.patch(Patcher(), "auto", "auto", True, "once", True)
    node.patch(Patcher(), "auto", "auto", True, "once", False)  # off: Triton's own folder
    assert seen == [env or os.path.join(comfy_stubs, "user", "BCNodes", "triton_cache"), None]
