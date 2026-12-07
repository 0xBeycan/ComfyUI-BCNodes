"""Qwen LM and LM Config (nodes/lm.py) through ComfyUI's validate_prompt + PromptExecutor, in this process (the
comfy_runtime fixture), the "core" LM backend replaced by a recording stand-in (no weights): the Qwen-LM folder is
registered with the .safetensors filter; a prompt LM Config -> Qwen LM -> Preview Any validates and runs, the backend
gets the official Qwen3.5 rendering, the config's edited fields over the model's defaults and a seed of 2**64 - 1, and
the same prompt queued again comes from the cache (seed fixed: the backend is not called again); thinking on a model
without it fails the run with the template's message; an LM Config field fed by a link (a PrimitiveFloat) is applied
with edited empty, the node reading the link from its hidden PROMPT. The catalog route as a client calls it:
tests/execution/test_lm_claude_routes.py."""

import copy
import os

import pytest

from _prompt import N

FILE = "Qwen3.5-9B_int8_convrot.safetensors"


def test_the_qwen_lm_folder_is_registered_with_the_safetensors_filter(comfy_runtime, comfy_folders, monkeypatch):
    """models/Qwen-LM, registered when ComfyUI reads the node's inputs."""
    import folder_paths
    import nodes

    monkeypatch.delitem(folder_paths.folder_names_and_paths, "Qwen-LM", raising=False)
    nodes.NODE_CLASS_MAPPINGS["BC_QwenLM"].INPUT_TYPES()
    paths, exts = folder_paths.folder_names_and_paths.get("Qwen-LM", ([], set()))
    assert os.path.join(folder_paths.models_dir, "Qwen-LM") in paths and exts == {".safetensors"}, (paths, exts)


def lm_prompt(model, thinking):
    return {
        "1": N("BC_LMConfig", do_sample=True, temperature=0.3, top_k=20, top_p=0.8, min_p=0.0, repetition_penalty=1.0,
               presence_penalty=1.5, mtp="off", edited="temperature, mtp"),
        "2": N("BC_QwenLM", model=model, precision="INT8 ConvRot", lora="None", lora_strength=1.0, thinking=thinking,
               max_new_tokens=32768, seed=2 ** 64 - 1, keep_model_loaded=True, system="You are a helpful assistant.",
               user="Describe this.", assistant="", config=["1", 0]),
        "3": N("PreviewAny", source=["2", 0]),
        "4": N("PreviewAny", source=["2", 1]),
    }


@pytest.fixture(scope="module")
def runs(bcnodes, comfy_runtime, tmp_path_factory):
    """The stand-in backend's calls; the prompt queued twice on one executor (the first run's outputs, the nodes the
    second ran); the run with thinking on Qwen3-VL; the run with a linked LM Config field. An empty file at the model's
    name in a Qwen-LM folder put first."""
    import folder_paths
    import nodes

    registry = bcnodes["models.common.registry"]
    qwen = tmp_path_factory.mktemp("qwen_lm")
    open(os.path.join(qwen, FILE), "wb").close()
    calls = []

    class StandIn:
        name = "core"

        def load(self, path, lora):
            calls.append(("load", path, lora))
            return "handle"

        def generate(self, handle, prompt, images, params):
            calls.append(("generate", prompt, params))
            return " A red cube.\n"

        def unload(self):
            return {}

    r = {"calls": calls, "folder": str(qwen)}
    with pytest.MonkeyPatch.context() as mp:
        nodes.NODE_CLASS_MAPPINGS["BC_QwenLM"].INPUT_TYPES()  # registers the Qwen-LM folder
        paths, extensions = folder_paths.folder_names_and_paths["Qwen-LM"]
        mp.setitem(folder_paths.folder_names_and_paths, "Qwen-LM", ([str(qwen), *paths], extensions))
        mp.setitem(registry._FAMILIES[registry.LM_BACKEND], "core", StandIn())
        # the same prompt queued twice on one executor, a fresh copy each time as the server sends it
        executor = comfy_runtime.executor()
        prompt = lm_prompt("Qwen3.5-9B", False)
        first, valid = comfy_runtime.run(copy.deepcopy(prompt), executor, {"client_id": "test"})
        r["first"] = (valid[0] and first.success, first.history_result.get("outputs") if first.success else None)
        second, _ = comfy_runtime.run(copy.deepcopy(prompt), executor, {"client_id": "test"})
        r["second_executed"] = second.server.executed()
        r["generated_after_twice"] = sum(1 for c in calls if c[0] == "generate")
        thinking, valid = comfy_runtime.run(lm_prompt("Qwen3-VL-8B Instruct", True))
        r["thinking"] = (valid, thinking.success, sum(1 for c in calls if c[0] == "generate"))
        linked = lm_prompt("Qwen3.5-9B", False)
        linked["5"] = N("PrimitiveFloat", value=0.42)
        linked["1"]["inputs"].update(temperature=["5", 0], edited="")  # a field fed by a link, edited empty
        executor, valid = comfy_runtime.run(linked)
        r["linked"] = (valid, executor.success, [c for c in calls if c[0] == "generate"][-1][2])
    return r


def test_lm_config_to_qwen_lm_runs_and_text_and_thinking_reach_the_outputs(runs):
    ok, out = runs["first"]
    assert ok and out["3"]["text"] == ["A red cube."] and out["4"]["text"] == [""], out


def test_the_backend_gets_the_official_qwen35_rendering_and_the_file_from_the_qwen_lm_folder(runs):
    calls = runs["calls"]
    generated = [c for c in calls if c[0] == "generate"]
    assert calls and calls[0][1] == os.path.join(runs["folder"], FILE) and calls[0][2] is None and generated \
        and generated[0][1] == ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                                "Describe this.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), calls


def test_the_configs_edited_fields_over_the_models_defaults_seed_2_64_minus_1(runs):
    generated = [c for c in runs["calls"] if c[0] == "generate"]
    params = generated[0][2] if generated else None
    assert params is not None and (params.temperature, params.mtp, params.top_p, params.presence_penalty, params.seed,
                                   params.max_new_tokens) == (0.3, "off", 0.8, 1.5, 2 ** 64 - 1, 32768), params


def test_the_same_prompt_queued_again_comes_from_the_cache(runs):
    """The backend is not called again."""
    assert runs["second_executed"] == [] and runs["generated_after_twice"] == 1, \
        (runs["second_executed"], runs["generated_after_twice"])


def test_thinking_on_a_model_without_it_fails_the_run(runs):
    """It validates; the run fails before the backend generates."""
    valid, ok, generated = runs["thinking"]
    assert valid[0] and not ok and generated == 1, valid[1]


def test_a_linked_lm_config_field_is_applied_with_edited_empty(runs):
    """The other fields keep the model's defaults."""
    valid, ok, params = runs["linked"]
    assert valid[0] and ok and (params.temperature, params.top_p, params.top_k, params.presence_penalty, params.mtp) \
        == (0.42, 0.8, 20, 1.5, "auto"), valid[1] if not valid[0] else params
