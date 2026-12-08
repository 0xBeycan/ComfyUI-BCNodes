"""Krea 2 Projector Scale (nodes/krea2_projector.py) through ComfyUI's validate_prompt + PromptExecutor, in this process
(the comfy_runtime fixture), on a tiny Krea 2 in float32 with rank-1 LoRAs on its projector (cfg 1, 3 steps): the
latent within float32 rounding (1e-5 of its largest value) of KSampler on a checkpoint whose projector weight is set by
hand, with no node and no LoRA:
  - a LoRA merged before the node (LoraLoaderModelOnly), the node at 3.0, a LoRA merged after it: 3 x (W + both
    deltas);
  - the LoRA after the node in bypass mode, by Lora Loader (Unmerged), instead: the same;
  - a Beinsezii-style projector LoRA (diffusers keys, lora_A the model's own projector weight, lora_B 100) at 0.02, no
    node: 3 x W, the node's 3.0;
  - the node at 3.0 with start 0.35 and end 0.65 (step 2 of 3 only) in one KSampler: three KSamplerAdvanced runs, step 2
    on the 3 x W checkpoint and steps 1 and 3 on the plain one;
  - the loaded model's projector holds no forward hook after the runs."""

import os

import pytest

import _tiny_krea2
from _prompt import N

TINY = "tiny_krea2_projector.safetensors"
REF_LORA, REF_3 = "tiny_krea2_pj_ref_lora.safetensors", "tiny_krea2_pj_ref_3.safetensors"
BEFORE, AFTER, BEINSEZII = ("tiny_krea2_pj_before.safetensors", "tiny_krea2_pj_after.safetensors",
                            "tiny_krea2_pj_beinsezii.safetensors")


@pytest.fixture(scope="module")
def runs(comfy_runtime):
    """The latents by run label, the runs that failed, each loaded model's projector module."""
    import comfy.sd
    import comfy.utils
    import folder_paths
    import nodes
    import torch
    from safetensors.torch import save_file

    unets, loras = (folder_paths.get_folder_paths(folder)[0] for folder in ("diffusion_models", "loras"))
    os.makedirs(unets, exist_ok=True)
    os.makedirs(loras, exist_ok=True)
    width = _tiny_krea2.write_krea2(os.path.join(unets, TINY))
    state = comfy.utils.load_torch_file(os.path.join(unets, TINY))
    own = state["txtfusion.projector.weight"]
    generator = torch.Generator().manual_seed(11)
    deltas = {}
    for name in (BEFORE, AFTER):
        down, up = torch.randn(1, own.shape[1], generator=generator) * 0.3, torch.randn(1, 1, generator=generator)
        save_file({"diffusion_model.txtfusion.projector.lora_A.weight": down,
                   "diffusion_model.txtfusion.projector.lora_B.weight": up}, os.path.join(loras, name))
        deltas[name] = up @ down
    save_file({"transformer.text_fusion.projector.lora_A.weight": own.clone(),
               "transformer.text_fusion.projector.lora_B.weight": torch.tensor([[100.0]])},
              os.path.join(loras, BEINSEZII))
    for name, weight in ((REF_LORA, 3.0 * (own + deltas[BEFORE] + deltas[AFTER])), (REF_3, 3.0 * own)):
        save_file({**state, "txtfusion.projector.weight": weight}, os.path.join(unets, name))

    kept, loaded = {}, []  # loaded: each loaded model's projector module (not the model: ComfyUI frees it)

    class Unet:
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"name": ("STRING", {"default": ""})}}

        def load(self, name):
            model = comfy.sd.load_diffusion_model(folder_paths.get_full_path("diffusion_models", name),
                                                  model_options={"dtype": torch.float32})
            loaded.append(model.model.diffusion_model.txtfusion.projector)
            return (model,)

    class Cond:
        RETURN_TYPES = ("CONDITIONING",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return ([[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(4)), {}]],)

    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""}), "samples": ("LATENT",)}}

        def keep(self, key, samples):
            kept[key] = samples["samples"].clone()
            return {}

    def sampled(key, unet, chain):
        """Unet -> `chain` (node id -> node, each taking the model of the one before it; the first: ["1", 0]) ->
        KSampler -> kept[key]."""
        prompt = {"1": N("BCTest_PJUnet", name=unet), "2": N("BCTest_PJCond"),
                  "3": N("EmptyHunyuanLatentVideo", width=64, height=64, length=1, batch_size=1)}
        model = ["1", 0]
        for i, (class_type, inputs) in enumerate(chain, 10):
            prompt[str(i)] = N(class_type, model=model, **inputs)
            model = [str(i), 0]
        prompt["8"] = N("KSampler", model=model, seed=5, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                        positive=["2", 0], negative=["2", 0], latent_image=["3", 0], denoise=1.0)
        prompt["9"] = N("BCTest_PJKeep", key=key, samples=["8", 0])
        return prompt

    def split(key):
        """Steps 1 and 3 of the KSampler run on the plain model, step 2 on the 3 x W checkpoint, in three
        KSamplerAdvanced runs -> kept[key]."""
        def advanced(model, latent, start, end, first, last):
            return N("KSamplerAdvanced", model=model, add_noise="enable" if first else "disable", noise_seed=5, steps=3,
                     cfg=1.0, sampler_name="euler", scheduler="simple", positive=["2", 0], negative=["2", 0],
                     latent_image=latent, start_at_step=start, end_at_step=end,
                     return_with_leftover_noise="disable" if last else "enable")

        return {"1": N("BCTest_PJUnet", name=TINY), "4": N("BCTest_PJUnet", name=REF_3),
                "2": N("BCTest_PJCond"), "3": N("EmptyHunyuanLatentVideo", width=64, height=64, length=1, batch_size=1),
                "a": advanced(["1", 0], ["3", 0], 0, 1, True, False), "b": advanced(["4", 0], ["a", 0], 1, 2, False, False),
                "c": advanced(["1", 0], ["b", 0], 2, 10000, False, True), "9": N("BCTest_PJKeep", key=key, samples=["c", 0])}

    scale = ("BC_Krea2ProjectorScale", {"strength": 3.0, "start": 0.0, "end": 1.0})
    prompts = {
        "merged": sampled("merged", TINY, [("LoraLoaderModelOnly", {"lora_name": BEFORE, "strength_model": 1.0}), scale,
                                           ("LoraLoaderModelOnly", {"lora_name": AFTER, "strength_model": 1.0})]),
        "bypass": sampled("bypass", TINY, [("LoraLoaderModelOnly", {"lora_name": BEFORE, "strength_model": 1.0}), scale,
                                           ("BC_UnmergedLoraLoader", {"lora_name": AFTER, "strength": 1.0})]),
        "ref_lora": sampled("ref_lora", REF_LORA, []),
        "beinsezii": sampled("beinsezii", TINY, [("LoraLoaderModelOnly", {"lora_name": BEINSEZII, "strength_model": 0.02})]),
        "ref_3": sampled("ref_3", REF_3, []),
        "window": sampled("window", TINY, [("BC_Krea2ProjectorScale", {"strength": 3.0, "start": 0.35, "end": 0.65})]),
        "split": split("split"),
        "plain": sampled("plain", TINY, []),
    }
    failed = []
    with pytest.MonkeyPatch.context() as mp:
        for key, cls in {"BCTest_PJUnet": Unet, "BCTest_PJCond": Cond, "BCTest_PJKeep": Keep}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        for label, prompt in prompts.items():
            executor, valid = comfy_runtime.run(prompt)
            if not (valid[0] and executor.success) or label not in kept:
                failed.append((label, valid[1] if not valid[0] else "no latent"))
    return {"kept": kept, "failed": failed, "loaded": loaded}


def gap(kept, a, b):
    return float((kept[a] - kept[b]).abs().max()) if a in kept and b in kept else None


def close(kept, a, b):
    return a in kept and b in kept and gap(kept, a, b) <= 1e-5 * float(kept[b].abs().max())


def test_every_run_went_through(runs):
    assert not runs["failed"], runs["failed"]


def test_lora_before_the_node_at_3_and_lora_after_is_3_times_the_weight_with_both_deltas(runs):
    assert close(runs["kept"], "merged", "ref_lora"), gap(runs["kept"], "merged", "ref_lora")


def test_the_lora_after_it_in_bypass_mode_is_scaled_too(runs):
    assert close(runs["kept"], "bypass", "ref_lora"), gap(runs["kept"], "bypass", "ref_lora")


def test_the_reference_differs_from_the_plain_models_projector(runs):
    difference = gap(runs["kept"], "ref_lora", "ref_3")
    assert difference is not None and difference > 1e-3, difference


def test_beinseziis_lora_layout_at_0_02_is_3_times_the_weight(runs):
    assert close(runs["kept"], "beinsezii", "ref_3"), gap(runs["kept"], "beinsezii", "ref_3")


def test_a_window_of_step_2_in_one_ksampler_equals_three_ksampleradvanced_runs(runs):
    assert close(runs["kept"], "window", "split"), gap(runs["kept"], "window", "split")


def test_the_windows_run_differs_from_the_whole_run_and_from_the_plain_model(runs):
    kept = runs["kept"]
    assert all(gap(kept, "window", b) is not None and gap(kept, "window", b) > 1e-3 for b in ("ref_3", "plain")), \
        (gap(kept, "window", "ref_3"), gap(kept, "window", "plain"))


def test_no_forward_hook_is_left_on_any_loaded_models_projector(runs):
    assert runs["loaded"] and not any(projector._forward_hooks for projector in runs["loaded"])
