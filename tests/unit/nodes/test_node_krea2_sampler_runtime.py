"""Krea 2 Sampler (nodes/krea2_sampler.py) through ComfyUI's validate_prompt + PromptExecutor, in this process (the
comfy_runtime fixture), on a tiny Krea 2, a tiny Wan 2.1 VAE and tiny depth, pose and style LoRAs at the pack's names in a
loras folder put first (nothing downloaded), a stand-in CLIP (each encode a seeded conditioning of its text and image count),
a stand-in depth map (Depth Anything's estimate replaced) and stand-in pose models (tests/_pose_fakes.py), each the same
for the node and the chain; the model and core's LoRA merges in float32 (core merges a LoRA's difference in float16 on
a GPU or MPS, lora_compute_dtype, and the windows' rows run beside the weights unmerged, so in half precision the
merge's rounding would be measured):
  - control none, style off, cfg 1: the latent and the image bit-identical to Krea 2 Shift (auto) -> CLIPTextEncode ->
    ConditioningZeroOut -> KSampler -> VAE Decode -> VAE DeGrid (defaults);
  - depth + style, cfg 4.5, control_end 0.5 (2 of 3 steps), in one run (the depth control beside the weights in its
    window): the latent within 1e-4 of the split chain's Krea 2 Shift -> LoraLoaderModelOnly (style) -> Depth Anything
    at the latent's size -> Krea 2 Control (depth) -> Text Encode Krea 2 Ostris Edit (the style image) and
    CLIPTextEncode (the negative) -> KSamplerAdvanced steps 0-2 with the leftover noise -> KSamplerAdvanced on the style
    model from step 2, no new noise (the images are not compared: the VAE decodes in the device's half type);
  - pose, cfg 1, control_end 0.67 (2 of 3 steps), in one run: the latent within 1e-4 of KSamplerAdvanced steps 0-2 on
    the pose chain (kv_cache, pose LoRA, the pose map's conditioning) then steps 2-3 on Krea 2 Shift with
    CLIPTextEncode;
  - style, cfg 1, style_start 0.34 (steps 2-3 of 3), in one run: the latent within 1e-4 of KSamplerAdvanced step 0-1 on
    Krea 2 Shift with CLIPTextEncode then steps 1-3 on the style LoRA with the style image's encode;
  - pose, style off, cfg 1, control_end 1: equal to Krea 2 Shift -> Krea 2 Ostris Edit Model Patch (kv_cache) -> pose
    LoRA -> Image Resize to the latent's size (crop, centre) -> Pose Detection -> Text Encode Krea 2 Ostris Edit (the
    pose map) -> ConditioningZeroOut -> KSampler -> decode -> DeGrid; its model, positive and negative sampled again
    equal the plain chain (Krea 2 Shift -> CLIPTextEncode -> ConditioningZeroOut) (pose with style, the kv_cache for
    the pose map only: tests/unit/models/test_model_krea2_edit.py);
  - core's memory compiler (0.49.0+) is off for the calls a control patches (depth and pose, the node's and the
    chain's) and on for the others, a control window's steps outside it included;
  - one encode of the positive for sampling: with pose on to the last step and positive unlinked the positive text is
    encoded once, linked twice (the pack's link stamp, as the server runs it on a queued prompt, reaches the
    CONDITIONING output)."""

import copy
import os

import pytest

import _tiny_krea2
from _prompt import N

UNET, VAE = "tiny_krea2_sampler.safetensors", "tiny_krea2_sampler_vae.safetensors"
LORAS = {"krea2_depth_controlnet.safetensors": None, "krea2_pose_controlnet.safetensors": 5,
         "krea2_style_reference.safetensors": 6}  # the pack's names under loras/krea_2 -> the plain LoRA's seed


@pytest.fixture(scope="module")
def runs(bcnodes, comfy_runtime, tmp_path_factory):
    """label -> (the node's run equals the chain's, the tensors kept); the gaps of the latents; the encode counts."""
    import zlib

    import comfy.model_management
    import comfy.sd
    import folder_paths
    import nodes
    import torch

    from _pose_fakes import FakeDetector, FakePose

    os.makedirs(folder_paths.get_folder_paths("diffusion_models")[0], exist_ok=True)
    os.makedirs(folder_paths.get_folder_paths("vae")[0], exist_ok=True)
    width = _tiny_krea2.write_krea2(os.path.join(folder_paths.get_folder_paths("diffusion_models")[0], UNET))
    _tiny_krea2.write_wan_vae(os.path.join(folder_paths.get_folder_paths("vae")[0], VAE), 3)
    loras = tmp_path_factory.mktemp("krea2_sampler_loras")  # a loras folder put first for the module's runs
    krea_2 = os.path.join(loras, "krea_2")
    os.makedirs(krea_2)
    for name, seed in LORAS.items():
        if seed is None:
            _tiny_krea2.write_control_lora(os.path.join(krea_2, name))
        else:
            _tiny_krea2.write_plain_lora(os.path.join(krea_2, name), seed)

    kept, encodes = {}, []
    control_image = torch.rand(1, 160, 120, 3, generator=torch.Generator().manual_seed(7))
    style_image = torch.rand(1, 64, 80, 3, generator=torch.Generator().manual_seed(8))

    class StandInClip:
        """Each encode a conditioning seeded by its text and image count; the texts are recorded."""

        def tokenize(self, text, **kwargs):
            return {"text": text, "images": len(kwargs.get("images", []))}

        def encode_from_tokens_scheduled(self, tokens):
            encodes.append(tokens["text"])
            seed = zlib.crc32(f"{tokens['text']}|{tokens['images']}".encode())
            return [[torch.randn(1, 8, width, generator=torch.Generator().manual_seed(seed)), {}]]

    class Clip:
        RETURN_TYPES = ("CLIP",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def make(self):
            return (StandInClip(),)

    class Images:
        RETURN_TYPES = ("IMAGE",)
        FUNCTION = "make"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"which": ("STRING", {"default": "control"})}}

        def make(self, which):
            return ({"control": control_image, "style": style_image}[which],)

    class Unet:
        """The tiny Krea 2 in float32 (UNETLoader's default is the device's half type)."""
        RETURN_TYPES = ("MODEL",)
        FUNCTION = "load"
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {}}

        def load(self):
            path = folder_paths.get_full_path("diffusion_models", UNET)
            return (comfy.sd.load_diffusion_model(path, model_options={"dtype": torch.float32}),)

    class Keep:
        RETURN_TYPES = ()
        FUNCTION = "keep"
        OUTPUT_NODE = True
        CATEGORY = "testing"

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {"key": ("STRING", {"default": ""})},
                    "optional": {"samples": ("LATENT",), "image": ("IMAGE",)}}

        def keep(self, key, samples=None, image=None):
            tensor = samples["samples"] if samples is not None else image
            if tensor is None:
                raise ValueError(f"BCTest_KSKeep {key!r}: link samples or image")
            kept[key] = tensor.clone()
            return {}

    def fake_estimate(rgb, model, resolution, size):  # the sampler always asks for a size
        h, w = size
        ramp = torch.linspace(0.0, 1.0, w).view(1, 1, w, 1).expand(rgb.shape[0], h, w, 3)
        return (ramp * float(rgb.mean())).contiguous()

    def node(control, style, cfg, seed=5, control_end=0.5, style_start=0.0):
        return N("BC_Krea2Sampler", model=["1", 0], clip=["2", 0], vae=["4", 0], latent=["3", 0], seed=seed,
                 preset="turbo", steps=3, cfg=cfg, sampler_name="euler", scheduler="simple", control=control,
                 control_strength=0.7, control_end=control_end, style=style, style_strength=0.6, degrid=True,
                 positive="a dancer on a roof", negative="blurry", style_start=style_start, style_end=1.0,
                 control_image=["5", 0], style_image=["6", 0])

    def advanced(model, positive, negative, cfg, latent, start, end, noise):
        return N("KSamplerAdvanced", model=model, add_noise="enable" if noise else "disable", noise_seed=5, steps=3,
                 cfg=cfg, sampler_name="euler", scheduler="simple", positive=positive, negative=negative,
                 latent_image=latent, start_at_step=start, end_at_step=end,
                 return_with_leftover_noise="enable" if end < 3 else "disable")

    def ksampler(model, positive, negative, cfg, seed=5):
        return N("KSampler", model=model, seed=seed, steps=3, cfg=cfg, sampler_name="euler", scheduler="simple",
                 positive=positive, negative=negative, latent_image=["3", 0], denoise=1.0)

    def finish(prompt, first, sampled, key):
        prompt[first] = N("VAEDecode", samples=[sampled, 0], vae=["4", 0])
        prompt[str(int(first) + 1)] = N("BC_VAEDeGrid", image=[first, 0], enabled=True, mode="auto", limit=0.02,
                                        skip_when_clean=True)
        prompt[str(int(first) + 2)] = N("BCTest_KSKeep", key=f"{key}_latent", samples=[sampled, 0])
        prompt[str(int(first) + 3)] = N("BCTest_KSKeep", key=f"{key}_image", image=[str(int(first) + 1), 0])

    base = {
        "1": N("BCTest_KSUnet"),
        "2": N("BCTest_KSClip"),
        "3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
        "4": N("VAELoader", vae_name=VAE),
        "5": N("BCTest_KSImages", which="control"), "6": N("BCTest_KSImages", which="style"),
        "7": N("BC_Krea2Shift", model=["1", 0], mode="auto", mu=1.15),
        "8": N("PrimitiveInt", value=128), "9": N("PrimitiveInt", value=96),
    }
    style_lora = N("LoraLoaderModelOnly", model=["7", 0], lora_name="krea_2/krea2_style_reference.safetensors",
                   strength_model=0.6)
    plain = dict(base, **{
        "10": node("none", False, 1.0),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]),
        "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "21": N("ConditioningZeroOut", conditioning=["20", 0]),
        "22": ksampler(["7", 0], ["20", 0], ["21", 0], 1.0),
    })
    finish(plain, "23", "22", "chain")
    depth = dict(base, **{
        "10": node("depth", True, 4.5),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]),
        "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": style_lora,
        "21": N("BC_DepthAnythingV2", image=["5", 0], resolution=518, model="v2-small", width=["8", 0], height=["9", 0]),
        "22": N("BC_Krea2Control", model=["20", 0], clip=["2", 0], vae=["4", 0], latent=["3", 0], prompt="unused",
                control_type="depth", strength=0.7, control_image=["21", 0]),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0], image1=["6", 0]),
        "24": N("CLIPTextEncode", clip=["2", 0], text="blurry"),
        "25": advanced(["22", 0], ["23", 0], ["24", 0], 4.5, ["3", 0], 0, 2, True),
        "30": advanced(["20", 0], ["23", 0], ["24", 0], 4.5, ["25", 0], 2, 10000, False),
    })
    finish(depth, "26", "30", "chain")
    pose = dict(base, **{
        "10": node("pose", False, 1.0, control_end=1.0),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]),
        "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "13": ksampler(["10", 2], ["10", 3], ["10", 4], 1.0, seed=6),
        "14": N("BCTest_KSKeep", key="node_detail", samples=["13", 0]),
        "40": N("BC_Krea2OstrisEditModelPatch", model=["7", 0], kv_cache=True),
        "21": N("LoraLoaderModelOnly", model=["40", 0], lora_name="krea_2/krea2_pose_controlnet.safetensors",
                strength_model=0.7),
        "41": N("BC_ImageResize", image=["5", 0], width=["8", 0], height=["9", 0], upscale_method="bicubic",
                keep_proportion="crop", pad_color="0, 0, 0", crop_position="center", divisible_by=1, device="cpu"),
        "22": N("BC_PoseDetection", images=["41", 0], body_stick_width=-1, hand_stick_width=-1, draw_head=True,
                draw_threshold=0.5),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0],
                image1=["22", 0]),
        "24": N("ConditioningZeroOut", conditioning=["23", 0]),
        "25": ksampler(["21", 0], ["23", 0], ["24", 0], 1.0),
        "30": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "31": N("ConditioningZeroOut", conditioning=["30", 0]),
        "32": ksampler(["7", 0], ["30", 0], ["31", 0], 1.0, seed=6),
        "33": N("BCTest_KSKeep", key="chain_detail", samples=["32", 0]),
    })
    finish(pose, "26", "25", "chain")
    pose_window = dict(base, **{
        "10": node("pose", False, 1.0, control_end=0.67),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]),
        "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        **{k: pose[k] for k in ("40", "21", "41", "22", "23", "24", "30", "31")},
        "25": advanced(["21", 0], ["23", 0], ["24", 0], 1.0, ["3", 0], 0, 2, True),
        "32": advanced(["7", 0], ["30", 0], ["31", 0], 1.0, ["25", 0], 2, 10000, False),
    })
    finish(pose_window, "26", "32", "chain")
    style_window = dict(base, **{
        "10": node("none", True, 1.0, style_start=0.34),
        "11": N("BCTest_KSKeep", key="node_latent", samples=["10", 1]),
        "12": N("BCTest_KSKeep", key="node_image", image=["10", 0]),
        "20": style_lora,
        "21": N("CLIPTextEncode", clip=["2", 0], text="a dancer on a roof"),
        "22": N("ConditioningZeroOut", conditioning=["21", 0]),
        "23": N("BC_TextEncodeKrea2OstrisEdit", clip=["2", 0], prompt="a dancer on a roof", vae=["4", 0], image1=["6", 0]),
        "24": N("ConditioningZeroOut", conditioning=["23", 0]),
        "25": advanced(["7", 0], ["21", 0], ["22", 0], 1.0, ["3", 0], 0, 1, True),
        "30": advanced(["20", 0], ["23", 0], ["24", 0], 1.0, ["25", 0], 1, 10000, False),
    })
    finish(style_window, "26", "30", "chain")
    alone = {key: base[key] for key in ("1", "2", "3", "4", "5", "6")}
    alone.update({"10": node("pose", True, 1.0, control_end=1.0), "11": N("BCTest_KSKeep", key="alone", image=["10", 0])})
    linked = dict(alone, **{"12": ksampler(["10", 2], ["10", 3], ["10", 4], 1.0),
                            "13": N("BCTest_KSKeep", key="linked", samples=["12", 0])})

    def same_run(tolerance):
        if "node_latent" not in kept or "chain_latent" not in kept:
            return False
        if tolerance is None:
            return (torch.equal(kept["node_latent"], kept["chain_latent"]) and "node_image" in kept
                    and "chain_image" in kept and torch.equal(kept["node_image"], kept["chain_image"]))
        # the latent only: the VAE decodes in the device's half type (float16 on MPS), where the latents' float32
        # rounding becomes a few half steps; the decode and DeGrid are the same code, bit-identical in the cases above
        return torch.allclose(kept["node_latent"], kept["chain_latent"], atol=tolerance)

    results, gaps, counts, graphs = {}, {}, {}, {}
    stamp = bcnodes["nodes.common"].LinkStamp(nodes.NODE_CLASS_MAPPINGS, comfy_runtime.server)
    device = comfy.model_management.get_torch_device()
    with pytest.MonkeyPatch.context() as mp:
        paths, extensions = folder_paths.folder_names_and_paths["loras"]
        mp.setitem(folder_paths.folder_names_and_paths, "loras", ([str(loras), *paths], extensions))
        for key, cls in {"BCTest_KSClip": Clip, "BCTest_KSImages": Images, "BCTest_KSKeep": Keep,
                         "BCTest_KSUnet": Unet}.items():
            mp.setitem(nodes.NODE_CLASS_MAPPINGS, key, cls)
        mp.setitem(comfy.model_management.LORA_COMPUTE_DTYPES, device, torch.float32)
        mp.setattr(bcnodes["pipelines.depth_anything"], "estimate", fake_estimate)
        mp.setattr(bcnodes["pipelines.pose"], "_to_device", lambda *models: None)
        mp.setattr(bcnodes["models.pose.loader"], "load_pose_models",
                   lambda detector=True: (FakeDetector() if detector else None, FakePose()))
        compiled = _tiny_krea2.record_calls(mp)
        for label, prompt, tolerance in (("plain", plain, None), ("depth", depth, 1e-4), ("pose", pose, None),
                                         ("pose_window", pose_window, 1e-4), ("style_window", style_window, 1e-4)):
            kept.clear()
            compiled.clear()
            executor, valid = comfy_runtime.run(prompt, extra_data={"client_id": "test"})
            graphs[label] = set(compiled)
            results[label] = (valid[0] and executor.success and same_run(tolerance), dict(kept))
            if "node_latent" in kept and "chain_latent" in kept:
                # (the largest difference, the largest value) of the latents
                gaps[label] = (float((kept["node_latent"] - kept["chain_latent"]).abs().max()),
                               float(kept["chain_latent"].abs().max()))
        for label, prompt in (("alone", alone), ("linked", linked)):
            encodes.clear()
            # the pack's link stamp, as the server's on_prompt handlers run it on a queued prompt
            stamped = stamp({"prompt": copy.deepcopy(prompt), "client_id": "test"})["prompt"]
            executor, valid = comfy_runtime.run(stamped, extra_data={"client_id": "test"})
            counts[label] = (valid[0] and executor.success, sum(text.endswith("a dancer on a roof") for text in encodes))
    return {"results": results, "gaps": gaps, "counts": counts, "graphs": graphs}


def test_control_none_style_off_is_bit_identical_to_the_core_chain(runs):
    ok, kept = runs["results"]["plain"]
    assert ok, sorted(kept)


def test_core_compiles_the_calls_without_a_control_and_not_those_with_one(runs):
    plain, depth, pose = (True, ()), (False, ("post_input",)), (False, ("attn1_patch",))
    assert runs["graphs"] == {"plain": {plain}, "depth": {depth, plain}, "pose": {pose, plain},
                              "pose_window": {pose, plain}, "style_window": {plain}}


def test_depth_and_style_in_one_run_within_1e_4_of_the_split_chain(runs):
    assert runs["results"]["depth"][0], runs["gaps"].get("depth")


def test_pose_to_0_67_in_one_run_within_1e_4_of_the_pose_chain_then_the_plain_one(runs):
    assert runs["results"]["pose_window"][0], runs["gaps"].get("pose_window")


def test_style_from_step_2_of_3_in_one_run_within_1e_4_of_the_plain_chain_then_the_style_one(runs):
    assert runs["results"]["style_window"][0], runs["gaps"].get("style_window")


def test_pose_to_the_last_step_equals_the_pose_chain(runs):
    ok, kept = runs["results"]["pose"]
    assert ok, sorted(kept)


def test_with_pose_on_its_model_positive_and_negative_sample_as_the_plain_chain(runs):
    import torch

    kept = runs["results"]["pose"][1]
    assert "node_detail" in kept and "chain_detail" in kept and torch.equal(kept["node_detail"], kept["chain_detail"]), \
        sorted(kept)


def test_the_positive_is_encoded_once_unlinked_and_twice_linked(runs):
    assert runs["counts"]["alone"] == (True, 1) and runs["counts"]["linked"] == (True, 2), runs["counts"]
