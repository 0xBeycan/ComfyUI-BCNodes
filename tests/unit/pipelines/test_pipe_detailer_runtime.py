"""The Detailer's pipeline (pipelines/detailer/) on ComfyUI's own ControlNets, model patches, area nodes and model
management, in this process on the real ComfyUI (the comfy_runtime fixture: core's and comfy_extras' node classes): the
cut of the conditioning and the model to a crop (conditioning.py), and the model a region is sampled with (core.py).
Each ControlNet is core's own class as core's node applies it, built without weights (an empty torch module or a model
on the meta device) with a stand-in VAE that records what it is given; each sequence runs as the detailer meets it, its
results read where it reached them."""

import types
import uuid

import pytest


@pytest.fixture(scope="module")
def detailer(bcnodes, comfy_runtime):
    """The pack's detailer conditioning module and the crop the checks cut to: x 32-96, y 16-80 of a 128 x 96 px image,
    sampled at 512 x 512."""
    return bcnodes["pipelines.detailer.conditioning"], bcnodes["pipelines.detailer.region"].Crop(32, 16, 96, 80, 512, 512)


def detailer_model(blocks=0, shift=3.0):
    """A ModelPatcher over a stand-in model for the model-patch checks, no weights: a flow model sampling at `shift` (the
    nodes read their sigma range from it) and a diffusion model with `blocks` transformer blocks (Qwen-Image 2.1's Fun
    ControlNet reads their count)."""
    import comfy.model_patcher
    import comfy.model_sampling
    import torch

    base = torch.nn.Module()
    settings = types.SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": shift})
    base.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow(settings)
    diffusion_model = torch.nn.Module()
    diffusion_model.transformer_blocks = torch.nn.ModuleList(torch.nn.Identity() for _ in range(blocks))
    base.diffusion_model = diffusion_model
    return comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))


# --- Z-Image's Fun ControlNet ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def zimage_patch(detailer):
    """crop_model on a model patched by core's own ZImageFunControlnet node, with an inpaint image and a mask: a Union
    2.1-shaped ZImage_Control (inpaint channels) built on the meta device, no weights (the node reads its class and
    additional_in_dim; a call past the last control block returns before the model runs), a stand-in VAE, and a stand-in
    model holding Z-Image's model sampling (the node reads the patch's sigma range from it). Core's patch is found
    although core loads its module under the file's path; on a clone, its hint, inpaint image and mask are cut to the
    crop, its sigma range kept, and core's own call encodes the cut at the crop's sampling size; the model connected
    keeps its lists, its patch and the patch's encode."""
    import comfy.ldm.lumina.controlnet
    import comfy.model_patcher
    import comfy.model_sampling
    import comfy.ops
    import nodes
    import torch

    cond, crop = detailer

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 16, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    control = comfy.ldm.lumina.controlnet.ZImage_Control(dim=64, n_heads=2, n_kv_heads=2, n_control_layers=3,
                                                         additional_in_dim=17, refiner_control=True, device="meta",
                                                         operations=comfy.ops.manual_cast)
    base = torch.nn.Linear(1, 1)
    # Z-Image's sampling settings (comfy/supported_models.py ZImage): end_percent 0.5 -> the sigma range (1.0, 0.75)
    base.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow(
        types.SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": 3.0}))
    model = comfy.model_patcher.ModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    patched = nodes.NODE_CLASS_MAPPINGS["ZImageFunControlnet"]().diffsynth_controlnet(
        model, types.SimpleNamespace(model=control), vae, image=image, strength=0.8, inpaint_image=image, mask=mask,
        end_percent=0.5)[0]
    lists = patched.model_options["transformer_options"]["patches"]
    patch = lists["double_block"][0]
    held = (patch.image, patch.inpaint_image, patch.mask, patch.encoded_image)
    entries = {name: list(entry) for name, entry in lists.items()}

    out = cond.crop_model(patched, crop, 128, 96)
    cut_lists = out.model_options["transformer_options"]["patches"]
    cut = cut_lists["double_block"][0]
    r = {}
    r["copied"] = (out is not patched and type(cut) is type(patch) and cut is not patch and cut_lists["noise_refiner"] == [cut]
                   and len(cut_lists["double_block"]) == 1,
                   f"{ {k: [type(p).__name__ for p in v] for k, v in cut_lists.items()} }")
    r["cut"] = (torch.equal(cut.image, image[:, 16:80, 32:96]) and torch.equal(cut.inpaint_image, image[:, 16:80, 32:96])
                and cut.mask.shape == (1, 1, 1, 64, 64) and torch.equal(cut.mask, patch.mask[..., 16:80, 32:96])
                and cut.encoded_image is None and cut.temp_data is None,
                f"{tuple(cut.image.shape)} {tuple(cut.mask.shape)} {cut.encoded_image is None}")
    r["range"] = (cut.sigma_range == patch.sigma_range == (1.0, 0.75), f"{cut.sigma_range} {patch.sigma_range}")

    vae.encoded.clear()
    latent = torch.zeros(1, 16, crop.height // 8, crop.width // 8)
    cut({"x": latent, "img": None, "img_input": None, "txt": None, "pe": None, "vec": None, "block_index": 30,
         "block_type": "double", "transformer_options": {"sigmas": torch.tensor([0.9])}})  # inside the range: core's call runs
    r["encode"] = (vae.encoded == [(1, 512, 512, 3)] * 2 and tuple(cut.encoded_image.shape) == (1, 33, 64, 64), f"{vae.encoded}")
    r["connected"] = ({name: list(entry) for name, entry in lists.items()} == entries and lists["double_block"][0] is patch
                      and all(a is b for a, b in zip((patch.image, patch.inpaint_image, patch.mask, patch.encoded_image), held))
                      and tuple(patch.encoded_image.shape) == (1, 33, 12, 16), f"{tuple(patch.encoded_image.shape)}")
    return r


def test_zimage_controlnet_cores_patch_found_and_copied_on_a_clone_one_copy_in_both_lists(zimage_patch):
    ok, detail = zimage_patch["copied"]
    assert ok, detail


def test_zimage_controlnet_hint_inpaint_image_and_mask_cut_to_the_crop_no_encode_kept(zimage_patch):
    ok, detail = zimage_patch["cut"]
    assert ok, detail


def test_zimage_controlnet_the_cut_keeps_the_patchs_sigma_range(zimage_patch):
    """start_percent / end_percent."""
    ok, detail = zimage_patch["range"]
    assert ok, detail


def test_zimage_controlnet_cores_call_encodes_the_cut_at_the_crops_sampling_size(zimage_patch):
    """The cut hint and inpaint image."""
    ok, detail = zimage_patch["encode"]
    assert ok, detail


def test_zimage_controlnet_the_model_connected_keeps_its_lists_patch_hint_and_encode(zimage_patch):
    ok, detail = zimage_patch["connected"]
    assert ok, detail


# --- Qwen-Image's Fun ControlNet in the conditioning --------------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen_fun_controlnet(detailer):
    """crop_conditioning on Qwen-Image's Fun ControlNet as core's Apply ControlNet (ControlNetApplyAdvanced) puts it
    there: a QwenFunControlNet configured as core's loader configures it (load_controlnet_qwen_fun), its control model an
    empty torch module (no weights) that core wraps in its patcher as it wraps a loaded one, and a stand-in VAE that
    records what it is given and stops get_control before the control model would run. Each link is copied through
    core's own copy(), so the copy keeps its class and settings and drops the hint core cached for another latent size;
    the hint is cut to the crop, and core scales the cut to the crop's sampling size before its VAE encode."""
    import comfy.controlnet
    import comfy.latent_formats
    import comfy.utils
    import nodes
    import torch

    cond, crop = detailer

    class Stop(Exception):
        pass

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(pixels.clone())
            raise Stop  # the control model (no weights) would run next

        def spacial_compression_encode(self):
            return 8

    vae = VAE()
    control = comfy.controlnet.QwenFunControlNet(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.Wan21(),
                                                 concat_mask=False, load_device=torch.device("cpu"), extra_conds=[])
    image = torch.rand(1, 96, 128, 3)
    positive, negative = nodes.ControlNetApplyAdvanced().apply_controlnet([[torch.zeros(1, 2, 4), {}]], [[torch.zeros(1, 2, 4), {}]],
                                                                          control, image, 1.0, 0.0, 1.0, vae=vae)
    applied = positive[0][1]["control"]
    applied.cond_hint = torch.zeros(1, 16, 1, 12, 16)  # the hint core cached in a run at the image's own size
    held = (applied.cond_hint_original, applied.cond_hint, dict(positive[0][1]), dict(negative[0][1]))

    done = {}
    cut_positive = cond.crop_conditioning(positive, crop, 128, 96, done)
    cut_negative = cond.crop_conditioning(negative, crop, 128, 96, done)
    cut = cut_positive[0][1]["control"]
    r = {}
    r["class"] = (type(cut) is comfy.controlnet.QwenFunControlNet and cut is not applied, f"{type(cut).__name__}")
    r["shared"] = (cut_negative[0][1]["control"] is cut, "")
    r["settings"] = (cut.vae is vae and cut.latent_format is applied.latent_format and cut.concat_mask is False
                     and cut.extra_concat_orig == [] and cut.extra_conds == [] and cut.compression_ratio == 1
                     and cut.upscale_algorithm == applied.upscale_algorithm
                     and (cut.strength, cut.timestep_percent_range) == (1.0, (0.0, 1.0)),
                     f"{cut.vae} {cut.concat_mask} {cut.extra_concat_orig}")
    r["no_hint"] = (cut.cond_hint is None, "")
    r["cut"] = (tuple(cut.cond_hint_original.shape) == (1, 3, 64, 64)
                and torch.equal(cut.cond_hint_original, image.movedim(-1, 1)[..., 16:80, 32:96]),
                f"{tuple(cut.cond_hint_original.shape)}")

    cut.control_model = types.SimpleNamespace(dtype=torch.float32)  # get_control reads its dtype before the hint
    try:
        cut.get_control(torch.zeros(1, 16, crop.height // 8, crop.width // 8), torch.tensor([0.5]),
                        {"c_crossattn": torch.zeros(1, 2, 4)}, [1], {})
    except Stop:
        pass
    want = comfy.utils.common_upscale(cut.cond_hint_original, crop.width, crop.height, cut.upscale_algorithm, "center").movedim(1, -1)
    r["encode"] = (len(vae.encoded) == 1 and torch.equal(vae.encoded[0], want), f"{[tuple(e.shape) for e in vae.encoded]}")
    r["connected"] = (positive[0][1] == held[2] and negative[0][1] == held[3] and positive[0][1]["control"] is applied
                      and applied.cond_hint_original is held[0] and applied.cond_hint is held[1]
                      and applied.previous_controlnet is None, "")
    return r


@pytest.mark.parametrize("key", ["class", "shared", "settings", "no_hint", "cut", "encode", "connected"])
def test_qwen_fun_controlnet_cut(qwen_fun_controlnet, key):
    """class: the copy keeps core's class; shared: the positive and the negative share one copy, as Apply ControlNet
    shares one link; settings: the copy keeps the VAE, the latent format and the mask settings; no_hint: the copy has no
    cached hint; cut: the hint cut to the crop; encode: core's get_control hands the VAE the cut hint at the crop's
    sampling size; connected: the conditioning and the ControlNet connected are left as they are."""
    ok, detail = qwen_fun_controlnet[key]
    assert ok, detail


# --- Qwen-Image 2.1's Fun ControlNet ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def qwen21_patch(detailer):
    """crop_model on a model patched by core's own ZImageFunControlnet node, with an inpaint image and a mask: a
    QwenImage21FunControl built on the meta device, no weights (the node reads its class, the registration its count of
    control blocks), a stand-in VAE, and a stand-in model with Qwen-Image 2.1's model sampling and four blocks. Core
    registers the patch as its bound DIFFUSION_MODEL wrapper and a block patch on every second block; on a clone, both
    reach one copy whose hint, inpaint image and mask are cut to the crop (core scales them as they are), its strength,
    sigma range and blocks kept; core's model_patches_to runs on the clone, and core's own wrapper computes the control
    from the cut at the crop's sampling size; the model connected keeps its wrapper, its block patches and its patch,
    which computed nothing."""
    import comfy.ldm.qwen_image21.model
    import comfy.ops
    import comfy.patcher_extension
    import nodes
    import torch

    cond, crop = detailer

    class VAE:
        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 64, pixels.shape[1] // 16, pixels.shape[2] // 16)

        def spacial_compression_encode(self):
            return 16

    control = comfy.ldm.qwen_image21.model.QwenImage21FunControl(num_blocks=2, inner_dim=64, attention_head_dim=32,
                                                                 device="meta", operations=comfy.ops.manual_cast)
    model = detailer_model(blocks=4, shift=0.69)  # Qwen-Image 2.1's sampling settings (comfy/supported_models.py QwenImage21)
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    patched = nodes.NODE_CLASS_MAPPINGS["ZImageFunControlnet"]().diffsynth_controlnet(
        model, types.SimpleNamespace(model=control), vae, image=image, strength=0.8, inpaint_image=image, mask=mask,
        end_percent=0.5)[0]
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    wrappers = list(patched.wrappers[kind][None])
    patch = wrappers[0].__self__
    dit = patched.model_options["transformer_options"]["patches_replace"]["dit"]
    held, images = dict(dit), (patch.image, patch.inpaint_image, patch.mask)

    out = cond.crop_model(patched, crop, 128, 96)
    cut_wrappers = out.wrappers[kind][None]
    cut = cut_wrappers[0].__self__
    cut_dit = out.model_options["transformer_options"]["patches_replace"]["dit"]
    r = {}
    r["copied"] = (out is not patched and type(cut) is type(patch) and cut is not patch and len(cut_wrappers) == 1
                   and cut_wrappers[0].__func__ is type(patch).diffusion_model_wrapper
                   and sorted(cut_dit) == [("single_block", 0), ("single_block", 2)]
                   and all(type(b) is type(held[k]) and b is not held[k] and b.control_patch is cut and b.block_index == k[1]
                           and b.previous is None for k, b in cut_dit.items()),
                   f"{type(cut).__name__} { {k: type(b).__name__ for k, b in cut_dit.items()} }")
    r["cut"] = (torch.equal(cut.image, image[:, 16:80, 32:96]) and torch.equal(cut.inpaint_image, image[:, 16:80, 32:96])
                and torch.equal(cut.mask, mask[:, 16:80, 32:96]) and cut.control is None,
                f"{tuple(cut.image.shape)} {tuple(cut.mask.shape)}")
    r["settings"] = ((cut.strength, cut.sigma_range, cut.injection_layers) == (0.8, patch.sigma_range, [0, 2])
                     and patch.sigma_range[0] == 1.0 and 0.0 < patch.sigma_range[1] < 1.0,
                     f"{cut.sigma_range} {cut.injection_layers}")

    out.model_patches_to(torch.device("cpu"))
    vae.encoded.clear()
    latent = torch.zeros(1, 64, crop.height // 16, crop.width // 16)
    ran = cut_wrappers[0](lambda *args: "ran", latent, None, None, None, None, {"sigmas": torch.tensor([0.9])})  # inside the range
    r["control"] = (ran == "ran" and vae.encoded == [(1, 512, 512, 3)] * 2 and tuple(cut.control.shape) == (1, 129, 32, 32),
                    f"{vae.encoded} {None if cut.control is None else tuple(cut.control.shape)}")
    r["connected"] = (patched.wrappers[kind][None] == wrappers and dit == held
                      and all(b.control_patch is patch for b in dit.values())
                      and all(a is b for a, b in zip((patch.image, patch.inpaint_image, patch.mask), images))
                      and patch.control is None, "")
    return r


@pytest.mark.parametrize("key", ["copied", "cut", "settings", "control", "connected"])
def test_qwen_image_21_controlnet_cut(qwen21_patch, key):
    """copied: core's patch found behind its wrapper and copied on a clone, the wrapper and both block patches reach the
    copy; cut: the hint, the inpaint image and the mask cut to the crop, no control kept; settings: the cut keeps the
    patch's strength, sigma range (end_percent) and blocks; control: core's wrapper computes the control from the cut hint
    and inpaint image at the crop's sampling size; connected: the model connected keeps its wrapper, its block patches
    and its patch, which computed nothing."""
    ok, detail = qwen21_patch[key]
    assert ok, detail


# --- every ControlBase class of core ------------------------------------------------------------------------------------

CONTROLNET_KINDS = ("ControlNet", "QwenFunControlNet", "ControlNetSD35", "ControlLora", "T2IAdapter")


def made_controlnets():
    """One of each ControlBase class of core's comfy/controlnet.py, built without weights (the three ControlNet kinds on
    an empty torch module, which core wraps in its patcher as it wraps a loaded one)."""
    import comfy.controlnet as cn
    import comfy.latent_formats
    import torch

    cpu = torch.device("cpu")
    return [cn.ControlNet(torch.nn.Module(), load_device=cpu),
            cn.QwenFunControlNet(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.Wan21(),
                                 load_device=cpu, extra_conds=[]),
            cn.ControlNetSD35(torch.nn.Module(), compression_ratio=1, latent_format=comfy.latent_formats.SD3(),
                              concat_mask=True, load_device=cpu),
            cn.ControlLora({"input_hint_block.0.weight": torch.zeros(16, 3, 3, 3)}),
            cn.T2IAdapter(None, 3, 8, "nearest-exact", device=cpu)]


def test_cores_controlnet_module_has_these_five_controlbase_classes_and_no_other(comfy_runtime):
    import comfy.controlnet as cn

    def subclasses(c):
        return {s for k in c.__subclasses__() for s in {k, *subclasses(k)}}

    found = {k for k in subclasses(cn.ControlBase) if k.__module__ == "comfy.controlnet"}
    assert found == {type(c) for c in made_controlnets()}, sorted(k.__name__ for k in found)


@pytest.mark.parametrize("kind", CONTROLNET_KINDS)
def test_each_controlnet_is_copied_with_its_class_and_settings_its_hint_and_mask_cut(detailer, kind):
    """Applied by core's Apply ControlNet with a strength, a step range and a mask as an extra concat (as Apply ControlNet
    Inpainting hands one on): the copy, made by core's own copy(), keeps its class and settings, with its hint and its
    mask cut to the crop; the ControlNet connected keeps its own."""
    import nodes
    import torch

    cond, crop = detailer
    control = made_controlnets()[CONTROLNET_KINDS.index(kind)]
    assert type(control).__name__ == kind
    image, mask, vae = torch.rand(1, 96, 128, 3), torch.rand(1, 1, 96, 128), object()
    settings = ("strength", "timestep_percent_range", "compression_ratio", "upscale_algorithm", "latent_format", "vae", "concat_mask",
                "global_average_pooling", "strength_type", "preprocess_image", "control_model", "control_weights", "t2i_model", "channels_in")
    positive, _ = nodes.ControlNetApplyAdvanced().apply_controlnet([[torch.zeros(1, 2, 4), {}]], [[torch.zeros(1, 2, 4), {}]], control,
                                                                   image, 0.7, 0.1, 0.9, vae=vae, extra_concat=[mask])
    applied = positive[0][1]["control"]
    cut = cond.crop_conditioning(positive, crop, 128, 96, {})[0][1]["control"]
    assert type(cut) is type(applied) and cut is not applied and all(getattr(cut, k, None) is getattr(applied, k, None) for k in settings) \
        and (cut.strength, cut.timestep_percent_range) == (0.7, (0.1, 0.9)) \
        and torch.equal(cut.cond_hint_original, image.movedim(-1, 1)[..., 16:80, 32:96]) and len(cut.extra_concat_orig) == 1 \
        and torch.equal(cut.extra_concat_orig[0], mask[..., 16:80, 32:96]) \
        and applied.cond_hint_original.shape[-2:] == (96, 128) and applied.extra_concat_orig[0] is mask, \
        (type(cut).__name__, [k for k in settings if getattr(cut, k, None) is not getattr(applied, k, None)])


# --- areas ------------------------------------------------------------------------------------------------------------

AREA_NODES = ("Conditioning (Set Area)", "Conditioning (Set Area Percentage)", "Conditioning (Set Area Percentage Video)")


@pytest.mark.parametrize("dims", [(48, 64), (1, 48, 64)], ids=["4d", "5d"])
@pytest.mark.parametrize("name", AREA_NODES, ids=["set_area", "set_area_percentage", "set_area_percentage_video"])
def test_an_area_placed_on_a_crops_latent_samples_the_images_area_cut_to_the_crop(bcnodes, comfy_runtime, name, dims):
    """place_areas through core's own area code: core's Conditioning (Set Area), Conditioning (Set Area Percentage) and
    Conditioning (Set Area Percentage Video) on a 1024 x 768 px image, each resolved and narrowed by core
    (samplers.resolve_areas_and_cond_masks_multidim, get_area_and_mult) on the whole image's latent (8 px a cell; 5-D for
    the video node) and, placed, on the 4-D and 5-D latents of a 320 x 240 px crop sampled at 1024 x 768 px by a 16x VAE
    (5 image px a cell): in the crop core samples the image pixels it samples in the whole image, cut to the crop, within
    half a cell of the crop's latent. Core cannot take a 2-D percentage on a 5-D latent itself (its resolve indexes past
    the area); placed, it can."""
    import comfy.samplers
    import nodes
    import torch
    from comfy_extras.nodes_video_model import ConditioningSetAreaPercentageVideo

    cond = bcnodes["pipelines.detailer.conditioning"]
    crop = bcnodes["pipelines.detailer.region"].Crop(200, 100, 520, 340, 1024, 768)
    base = [[torch.zeros(1, 2, 4), {}]]
    made = {  # each: the image's rows 64-256 / 192-576 px, columns 320-576 / 256-512 px
        "Conditioning (Set Area)": lambda: nodes.ConditioningSetArea().append(base, 256, 192, 320, 64, 1.0)[0],
        "Conditioning (Set Area Percentage)":
            lambda: nodes.ConditioningSetAreaPercentage().append(base, 0.25, 0.5, 0.25, 0.25, 1.0)[0],
        "Conditioning (Set Area Percentage Video)":
            lambda: ConditioningSetAreaPercentageVideo().append(base, 0.25, 0.5, 1.0, 0.25, 0.25, 0.0, 1.0)[0],
    }

    def window(extra, dims):
        """(top, bottom, left, right): the cells of a latent of `dims` core samples the entry on."""
        conds = [dict(extra, model_conds={}, uuid=uuid.uuid4())]
        comfy.samplers.resolve_areas_and_cond_masks_multidim(conds, dims, "cpu")
        a = comfy.samplers.get_area_and_mult(conds[0], torch.zeros(1, 4, *dims), torch.tensor([0.5])).area
        n = len(a) // 2
        return a[2 * n - 2], a[2 * n - 2] + a[n - 2], a[2 * n - 1], a[2 * n - 1] + a[n - 1]

    conditioning = made[name]()
    whole = [side * 8 for side in window(conditioning[0][1], (1, 96, 128) if "Video" in name else (96, 128))]
    want = (max(whole[0], crop.y0), min(whole[1], crop.y1), max(whole[2], crop.x0), min(whole[3], crop.x1))
    (placed,) = cond.place_areas(conditioning, crop, 1024, 768, dims, "positive")
    cells = window(placed[1], dims)
    got = (crop.y0 + cells[0] * 5, crop.y0 + cells[1] * 5, crop.x0 + cells[2] * 5, crop.x0 + cells[3] * 5)
    assert max(abs(a - b) for a, b in zip(got, want)) <= 2.5 and placed[1]["strength"] == 1.0, (whole, cells, got, want)


# --- core's other model-patch ControlNets -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model_patch_kinds(detailer):
    """crop_model on core's other model-patch ControlNets, each core's own class on a model as its node patches it, no
    weights (stand-ins for the ControlNet model and the VAE): DiffSynthCnetPatch (Apply Qwen Image DiffSynth ControlNet,
    with a mask), WanUni3CCnetPatch (built and registered as Apply Wan Uni3C ControlNet does, which needs a Uni3C model),
    AnimaLLLitePatch with its attention and MLP patches (Apply Anima LLLite, with a mask) and MiniMaxH3FunControlPatch
    with its wrapper and block patches (Apply MiniMax H3 Fun ControlNet). On a clone, one copy, reached from everywhere
    the node put the patch, holds core's images and masks cut to the crop with what core computed from them dropped and
    every other setting kept; core's model_patches_to runs on the clone, and the DiffSynth copy encodes the cut at the
    crop's sampling size on its first call. SUPIRPatch, as Apply SUPIR Patch registers it, is an error that names it."""
    import sys

    import comfy.ldm.anima.lllite as lllite
    import comfy.ldm.supir.supir_patch
    import comfy.patcher_extension
    import nodes
    import torch

    cond, crop = detailer
    extras = sys.modules[nodes.NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"].__module__]

    class VAE:
        """Qwen-Image's VAE as the patches see it: 8x, a (B, 16, 1, h, w) latent."""

        def __init__(self):
            self.encoded = []

        def encode(self, pixels):
            self.encoded.append(tuple(pixels.shape))
            return torch.zeros(pixels.shape[0], 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    image, video, mask, vae = torch.rand(1, 96, 128, 3), torch.rand(2, 96, 128, 3), torch.zeros(1, 96, 128), VAE()
    mask[:, 20:60, 40:90] = 1.0
    box, box_hwc = (..., slice(16, 80), slice(32, 96)), (slice(None), slice(16, 80), slice(32, 96))
    r = {}

    # DiffSynth: the mask scaled onto the latent as it is (same aspect here), the hint encoded when applied
    diffsynth = types.SimpleNamespace(model=types.SimpleNamespace(additional_in_dim=4, process_input_latent_image=lambda x: x,
                                                                  control_block=lambda img, hint, index: torch.zeros_like(img)))
    patched = nodes.NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"]().diffsynth_controlnet(detailer_model(), diffsynth, vae, image,
                                                                                                0.8, mask=mask, end_percent=0.5)[0]
    patch = patched.model_options["transformer_options"]["patches"]["double_block"][0]
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.model_options["transformer_options"]["patches"]["double_block"][0]
    out.model_patches_to(torch.device("cpu"))
    vae.encoded.clear()
    cut({"x": torch.zeros(1, 16, 1, crop.height // 8, crop.width // 8), "img": torch.zeros(1, 32, 8), "block_index": 0,
         "transformer_options": {"sigmas": torch.tensor([0.9])}})
    r["diffsynth_copied"] = (type(cut) is extras.DiffSynthCnetPatch and cut is not patch and torch.equal(cut.image, image[box_hwc])
                             and torch.equal(cut.mask, patch.mask[box]) and (cut.strength, cut.sigma_range) == (0.8, patch.sigma_range),
                             "")
    r["diffsynth_encode"] = (vae.encoded == [(1, 512, 512, 3)] and tuple(cut.encoded_image.shape) == (1, 17, 1, 64, 64)
                             and patched.model_options["transformer_options"]["patches"]["double_block"] == [patch]
                             and tuple(patch.encoded_image.shape) == (1, 17, 1, 12, 16)
                             and patch.encoded_image_size == (96, 128), f"{vae.encoded} {tuple(cut.encoded_image.shape)}")

    # Wan's Uni3C
    patched = detailer_model().clone()
    patch = extras.WanUni3CCnetPatch(types.SimpleNamespace(), video, vae, None, 0.8, 1.0, 0.25)
    patched.set_model_double_block_patch(patch)
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.model_options["transformer_options"]["patches"]["double_block"][0]
    out.model_patches_to(torch.device("cpu"))
    r["uni3c"] = (type(cut) is extras.WanUni3CCnetPatch and cut is not patch and torch.equal(cut.render_video, video[box_hwc])
                  and cut.prepared_render is None and (cut.strength, cut.sigma_start, cut.sigma_end, cut.vae) == (0.8, 1.0, 0.25, vae)
                  and patch.render_video is video, "")

    # Anima's LLLite: the patch and the three that read what it computes by the patch object
    anima = types.SimpleNamespace(model=types.SimpleNamespace(cond_in_channels=4))  # an inpaint LLLite: hint and mask
    patched = nodes.NODE_CLASS_MAPPINGS["AnimaLLLiteApply"]().apply_patch(detailer_model(), anima, image, 0.8, 0.0, 0.5, mask=mask)[0]
    lists = patched.model_options["transformer_options"]["patches"]
    patch = lists["post_input"][0]
    out = cond.crop_model(patched, crop, 128, 96)
    cut_lists = out.model_options["transformer_options"]["patches"]
    cut = cut_lists["post_input"][0]
    out.model_patches_to(torch.device("cpu"))
    r["lllite_copied"] = (type(cut) is lllite.AnimaLLLitePatch and cut is not patch and torch.equal(cut.image, image[box_hwc])
                          and torch.equal(cut.mask, mask[box])
                          and (cut.strength, cut.sigma_start, cut.sigma_end) == (0.8, patch.sigma_start, patch.sigma_end), "")
    r["lllite_patches"] = (all(type(cut_lists[n][0]) is type(lists[n][0]) and cut_lists[n][0].patch is cut and lists[n][0].patch is patch
                               for n in ("attn1_patch", "attn2_patch", "mlp_patch"))
                           and cut_lists["attn1_patch"][0].targets is lists["attn1_patch"][0].targets, "")

    # MiniMax H3's Fun ControlNet: a wrapper and a block patch per injection layer
    minimax = nodes.NODE_CLASS_MAPPINGS["MiniMaxH3FunControlNetApply"]
    patched = minimax.execute(detailer_model(), types.SimpleNamespace(model=types.SimpleNamespace(injection_layers=(0, 5))), vae, 0.8,
                              0.0, 0.5, control_video=video, mask=mask, source_video=video).args[0]
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    patch = patched.wrappers[kind][None][0].__self__
    out = cond.crop_model(patched, crop, 128, 96)
    cut = out.wrappers[kind][None][0].__self__
    blocks = out.model_options["transformer_options"]["patches_replace"]["dit"]
    out.model_patches_to(torch.device("cpu"))
    r["minimax"] = (type(cut) is type(patch) and cut is not patch and sorted(blocks) == [("double_block", 0), ("double_block", 5)]
                    and all(b.control_patch is cut for b in blocks.values()) and torch.equal(cut.control_video, patch.control_video[box])
                    and torch.equal(cut.source_video, patch.source_video[box]) and torch.equal(cut.mask, mask[box])
                    and cut.control_latent is None
                    and (cut.strength, cut.sigma_start, cut.sigma_end) == (0.8, patch.sigma_start, patch.sigma_end)
                    and all(b.control_patch is patch for b in patched.model_options["transformer_options"]["patches_replace"]["dit"].values()),
                    "")

    # SUPIR: the whole image's latent
    patched = detailer_model().clone()
    comfy.ldm.supir.supir_patch.SUPIRPatch(types.SimpleNamespace(), [], torch.zeros(1, 4, 12, 16), 1.0, 1.0).register(patched)
    try:
        cond.crop_model(patched, crop, 128, 96)
        error = ""
    except ValueError as e:
        error = str(e)
    r["supir"] = ("SUPIRPatch" in error and "cannot use" in error, error)
    return r


@pytest.mark.parametrize("key", ["diffsynth_copied", "diffsynth_encode", "uni3c", "lllite_copied", "lllite_patches", "minimax",
                                 "supir"])
def test_model_patch_controlnet_cut(model_patch_kinds, key):
    """diffsynth_copied: core's DiffSynth patch copied on a clone, its hint and mask cut, strength and sigma range kept;
    diffsynth_encode: core's call encodes the cut hint at the crop's sampling size, the model connected keeps its patch
    and its encode; uni3c: core's Uni3C patch copied on a clone, its render video cut, nothing encoded kept, settings
    kept; lllite_copied: core's Anima LLLite patch copied on a clone, its hint and mask cut, settings kept;
    lllite_patches: its attention and MLP patches copied, each reaching the copy, the model connected keeps its own;
    minimax: core's MiniMax H3 patch copied on a clone, its wrapper and block patches reaching the copy, its videos and
    mask cut, nothing computed kept, settings kept; supir: core's SUPIRPatch on the model is an error that names it."""
    ok, detail = model_patch_kinds[key]
    assert ok, detail


# --- the model the Detailer samples with --------------------------------------------------------------------------------


def tracked_after_an_interrupt(monkeypatch, core, sample, connected):
    """(the model ComfyUI's record of it tracks once the sampling `sample()` runs is interrupted and its frames are freed
    by the garbage collector, whether the model sampled was a clone of `connected`). The sampler is replaced by a
    stand-in that takes the record and raises core's interrupt."""
    import gc

    import comfy.model_management as mm

    seen = {}

    def interrupted(model, *args, **kwargs):  # libs/sampling.ksampler's place: core's sampler loads `model`
        seen["record"], seen["below"] = mm.LoadedModel(model), model.parent is connected
        raise mm.InterruptProcessingException()

    with monkeypatch.context() as mp:
        mp.setattr(core, "ksampler", interrupted)
        try:
            sample()
        except mm.InterruptProcessingException as e:
            cycle = [e]  # the traceback and its frames in a reference cycle, as ComfyUI's executor leaves them
            cycle.append(cycle)
            del cycle
    gc.collect()
    return seen["record"].model, seen["below"]


@pytest.fixture(scope="module")
def record_setup(bcnodes, comfy_runtime):
    """The Detailer's run settings on a 128 x 96 px image with a small mask, and a model patched by core's DiffSynth
    ControlNet node (a model-patch ControlNet: each crop gets a clone of its own); Qwen-Image's VAE as the patch and the
    inpaint conditioning see it (8x, a (B, 16, 1, h, w) latent), no weights."""
    import nodes
    import torch

    core = bcnodes["pipelines.detailer.core"]

    class VAE:
        def encode(self, pixels):
            return torch.zeros(pixels.shape[0], 16, 1, pixels.shape[1] // 8, pixels.shape[2] // 8)

        def spacial_compression_encode(self):
            return 8

    image, mask = torch.rand(1, 96, 128, 3), torch.zeros(1, 96, 128)
    mask[:, 40:60, 50:70] = 1.0
    settings = core.Settings(vae=VAE(), positive=[[torch.zeros(1, 2, 4), {}]], negative=[[torch.zeros(1, 2, 4), {}]], seed=0,
                             steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=0.5, size=64, crop_size=128)
    diffsynth = types.SimpleNamespace(model=types.SimpleNamespace(additional_in_dim=4, process_input_latent_image=lambda x: x))
    patched = nodes.NODE_CLASS_MAPPINGS["QwenImageDiffsynthControlnet"]().diffsynth_controlnet(detailer_model(), diffsynth, VAE(),
                                                                                                image, 0.8)[0]
    return core, image, mask, settings, patched


@pytest.mark.parametrize("which", ["plain", "diffsynth"])
def test_the_model_sampled_is_one_clone_below_the_model_connected_and_comfys_record_follows_it(record_setup, monkeypatch,
                                                                                               which):
    """The model the Detailer samples a region with is one clone below the model connected, so ComfyUI's record of it
    (comfy.model_management.LoadedModel) survives an interrupt. ComfyUI's executor leaves an interrupted node's frames in
    a reference cycle, so the sampled patcher is freed by the garbage collector, and the record follows a freed patcher
    to its parent only while that parent lives: the model connected does (ComfyUI's cache holds it), a clone the Detailer
    made dies in the same collection, and the record is then dead (every later model load warns "memory leak with model
    ..." and runs a full collection). A model without a model-patch ControlNet (plain) samples the run's Differential
    Diffusion clone, one with core's DiffSynth ControlNet the crop's own."""
    core, image, mask, settings, patched = record_setup
    connected = detailer_model() if which == "plain" else patched
    tracked, below = tracked_after_an_interrupt(monkeypatch, core, lambda: core.run(image, mask, connected, settings, 64),
                                                connected)
    assert below and tracked is connected, (below, tracked)


def test_control_a_clone_of_the_runs_differential_diffusion_clone_loses_comfys_record(detailer, record_setup, monkeypatch):
    """The structure the Detailer had before: a clone of the run's Differential Diffusion clone is freed with it."""
    cond, crop = detailer
    core, _, _, _, patched = record_setup

    def clone_of_the_runs_clone():
        sampler = core.differential(patched)
        core.ksampler(cond.crop_model(sampler, crop, 128, 96))

    tracked, below = tracked_after_an_interrupt(monkeypatch, core, clone_of_the_runs_clone, patched)
    assert not below and tracked is None, (below, tracked)
