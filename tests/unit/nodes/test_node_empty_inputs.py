"""Every node with None / empty input: an empty input gives an empty output, None (a missing input) an error naming
the input or a blocked output, never a made-up value; plus plain spot checks of node outputs. On the real ComfyUI,
its folders in tmp_path (no model file on disk), its ExecutionBlocker, MemoryState, CausalMemoryCache (recorded) and
colour transfers, Patch Sage Attention's model core's ModelPatcher around an empty torch module; the SeedVR2 VAE is a
stand-in.

The checks run once, in order, as one sequence: a check can read what the steps before it did (the files a save
wrote, a caption edited, a root opened). Each check is one test, test_check[<its name>], which fails with the error
its check raised.
"""

import ast
import inspect
import json
import os
import textwrap

import pytest
import torch


def run_checks(m, tmp, monkeypatch, check):
    """The checks, in order, each through check(name, fn): fn returns a true value or raises. `m` is the pack (the
    bcnodes fixture), `tmp` the root of ComfyUI's folders (comfy_folders)."""
    import comfy.cli_args
    import comfy.model_patcher
    import folder_paths
    from comfy.ldm.seedvr import vae as seedvr_vae
    from comfy.ldm.seedvr.vae import MemoryState
    from comfy_execution.graph import ExecutionBlocker

    class RecordedCache(seedvr_vae.CausalMemoryCache):
        """Core's CausalMemoryCache, each one made kept in `made` with whether it was freed."""

        made = []

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.freed = False
            RecordedCache.made.append(self)

        def free(self):
            super().free()
            self.freed = True

    monkeypatch.setattr(seedvr_vae, "CausalMemoryCache", RecordedCache)
    monkeypatch.setattr(comfy.cli_args.args, "disable_metadata", False)  # ComfyUI started without --disable-metadata

    blank = torch.zeros((1, 64, 64))
    empty_mask = torch.zeros((0, 8, 8))

    def blocked(value, start):
        return isinstance(value, ExecutionBlocker) and value.message.startswith(start)

    def names_input(fn, message):
        """fn() raises a ValueError whose message is `message`."""
        try:
            fn()
        except ValueError as e:
            return str(e) == message
        return False

    lb = m["logic"].LogicBoolean()
    check("LogicBoolean 0.0", lambda: lb.return_boolean(0.0) == (False, 0, 0, 0.0) or _fail())
    check("LogicBoolean default", lambda: lb.return_boolean() == (True, 1, 1, 1.0) or _fail())

    ime = m["logic"].IsMaskEmpty()
    check("IsMaskEmpty None", lambda: ime.is_empty(None) == (True,) or _fail())
    check("IsMaskEmpty empty tensor", lambda: ime.is_empty(empty_mask) == (True,) or _fail())

    mfh = m["mask"].MaskFillHoles()
    check("MaskFillHoles None -> ValueError naming masks",
          lambda: names_input(lambda: mfh.fill_region(None), "Mask Fill Holes: the masks input got no MASK: it is not connected, or the node feeding it gave none.") or _fail())
    check("MaskFillHoles empty tensor", lambda: torch.equal(mfh.fill_region(empty_mask)[0], blank) or _fail())
    check("MaskFillHoles nothing wired -> ValueError", lambda: _raises(ValueError, lambda: mfh.fill_region()))

    mg = m["mask"].MaskGrow()
    check("MaskGrow None -> ValueError naming mask",
          lambda: names_input(lambda: mg.mask_grow(True, 4, 4, mask=None), "MaskGrow: the mask input got no MASK: it is not connected, or the node feeding it gave none.") or _fail())
    check("MaskGrow empty tensor", lambda: torch.equal(mg.mask_grow(False, -2, 0, mask=empty_mask)[0], blank) or _fail())
    check("MaskGrow nothing wired -> ValueError", lambda: _raises(ValueError, lambda: mg.mask_grow(True, 4, 4)))

    dmi = m["mask"].DrawMaskOnImage()
    img = torch.rand(2, 8, 8, 3)
    check("DrawMaskOnImage None mask -> ValueError naming mask",
          lambda: names_input(lambda: dmi.apply(img, None, "255, 0, 0"), "Draw Mask On Image: the mask input got no MASK: it is not connected, or the node feeding it gave none.") or _fail())
    check("DrawMaskOnImage empty mask -> image unchanged", lambda: dmi.apply(img, empty_mask, "255, 0, 0")[0] is img or _fail())
    check("DrawMaskOnImage empty image batch", lambda: dmi.apply(torch.zeros((0, 8, 8, 3)), blank, "0, 0, 0")[0].shape == (0, 8, 8, 3) or _fail())
    check("DrawMaskOnImage None image -> ValueError", lambda: _raises(ValueError, lambda: dmi.apply(None, blank, "0, 0, 0")))
    check("DrawMaskOnImage full mask, opaque red -> red", lambda: torch.equal(dmi.apply(img, torch.ones(1, 8, 8), "255, 0, 0")[0], torch.tensor([1.0, 0.0, 0.0]).expand(2, 8, 8, 3)) or _fail())

    bm = m["mask"].BlockifyMask()
    check("BlockifyMask None -> ValueError", lambda: _raises(ValueError, lambda: bm.process(None, 32)))
    check("BlockifyMask empty tensor", lambda: torch.equal(bm.process(empty_mask, 32)[0], blank) or _fail())
    check("BlockifyMask zero mask stays zero", lambda: torch.equal(bm.process(torch.zeros(2, 16, 16), 8)[0], torch.zeros(2, 16, 16)) or _fail())

    rmb = m["mask"].RepeatMaskBatch()
    check("RepeatMaskBatch None -> ValueError", lambda: _raises(ValueError, lambda: rmb.repeat(None, 3)))
    check("RepeatMaskBatch empty tensor", lambda: torch.equal(rmb.repeat(empty_mask, 3)[0], blank) or _fail())
    check("RepeatMaskBatch 2 masks x 3 -> 6, in batch order", lambda: (lambda x: torch.equal(rmb.repeat(x, 3)[0], torch.cat([x, x, x])))(torch.rand(2, 4, 4)) or _fail())

    irs = m["image_scale"].ImageResize()
    resize_kw = dict(width=32, height=32, upscale_method="bilinear", keep_proportion="pad", pad_color="0, 0, 0", crop_position="center", divisible_by=2)
    check("ImageResize None image -> ValueError", lambda: _raises(ValueError, lambda: irs.resize(None, **resize_kw)))
    check("ImageResize empty batch", lambda: irs.resize(torch.zeros((0, 16, 8, 3)), **resize_kw)[0].shape == (0, 32, 32, 3) or _fail())
    at_size = torch.rand(1, 32, 32, 3)
    check("ImageResize pad at the output size -> the same tensor, a zero mask of its size (no padding)",
          lambda: (lambda r: r[0] is at_size and r[1:3] == (32, 32) and torch.equal(r[3], torch.zeros(1, 32, 32)))(irs.resize(at_size, **resize_kw)) or _fail())
    check("ImageResize stretch at the output size -> the same tensor, (1, 64, 64) zero mask",
          lambda: (lambda r: r[0] is at_size and torch.equal(r[3], blank))(irs.resize(at_size, **dict(resize_kw, keep_proportion="stretch"))) or _fail())
    check("ImageResize pad without a mask -> padding mask, 1 = padding",
          lambda: (lambda r: r[0].shape == (1, 32, 32, 3) and r[3].shape == (1, 32, 32) and r[3][0, 0, 0] == 1 and r[3][0, 16, 16] == 0)(irs.resize(torch.rand(1, 16, 8, 3), **resize_kw)) or _fail())

    isr = m["image_scale"].ImageScaleByAspectRatio()
    scale_kw = dict(aspect_ratio="original", proportional_width=1, proportional_height=1, fit="crop", method="lanczos",
                    round_to_multiple="16", scale_to_side="longest", scale_to_length=64, background_color="#000000")
    image = torch.rand(2, 48, 96, 3)
    check("ImageScale nothing wired -> ValueError", lambda: _raises(ValueError, lambda: isr.scale(**scale_kw)))
    check("ImageScale image only -> zero mask (B, H, W)",
          lambda: torch.equal(isr.scale(image=image, **scale_kw)[1], torch.zeros((2, 32, 64))) or _fail())
    check("ImageScale placeholder mask -> zero mask (B, H, W)",
          lambda: torch.equal(isr.scale(image=image, mask=blank, **scale_kw)[1], torch.zeros((2, 32, 64))) or _fail())
    check("ImageScale outputs: image (B, H, W, 3), box, width, height",
          lambda: (lambda r: r[0].shape == (2, 32, 64, 3) and r[2] == [96, 48] and (r[3], r[4]) == (64, 32))(isr.scale(image=image, **scale_kw)) or _fail())
    check("ImageScale mask size mismatch -> ValueError",
          lambda: _raises(ValueError, lambda: isr.scale(image=image, mask=torch.ones(1, 10, 10), **scale_kw)))
    check("ImageScale mask only -> IMAGE blocked (naming image), mask (1, 32, 64)",
          lambda: (lambda r: blocked(r[0], "Image Scale By Aspect Ratio: no IMAGE on the image input.") and r[1].shape == (1, 32, 64))(
              isr.scale(mask=torch.ones(1, 48, 96), **scale_kw)) or _fail())
    check("ImageScale empty image batch + mask -> IMAGE (0, 32, 64, 3), never None",
          lambda: isr.scale(image=torch.zeros(0, 48, 96, 3), mask=torch.ones(1, 48, 96), **scale_kw)[0].shape == (0, 32, 64, 3) or _fail())

    jil = m["lists"].JoinImageLists()
    check("JoinImageLists no inputs", lambda: jil.join_lists() == ([], []) or _fail())
    check("JoinImageLists None inputs", lambda: jil.join_lists(In1=None, In2=None) == ([], []) or _fail())
    check("JoinImageLists empty lists", lambda: jil.join_lists(In1=[], In2=[]) == ([], [0, 0]) or _fail())

    me = m["math_expression"].MathExpression()
    check("MathExpression empty expression -> both outputs blocked, no value shown",
          lambda: (lambda r: r["ui"]["value"] == [] and all(blocked(x, "Math Expression: the expression is empty.") for x in r["result"]))(me.run(""))
          or _fail())
    check("MathExpression whitespace expression -> blocked",
          lambda: all(blocked(x, "Math Expression") for x in me.run(" \n ")["result"]) or _fail())
    check("MathExpression None expression -> blocked", lambda: all(blocked(x, "Math Expression") for x in me.run(None)["result"]) or _fail())
    check("MathExpression unconnected input -> ValueError", lambda: _raises(ValueError, lambda: me.run("a + 1")))

    pl = m["prompt_list"].PromptList()
    check("PromptList empty text -> ValueError", lambda: _raises(ValueError, lambda: pl.make_list("")))
    check("PromptList None text -> ValueError", lambda: _raises(ValueError, lambda: pl.make_list(None)))
    check("PromptList start beyond end -> ValueError", lambda: _raises(ValueError, lambda: pl.make_list("a\nb", start_index=99, max_rows=5)))

    apl = m["prompt_list"].AspectPromptList()
    check("AspectPromptList empty text -> ValueError", lambda: _raises(ValueError, lambda: apl.make_list("")))
    check("AspectPromptList None text -> ValueError", lambda: _raises(ValueError, lambda: apl.make_list(None)))
    check("AspectPromptList two sections", lambda: apl.make_list("[8x16]\na\n[24x8]\nb") == (["a", "b"], ["a", "b"], [8, 24], [16, 8]) or _fail())

    sw = m["any_switch"].AnySwitch()
    check("AnySwitch no inputs -> None", lambda: sw.switch() == (None,) or _fail())
    check("AnySwitch all None -> None", lambda: sw.switch(any_01=None, any_02=None) == (None,) or _fail())
    check("AnySwitch skips None", lambda: sw.switch(any_01=None, any_02=0, any_03=5) == (0,) or _fail())

    ss = m["select_switch"].SelectSwitch()
    check("SelectSwitch no options -> ValueError", lambda: _raises(ValueError, lambda: ss.select("")))
    check("SelectSwitch unconnected selection -> ValueError", lambda: _raises(ValueError, lambda: ss.select("option_a")))
    check("SelectSwitch None input passes None", lambda: ss.select("option_a", option_a=None) == (None,) or _fail())

    cpp = m["cond_pipe"].CondPipePack()
    check("CondPipePack no inputs -> four empty slots",
          lambda: cpp.pack() == (m["cond_pipe"].CondPipe(positive=None, negative=None, cn_positive=None, cn_negative=None),) or _fail())

    bn = m["birefnet"].BiRefNetRemoveBackground()
    check("BiRefNet empty batch (no model load)", lambda: bn.remove_background(torch.zeros((0, 8, 8, 3)), "BiRefNet_lite")[1].shape == (0, 64, 64) or _fail())
    check("BiRefNet empty batch -> 3 outputs, MASK_IMAGE (0,64,64,3)", lambda: bn.remove_background(torch.zeros((0, 8, 8, 3)), "BiRefNet_lite")[2].shape == (0, 64, 64, 3) or _fail())
    check("BiRefNet None image -> ValueError naming image",
          lambda: names_input(lambda: bn.remove_background(None, "BiRefNet_lite"), "BiRefNet Remove Background: the image input got no IMAGE: it is not connected, or the node feeding it gave none.") or _fail())
    da = m["depth_anything"].DepthAnythingV2()
    check("DepthAnythingV2 empty batch (no model load)", lambda: da.estimate_depth(torch.zeros((0, 8, 8, 3)), 518)[0].shape == (0, 64, 64, 3) or _fail())
    check("DepthAnythingV2 None image -> ValueError", lambda: _raises(ValueError, lambda: da.estimate_depth(None, 518)))

    ku = m["kandinsky"].KandinskyImageUpscale()
    ku_inputs = ku.INPUT_TYPES()["required"]
    ku_kw = dict(model="kandinsky_imagesr_2.0_int8_convrot.safetensors", vae="kandinsky_imagesr_2.0_vae.safetensors",
                 scale="x4", creativity=4, overlap=0.25, attention="comfyui")
    check("KandinskyImageUpscale INPUT_TYPES with no file on disk: the default model and VAE offered, scale x4, "
          "creativity 4, overlap 0.25, attention comfyui",
          lambda: ([(k, v[1]["default"]) for k, v in ku_inputs.items() if k != "image"] == list(ku_kw.items())
                   and ku_inputs["model"][0] == [ku_kw["model"]] and ku_inputs["vae"][0] == [ku_kw["vae"]]
                   and ku_inputs["scale"][0] == ["x1", "x2", "x4"] and ku_inputs["attention"][0] == ["comfyui", "sage"]
                   and (ku_inputs["creativity"][1]["min"], ku_inputs["creativity"][1]["max"]) == (0, 8)
                   and (ku_inputs["overlap"][1]["min"], ku_inputs["overlap"][1]["max"]) == (0.0, 0.95)) or _fail())
    check("KandinskyImageUpscale None image -> ValueError", lambda: _raises(ValueError, lambda: ku.upscale(None, **ku_kw)))
    check("KandinskyImageUpscale empty batch -> an empty batch at the scaled size, the input's dtype (no model load)",
          lambda: (lambda o: o.shape == (0, 32, 40, 3) and o.dtype == torch.float16)(
              ku.upscale(torch.zeros((0, 16, 20, 3), dtype=torch.float16), **dict(ku_kw, scale="x2"))[0]) or _fail())
    check("KandinskyImageUpscale on a device without CUDA -> RuntimeError (no model load)",
          lambda: _raises(RuntimeError, lambda: ku.upscale(torch.rand(1, 8, 8, 3), **ku_kw)))

    # The matte options run on a synthetic matte: a white image, a 16x16 matte
    # that is 1 in the centre 8x8 square and 0 outside.
    finish = m["pipelines.matting"].finish
    rgb = torch.ones((1, 16, 16, 3))
    matte = torch.zeros((1, 16, 16))
    matte[:, 4:12, 4:12] = 1.0
    check("BiRefNet finish shapes (Alpha)", lambda: tuple(t.shape for t in finish(rgb, matte)) == ((1, 16, 16, 4), (1, 16, 16), (1, 16, 16, 3)) or _fail())
    check("BiRefNet finish alpha = matte", lambda: torch.equal(finish(rgb, matte)[0][..., 3], matte) or _fail())
    check("BiRefNet finish Color: RGB out, bg where matte is 0", lambda: (lambda img: img.shape == (1, 16, 16, 3) and torch.allclose(img[0, 0, 0], torch.tensor([1.0, 0.0, 0.0])) and torch.allclose(img[0, 8, 8], torch.tensor([1.0, 1.0, 1.0])))(finish(rgb, matte, background="Color", background_color="#ff0000")[0]) or _fail())
    check("BiRefNet finish short colour form", lambda: torch.allclose(finish(rgb, matte, background="Color", background_color="#0f0")[0][0, 0, 0], torch.tensor([0.0, 1.0, 0.0])) or _fail())
    check("BiRefNet finish bad colour -> ValueError", lambda: _raises(ValueError, lambda: finish(rgb, matte, background="Color", background_color="red")))
    check("BiRefNet finish invert", lambda: torch.equal(finish(rgb, matte, invert_output=True)[1], 1 - matte) or _fail())
    check("BiRefNet finish offset +1 grows by one pixel", lambda: (lambda mk: mk[0, 3, 3] == 1 and mk[0, 2, 2] == 0)(finish(rgb, matte, mask_offset=1)[1]) or _fail())
    check("BiRefNet finish offset -1 shrinks by one pixel", lambda: (lambda mk: mk[0, 4, 4] == 0 and mk[0, 5, 5] == 1)(finish(rgb, matte, mask_offset=-1)[1]) or _fail())
    check("BiRefNet finish blur softens the edge, keeps range", lambda: (lambda mk: 0 < mk[0, 4, 8] < 1 and mk.min() >= 0 and mk.max() <= 1)(finish(rgb, matte, mask_blur=2)[1]) or _fail())
    check("BiRefNet finish sensitivity 0.5 amplifies a faint matte", lambda: torch.allclose(finish(rgb, matte * 0.4, sensitivity=0.5)[1][0, 8, 8], torch.tensor(0.6)) or _fail())
    check("BiRefNet finish refine keeps a hard matte's interior", lambda: torch.allclose(finish(rgb, matte, refine_foreground=True)[0][0, 8, 8], torch.tensor([1.0, 1.0, 1.0, 1.0])) or _fail())
    check("BiRefNet finish MASK_IMAGE is the matte on 3 channels", lambda: torch.equal(finish(rgb, matte)[2][..., 1], matte) or _fail())

    sd = m["seed"].Seed()
    check("Seed None -> ValueError", lambda: _raises(ValueError, lambda: sd.main(None)))
    check("Seed 0 stays 0", lambda: sd.main(0) == (0,) or _fail())
    check("Seed -1 -> concrete, never -1", lambda: (lambda s: s != -1 and 0 <= s <= 2 ** 53 - 1)(sd.main(-1)[0]) or _fail())
    check("Seed -1 with no prompt/workflow", lambda: sd.main(-1, prompt=None, extra_pnginfo=None, unique_id="5")[0] >= 0 or _fail())

    def seed_metadata():
        prompt = {"5": {"class_type": "BC_Seed", "inputs": {"seed": -1}}}
        info = {"workflow": {"nodes": [{"id": 5, "type": "BC_Seed", "widgets_values": [-1]}]}}
        (s,) = sd.main(-1, prompt=prompt, extra_pnginfo=info, unique_id="5")
        assert prompt["5"]["inputs"]["seed"] == s and info["workflow"]["nodes"][0]["widgets_values"] == [s]
    check("Seed -1 written back into prompt + workflow metadata", seed_metadata)

    st = m["show_text"].ShowText()
    check("ShowText None", lambda: st.show(None) == {"ui": {"text": []}, "result": ([],)} or _fail())
    check("ShowText empty list", lambda: st.show([]) == {"ui": {"text": []}, "result": ([],)} or _fail())
    check("ShowText list with None", lambda: st.show(["a", None])["ui"]["text"] == ["a", ""] or _fail())

    qlm = m["lm"].QwenLM()
    check("QwenLM INPUT_TYPES with no file or LoRA on disk", lambda: (lambda r: r["model"][1]["default"] in r["model"][0]
          and r["lora"][0] == ["None"])(qlm.INPUT_TYPES()["required"]) or _fail())
    check("QwenLM empty user, no image -> ValueError (before any file search)",
          lambda: _raises(ValueError, lambda: qlm.generate("Qwen3.5-9B", "INT8 ConvRot", "None", 1.0, False, 8, 0, True, "", "", "")))
    lml = m["lm"].LMLoader()
    check("LMLoader INPUT_TYPES with no file or LoRA on disk", lambda: (lambda r: r["model"][1]["default"] in r["model"][0]
          and r["family"][1]["default"] in r["family"][0] and r["lora"][0] == ["None"])(lml.INPUT_TYPES()["required"])
          or _fail())
    check("LMLoader with no file on disk -> its spec, nothing loaded",
          lambda: lml.load("Qwen LM", "Qwen3.5-9B", "INT8 ConvRot", "None", 1.0, True)[0].model == "Qwen3.5-9B" or _fail())
    check("LMLoader precision of another model -> ValueError",
          lambda: _raises(ValueError, lambda: lml.load("Qwen LM", "Qwen3.5-9B", "W4A8", "None", 1.0, True)))
    lmc = m["lm"].LMConfig()
    check("LMConfig nothing edited -> {}", lambda: lmc.build(True, 0.7, 20, 0.8, 0.0, 1.0, 1.5, "auto", "") == ({},) or _fail())

    pfo = m["preflight"].PreFlightObserve()
    check("PreFlightObserve empty batch -> {\"error\": ...}, no model run",
          lambda: json.loads(pfo.observe(torch.zeros((0, 8, 8, 3)), lml.load("Qwen LM", "Qwen3.5-9B", "INT8 ConvRot", "None",
                                                                         1.0, True)[0], 6)[0])["error"].startswith("ValueError")
          or _fail())
    pfr = m["preflight"].PreFlightReport()
    check("PreFlightReport empty observations -> UNKNOWN, nothing logged, no image: the image output blocked",
          lambda: (lambda r: json.loads(r[0])["unknown"] is True and r[2] == "" and blocked(r[3], "PreFlight Report: no IMAGE on the image input."))(
              pfr.report("", "", False)) or _fail())
    check("PreFlightReport image passed on as it is", lambda: (lambda x: pfr.report("", "", False, image=x)[3] is x)(torch.zeros(1, 8, 8, 3)) or _fail())
    check("PreFlightOutcome INPUT_TYPES with no store", lambda: m["preflight"].PreFlightOutcome.INPUT_TYPES()["required"]["record"][0] == ["no records yet"] or _fail())
    check("PreFlightOutcome nothing selected", lambda: "no record selected" in m["preflight"].PreFlightOutcome().log("no records yet", "x", "clean", "")[0] or _fail())
    check("PreFlightCalibrate no store", lambda: "Store is empty" in m["preflight"].PreFlightCalibrate().calibrate()[0] or _fail())

    ic = m["image_comparer"].ImageComparer()
    check("ImageComparer nothing wired", lambda: ic.compare() == {"ui": {"a_images": [], "b_images": []}} or _fail())
    check("ImageComparer empty batches", lambda: ic.compare(torch.zeros((0, 8, 8, 3)), torch.zeros((0, 8, 8, 3))) == {"ui": {"a_images": [], "b_images": []}} or _fail())

    pl2 = m["power_lora_loader"].PowerLoraLoader()
    check("PowerLoraLoader no model -> error", lambda: _raises(ValueError, lambda: pl2.load_loras()))
    check("PowerLoraLoader model, no rows", lambda: pl2.load_loras(model="M") == ("M",) or _fail())
    check("PowerLoraLoader rows off / at 0 / None -> model untouched", lambda: pl2.load_loras(model="M", lora_1={"on": False, "lora": "x", "strength": 1}, lora_2={"on": True, "lora": "missing.safetensors", "strength": 0}, lora_3={"on": True, "lora": "None", "strength": 1}) == ("M",) or _fail())
    check("PowerLoraLoader missing file -> error", lambda: _raises(ValueError, lambda: pl2.load_loras(model="M", lora_1={"on": True, "lora": "missing.safetensors", "strength": 1})))
    check("PowerLoraLoader None row ignored", lambda: pl2.load_loras(model="M", lora_1=None) == ("M",) or _fail())

    lkf = m["lora_key_fix"].LoraLoaderKeyFix()
    check("LoraLoaderKeyFix no model -> error", lambda: _raises(ValueError, lambda: lkf.load(None, "missing.safetensors", 1.0)))
    check("LoraLoaderKeyFix strength 0 -> model untouched, no file read", lambda: lkf.load("M", "missing.safetensors", 0.0) == ("M",) or _fail())
    check("LoraLoaderKeyFix INPUT_TYPES with no LoRA on disk", lambda: lkf.INPUT_TYPES()["required"]["lora_name"][0] == [] or _fail())
    upl = m["power_lora_loader"].UnmergedPowerLoraLoader()
    check("UnmergedPowerLoraLoader no model -> error", lambda: _raises(ValueError, lambda: upl.load_loras()))
    check("UnmergedPowerLoraLoader rows off / at 0 / None -> model untouched", lambda: upl.load_loras(model="M", lora_1={"on": False, "lora": "x", "strength": 1}, lora_2={"on": True, "lora": "missing.safetensors", "strength": 0}, lora_3={"on": True, "lora": "None", "strength": 1}) == ("M",) or _fail())
    check("UnmergedPowerLoraLoader missing file -> error", lambda: _raises(ValueError, lambda: upl.load_loras(model="M", lora_1={"on": True, "lora": "missing.safetensors", "strength": 1})))
    ulk = m["lora_key_fix"].UnmergedLoraLoader()
    check("UnmergedLoraLoader no model -> error", lambda: _raises(ValueError, lambda: ulk.load(None, "missing.safetensors", 1.0)))
    check("UnmergedLoraLoader strength 0 -> model untouched, no file read", lambda: ulk.load("M", "missing.safetensors", 0.0) == ("M",) or _fail())

    vl_inputs = m["vae_loader"].VAELoader.INPUT_TYPES()["required"]
    check("VAELoader INPUT_TYPES with no VAE on disk: the VAE family's models, Wan 2.1 first",
          lambda: (vl_inputs["model"][0] == ["Wan 2.1"] and vl_inputs["model"][1]["default"] == "Wan 2.1"
                   and vl_inputs["vae_name"][0] == []) or _fail())
    lu_inputs = m["latent_upscale"].LatentUpscale.INPUT_TYPES()["required"]
    check("LatentUpscale INPUT_TYPES with no weights file on disk: the latent upscale family's models, Wan 2.1 2x first",
          lambda: (lu_inputs["model"][0] == ["Wan 2.1 2x"] and lu_inputs["model"][1]["default"] == "Wan 2.1 2x"
                   and lu_inputs["upscale_model_name"][0] == []) or _fail())

    # Patch Sage Attention: core's ModelPatcher loading on cuda:0 (never moved there), core's attention module (0.3.60+,
    # wrap_attn) and patcher_extension; sageattention reported missing whatever this Python has installed.
    monkeypatch.setattr(m["libs.sage_attention"], "_installed", lambda package: None)
    psa = m["sage_attention"].PatchSageAttention()
    model = comfy.model_patcher.ModelPatcher(torch.nn.Module(), torch.device("cuda:0"), torch.device("cpu"))

    def unpatched_clone(out):
        return out is not model and "optimized_attention_override" not in out.model_options["transformer_options"]

    def stops_with(prefix):
        try:
            psa.patch(model, "auto", "auto", True, "once")
        except RuntimeError as e:
            return str(e).startswith(prefix)
        return False

    monkeypatch.setattr(m["libs.sage_wheels"], "fetch_manifest", lambda timeout=20: {"wheels": []})  # no network here
    check("PatchSageAttention no model -> ValueError", lambda: _raises(ValueError, lambda: psa.patch(None, "auto", "auto", True, "once")))
    check("PatchSageAttention disabled -> an unpatched clone", lambda: unpatched_clone(psa.patch(model, "disabled", "auto", True, "once")[0]) or _fail())
    check("PatchSageAttention without sageattention -> stops with the reason and the environment",
          lambda: stops_with("[BCNodes] Patch Sage Attention: auto (sageattn_qk_int8_pv_fp16_cuda): sageattention is not "
                             "installed.\nEnvironment: Python ") or _fail())

    ae = m["everywhere"].AnythingEverywhere()
    check("AnythingEverywhere noop", lambda: ae.noop(anything=None) == () or _fail())
    check("FastGroupsBypasser noop", lambda: m["everywhere"].FastGroupsBypasser().noop() == () or _fail())

    dl = m["downloader"].AutoModelDownloader()
    check("Downloader empty entries", lambda: dl.download("")["ui"]["text"] == ["no models listed"] or _fail())
    check("Downloader empty list", lambda: dl.download("[]")["ui"]["text"] == ["no models listed"] or _fail())
    check("Downloader None entries", lambda: dl.download(None)["ui"]["text"] == ["no models listed"] or _fail())
    check("Downloader blank line ignored", lambda: m["pipelines.model_download"].parse_entries(json.dumps([{"url": " ", "dir": ""}])) == [] or _fail())
    dm = m["pipelines.model_download"]
    check("Downloader host: exact and subdomain match, lookalikes do not",
          lambda: [m["libs.download"].service_of(u) for u in ("https://huggingface.co/a/b", "https://cdn-lfs.huggingface.co/x", "https://civitai.com/api/download/models/1",
                                               "https://evilhuggingface.co/a", "https://huggingface.co.evil.com/a", "https://evilcivitai.com/a",
                                               "https://user@evilhuggingface.co/a", "http://192.168.1.10/m.safetensors")]
          == ["huggingface", "huggingface", "civitai", None, None, None, None, None] or _fail())
    check("Downloader refuses a host outside the allow-list",
          lambda: _raises(ValueError, lambda: dm.resolve_entry({"url": "http://192.168.1.10/m.safetensors", "dir": "checkpoints"})))
    check("Downloader refuses an encoded separator in the URL file name",
          lambda: all(_raises(ValueError, lambda n=n: dm.resolve_entry({"url": f"https://huggingface.co/o/r/resolve/main/{n}", "dir": "checkpoints"}))
                      for n in ("..%2F..%2Fx.json", "..%5C..%5Cx.json", "%2E%2E%2Fx.safetensors")))
    check("Downloader keeps a plain URL file name under models/",
          lambda: dm.resolve_entry({"url": "https://huggingface.co/o/r/resolve/main/m.safetensors", "dir": "checkpoints"})["path"]
          == os.path.join(os.path.abspath(folder_paths.models_dir), "checkpoints", "m.safetensors") or _fail())

    sr = m["seedvr2"].SeedVR2Resize()
    check("SeedVR2Resize None -> ValueError", lambda: _raises(ValueError, lambda: sr.resize(None, 2.0, 0.5, 0, False)))
    check("SeedVR2Resize empty batch -> ValueError", lambda: _raises(ValueError, lambda: sr.resize(torch.zeros(0, 8, 8, 3), 2.0, 0.5, 0, False)))
    # 60x90 (h x w) -> 0.5x lanczos 30x45 -> resolution min(60, 90) * 1 = 60 -> 60 x int(60 * 45 / 30) = 90 -> padded 64 x 96.
    check("SeedVR2Resize downscale, shortest edge from the original, floor long edge, pad 16",
          lambda: (lambda r: r[0].shape == (1, 64, 96, 3) and r[1].shape == (1, 60, 90, 3))(sr.resize(torch.rand(1, 60, 90, 3), 1.0, 0.5, 0, False)) or _fail())
    # 60x100 -> 30x50 -> 60x100, cap 96 -> round(60 * 96 / 100) = 58 by 96 -> image padded to 64x96, reference 58x96.
    check("SeedVR2Resize max_resolution second pass",
          lambda: (lambda r: r[0].shape == (1, 64, 96, 3) and r[1].shape == (1, 58, 96, 3))(sr.resize(torch.rand(1, 60, 100, 3), 1.0, 0.5, 96, False)) or _fail())
    # 20x31, no downscale, x3.2 -> resolution 64 -> 64x99 -> image padded 64x112, reference cropped to 64x98.
    check("SeedVR2Resize odd long edge: reference cropped to even",
          lambda: (lambda r: r[0].shape == (1, 64, 112, 3) and r[1].shape == (1, 64, 98, 3))(sr.resize(torch.rand(1, 20, 31, 3), 3.2, 1.0, 0, False)) or _fail())
    check("SeedVR2Resize RGBA in -> RGB out", lambda: sr.resize(torch.rand(1, 16, 16, 4), 2.0, 1.0, 0, False)[0].shape == (1, 32, 32, 3) or _fail())
    check("SeedVR2Resize 3 frames -> image 5 frames (4n+1), reference 3",
          lambda: (lambda r: r[0].shape[0] == 5 and r[1].shape[0] == 3 and torch.equal(r[0][4], r[0][2]))(sr.resize(torch.rand(3, 16, 16, 3), 2.0, 1.0, 0, False)) or _fail())
    check("SeedVR2Resize 9 frames stay 9",
          lambda: (lambda r: r[0].shape[0] == 9 and r[1].shape[0] == 9)(sr.resize(torch.rand(9, 16, 16, 3), 2.0, 1.0, 0, False)) or _fail())
    check("SeedVR2Resize image and reference float16",
          lambda: (lambda r: r[0].dtype == torch.float16 and r[1].dtype == torch.float16)(sr.resize(torch.rand(1, 16, 16, 3), 2.0, 1.0, 0, True)) or _fail())
    levels = torch.randint(0, 256, (6, 30, 52, 3), generator=torch.Generator().manual_seed(1)).float() / 255  # an 8-bit clip
    check("SeedVR2Resize 8-bit clip as float16 = as float32 (requantized to k/255), with and without the lanczos downscale",
          lambda: all(torch.equal(a, b) for down in (0.5, 0.75, 1.0) for a, b in zip(sr.resize(levels.to(torch.float16), 1.5, down, 0, True),
                                                                                    sr.resize(levels, 1.5, down, 0, True))) or _fail())

    fd = m["seedvr2"].SeedVR2FramingDownscale()
    fd_widgets = dict(sam3_model=m["models.sam3.checkpoint"].DEFAULT_SAM3, close_up_min_face=0.3, close_up_factor=0.5, medium_min_face=0.18,
                      medium_factor=0.75, far_factor=1.0, no_face_factor=1.0, detection_threshold=0.5)
    check("SeedVR2FramingDownscale None -> ValueError", lambda: _raises(ValueError, lambda: fd.choose(None, **fd_widgets)))
    check("SeedVR2FramingDownscale empty batch -> ValueError", lambda: _raises(ValueError, lambda: fd.choose(torch.zeros(0, 8, 8, 3), **fd_widgets)))
    check("SeedVR2FramingDownscale: the default checkpoint is offered even with no checkpoints on disk",
          lambda: m["models.sam3.checkpoint"].DEFAULT_SAM3 in fd.INPUT_TYPES()["required"]["sam3_model"][0] or _fail())

    class VideoAutoencoderKLWrapper(torch.nn.Module):  # stand-in for comfy's SeedVR2 VAE: 4 pixel frames <-> 1 latent frame (first slice 5 <-> 2), 8x spatial
        # a module with no weights, in core's ModelPatcher; a slice's state is core's MemoryState, the calls record its value
        slicing_latent_min_size = 1
        slicing_sample_min_size = 4
        temporal_downsample_factor = 4
        spatial_downsample_factor = 8
        device = torch.device("cpu")
        encoder = decoder = None  # the stages a compiled pass names; never compiled on the CPU
        calls = []

        @staticmethod
        def comfy_memory_used_encode(shape, dtype):
            return 0

        def _decode(self, z, tail_frames, memory_state=MemoryState.DISABLED, memory_cache=None):  # core's real ones: test_pipe_seedvr2_core_vae.py
            self.calls.append((tuple(z.shape), memory_state.value, memory_cache is not None))
            t = z.shape[2] * 4 - 3 if memory_state != MemoryState.ACTIVE else z.shape[2] * 4
            return torch.full((z.shape[0], 3, t, z.shape[3] * 8, z.shape[4] * 8), float(z.shape[2]), dtype=torch.float16)

        def _encode(self, x, head_frames, memory_state=MemoryState.DISABLED, memory_cache=None):
            self.calls.append((tuple(x.shape), memory_state.value, memory_cache is not None))
            t = (x.shape[2] + 3) // 4 if memory_state != MemoryState.ACTIVE else x.shape[2] // 4
            h = torch.zeros((x.shape[0], 32, t, x.shape[3] // 8, x.shape[4] // 8), dtype=torch.float16)
            h[:, :16] = x.float().mean()  # the mean half carries the slice mean, so the range conversion is visible
            return h

    class FakeVAE:
        first_stage_model = VideoAutoencoderKLWrapper()
        vae_dtype = torch.float16
        device = torch.device("cpu")
        patcher = comfy.model_patcher.ModelPatcher(first_stage_model, torch.device("cpu"), torch.device("cpu"))
        disable_offload = True
        memory_used_decode = staticmethod(lambda shape, dtype: 0)
        process_output = staticmethod(lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0))

    se = m["seedvr2"].SeedVR2VAEEncode()
    check("SeedVR2VAEEncode 1 frame 32x48 -> latent (1, 16, 1, 4, 6) float32",
          lambda: (lambda r: r[0]["samples"].shape == (1, 16, 1, 4, 6) and r[0]["samples"].dtype == torch.float32)(se.encode(torch.ones(1, 32, 48, 3), FakeVAE(), 4096, 256)) or _fail())
    check("SeedVR2VAEEncode 9 frames -> 3 latent frames; slices 5 (INITIALIZING) + 4 (ACTIVE), shared cache",
          lambda: (VideoAutoencoderKLWrapper.calls.clear(),
                   se.encode(torch.ones(9, 16, 16, 3), FakeVAE(), 4096, 256)[0]["samples"].shape == (1, 16, 3, 2, 2)
                   and VideoAutoencoderKLWrapper.calls == [((1, 3, 5, 16, 16), 1, True), ((1, 3, 4, 16, 16), 2, True)])[1] or _fail())
    check("SeedVR2VAEEncode 7 frames: runt last slice (2) merged into the first one -> one 7-frame call",
          lambda: (VideoAutoencoderKLWrapper.calls.clear(), se.encode(torch.ones(7, 16, 16, 3), FakeVAE(), 4096, 256),
                   [c[0][2] for c in VideoAutoencoderKLWrapper.calls] == [7])[2] or _fail())
    check("SeedVR2VAEEncode x*2-1 then * 0.9152: ones -> 1 * 0.9152",
          lambda: torch.allclose(se.encode(torch.ones(1, 16, 16, 3), FakeVAE(), 4096, 256)[0]["samples"], torch.full((1, 16, 1, 2, 2), 0.9152)) or _fail())
    check("SeedVR2VAEEncode RGBA in -> 3 channels used", lambda: se.encode(torch.ones(1, 16, 16, 4), FakeVAE(), 4096, 256)[0]["samples"].shape == (1, 16, 1, 2, 2) or _fail())
    check("SeedVR2VAEEncode None -> ValueError", lambda: _raises(ValueError, lambda: se.encode(None, FakeVAE(), 4096, 256)))
    # 48x64 frames, tile 32 / overlap 16 -> 2 x 3 tiles on the pixel grid, blended on the latent grid; constant input stays constant.
    check("SeedVR2VAEEncode tiled: 9 frames 48x64, tile 32/16 -> (1, 16, 3, 6, 8), blend normalises to the input",
          lambda: (lambda r: r["samples"].shape == (1, 16, 3, 6, 8) and torch.allclose(r["samples"], torch.full((1, 16, 3, 6, 8), 0.9152), atol=1e-3))(
              se.encode(torch.ones(9, 48, 64, 3), FakeVAE(), 32, 16)[0]) or _fail())
    check("SeedVR2VAEEncode tiled: one causal cache per tile, INITIALIZING then ACTIVE, 6 tiles x 2 slices",
          lambda: (VideoAutoencoderKLWrapper.calls.clear(), se.encode(torch.ones(9, 48, 64, 3), FakeVAE(), 32, 16),
                   [c[1] for c in VideoAutoencoderKLWrapper.calls] == [1, 2] * 6)[2] or _fail())
    caches = RecordedCache.made
    check("SeedVR2VAEEncode tiled: core's CausalMemoryCache, its one tile size's plan's and one per tile, each freed",
          lambda: (caches.clear(), se.encode(torch.ones(9, 48, 64, 3), FakeVAE(), 32, 16),
                   len(caches) == 7 and all(c.freed for c in caches))[2] or _fail())

    sd = m["seedvr2"].SeedVR2VAEDecode()
    check("SeedVR2VAEDecode 1 latent frame -> 1 frame, (B*T, H, W, 3) float16, even crop",
          lambda: (lambda r: r[0].shape == (1, 40, 56, 3) and r[0].dtype == torch.float16)(sd.decode({"samples": torch.zeros(1, 16, 1, 5, 7)}, FakeVAE(), 4096, 256)) or _fail())
    check("SeedVR2VAEDecode 3 latent frames -> 9 frames, slices INITIALIZING then ACTIVE with a shared cache",
          lambda: (VideoAutoencoderKLWrapper.calls.clear(),
                   sd.decode({"samples": torch.zeros(1, 16, 3, 2, 2)}, FakeVAE(), 4096, 256)[0].shape == (9, 16, 16, 3)
                   and VideoAutoencoderKLWrapper.calls == [((1, 16, 2, 2, 2), 1, True), ((1, 16, 1, 2, 2), 2, True)])[1] or _fail())
    check("SeedVR2VAEDecode values pass through (x + 1) / 2",
          lambda: torch.equal(sd.decode({"samples": torch.zeros(1, 16, 1, 2, 2)}, FakeVAE(), 4096, 256)[0], torch.full((1, 16, 16, 3), 1.0, dtype=torch.float16)) or _fail())
    check("SeedVR2VAEDecode wrong VAE -> ValueError", lambda: _raises(ValueError, lambda: sd.decode({"samples": torch.zeros(1, 16, 1, 2, 2)}, object(), 4096, 256)))
    check("SeedVR2VAEDecode 4-D latent -> ValueError", lambda: _raises(ValueError, lambda: sd.decode({"samples": torch.zeros(1, 16, 2, 2)}, FakeVAE(), 4096, 256)))
    # latent 6x8, tile 32 px -> 4 latent cells, overlap 16 px -> 2 cells: 2 x 3 tiles; constant frames stay constant after the blend.
    check("SeedVR2VAEDecode tiled: (1, 16, 3, 6, 8), tile 32/16 -> (9, 48, 64, 3) of ones",
          lambda: (lambda r: r.shape == (9, 48, 64, 3) and torch.equal(r, torch.ones(9, 48, 64, 3, dtype=torch.float16)))(
              sd.decode({"samples": torch.zeros(1, 16, 3, 6, 8)}, FakeVAE(), 32, 16)[0]) or _fail())
    check("SeedVR2VAEDecode tiled: 6 tiles x 2 slices, one cache per tile",
          lambda: (VideoAutoencoderKLWrapper.calls.clear(), sd.decode({"samples": torch.zeros(1, 16, 3, 6, 8)}, FakeVAE(), 32, 16),
                   [c[1] for c in VideoAutoencoderKLWrapper.calls] == [1, 2] * 6)[2] or _fail())
    # 6 tiles of 4 sizes ((3, 2), (3, 4), (4, 2), (4, 4) latent cells): a plan per size, as core plans each tile
    check("SeedVR2VAEDecode tiled: core's CausalMemoryCache, a plan's per tile size and one per tile, each freed",
          lambda: (caches.clear(), sd.decode({"samples": torch.zeros(1, 16, 3, 6, 8)}, FakeVAE(), 32, 16),
                   len(caches) == 4 + 6 and all(c.freed for c in caches))[2] or _fail())

    pp = m["seedvr2"].SeedVR2PostProcess()
    dec = torch.rand(5, 34, 22, 3)
    ref = torch.rand(3, 32, 20, 3)
    check("SeedVR2PostProcess crops to the reference frames/size and to even, float16",
          lambda: (lambda r: r[0].shape == (3, 32, 20, 3) and r[0].dtype == torch.float16)(pp.process(dec, ref, "lab")) or _fail())
    check("SeedVR2PostProcess none = cropped input",
          lambda: torch.equal(pp.process(dec, ref, "none")[0], dec[:3, :32, :20].to(torch.float16)) or _fail())
    # core's lab transfer from a reference that is the decoded frame itself changes nothing but the range round trip
    check("SeedVR2PostProcess lab stub passthrough = input through the range round trip",
          lambda: (pp.process(dec, dec[:3, :32, :20].clone(), "lab")[0].float() - dec[:3, :32, :20]).abs().max().item() < 1e-3
          or _fail())
    check("SeedVR2PostProcess alpha from the reference",
          lambda: (lambda r: r[0].shape == (3, 32, 20, 4) and torch.equal(r[0][..., 3], torch.ones(3, 32, 20, dtype=torch.float16)))(
              pp.process(dec, torch.cat([ref, torch.ones(3, 32, 20, 1)], dim=-1), "none")) or _fail())
    check("SeedVR2PostProcess odd reference -> even output", lambda: pp.process(torch.rand(1, 33, 21, 3), torch.rand(1, 33, 21, 3), "none")[0].shape == (1, 32, 20, 3) or _fail())
    check("SeedVR2PostProcess None -> ValueError", lambda: _raises(ValueError, lambda: pp.process(None, ref, "lab")))
    check("SeedVR2PostProcess bad method -> ValueError", lambda: _raises(ValueError, lambda: pp.process(dec, ref, "hsv")))

    pc, ppc = m["seedvr2"].SeedVR2PreprocessCompact(), m["seedvr2"].SeedVR2PostProcessCompact()
    clip = torch.rand(3, 20, 31, 3)
    # 20x31, no downscale, x3.2 -> resolution 64 -> 64x99: padded 64x112 and 5 frames for the encode, the output 64x98 and 3 frames
    latent, plan = pc.preprocess(clip, FakeVAE(), 3.2, 1.0, 0, False, 4096, 256)
    check("SeedVR2PreprocessCompact = VAE Encode of Resize's image, plus the plan",
          lambda: torch.equal(latent["samples"], se.encode(sr.resize(clip, 3.2, 1.0, 0, False)[0], FakeVAE(), 4096, 256)[0]["samples"])
          and plan == {"frames": 3, "height": 20, "width": 31, "downscale_factor": 1.0, "resolution": 64, "max_resolution": 0,
                       "out_height": 64, "out_width": 98} or _fail())
    check("SeedVR2PreprocessCompact None -> ValueError", lambda: _raises(ValueError, lambda: pc.preprocess(None, FakeVAE(), 2.0, 0.5, 0, False, 4096, 256)))
    check("SeedVR2PreprocessCompact wrong VAE -> ValueError", lambda: _raises(ValueError, lambda: pc.preprocess(clip, object(), 2.0, 0.5, 0, False, 4096, 256)))
    check("SeedVR2PostProcessCompact = VAE Decode then PostProcess (adain stub: the reference), 3 frames of 64x98 float16",
          lambda: (lambda r, e: r.shape == (3, 64, 98, 3) and r.dtype == torch.float16 and torch.equal(r, e))(
              ppc.process(latent, FakeVAE(), clip, plan, "adain", 4096, 256)[0],
              pp.process(sd.decode(latent, FakeVAE(), 4096, 256)[0], sr.resize(clip, 3.2, 1.0, 0, False)[1], "adain")[0]) or _fail())
    check("SeedVR2PostProcessCompact none = the decode cut to the plan",
          lambda: torch.equal(ppc.process(latent, FakeVAE(), clip, plan, "none", 4096, 256)[0], sd.decode(latent, FakeVAE(), 4096, 256)[0][:3, :64, :98]) or _fail())
    check("SeedVR2PostProcessCompact frames other than the plan's -> ValueError",
          lambda: _raises(ValueError, lambda: ppc.process(latent, FakeVAE(), clip[:2], plan, "lab", 4096, 256)))
    check("SeedVR2PostProcessCompact None image -> ValueError", lambda: _raises(ValueError, lambda: ppc.process(latent, FakeVAE(), None, plan, "lab", 4096, 256)))
    check("SeedVR2PostProcessCompact bad method -> ValueError", lambda: _raises(ValueError, lambda: ppc.process(latent, FakeVAE(), clip, plan, "hsv", 4096, 256)))

    # --- PostFx -------------------------------------------------------------
    pfa = m["postfx"].PostFxApply()
    themes = pfa.INPUT_TYPES()["required"]["theme"][0]
    default_theme = pfa.INPUT_TYPES()["required"]["theme"][1]["default"]
    img = torch.rand(2, 32, 40, 3)
    check("PostFxApply themes: 'none' first, portra_400 default", lambda: (themes[0] == "none" and default_theme.endswith("portra_400")) or _fail())
    check("PostFxApply theme none = the input object", lambda: pfa.apply(img, "none", "neutral", 1.0, 0, "fixed")[0] is img or _fail())
    check("PostFxApply default theme: same shape, float32, in [0, 1], changed",
          lambda: (lambda r: r.shape == img.shape and r.dtype == torch.float32 and r.min() >= 0 and r.max() <= 1 and not torch.equal(r, img))(
              pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed")[0]) or _fail())
    check("PostFxApply strength 0 = the input", lambda: torch.allclose(pfa.apply(img, default_theme, "neutral", 0.0, 0, "fixed")[0], img, atol=1e-5) or _fail())
    check("PostFxApply all-black mask selects nothing -> the input unchanged",
          lambda: pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed", mask=torch.zeros(1, 32, 40))[0] is img or _fail())
    check("PostFxApply LoadImage's 64x64 placeholder -> the whole image, as no mask",
          lambda: torch.equal(pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed", mask=torch.zeros(1, 64, 64))[0],
                              pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed")[0]) or _fail())
    half = torch.zeros(1, 32, 40)
    half[:, :, 20:] = 1.0
    check("PostFxApply half mask: left = source, right = effect",
          lambda: (lambda r, full: torch.allclose(r[:, :, :20], img[:, :, :20]) and torch.allclose(r[:, :, 20:], full[:, :, 20:]))(
              pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed", mask=half)[0], pfa.apply(img, default_theme, "neutral", 1.0, 0, "fixed")[0]) or _fail())
    check("PostFxApply batch_seed increment: frames get different grain",
          lambda: (lambda r: not torch.equal(r[0], r[1]))(pfa.apply(torch.rand(1, 32, 40, 3).expand(2, -1, -1, -1).contiguous(),
                                                                    default_theme, "night_flash", 1.0, 0, "increment")[0]) or _fail())
    pft = m["postfx"].PostFxTheme()
    look = pft.load(default_theme)[0]
    check("PostFxTheme -> look dict with a name", lambda: (isinstance(look, dict) and look.get("name")) or _fail())
    check("PostFxApply connected look overrides theme none", lambda: not torch.equal(pfa.apply(img, "none", "neutral", 1.0, 0, "fixed", look=look)[0], img) or _fail())
    pfc = m["postfx"].PostFxCustomLook()
    neutral_args = dict(temp=0.0, tint=0.0, exposure=0.0, contrast=0.0, vibrance=0.0, saturation=1.0,
                        grain=0.0, grain_size=1.5, vignette=0.0, halation=0.0, clarity=0.0)
    check("PostFxCustomLook all neutral on a look = same name, look untouched",
          lambda: (lambda r: r["name"] == look["name"] and r is not look)(pfc.build(look=look, **neutral_args)[0]) or _fail())
    check("PostFxCustomLook exposure moved -> '+custom' and an exposure block",
          lambda: (lambda r: r["name"].endswith("+custom") and r["exposure"]["stops"] == 1.0)(pfc.build(**dict(neutral_args, exposure=1.0))[0]) or _fail())
    pfl = m["postfx"].PostFxLut()
    check("PostFxLut none, no path -> neutral look", lambda: pfl.build("none", 1.0)[0].get("lut", {}).get("file") in (None, "") or _fail())
    check("PostFxLut missing file -> FileNotFoundError", lambda: _raises(FileNotFoundError, lambda: pfl.build("none", 1.0, lut_path=os.path.join(tmp, "input", "missing.cube"))))
    check("PostFxLut dropdown lists nothing when luts/ is empty", lambda: pfl.INPUT_TYPES()["required"]["lut"][0][0] == "none" or _fail())
    pfs = m["postfx"].PostFxSignatureSheet()
    check("PostFxSignatureSheet -> one image", lambda: (lambda r: r.ndim == 4 and r.shape[0] == 1 and r.shape[-1] == 3)(pfs.build(torch.rand(1, 48, 64, 3), "signature", "neutral", 1.0, 5)[0]) or _fail())

    # --- Caption Audit ------------------------------------------------------
    ca = m["caption_audit"]
    ds = os.path.join(tmp, "input", "captions")  # inside ComfyUI's folders
    os.makedirs(ds)
    for i, text in enumerate(["sks1 woman, red scarf, studio lighting", "sks1 woman, red scarf, on a beach",
                              "sks1 woman, red scarf, night street", "sks1 woman, red scarf, close-up"]):
        with open(os.path.join(ds, f"{i}.txt"), "w") as fh:
            fh.write(text)
    node = ca.CaptionAudit()
    audit_kw = dict(trigger="sks1", class_words="woman", fuse="", critical_threshold=0.85, warn_threshold=0.6,
                    info_threshold=0.35, ngram_max=3, no_stopwords=False, recursive=False, table_rows=12)
    out = node.audit(ds, **audit_kw)
    check("CaptionAudit -> ui payload + 5 results", lambda: (set(out) == {"ui", "result"} and len(out["result"]) == 5) or _fail())
    check("CaptionAudit card is (1, H, 1280, 3) with H from table_rows",
          lambda: out["result"][0].shape == (1, m["pipelines.caption_audit.card"].card_size(12)[1], 1280, 3) or _fail())
    check("CaptionAudit 'red scarf' in every caption -> critical >= 1", lambda: (out["result"][3] >= 1 and "red scarf" in out["result"][1]) or _fail())
    check("CaptionAudit report_json parses", lambda: json.loads(out["result"][2])["summary"]["critical"] == out["result"][3] or _fail())
    check("CaptionAudit fuse='red scarf' -> critical 0", lambda: node.audit(ds, **dict(audit_kw, fuse="red scarf"))["result"][3] == 0 or _fail())
    check("CaptionAudit preview lands in the temp dir", lambda: any(f.startswith("caption_audit_") for f in os.listdir(os.path.join(tmp, "temp"))) or _fail())
    check("CaptionAudit missing folder -> error card, critical 1, no raise",
          lambda: (lambda r: r["result"][3] == 1 and r["result"][2] == "{}")(node.audit(os.path.join(tmp, "nope"), **audit_kw)) or _fail())
    check("CaptionAudit thresholds out of order -> error card, critical 1",
          lambda: node.audit(ds, **dict(audit_kw, warn_threshold=0.9))["result"][3] == 1 or _fail())
    fp0 = ca.CaptionAudit.IS_CHANGED(ds)
    with open(os.path.join(ds, "0.txt"), "a") as fh:
        fh.write(", edited")
    os.utime(os.path.join(ds, "0.txt"), None)
    check("CaptionAudit IS_CHANGED moves when a caption is edited", lambda: ca.CaptionAudit.IS_CHANGED(ds) != fp0 or _fail())

    # A widget path comes from the workflow JSON, so it is confined to the
    # ComfyUI tree plus the roots named in BC_CAPTION_ROOTS.
    outside = os.path.join(tmp, "outside")  # beside ComfyUI's folders, in none of them
    os.makedirs(outside)
    with open(os.path.join(outside, "0.txt"), "w") as fh:
        fh.write("sks1 woman, red scarf, studio lighting")
    check("CaptionAudit outside the allowed roots -> error card, critical 1, no raise",
          lambda: (lambda r: r["result"][3] == 1 and r["result"][2] == "{}")(node.audit(outside, **audit_kw)) or _fail())
    check("CaptionAudit resolve_dir rejects an outside path", lambda: _raises(ValueError, lambda: m["pipelines.caption_audit.audit"].resolve_dir(outside)))
    check("CaptionAudit resolve_dir rejects '..' back out of a root",
          lambda: _raises(ValueError, lambda: m["pipelines.caption_audit.audit"].resolve_dir(os.path.join(ds, "..", "..", "..", "etc"))))
    check("CaptionAudit IS_CHANGED on a rejected path is stable, not a raise",
          lambda: (lambda v: isinstance(v, str) and v.startswith("rejected:") and v == ca.CaptionAudit.IS_CHANGED(outside))(ca.CaptionAudit.IS_CHANGED(outside)) or _fail())
    monkeypatch.setenv(m["pipelines.caption_audit.audit"].ROOTS_ENV, outside)
    check("CaptionAudit BC_CAPTION_ROOTS opens a root outside ComfyUI",
          lambda: m["pipelines.caption_audit.audit"].resolve_dir(outside) == os.path.realpath(outside) or _fail())
    check("CaptionAudit an opened root audits normally", lambda: node.audit(outside, **audit_kw)["result"][2] != "{}" or _fail())
    monkeypatch.delenv(m["pipelines.caption_audit.audit"].ROOTS_ENV)

    # --- Social Media Export ------------------------------------------------
    sme = m["social_media_export"].SocialMediaExport()
    req = sme.INPUT_TYPES()["required"]
    check("SocialMediaExport one checkbox per platform, instagram_feed on by default",
          lambda: (req["instagram_feed"][0] == "BOOLEAN" and req["instagram_feed"][1]["default"] is True and req["resize_mode"][0] == ["crop", "pad"]) or _fail())
    master = torch.rand(1, 90, 160, 3)
    check("SocialMediaExport no platform -> ValueError", lambda: _raises(ValueError, lambda: sme.export(master, "crop", 92, False, "social/export")))
    r = sme.export(master, "crop", 92, False, "social/export", instagram_feed=True)
    check("SocialMediaExport passes the input through and returns a report", lambda: (r["result"][0] is master and r["result"][1].startswith(m["pipelines.social_export"].REPORT_HEADER.split("\n")[0])) or _fail())
    check("SocialMediaExport writes output/social/export_instagram_feed_00001_.jpg",
          lambda: os.path.isfile(os.path.join(tmp, "output", "social", "export_instagram_feed_00001_.jpg")) or _fail())
    check("SocialMediaExport pad mode, two platforms, batch of 2 -> 4 report lines",
          lambda: len(sme.export(torch.rand(2, 90, 160, 3), "pad", 80, True, "social/pad", instagram_feed=True, instagram_story=True)["result"][1].splitlines()) == 1 + 4 + len(m["pipelines.social_export"].REPORT_HEADER.splitlines()) - 1 or _fail())

    # --- Save Image ---------------------------------------------------------
    si = m["save_image"]
    from datetime import datetime
    ts = datetime(2024, 5, 22, 9, 13, 58)
    sample_prompt = {
        "3": {"class_type": "KSampler", "inputs": {"seed": 5, "steps": 20, "cfg": 7.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0,
                                                    "positive": ["6", 0], "negative": ["7", 0]}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl/base_v1.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["4", 1]}},
        "9": {"class_type": "LoraLoader", "inputs": {"lora_name": "style.safetensors", "cfg": 3.5}},
    }
    name = lambda keys, prefix="", named=False: m["pipelines.save_image"].custom_name([k.strip() for k in keys.split(",")], prefix, "-", sample_prompt, "512x768", ts, named)
    check("SaveImage name: widget keys, highest node wins, float trimmed", lambda: name("sampler_name, cfg, steps", "ComfyUI") == "ComfyUI-euler-3.5-20" or _fail())
    check("SaveImage name: 3.cfg picks node 3; unknown node falls back", lambda: name("3.cfg, 99.cfg") == "7.0-3.5" or _fail())
    check("SaveImage name: strftime, quoted literal, resolution, unknown key literal", lambda: name("%F %H-%M-%S, 'fixed', resolution, nope") == "2024-05-22 09-13-58-'fixed'-512x768-nope" or _fail())
    check("SaveImage name: ckpt_name strips the extension, ckpt_path is its folder, lora_name", lambda: name("ckpt_name, ckpt_path, lora_name") == "base_v1-sdxl-style" or _fail())
    check("SaveImage name: /sub steps into a folder, named_keys", lambda: name("seed, /steps", named=True) == os.sep.join(["seed=5", "steps=20"]) or _fail())
    check("SaveImage name: ./ steps into a folder, illegal characters dropped", lambda: name("./seed, 'a:b?'") == os.sep.join([".", "5-'ab'"]) or _fail())
    check("SaveImage name: no prompt -> prefix only", lambda: m["pipelines.save_image"].custom_name(["cfg"], "x", "-", None, "1x1", ts, False) == "x" or _fail())
    cdir = os.path.join(tmp, "counter")
    os.makedirs(cdir)
    for f in ("img-0001.webp", "img-0007.webp", "other-0009.webp", "0003.webp", "0002-img.webp"):
        open(os.path.join(cdir, f), "w").close()
    check("SaveImage counter: last -> 8", lambda: m["libs.files"].latest_counter(cdir, "img", 4, "last", ".webp", "-") == 8 or _fail())
    check("SaveImage counter: first -> 3", lambda: m["libs.files"].latest_counter(cdir, "img", 4, "first", ".webp", "-") == 3 or _fail())
    check("SaveImage counter: no name -> 4; other ext -> 1; missing dir -> 1",
          lambda: (m["libs.files"].latest_counter(cdir, "", 4, "last", ".webp", "-") == 4 and m["libs.files"].latest_counter(cdir, "img", 4, "last", ".png", "-") == 1
                   and m["libs.files"].latest_counter(os.path.join(tmp, "nope"), "img", 4, "last", ".webp", "-") == 1) or _fail())
    node = si.SaveImage()
    save_kw = dict(filename_prefix="shot", filename_keys="sampler_name, 3.cfg", foldername_prefix="", foldername_keys="ckpt_name", delimiter="-",
                   save_job_data="basic, models, sampler, prompt", job_data_per_image=False, job_custom_text="note", save_metadata=True,
                   counter_digits=4, counter_position="last", one_counter_per_folder=True, image_preview=True, output_ext=".png", quality=90,
                   named_keys=False, prompt=sample_prompt, extra_pnginfo={"workflow": {"nodes": []}})
    pixels = torch.rand(2, 8, 12, 3)
    r = node.save_images(pixels, **save_kw)
    out_png = os.path.join(tmp, "output", "base_v1", "shot-euler-7.0-0001.png")
    check("SaveImage writes output/base_v1/shot-euler-7.0-0001.png + 0002, ui lists both with the subfolder",
          lambda: (os.path.isfile(out_png) and os.path.isfile(out_png.replace("0001", "0002"))
                   and r["ui"]["images"] == [{"filename": "shot-euler-7.0-0001.png", "subfolder": "base_v1", "type": "output"},
                                             {"filename": "shot-euler-7.0-0002.png", "subfolder": "base_v1", "type": "output"}]) or _fail())
    def png_meta():
        from PIL import Image, PngImagePlugin
        with Image.open(out_png) as im:
            return isinstance(im, PngImagePlugin.PngImageFile) and json.loads(im.text["prompt"])["4"]["inputs"]["ckpt_name"] == "sdxl/base_v1.safetensors" and "workflow" in im.text and im.size == (12, 8)
    check("SaveImage PNG carries prompt + workflow text chunks", lambda: png_meta() or _fail())
    def job():
        with open(os.path.join(tmp, "output", "base_v1", "jobs.json")) as fh:
            (entry,) = json.load(fh).values()
        return (entry["resolution"] == "12x8" and entry["custom_text"] == "note" and entry["checkpoint"] == "sdxl/base_v1"
                and entry["loras"] == "style" and entry["sampler_parameters"]["sampler_name"] == "euler" and entry["positive_prompt"] == "a cat"
                and entry["negative_prompt"] == "blurry")
    check("SaveImage jobs.json: basic, models (loras), sampler, prompts read from KSampler links", lambda: job() or _fail())
    r = node.save_images(pixels[:1], **dict(save_kw, image_preview=False, output_ext=".webp", quality=100, job_data_per_image=True))
    check("SaveImage second run: counter continues, image_preview off -> no ui images, per-image json",
          lambda: (r["ui"]["images"] == [] and os.path.isfile(os.path.join(tmp, "output", "base_v1", "shot-euler-7.0-0001.webp"))
                   and os.path.isfile(os.path.join(tmp, "output", "base_v1", "shot-euler-7.0-0001.json"))) or _fail())
    def webp_meta():
        from PIL import Image
        with Image.open(os.path.join(tmp, "output", "base_v1", "shot-euler-7.0-0001.webp")) as im:
            exif = im.getexif()
        return exif[0x010F].startswith("Prompt: ") and json.loads(exif[0x010F][8:])["3"]["inputs"]["seed"] == 5 and exif[0x010E].startswith("Workflow: ")
    check("SaveImage WebP lossless carries prompt / workflow in EXIF", lambda: webp_meta() or _fail())
    r = node.save_images(pixels[:1], **dict(save_kw, filename_prefix="", filename_keys="", foldername_keys="", save_job_data="disabled", counter_digits=3, output_ext=".jpg"))
    check("SaveImage no name at all -> output/001.jpg, root subfolder ''",
          lambda: (os.path.isfile(os.path.join(tmp, "output", "001.jpg")) and r["ui"]["images"][0]["subfolder"] == "") or _fail())
    r = node.save_images(pixels[:1], **dict(save_kw, counter_digits=0, counter_position="first", save_job_data="disabled", save_metadata=False))
    check("SaveImage counter 0 -> plain name, overwrite", lambda: os.path.isfile(os.path.join(tmp, "output", "base_v1", "shot-euler-7.0.png")) or _fail())
    check("SaveImage a folder outside output (../) -> ValueError naming it, nothing written",
          lambda: _raises(ValueError, lambda: node.save_images(pixels[:1], **dict(save_kw, foldername_keys="../escaped")))
          and not os.path.exists(os.path.join(tmp, "escaped")))
    check("SaveImage empty batch -> no files, no raise",
          lambda: node.save_images(torch.zeros(0, 8, 8, 3), **save_kw) == {"ui": {"images": []}} or _fail())
    check("SaveImage None -> ValueError", lambda: _raises(ValueError, lambda: node.save_images(None, **save_kw)))
    check("SaveImage output_ext combo has the base formats, .webp default",
          lambda: (lambda spec: set(m["libs.image_write"].BASE_EXTENSIONS) <= set(spec[0]) and spec[1]["default"] == ".webp")(si.SaveImage.INPUT_TYPES()["required"]["output_ext"]) or _fail())

    # --- Save Image With Caption --------------------------------------------
    swc = m["save_image_with_caption"].SaveImageWithCaption()
    check("SaveImageWithCaption empty batch -> '' and no files, no raise",
          lambda: (swc.save_images(torch.zeros(0, 8, 8, 3), "nothing", "output", caption="c") == ("",)
                   and not any(f.startswith("nothing") for f in os.listdir(os.path.join(tmp, "output")))) or _fail())
    check("SaveImageWithCaption None -> ValueError", lambda: _raises(ValueError, lambda: swc.save_images(None, "nothing", "output")))

    # --- Image Quality Gate -------------------------------------------------
    iqg = m["image_quality_gate"].ImageQualityGate()
    args = dict(blur_threshold=0.4, blur_var_threshold=30.0, sharpness_threshold=15.0, noise_threshold=25.0, clipping_threshold=0.02, entropy_threshold=5.0)
    noise = torch.rand(1, 96, 128, 3)
    gate = [column[0] for column in iqg.analyze(noise, "custom", "full image", **args)]  # one image: lists of one
    check("ImageQualityGate -> badge (1, 310, 420, 3), int verdict, report, 5 floats",
          lambda: (gate[0].shape == (1, 310, 420, 3) and gate[1] in (0, 1, 2) and gate[2].split(" ")[0] in ("PASS", "SO-SO", "FAIL") and len(gate) == 8
                   and all(isinstance(float(x), float) for x in gate[3:])) or _fail())
    check("ImageQualityGate flat grey -> entropy 0 -> FAIL (0)", lambda: (lambda r: r[1] == [0] and r[7] == [0.0])(iqg.analyze(torch.full((1, 96, 128, 3), 0.5), "custom", "full image", **args)) or _fail())
    check("ImageQualityGate every preset + center-weighted runs",
          lambda: all(iqg.analyze(noise, st, "center-weighted", **args)[1][0] in (0, 1, 2) for st in ("close-up", "medium", "wide / full-body")) or _fail())
    check("ImageQualityGate badge colour follows the verdict",
          lambda: (lambda b: torch.allclose(b[0, 5, 5], torch.tensor([170, 30, 30]) / 255.0))(iqg.analyze(torch.full((1, 96, 128, 3), 0.5), "custom", "full image", **args)[0][0]) or _fail())
    check("ImageQualityGate a batch of 3 -> 3 verdicts, each frame's own",
          lambda: (lambda out: [len(c) for c in out] == [3] * 8 and out[1][0] == 0)(iqg.analyze(torch.cat([torch.full((1, 96, 128, 3), 0.5), noise, noise]), "custom", "full image", **args)) or _fail())

    # --- Skin Texture -------------------------------------------------------
    st = m["skin_texture"]
    default_sam3 = m["models.sam3.checkpoint"].DEFAULT_SAM3  # the node imports it inside INPUT_TYPES
    node = st.SkinTexture()
    kw = dict(sam3_model=default_sam3, texture=0.5, detail=0.6, pore_scale=1.0, feather=0, seed=3, threshold=0.5)
    src = torch.rand(1, 64, 80, 3) * 0.5 + 0.25
    ones = torch.ones(1, 64, 80)
    check("SkinTexture: the default checkpoint is offered even with no checkpoints on disk",
          lambda: default_sam3 in node.INPUT_TYPES()["required"]["sam3_model"][0] or _fail())
    check("SkinTexture None -> ValueError", lambda: _raises(ValueError, lambda: node.run(None, **kw)))
    check("SkinTexture empty batch -> empty", lambda: node.run(torch.zeros(0, 64, 80, 3), **kw)[0].shape == (0, 64, 64, 3) or _fail())
    r = node.run(src, mask=ones, **kw)
    check("SkinTexture: mask path skips SAM 3, same shape, in [0, 1], changed",
          lambda: (r[0].shape == src.shape and r[0].min() >= 0 and r[0].max() <= 1 and not torch.equal(r[0], src) and torch.equal(r[1], ones)) or _fail())
    check("SkinTexture: texture 0 + detail 0 = the input", lambda: torch.allclose(node.run(src, mask=ones, **dict(kw, texture=0.0, detail=0.0))[0], src, atol=2e-3) or _fail())
    check("SkinTexture: zero mask = the input", lambda: torch.allclose(node.run(src, mask=torch.zeros(1, 64, 80), **kw)[0], src, atol=1e-6) or _fail())
    half = torch.zeros(1, 64, 80)
    half[:, :, 40:] = 1
    check("SkinTexture: texture stays inside the mask",
          lambda: (lambda o: torch.allclose(o[:, :, :40], src[:, :, :40], atol=1e-6) and not torch.allclose(o[:, :, 40:], src[:, :, 40:], atol=1e-3))(node.run(src, mask=half, **kw)[0]) or _fail())
    check("SkinTexture: exclude_mask carves the mask", lambda: torch.equal(node.run(src, mask=ones, exclude_mask=half, **kw)[1], 1 - half) or _fail())
    check("SkinTexture: feather softens the mask edge", lambda: (lambda mm: 0 < mm[0, 32, 40] < 1)(node.run(src, mask=half, **dict(kw, feather=8))[1]) or _fail())
    check("SkinTexture: mask of another size is resized", lambda: node.run(src, mask=torch.ones(1, 32, 40), **kw)[1].shape == (1, 64, 80) or _fail())
    check("SkinTexture: deterministic in the seed", lambda: torch.equal(node.run(src, mask=ones, **kw)[0], node.run(src, mask=ones, **kw)[0]) or _fail())
    check("SkinTexture: another seed, another field", lambda: not torch.equal(node.run(src, mask=ones, **dict(kw, seed=4))[0], r[0]) or _fail())
    check("SkinTexture: black stays black (luma gate)", lambda: torch.allclose(node.run(torch.zeros(1, 64, 80, 3), mask=ones, **kw)[0], torch.zeros(1, 64, 80, 3), atol=1e-6) or _fail())
    check("SkinTexture: face gate — no face = 1, small face fades", lambda: (m["pipelines.skin_texture"].face_gate([], 100) == 1.0
          and 0 < m["pipelines.skin_texture"].face_gate([{"x": 0.0, "y": 40.0, "width": 10.0, "height": 10.0, "score": 0.9}], 100) < 1.0) or _fail())
    check("SkinTexture: batch of 3 with one mask", lambda: node.run(torch.rand(3, 64, 80, 3), mask=ones, **kw)[0].shape == (3, 64, 80, 3) or _fail())

    # --- Frequency Merge ----------------------------------------------------
    fm = m["frequency_merge"].FrequencyMerge()
    pic = torch.rand(2, 24, 32, 3)
    check("FrequencyMerge None -> ValueError", lambda: _raises(ValueError, lambda: fm.merge(None, pic, 3.0, 1.0)))
    check("FrequencyMerge empty batches -> an empty batch", lambda: fm.merge(torch.zeros(0, 24, 32, 3), torch.zeros(0, 24, 32, 3), 3.0, 1.0)[0].shape
          == (0, 24, 32, 3) or _fail())
    check("FrequencyMerge another size -> ValueError", lambda: _raises(ValueError, lambda: fm.merge(pic, torch.rand(2, 24, 30, 3), 3.0, 1.0)))
    check("FrequencyMerge detail = base -> base", lambda: torch.allclose(fm.merge(pic, pic, 3.0, 1.0)[0], pic, atol=1e-6) or _fail())
    check("FrequencyMerge on the gpu choice runs (ComfyUI's device)", lambda: fm.merge(pic, pic, 3.0, 1.0, device="gpu")[0].shape == pic.shape or _fail())

    # --- VAE DeGrid ---------------------------------------------------------
    vd = m["vae_degrid"].VAEDeGrid()
    vd_kw = dict(enabled=True, mode="auto", limit=0.02, skip_when_clean=True)
    flat = torch.full((2, 32, 40, 3), 0.5)
    check("VAEDeGrid None -> ValueError", lambda: _raises(ValueError, lambda: vd.run(None, **vd_kw)))
    check("VAEDeGrid empty batch -> an empty batch", lambda: vd.run(torch.zeros(0, 32, 40, 3), **vd_kw)[0].shape == (0, 32, 40, 3) or _fail())
    check("VAEDeGrid clean image -> the input itself", lambda: vd.run(flat, **vd_kw)[0] is flat or _fail())
    check("VAEDeGrid off -> the input itself, a grey removed grid",
          lambda: (lambda o: o[0] is flat and torch.equal(o[1], torch.full((2, 32, 40, 3), 0.5)) and "off" in o[2])(
              vd.run(flat, **dict(vd_kw, enabled=False))) or _fail())
    check("VAEDeGrid too small -> ValueError", lambda: _raises(ValueError, lambda: vd.run(torch.rand(1, 20, 40, 3), **vd_kw)))
    check("VAEDeGrid checkerboard -> removed, one report line per image",
          lambda: (lambda o: float((o[0] - 0.5).abs().max()) < 1e-3 and len(o[2].splitlines()) == 3)(
              vd.run(flat + 0.01 * (1 - 2 * ((torch.arange(32)[:, None] + torch.arange(40)[None, :]) % 2)).float()[None, :, :, None], **vd_kw)) or _fail())

    # --- Camera Look --------------------------------------------------------
    look = m["camera"].CameraLook()
    no_frames = torch.zeros(0, 24, 32, 3)
    check("CameraLook None -> ValueError naming the input", lambda: names_input(
        lambda: look.apply(None, "phone/iphone14_main", 1.0, "auto", 1.0, 0),
        "Camera Look: the image input got no IMAGE: it is not connected, or the node feeding it gave none.") or _fail())
    check("CameraLook empty batch -> the input itself",
          lambda: look.apply(no_frames, "phone/iphone14_main", 1.0, "auto", 1.0, 0)[0] is no_frames or _fail())

    # --- Detailer / Face Detailer -------------------------------------------
    dt = m["detailer"]
    sampling = dict(seed=0, steps=1, cfg=1.0, sampler_name="euler", scheduler="simple", denoise=0.5)
    face_kw = dict(sampling, face_size=640, face_crop_size=1280, max_face_height=384, eye_size=320, eye_crop_size=640,
                   eye_denoise=0.35, sam3_model=default_sam3, threshold=0.5, face=True, eyes=True)
    sampling.update(region_size=640, region_crop_size=1280, max_region_size=384)
    check("FaceDetailer: the default checkpoint is offered even with no checkpoints on disk",
          lambda: default_sam3 in dt.FaceDetailer.INPUT_TYPES()["required"]["sam3_model"][0] or _fail())
    check("Detailer None image -> ValueError", lambda: _raises(ValueError, lambda: dt.Detailer().detail(None, torch.zeros(0, 8, 8), None, None, [], [], **sampling)))
    check("Detailer None mask -> ValueError naming mask",
          lambda: names_input(lambda: dt.Detailer().detail(pic, None, None, None, [], [], **sampling), "Detailer: the mask input got no MASK: it is not connected, or the node feeding it gave none.") or _fail())
    check("Detailer empty batch -> empty", lambda: dt.Detailer().detail(torch.zeros(0, 8, 8, 3), torch.zeros(0, 8, 8), None, None, [], [], **sampling)[0].shape == (0, 64, 64, 3) or _fail())
    check("FaceDetailer None -> ValueError", lambda: _raises(ValueError, lambda: dt.FaceDetailer().detail(None, None, None, [], [], **face_kw)))
    check("FaceDetailer empty batch -> empty",
          lambda: dt.FaceDetailer().detail(torch.zeros(0, 8, 8, 3), None, None, [], [], **face_kw)[1].shape == (0, 64, 64) or _fail())
    check("Detailer empty mask -> the input, nothing changed",
          lambda: (lambda o: torch.equal(o[0], pic) and not bool(o[1].any()))(dt.Detailer().detail(pic, torch.zeros(0, 24, 32), None, None, [], [], **sampling))
          or _fail())
    check("Detailer zero mask -> the input, nothing sampled",
          lambda: (lambda o: torch.equal(o[0], pic) and not bool(o[1].any()))(dt.Detailer().detail(pic, torch.zeros(1, 24, 32), None, None, [], [], **sampling))
          or _fail())


def _fail():
    raise AssertionError("unexpected result")


def _raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} not raised")


def _check_names():
    """run_checks' check names, in order: the literal first argument of each check(...) call."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(run_checks)))
    calls = sorted((node for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "check"),
                   key=lambda node: (node.lineno, node.col_offset))
    return [ast.literal_eval(call.args[0]) for call in calls]


NAMES = _check_names()
_RUN = []  # the one run of the checks: ({name: the error its check raised, or None}, what stopped the run, or None)


@pytest.fixture
def outcomes(bcnodes, comfy_folders, monkeypatch):
    """The run of the checks, made at the first test that asks for it, in that test's ComfyUI folders."""
    if not _RUN:
        results, stopped = {}, None

        def check(name, fn):
            try:
                fn()
                results[name] = None
            except Exception as e:  # a check fails on its own, the run goes on
                results[name] = e

        try:
            run_checks(bcnodes, str(comfy_folders), monkeypatch, check)
        except Exception as e:  # a step between the checks failed: the checks after it did not run
            stopped = e
        _RUN.append((results, stopped))
    return _RUN[0]


@pytest.mark.parametrize("name", NAMES, ids=NAMES)  # the name itself, however long
def test_check(name, outcomes):
    results, stopped = outcomes
    if name not in results:
        raise AssertionError("the run stopped before this check") from stopped
    if results[name] is not None:
        raise results[name]
