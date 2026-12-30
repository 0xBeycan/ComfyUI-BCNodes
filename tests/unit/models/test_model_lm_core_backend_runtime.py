"""The LM runtime (models/common/lm/core_backend.py and the LoRA plan it applies, libs/lm_lora.py) against core's own Qwen
code, in this process on the real ComfyUI, no weights:

- tokenization: for ordinary text (no `embedding:`, no `\\(`, no combining marks) the token structure core_backend.tokenize
  builds equals what core's Qwen3.5 (qwen35_9b) and Qwen3-VL (qwen3vl_8b) tokenizers return from tokenize_with_weights,
  for prompts of every template, thinking on and off, with a prefill and 0 / 1 / 3 images: the same ids, weights 1.0,
  and image entries holding the very frames in order. With combining marks ours gives the official Qwen3.5 ids
  (literals from the official tokenizer.json) where core's differ; Qwen3-VL's tokenizer is used as it is. On `\\(` and
  `embedding:` core changes the ids; ours keeps the HF tokenizer's own. A stray <|image_pad|> in the text, which core
  leaves as an id with no image, is refused;
- LoRA (libs/lm_lora): core's CLIP models built on the meta device give the real key maps. Every PEFT key form
  (ForCausalLM and ForConditionalGeneration module names, `.default` factors, embed_tokens, lm_head, the vision tower)
  lands on its weight; weight_shapes covers every weight the key map addresses; an adapter of Qwen3.5-9B's structure
  (200 modules) passes check_base on qwen35_9b and is refused on qwen35_4b and qwen35_27b (every name there, no shape
  fits) and on qwen3vl_8b (72 modules missing, where core alone would apply 120 of the 200); on qwen35_4b, whose core
  build ties lm_head to embed_tokens (no lm_head weight), a LoRA on embed_tokens or lm_head is refused for the tie;
  core's load_lora reads every tensor of the plan, alpha included;
- the cuDNN attention fallback's footing in core: its SDPA wrapper reads SDPA_BACKEND_PRIORITY at call time, and the
  executor's cleanup it calls exists."""

import types

import pytest

TEXTS = ["Describe this.", "  Two spaces, a tab\tand\nnew\n\nlines.  \n", 'JSON: {"a": [1, 2.5e-3], "b": null}',
         "def f(x):\n    return x ** 2  # code \\d+ C:\\path", "Unicode: çğıöşü İ 日本語 中文 العربية 👩‍👩‍👧 é",
         "(weight:1.2) [brackets] <angle> 100% & 'q'"]

# Core's Qwen3.5 tokenizer splits words with Qwen2's regex (no \p{M}); ours with the official one, so a word with
# combining marks gets the official ids. The ids below come from the official tokenizer.json of Qwen/Qwen3.5-9B
# (Qwen/Qwen3.8-27B's gives the same).
OFFICIAL = {
    "नमस्ते दुनिया, यह एक परीक्षण है।": [58069, 84237, 150104, 153348, 184642, 235886, 11, 175089, 171549, 155171, 42201,
                                   242749, 170046, 154845],
    "สวัสดีครับ ภาษาไทย": [34469, 168607, 153295, 212495, 149826],
    "مَرْحَبًا بِالْعَالَم": [9873, 164865, 28850, 150765, 150021, 222153, 187581, 155815, 152397],
    "আমি বাংলায় গান গাই": [168955, 148653, 59283, 166781, 148787, 152485, 149321, 152485, 172980],
    "<|im_start|>user\nவணக்கம் உலகம்<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n":
        [248045, 846, 198, 149608, 150229, 152246, 150075, 160321, 149255, 148574, 150075, 248046, 198, 248045, 74455,
         198, 248068, 271, 248069, 271],
    "Describe a cat on a sofa. It's 12:30, isn't it?": [72240, 264, 7993, 383, 264, 30051, 13, 1049, 579, 220, 16, 17,
                                                        25, 18, 15, 11, 4290, 914, 424, 30],
    "Şu görseli ayrıntılı anlat, lütfen. İĞÜŞÖÇ ığüşöç": [168981, 84, 29200, 5259, 11942, 215583, 398, 50420, 204408, 11,
                                                     324, 2314, 8665, 268, 13, 37146, 169384, 50724, 168981, 61222,
                                                     44382, 220, 89393, 153675, 2862, 3031],
}


@pytest.fixture(scope="module")
def lm(bcnodes):
    """The pack's LM modules, the Qwen LM catalog, and core's qwen35_9b and qwen3vl_8b tokenizers."""
    import comfy.text_encoders.qwen35 as qwen35
    import comfy.text_encoders.qwen3vl as qwen3vl

    family = bcnodes["models.qwen_lm"].FAMILY
    return types.SimpleNamespace(
        core_backend=bcnodes["models.common.lm.core_backend"], chat=bcnodes["models.qwen_lm.chat"],
        lm_lora=bcnodes["libs.lm_lora"], PromptParts=bcnodes["models.common.lm.family"].PromptParts,
        catalog=bcnodes["models.common.lm.catalog"].load_catalog(family.catalog_path, [], family.templates,
                                                                default_backend=family.default_backend),
        tokenizers={"qwen35_9b": qwen35.tokenizer(model_type="qwen35_9b")(embedding_directory=None),
                    "qwen3vl_8b": qwen3vl.tokenizer(model_type="qwen3vl_8b")(embedding_directory=None)})


def ours(lm, tok, prompt, images):
    return lm.core_backend.tokenize(types.SimpleNamespace(tokenizer=tok), prompt, images)


def entry_equal(x, y):
    if isinstance(x, dict):
        return (isinstance(y, dict) and x.keys() == y.keys() == {"type", "data", "original_type"}
                and x["type"] == y["type"] == "image" and x["original_type"] == y["original_type"]
                and x["data"].data_ptr() == y["data"].data_ptr() and x["data"].shape == y["data"].shape)
    return type(x) is type(y) and x == y


def same(a, b):
    """Equal token structures: one key, the same rows of (id or image entry, weight)."""
    return a.keys() == b.keys() and all(
        len(a[k]) == len(b[k]) and all(len(r) == len(s) and all(entry_equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(r, s))
                                       for r, s in zip(a[k], b[k])) for k in a)


def test_the_token_structure_of_ordinary_prompts_equals_cores_tokenize_with_weights(lm):
    """594 prompts, no combining marks: Qwen3.5 / 3.8 on qwen35_9b's tokenizer, Qwen3-VL on qwen3vl_8b's; 0 / 1 / 3
    images."""
    import torch

    total = equal = 0
    for model_name, tok_name in (("Qwen3.5-9B", "qwen35_9b"), ("Qwen3.8-27B", "qwen35_9b"), ("Qwen3-VL-8B Instruct", "qwen3vl_8b")):
        model, tok = lm.catalog[model_name], lm.tokenizers[tok_name]
        for system in ("", "You are a helpful assistant.", TEXTS[1]):
            for user in TEXTS:
                for prefill in ("", '{"name": "', "  Sure,\n"):
                    for n in (0, 1, 3):
                        for thinking in ((False, True) if model.thinking else (False,)):
                            if thinking and prefill:
                                continue
                            prompt = lm.chat.build_prompt(model, lm.PromptParts(system=system, user=user, assistant=prefill,
                                                                                n_images=n, thinking=thinking))
                            images = torch.rand((n, 4, 5, 3)) if n else None
                            frames = [] if images is None else [images[i:i + 1] for i in range(n)]
                            total += 1
                            equal += same(ours(lm, tok, prompt, images), tok.tokenize_with_weights(prompt, False, images=frames))
    assert total == 594 and equal == total, f"{equal} of {total}"


def test_qwen35_ours_gives_the_official_tokenizer_json_ids(lm):
    """Hindi, Thai, Arabic, Bengali, a Tamil chat prompt, English, Turkish."""
    tok = lm.tokenizers["qwen35_9b"]
    got = {text: [t for t, _ in ours(lm, tok, text, None)[tok.clip_name][0]] for text in OFFICIAL}
    assert got == OFFICIAL, [t for t in OFFICIAL if got[t] != OFFICIAL[t]]


def test_with_combining_marks_cores_qwen35_tokenize_departs_and_qwen3vl_is_used_as_it_is(lm):
    """Qwen3-VL's tokenizer has no pretokenize_regex: Qwen2's split is official there."""
    marked = list(OFFICIAL)[:5]
    differ, vl_equal = 0, 0
    for text in marked:
        for model_name, tok_name in (("Qwen3.5-9B", "qwen35_9b"), ("Qwen3-VL-8B Instruct", "qwen3vl_8b")):
            prompt = lm.chat.build_prompt(lm.catalog[model_name], lm.PromptParts(system="", user=text, assistant="", n_images=0,
                                                                                 thinking=False))
            tok = lm.tokenizers[tok_name]
            same_as_core = same(ours(lm, tok, prompt, None), tok.tokenize_with_weights(prompt, False))
            differ += tok_name == "qwen35_9b" and not same_as_core
            vl_equal += tok_name == "qwen3vl_8b" and same_as_core
    assert differ == vl_equal == len(marked), (differ, vl_equal, len(marked))


@pytest.mark.parametrize("user", ["Keep \\(x\\) as written.", "Use embedding:foo here."], ids=["escaped_parenthesis", "embedding"])
def test_on_escapes_and_embeddings_core_changes_the_ids_ours_keeps_the_hf_tokenizers(lm, user):
    model = lm.catalog["Qwen3.5-9B"]
    kept = changed = True
    for tok in lm.tokenizers.values():
        prompt = lm.chat.build_prompt(model, lm.PromptParts(system="", user=user, assistant="", n_images=0, thinking=False))
        canonical = getattr(tok, tok.clip).tokenizer(prompt)["input_ids"]
        kept &= [t for t, _ in ours(lm, tok, prompt, None)[tok.clip_name][0]] == canonical
        changed &= [t for t, _ in tok.tokenize_with_weights(prompt, False)[tok.clip_name][0]] != canonical
    assert kept and changed, (kept, changed)


def test_a_stray_image_pad_in_a_prompt_is_refused_by_the_backend(lm):
    """Core leaves it as an id with no image."""
    import torch

    tok = lm.tokenizers["qwen35_9b"]
    # build_prompt refuses a typed pad (chat._check); one is written in here to test the backend's own guard
    prompt = lm.chat.build_prompt(lm.catalog["Qwen3.5-9B"], lm.PromptParts(system="", user="see", assistant="", n_images=1,
                                                                           thinking=False)).replace(
        "see<|im_end|>", "see <|image_pad|><|im_end|>")
    image = torch.rand((1, 4, 5, 3))
    stray = sum(1 for t, _ in tok.tokenize_with_weights(prompt, False, images=[image])[tok.clip_name][0] if t == 248056)
    assert stray == 1
    with pytest.raises(ValueError, match=r"2 <\|image_pad\|> token\(s\) for 1 image\(s\)"):
        ours(lm, tok, prompt, image)


@pytest.fixture(scope="module")
def built(lm):
    """Core's CLIP models of qwen35_9b, qwen35_4b, qwen35_27b and qwen3vl_8b built on the meta device -> name -> (core's
    key map, weight_shapes, the model)."""
    import comfy.lora
    import comfy.text_encoders.qwen35 as qwen35
    import comfy.text_encoders.qwen3vl as qwen3vl
    import torch

    out = {}
    for name, te in (("qwen35_9b", qwen35.te(model_type="qwen35_9b", mtp=True)), ("qwen35_4b", qwen35.te(model_type="qwen35_4b", mtp=True)),
                     ("qwen35_27b", qwen35.te(model_type="qwen35_27b", mtp=True)), ("qwen3vl_8b", qwen3vl.te(model_type="qwen3vl_8b"))):
        with torch.device("meta"):
            clip_model = te(device="meta", dtype=torch.bfloat16)
        out[name] = (comfy.lora.model_lora_keys_clip(clip_model, {}), lm.core_backend.weight_shapes(clip_model), clip_model)
    return out


def test_weight_shapes_holds_every_weight_cores_key_map_addresses_with_the_state_dicts_shapes(built):
    assert all(set(km.values()) <= ws.keys() and all(ws[k] == tuple(v.shape) for k, v in m.state_dict().items() if k.endswith(".weight"))
               for km, ws, m in built.values())


def source(lm, tensors):
    return lm.lm_lora.LoraSource("synthetic", tensors, {}, {"r": 2, "lora_alpha": 4, "peft_type": "LORA"}, "adapter_config.json")


def pair(name, out_in, a="lora_A.weight", b="lora_B.weight"):
    import torch

    out, inn = out_in
    return {f"{name}.{a}": torch.zeros(2, inn), f"{name}.{b}": torch.zeros(out, 2)}


# PEFT module name -> the state-dict key it must patch, per model
FORMS = {
    "qwen35_9b": {"base_model.model.model.layers.0.linear_attn.in_proj_qkv": "model.layers.0.linear_attn.in_proj_qkv",
                  "base_model.model.model.language_model.layers.3.self_attn.q_proj": "model.layers.3.self_attn.q_proj",
                  "base_model.model.model.language_model.layers.5.mlp.down_proj": "model.layers.5.mlp.down_proj",
                  "base_model.model.lm_head": "model.lm_head",
                  "base_model.model.model.visual.blocks.0.attn.qkv": "visual.blocks.0.attn.qkv",
                  "base_model.model.model.visual.merger.linear_fc1": "visual.merger.linear_fc1"},
    "qwen3vl_8b": {"base_model.model.model.layers.0.self_attn.k_proj": "model.layers.0.self_attn.k_proj",
                   "base_model.model.model.language_model.layers.35.mlp.up_proj": "model.layers.35.mlp.up_proj",
                   "base_model.model.lm_head": "model.lm_head",
                   "base_model.model.model.visual.blocks.26.mlp.linear_fc2": "visual.blocks.26.mlp.linear_fc2",
                   "base_model.model.model.visual.deepstack_merger_list.0.linear_fc1": "visual.deepstack_merger_list.0.linear_fc1"},
}


@pytest.mark.parametrize("embed", ["base_model.model.model.embed_tokens", "base_model.model.model.language_model.embed_tokens"],
                         ids=["model.embed_tokens", "language_model.embed_tokens"])
@pytest.mark.parametrize("name", list(FORMS))
def test_the_peft_key_forms_land_on_their_weights_and_pass_check_base(lm, built, name, embed):
    import torch

    km, ws, _ = built[name]
    target = {peft: f"{name}.transformer.{module}.weight" for peft, module in FORMS[name].items()}
    tensors = {}
    for i, (peft, key) in enumerate(target.items()):
        a, b = ("lora_A.default.weight", "lora_B.default.weight") if i % 2 else ("lora_A.weight", "lora_B.weight")
        tensors.update(pair(peft, ws[key], a, b))
    vocab, hidden = ws[f"{name}.transformer.model.embed_tokens.weight"]
    plan = lm.lm_lora.plan_lora(source(lm, {**tensors, f"{embed}.lora_embedding_A": torch.zeros(2, vocab),
                                            f"{embed}.lora_embedding_B": torch.zeros(hidden, 2)}))
    try:
        lm.lm_lora.check_base(plan, km, ws)
        landed = {km.get(m) for m in plan.modules}
    except lm.lm_lora.LoraError as e:
        landed = str(e)
    assert landed == set(target.values()) | {f"{name}.transformer.model.embed_tokens.weight"}, landed


def test_qwen35_4b_with_its_tied_head_refuses_a_lora_on_embed_tokens_or_lm_head(lm, built):
    """qwen35_4b has no lm_head weight: core's logits (and MTP head) use embed_tokens.weight, so a LoRA on either would
    patch both; told from the weight shapes. One without them passes."""
    import torch

    km4, ws4, _ = built["qwen35_4b"]
    vocab, hidden = ws4["qwen35_4b.transformer.model.embed_tokens.weight"]
    layer = pair("base_model.model.model.language_model.layers.3.self_attn.q_proj",
                 ws4["qwen35_4b.transformer.model.layers.3.self_attn.q_proj.weight"])
    verdicts = {}
    for label, extra in (("none", {}), ("embed_tokens", {"base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(2, vocab),
                                                         "base_model.model.model.embed_tokens.lora_embedding_B": torch.zeros(hidden, 2)}),
                         ("language_model.embed_tokens", {"base_model.model.model.language_model.embed_tokens.lora_embedding_A": torch.zeros(2, vocab),
                                                          "base_model.model.model.language_model.embed_tokens.lora_embedding_B": torch.zeros(hidden, 2)}),
                         ("lm_head", pair("base_model.model.lm_head", (vocab, hidden)))):
        try:
            lm.lm_lora.check_base(lm.lm_lora.plan_lora(source(lm, {**layer, **extra})), km4, ws4)
            verdicts[label] = "pass"
        except lm.lm_lora.LoraError as e:
            verdicts[label] = str(e)
    assert verdicts["none"] == "pass" and all(verdicts[k].startswith("this model ties lm_head to embed_tokens")
                                              and "another base" not in verdicts[k]
                                              for k in ("embed_tokens", "language_model.embed_tokens", "lm_head")), verdicts


@pytest.fixture(scope="module")
def qwen35_9b_plan(lm, built):
    """A Qwen3.5-9B adapter's plan: 24 linear-attention layers x 3, 8 full-attention layers x 4, 32 MLPs x 3."""
    _, ws9, _ = built["qwen35_9b"]
    modules = [f"layers.{i}.{kind}.{p}" for i in range(32)
               for kind, projections in ((("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")) if i % 4 == 3 else
                                          ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj"))), ("mlp", ("gate_proj", "up_proj", "down_proj")))
               for p in projections]
    tensors = {}
    for module in modules:
        tensors.update(pair(f"base_model.model.model.language_model.{module}", ws9[f"qwen35_9b.transformer.model.{module}.weight"]))
    return lm.lm_lora.plan_lora(source(lm, tensors))


def test_a_qwen35_9b_adapter_passes_check_base_on_qwen35_9b_only(lm, built, qwen35_9b_plan):
    """200 modules; on qwen3vl_8b core alone would apply 120."""
    plan = qwen35_9b_plan
    verdicts, counts = {}, {}
    for name, (km, ws, _) in built.items():
        try:
            lm.lm_lora.check_base(plan, km, ws)
            verdicts[name] = "pass"
        except lm.lm_lora.LoraError as e:
            verdicts[name] = str(e)
        named = [m for m in plan.modules if m in km]
        delta = {m: (plan.tensors[f"{m}.lora_B.weight"].shape[0], plan.tensors[f"{m}.lora_A.weight"].shape[1]) for m in named}
        counts[name] = (len(named), sum(1 for m in named if ws[km[m]] == delta[m]))  # (names core finds, shapes that fit)
    assert len(plan.modules) == 200 and verdicts["qwen35_9b"] == "pass" \
        and counts == {"qwen35_9b": (200, 200), "qwen35_4b": (200, 0), "qwen35_27b": (200, 0), "qwen3vl_8b": (128, 120)} \
        and all("200 of 200" in verdicts[n] for n in ("qwen35_4b", "qwen35_27b")) and "72 of 200" in verdicts["qwen3vl_8b"], \
        (len(plan.modules), counts, verdicts)


def test_cores_load_lora_reads_every_tensor_of_the_plan(built, qwen35_9b_plan, caplog):
    """Alpha 4 for rank 2: scale 2."""
    import logging

    import comfy.lora
    import comfy.lora_convert

    caplog.set_level(logging.INFO)
    km9, _, _ = built["qwen35_9b"]
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(dict(qwen35_9b_plan.tensors)), km9)
    assert len(patches) == 200 and not any("not loaded" in message for message in caplog.messages) \
        and all(p.weights[2] == 4.0 for p in patches.values()), (len(patches), caplog.messages[:3])


def test_cores_sdpa_wrapper_reads_the_backend_priority_at_call_time_and_the_cleanup_exists():
    """The cuDNN attention fallback (core_backend.generate_ids) relies on core's SDPA wrapper reading the module global
    at every call, and calls the executor's own after-node cleanup between the attempts."""
    import inspect

    import comfy.memory_management
    import comfy.model_management
    import comfy.model_prefetch
    import comfy.ops

    source = inspect.getsource(comfy.ops)
    assert ("with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True)" in source  # to ComfyUI 0.49
            or ("priority = SDPA_BACKEND_PRIORITY\n" in source and "SDPA_PRIORITY_OVERRIDES.get(q.device, priority)" in source
                and "with sdpa_kernel(priority, set_priority=True)" in source)) \
        and callable(getattr(comfy.model_prefetch, "cleanup_prefetch_queues", None)) \
        and callable(getattr(comfy.model_management, "reset_cast_buffers", None)) \
        and isinstance(getattr(comfy.memory_management, "aimdo_enabled", None), bool)
