# ComfyUI-BCNodes

A ComfyUI custom-node pack (`BC_*` utility nodes plus a `web/js` frontend). The node list and what
each node does are in `docs/`, one page per menu category, each node under a heading with its key;
`README.md` links every page.

## Pack rules

The rules this pack shares with ComfyUI-BCVideoNodes.

- The job stays, the inside is free: the same inputs (the interface, saved workflows) give the
  same result, and a simpler, faster, less bug-prone design that does the same job rebuilds the
  code. No node and no decision is untouchable; one is revisited when there is a reason, and
  changing what a node does is the maintainer's call.
- A bug: find its root cause and every place it shows before the first fix. Before behaviour
  users rely on changes, a table of every input shape against the released version's result
  (`git show vX.Y.Z:<file>`) becomes tests, and all of it is fixed in one pass. A fix that brings a
  new finding means the design is the cause: stop patching, rebuild it. What a released version
  does is said only after reading its code.
- Nothing silent: no silent fallback, skipped input or file, precision drop or swallowed error.
  An input the node processes is needed: without it, an output that is used stops with an error
  naming the input, and an output that is not used does nothing. An input is optional only when
  the node does its job without it (a mask that only narrows where an effect goes) or when it is
  one of a growing set of slots (a switch's inputs).
  Errors say what to do.
- ComfyUI's own way first: a linked widget's value is found by following the link, as ComfyUI
  resolves it; a batch whose every frame needs its own result goes through ComfyUI's list
  mechanism (`OUTPUT_IS_LIST`); a node writes only into ComfyUI's output folder; a node's widgets
  work together (sizes, rounding, divisibility).
- A question these rules answer is not asked: it is fixed. Only product decisions and spending
  go to the maintainer, few, each with a recommendation.
- A new node or a change to a node's interface starts on its topic page: its section (what it
  does, inputs, widgets, defaults, outputs) is written first, the maintainer approves it, then the
  tests, then the code.
- Frontend: only the public API of the targeted ComfyUI's frontend version. Every extension works
  in both renderers (classic canvas and Vue nodes). Accepted when a headless probe with
  `alwaysRepeatWarnings`, running from the document's opening to its end, shows no warning or
  error from the pack's frames.
- An optimization may change the output; the measure is the accepted previous output (the
  maintainer looks, measurements compare), and the new output does not drift from it.
  Bit-identical where the change allows it. A departure from the original behaviour is a widget
  setting, never hidden. Mathematical errors are fixed everywhere, copied code included; working
  code is not touched just to touch it.
- Python: development on 3.14; `requires-python` stays at ComfyUI's floor (>=3.10) and ty checks
  3.10 and 3.14. Other versions: a contribution that adds support for them within these rules is
  accepted.
- A bug found in ComfyUI or its frontend is fixed in the pack first, then sent upstream as a pull
  request from a fork; none is opened when one for the same bug is already open. Comfy-Org's CI
  (`check-ai-co-authors.yml`) rejects a pull request whose commits carry an AI co-author trailer.
- Each pack works alone. Installed together, this pack and ComfyUI-BCVideoNodes share
  `bc_full_clear_hooks` (the full clear calls every pack's model release) and the link stamp
  (`bc_link_stamp`, `stamps_last`); both packs document them, and a change here that touches
  either names, in its report to the maintainer, the change ComfyUI-BCVideoNodes needs.
- The docs are one source for users and agents (the node pages). The contributor rules are
  public; the maintainer's environment (containers, directories, pods) and real data never enter
  the repository.

## Architecture

Four layers, one-way dependencies:

```
nodes/  ->  pipelines/  ->  models/  ->  libs/
```

| layer | holds | never holds |
|---|---|---|
| `nodes/` | The ComfyUI surface: `INPUT_TYPES`, tooltips, `DESCRIPTION`, categories. Converting ComfyUI types (IMAGE/MASK tensors, LATENT dicts, hidden `PROMPT`/`EXTRA_PNGINFO`, `ui` payloads, temp/output folders) to library types and back, then one pipeline call (three deliberate exceptions, nodes that pick a flow and call each branch's pipelines: `nodes/preflight.py`, Krea 2 Control in `nodes/krea2_control.py`, one mode per branch, and Krea 2 Sampler in `nodes/krea2_sampler.py`, the shift, each enabled feature's LoRA and control, the encodes, one sampler run with each feature in its step window, the decode and VAE DeGrid). One file per domain. The pack's HTTP routes: the downloader's, the LM catalog, Claude Chat's, the PreFlight records, the Process Monitor's. | algorithms |
| `pipelines/` | Flows that combine models and libs. Config and contract types (dataclasses, TypedDicts). | model architectures, ComfyUI node classes |
| `models/` | One package per model: architecture, weights, cache, model-specific pre/post-processing, adapters over ComfyUI core models. `models/common/` holds the registry and the weight download. | pipeline logic |
| `libs/` | Model-independent helpers. | imports of `models/`, `pipelines/` or `nodes/`; ComfyUI node classes |

The root `__init__.py` only registers: it imports the node modules and merges their mappings (their
order is the menu order), then registers the link stamp of the unused heavy outputs
(`register_link_stamp`, which also hooks `stamps_last` to the server's startup; below), and the
HTTP routes of `nodes/lm.py` (the LM catalog), `nodes/claude.py` (Claude Chat) and `nodes/preflight.py`
(the PreFlight records) through each module's `register_routes()`, which returns at once outside a
running server. `WEB_DIRECTORY = "./web"`.
It also imports `nodes/process_monitor.py`, which registers no nodes: it registers the Process
Monitor's HTTP routes and, when the monitor's saved setting is on, starts it (see Process Monitor).

```
nodes/common.py               AnyType, FlexibleOptionalInputType, slot_index, compute_device (the device widgets),
                              lm_folders (an LM family's model and text_encoders folders, its folder_paths key
                              registered; Qwen LM and PreFlight Observe), the unused-heavy-outputs helper (LinkStamp,
                              register_link_stamp, stamps_last, heavy_wanted, linked_heavy, wants, drop_unwanted,
                              drop_unlinked_heavy),
                              edited_fields (a config node's edited and linked fields: LM Config, DyPE Config),
                              require_input (None on an input the node needs: an error naming it) and blocked_output
                              (an output passing on an optional input that is not connected: core's ExecutionBlocker
                              with a message)
nodes/<domain>.py             one per domain (49); social_specs.json is the user-editable platform table
nodes/lm.py                   Qwen LM, LM Config, LM Loader (family, model, precision, LoRA, keep -> a BC_LM value, an
                              LMSpec; loads nothing);
                              model_inputs and MODEL_DEFAULTS, the model / precision / lora / lora_strength widgets
                              and initial values Qwen LM and LM Loader share; the catalog route
pipelines/matting.py          finish() option chain; remove_background() -> models.birefnet.inference.matte
pipelines/model_download.py   downloader entries -> resolved items, token gate, "seen" marker
pipelines/postfx.py           postfx adapter: catalogs, LUTS_DIR, looks, apply, contact sheet
pipelines/skin_texture.py     SAM 3 prompts, face gate, mask assembly, texture call
pipelines/detailer/           region (the crop around a region: sampled at crop_size, the region's longer side at size inside
                              it; None when that side is size or more),
                              conditioning (each ControlNet's hint cut to the crop: every ControlBase chain in the
                              conditioning, and core's model-patch ControlNets (PATCHES, found by class name) on a clone
                              of the model; a kind it cannot cut an error that names it; core's inpaint conditioning), core
                              (Detailer's flow: crop -> Differential Diffusion sampling -> paste), face (Face
                              Detailer: SAM 3 faces, the character, the size gate, the face and eye passes)
pipelines/quality_gate.py     shot profiles, QualityCheck, verdict, report, badge
pipelines/social_export.py    Social Media Export engine: plan, crop/pad, encode, report line
pipelines/dual_sampler.py     Dual Sampler (any model): DyPE on model_2 before any sampling (start sigma: the second pass's
                              first model call's, read by DyPE in the run; auto: on when scale_by is over
                              dype_auto_scale), first pass, the upscale (latent way, pixel way decode -> resize
                              -> encode, core's Latent Blend of the two; 16 px sides; a 5-D latent as it is), second pass
                              (start_mode: denoise as core's; sigma at start_sigma; auto at the sigma covering the
                              upscale's round-trip error on the first latent, measured through the node's own upscale;
                              sigma and auto on a FINE_STEPS schedule without its full-noise sigmas, so the shift
                              wrappers' refine rule holds, cut by StartAt, the innermost OUTER_SAMPLE wrapper; flow
                              models only; strength / auto_min / auto_max not yet calibrated), the decodes wanted
pipelines/save_image.py       name grammar, PROMPT walking, job JSON, save loop; Save Image With Caption's folder,
                              caption extension check, save loop
pipelines/depth_anything.py   Depth Anything: output size (short side, or cover + centre crop), per-frame
                              normalisation, one depth-family predict per frame
pipelines/pose.py             Pose Detection and Pose Config's PoseConfig (ported from ComfyUI-BCVideoNodes, its ViTPose-H
                              path): detect (YOLOv10x boxes or the supplied ones, box_window, edge_snap, the ViTPose crops
                              and keypoints), draw (the draw rules, the pose images at the frame size or width x height),
                              key_frame_body_points; half frames read one at a time through libs/image.float_frame
pipelines/kandinsky_imagesr.py   Kandinsky Image Upscale: the official ImageSR 2.0 flow per image (pad, tiles, bicubic, core's
                              VAE encode, one transformer call per tile, decode, Hann blend), the tiles of an image step by
                              step (all encodes, all transformer calls, all decodes); attention: core's, or the pack's Sage
                              override as Patch Sage Attention applies it
pipelines/krea2_stages.py     the Krea stage samplers and the resolution selector's sizes (derived from
                              Auryg/Krea-2-Two-Stage-Sampler, MIT, THIRD_PARTY_NOTICES): each stage's schedule planned at
                              its own run's Krea 2 Shift mu, the handoffs on those sigmas, each run handed the grid its
                              wrapper shifts back (models/krea2/shift unshift); carry_leftover / fresh_high_res; core's or
                              SesquiLSR's latent resize; the images (stage 1's denoised estimate at its handoff: carry_leftover's
                              x0 from one euler run to 0, stage_x0; the final latent), decoded only when wanted
pipelines/krea2_edit.py       Text Encode Krea 2 Ostris Edit (derived from ostris/ComfyUI-Krea2-Ostris-Edit, MIT,
                              THIRD_PARTY_NOTICES): the ai-toolkit sizes, the images frame by frame, "Picture N" in Krea
                              2's template, the reference latents with core's index_timestep_zero method; a batch
                              encoded frame by frame (frame i: image i of every input), joined into a batch; keep_size, a
                              reference latent at its own size (the pose map at the latent's size: Krea 2 Control, Krea
                              2 Sampler)
pipelines/krea2_identity_edit.py   Krea 2 Edit (derived from lbouaraba/comfyui-krea2edit v2.0.0, Apache-2.0,
                              THIRD_PARTY_NOTICES): the model patch's references (latents, or images fitted in pixels and
                              VAE-encoded once per latent size, before sampling with target_latent; their sizes without
                              encoding), the grounded prompt (the images in Qwen3-VL's user turn, a custom system prompt
                              through core's system_prompt); an input either node would not use is an error
pipelines/krea2_control.py    Krea 2 Control Image Encode: each image on its own (Krea 2's VAE reads a batch as one video),
                              resized to the latent's pixel size (libs/resize), grey / RGB, min-max, invert, VAE encode;
                              apply_depth (the depth LoRA and the depth map's control latent on a clone: Krea 2 Control,
                              Krea 2 Sampler)
pipelines/lora.py             a LoRA file through core's conversion and libs/lora_keys' renames, then add_lora (the model
                              half of core's load_lora_for_models, merged through libs/lora_merge: Lora Loader (Key Fix),
                              each Power Lora Loader row) or add_bypass_lora (libs/bypass_lora: Quantized Lora Loader,
                              each Quantized Power Lora Loader row, a Scheduled Lora Loader / Stack LoRA with its
                              schedule, uncond factor and block weights; a DoRA file an error), in place on the one clone
                              the node makes for all its rows; a LoRA the model takes no key of an error; add_lora's two
                              steps, lora_patches (the file read once) and put_patches, for one file on two clones of
                              one model (Krea 2 Sampler)
pipelines/lm.py               the LM flow: one LM node run (family, catalog, model file found or downloaded, LoRA,
                              sampling, images, backend; keep_model_loaded off unloads in a finally); LMSpec (the
                              BC_LM value: family, model, precision, lora, lora_strength, keep_model_loaded; no
                              weights), lm_spec (LM Loader's checks), prepare (once per wrapper call: catalog, file, LoRA, sampling -> Prepared) and
                              generate (once per model call: prompt, images, load,
                              generate, split), each step one function run, prepare and generate order;
                              unload_backends (a node running the model several times unloads once after them:
                              PreFlight Observe); the catalog, LoRA list and catalog route data the LM
                              nodes show
pipelines/claude/             messages (the Claude node's one Messages API request through Anthropic's SDK, the key
                              from the token store: images downscaled to the API's own size with the official sizing
                              code, no tools, no sampling fields, adaptive thinking, the server-side fallback,
                              streamed with ComfyUI's interrupt checked; the models, client and error messages every
                              request shares), chat (Claude Chat's sessions in user/BCNodes/claude_chat/, append-only
                              history with the assistant blocks kept as returned, prompt caching, one turn's events)
pipelines/caption_audit/      audit.py (args, dataset roots, run, reports), card.py (the card)
pipelines/preflight/          prompts (the observation prompt and schema), observe (frames sampled, generate -> parse
                              -> one retry -> validate -> meta, fail closed; greedy decoding, the model from the
                              node's required lm input, as a wrapper's), rules (the rules engine), feedback (the
                              append-only store), report, outcome (the record list), calibrate (the tables); the node
                              hands in the generate callable and the store path
pipelines/seedvr2/            resize, encode, decode, postprocess, compact flows; framing (Resize's downscale factor
                              from the SAM 3 face size); chunk_size (SeedVR2 Chunk Size: frames per chunk for the
                              card); progress; shared constants
pipelines/process_monitor/    monitor (sampler thread, runs, per-node records, snapshot), hook (the executor hook),
                              blackbox (run logs, reports), emulate + profiles (estimate, per-node-type costs), settings,
                              clear (the full clear: its steps, each measured against the startup baseline;
                              release_pack_models: the pack's model slots and every registered LM backend),
                              drop_stale (drop stale outputs: a hook on ComfyUI's output cache, applied monitor
                              on or off)
models/common/                registry.py (families matting, depth, lm_family, lm_backend, vae, latent_upscale and dype; a depth
                              entry is a loader returning `predict`, a vae entry load(path) -> (core VAE, note), a
                              latent_upscale entry upscale(samples, path) -> samples, a dype entry a model's DyPE adapter),
                              download.py (fetch_with_progress; model_file: a file in a ComfyUI model folder, downloaded
                              there when missing), dype.py (DyPE on a model for DyPE Patcher and Dual Sampler: the
                              adapter, the values (each adapter's own; DyPE Config's for its model only), a
                              CALC_COND_BATCH wrapper setting a step embedder for one sampling step on the diffusion
                              model and on a ControlNet model with its own, and putting each back; each call
                              sized from its own input (an APPLY_MODEL wrapper: the model's latent; a control model's
                              forward hook: its x), so an area crop runs at its size; no object patch, the shift never
                              touched)
models/common/lm/             the LM runtime the LM families share: catalog (the built-in models.yaml merged with the
                              user's), family and backend contracts, core_backend (the "core" LM backend: core's
                              text-encoder loader, LoRA loader and generate; the prompt tokenized here, with the
                              official pre-tokenizer; the cuDNN attention fallback)
models/qwen_lm/               the Qwen LM family, registered as qwen_lm under LM_FAMILY: models.yaml (the built-in
                              catalog), chat (the official chat templates, the output split), images (the official
                              image sizing)
models/birefnet/              checkpoints (registered under MATTING), weights, loader, inference, arch/ (vendored, MIT)
models/depth_anything_v2/     Depth Anything V2 Small: weights, loader, inference, arch/ (vendored, Apache-2.0); registered
                              as v2-small in the depth family
models/depth_anything_3/      Depth Anything 3 over core (comfy.ldm.depth_anything_3, nothing vendored): weights
                              (beycanai/Depth-Anything, unchanged copies of Comfy-Org/Depth-Anything-3, into
                              models/geometry_estimation), loader, inference; registered as v3-small, v3-base,
                              v3-mono-large, v3-metric-large in the depth family
models/pose/                  YOLOv10x and ViTPose-H as native torch modules (ported from ComfyUI-BCVideoNodes; no registry):
                              blocks, yolo_net, vitpose_net (the architectures from the config in the file's metadata),
                              checkpoint (build, the file's checks), native (a module in a CoreModelPatcher, load_models),
                              yolo, vitpose (the wrappers: pre/post-processing), crop (the pose crop), weights (the files
                              at BCVideoNodes' paths: models/detection, beycanai/utility-models), loader (one slot per
                              file, in release_pack_models)
models/kandinsky_imagesr/     Kandinsky ImageSR 2.0 (MIT; no registry): net (the baked transformer on core's Kandinsky 5 layers
                              and the operations core picks, so int8 layers load as core QuantizedTensors), config (the
                              official config, the creativity -> timestep tables), tiling (the official tiling; the blend
                              weights as two axis sums; a side without overlap weighted flat), weights (the default
                              files and their download), loader (one transformer and one core VAE slot, in release_pack_models)
models/seedvr2/               VAE adapter (working_set: core's figures; tile_for: the auto tile, rows and columns apart;
                              cache_placement: where the causal caches stay), tiling (the tile plan per
                              axis), frame-shape rules; dit (the sampler's
                              VRAM law and safety margin, from measurements) (no registry)
models/sam3/                  checkpoint, loader, detect (over ComfyUI core SAM 3)
models/wan_vae/               "Wan 2.1" in the vae family (VAE Loader): core's VAE; a decoder packing an r-times image
                              into its channels (upscale 2x) switched to a subclass whose decodes unpack it (no cache:
                              core owns the VAE)
models/z_image/               "Z-Image" in the dype family (core's ZImage config only): adapter (values, the embedder of one
                              step), dype/ (the Z-Image rotary embedder, derived from ComfyUI-DyPE, Apache-2.0, LICENSE +
                              NOTICE)
models/krea2/                 Krea 2 over core's port (no registry): shift (the official mu: turbo 1.15, raw on the line
                              (256 tokens, 0.5) -> (6400, 1.15); run_mu, auto by the run's cfg; flux_sampling, core's
                              ModelSamplingFlux + CONST; Shift, Krea 2 Shift's OUTER_SAMPLE wrapper: mu 0 outside a run;
                              on_model and unshift for a sampler that plans its runs' sigmas; put_on, Krea 2 Shift on a
                              clone: Krea 2 Shift, Krea 2 Sampler); edit (Krea 2 Ostris Edit
                              Model Patch's kv_cache, derived from ostris/ComfyUI-Krea2-Ostris-Edit, MIT: the reference
                              keys and values from one pass at timestep 0 through core's blocks, appended in each block
                              by an attn1 patch that applies RoPE itself; RefKV, a DIFFUSION_MODEL wrapper, cached by
                              content and batch, its first `keep` references left to core's own pass (a negative `keep`:
                              all but the last -keep; Krea 2 Sampler's style image beside the pose map), on in a step
                              window's steps only when given one; Reset, an OUTER_SAMPLE wrapper emptying the cache around a run; put_on,
                              the patch's work on a clone: Krea 2 Ostris Edit Model Patch, the pose of Krea 2 Control and
                              Krea 2 Sampler); control
                              (control LoRAs with an expanded input projection, written from Patil/Krea-2-depth-controlnet's
                              model card and checkpoint: read against the live weights, the block LoRA as core LoRA
                              patches, first's trained image half and bias as "set" patches; Project, a DIFFUSION_MODEL
                              wrapper adding the control half . control tokens through a post_input patch on the call's
                              own options; attach and set_control, the loader's and the apply's work on a clone the node
                              made; in a step window (Krea 2 Sampler's control_end) the block LoRA and first's
                              differences from the model's own as one scheduled libs/bypass_lora row, Project on in the
                              window only); weights (the depth, pose and style LoRA files of Krea 2 Control and Krea 2 Sampler:
                              one per kind at the pack's name in loras/krea_2, downloaded from beycanai/image-models when
                              missing, each checked for its kind from its header, the asking node named); identity_edit (Krea 2 Edit Model Patch's Edit, a DIFFUSION_MODEL wrapper
                              derived from lbouaraba/comfyui-krea2edit, Apache-2.0: the references handed to core's
                              forward by its "index" method, after the target; their RoPE positions (stride 1 at the
                              centre for fit references; aligned / beside / bag of features) by a post_input patch, the
                              boost by an attn1 bias, both on the call's own options; the original's pixel and latent fit;
                              Prepare, a PREPARE_SAMPLING wrapper: the references in core's memory estimate (the model's
                              memory_required wrapped for that call), the warning for a side core pads)
models/qwen_image/            "Qwen-Image" in the dype family (core's QwenImage config only; 2.1 is not): adapter (values,
                              the InstantX ControlNet's own embedder, the embedder of one call), dype/ (the Qwen-Image
                              rotary embedder: each axis's scale from the latent, derived from ComfyUI-DyPE, Apache-2.0,
                              LICENSE + NOTICE)
models/sesqui_lsr/            SesquiLSR's Wan 2.1 latent upscaler, an optional custom node (its sesqui_lsr package and
                              weights; nothing vendored or downloaded; no registry): loader (single slot, in
                              release_pack_models), inference (any target size, frame by frame)
models/wan_latent_upscale/    "Wan 2.1 2x" in the latent_upscale family (Latent Upscale): arch/ (vendored, MIT), loader (the
                              file the node picks from core's latent_upscale_models folder, single slot keyed by path, in
                              release_pack_models; nothing downloaded), inference
libs/image.py                 is_half, float_frame, output_dtype (half-precision inputs), tensor_to_u8, tensor_to_pil_u8,
                              pil_to_tensor_hwc, fit_image, fitted (each frame at given sizes by core's area resize: the
                              Krea 2 edit encodes)
libs/mask.py filters.py       mask ops; the two Gaussians (reflect / replicate), kept apart on purpose
libs/frequency.py             Frequency Merge: one image's Gaussian low-pass + another's high-pass
libs/degrid.py                VAE DeGrid: a notch at the three Nyquist points (columns, rows, checkerboard; demodulated,
                              [1, 2, 1] / 4, Gaussian), each pixel's share of it against the one-pixel-line bound of its
                              local second-difference energy, clamped to the limit (auto: from the grid found); the image
                              extended at its edges (reflected, the edge slope continued)
libs/color.py texture.py image_metrics.py   (color.match_band: a patch's colour matched over a band, the detailer's paste)
libs/blend.py                 Laplacian-pyramid (multiband) blend
libs/geometry.py              integer size arithmetic; short_side_size (a ControlNet preprocessor's output size)
libs/resize.py                Image Resize: size plan, crop / resample / pad per frame; is_placeholder (ComfyUI's
                              all-zero 64x64 "no mask": Image Resize, PostFx Apply)
libs/math_expression.py       whitelisted AST evaluator with injected resolvers
libs/prompt_links.py          widget_value: a widget's value in an executed prompt, a link followed through core's
                              primitive nodes and Seed (Save Image's linked keys and job data, Emulate's linked widgets)
libs/download.py              HTTP download with resume (one writer per file across threads: the downloader's job and
                              every node's own download), host list, token store (the downloader's tokens and the
                              Claude node's Anthropic key, which no download gets)
libs/files.py image_write.py  output counters, walk_once (os.walk with links followed, each folder once), inside and
                              check_in_output (a path inside a folder, ComfyUI's output directory, as the file system
                              resolves it: Save Image, Save Image With Caption, Social Media Export); image formats,
                              metadata, write_image
libs/memory_sources.py        RAM (cgroup v2 / v1, process RSS) and VRAM (CUDA, MPS, NVML) readers; what the RAM is made
                              of (cgroup anon / file, RssAnon / RssFile), glibc's free blocks and malloc_trim
libs/tensor_census.py         tensor bytes, each byte counted once by address range, file-backed memory told apart; the live tensor census
libs/safetensors_info.py      weights from a safetensors header, no load
libs/pose/                    pose helpers ported from ComfyUI-BCVideoNodes: bbox (person boxes), keypoints, data (the
                              POSEDATA contract), draw_rules (what the pose images leave out), wan/ (Wan2.2's pose drawing
                              and heatmap decoding, Apache-2.0, LICENSE there; cv2 imported inside the functions)
libs/lora_keys.py             LoRA keys core's loader leaves out (.diff_m, PEFT keys without the diffusion_model.
                              prefix or with base_model.model. in its place), renamed to the names its key map
                              holds (a renamed .diff_m patches a Wan modulation, which ComfyUI 0.47.0's load still
                              leaves out: libs/lora_merge); strings only; first_names (the "first five, then ..." list
                              of names in messages)
libs/lm_lora.py               LM LoRA files (PEFT, core's names) -> the tensors core applies: the alpha resolved, the
                              base-model and tied-head check; the LoRA folder listing
libs/bypass_lora.py           LoRA adapters beside their weights (bypass mode, for quantized models) over core's bypass
                              hook: a fused weight's slices (Z-Image's q / k / v on attention.qkv), any number of
                              adapters per module, one injection per model that chains loaders (ejected in reverse),
                              each hook's device copy of its adapter dropped on eject; a Linear / conv layer's .diff /
                              bias difference beside it; rows: constant (core's hook, any other patch merged through
                              libs/lora_merge) or scheduled (additive adapters scaled by the call's strength, any other
                              patch an error), the strengths published per model call by the injection's APPLY_MODEL
                              wrapper (sigma, the run's sample_sigmas, cond_or_uncond), the run's strengths printed at
                              its first call
libs/lora_merge.py            the pack's merges (merge: core's add_patches, each key's patches in one Merged adapter)
                              as core's full load merges them in every load mode: under dynamic VRAM / low VRAM a
                              weight's patches summed at core's LoRA compute dtype and rounded once (stochastically,
                              stochastic_round, for a float8 / quantized weight), core's own chain when the weight
                              comes at that dtype (#17690); patches on parameters of modules with child layers (Wan's
                              modulation), which ComfyUI 0.47.0's load leaves out (#18184), not applied by the pack
                              either: added as any patch (a core with PR #18193 applies them once), one console line
                              per merge naming them
libs/lora_schedule.py         Scheduled Lora Loader's three-phase sigma curve (early / mid / late, centred ramps;
                              ported from ComfyUI-ZQX) and its block-weight spec (numbered blocks per model layout,
                              the refiner / other groups)
libs/sage_attention.py        Patch Sage Attention: SageAttention kernels as core's optimized_attention_override (the
                              kernel table from the official code, resolve + one test call, checked once per session
                              with the error the node stops with, core's layouts, the calls that run the original
                              attention, nan_guard (fp32 sums, checked once per model call by an APPLY_MODEL wrapper;
                              a non-finite one runs again checked call by call), the Triton cache folder set for the
                              kernel's own calls only, the per-run counts; attend_with_lse: the kernel with
                              return_lse for another pack's caller that combines key groups by their LSE, found by
                              duck typing, the same checks and counts, a kernel without LSE declined); the node hangs
                              it on a model clone with ON_PRE_RUN / ON_CLEANUP callbacks and, with nan_guard, the
                              APPLY_MODEL wrapper
libs/sage_wheels.py           the prebuilt SageAttention 2.2 wheels (beycanai/sageattention-wheels): the manifest, this
                              environment's key (platform, Python, torch minor, CUDA build), the install advice in
                              Patch Sage Attention's error; stdlib only at module level, loaded by path by install.py
install.py                    run by ComfyUI-Manager with ComfyUI's Python: the matching prebuilt SageAttention wheel,
                              sha256-checked, --no-deps; never compiles, never fails the pack's install
tools/install_sageattention.sh   builds SageAttention 2.2 against ComfyUI's torch where no wheel matches; never run
                              automatically
libs/sampling.py              ksampler: one sampler run as core's common_ksampler (Detailer, Dual Sampler, the Krea stage
                              samplers, Krea 2 Sampler); a schedule of the caller's through core's own sigmas argument;
                              disable_noise;
                              decode (core's VAE Decode of a LATENT) and undecoded (the 0-frame IMAGE of a decode not
                              wanted): Dual Sampler, the Krea stage samplers, Krea 2 Sampler; encode_each (a batch's VAE
                              encode image by image, as Krea 2's video VAE needs): both Krea 2 edit encodes; zero_out
                              (core's ConditioningZeroOut): the Krea stage samplers, Krea 2 Sampler
libs/step_window.py           a part of one sampler run in its steps, resolved at each model call against the run's own
                              schedule (sample_sigmas; a call belongs to the step whose midpoint-split interval holds its
                              sigma): step_of, Window (on / off, a libs/bypass_lora schedule), call_sigmas, CondSwitch (a
                              CALC_COND_BATCH wrapper keeping the conds tagged for the call's step); Krea 2 Sampler's
                              control and style windows
libs/start_sigma.py           where a refine pass starts: cut_schedule (a schedule cut at a start sigma on its own curve,
                              even in its step index), remaining_fraction, StartAt (the OUTER_SAMPLE wrapper putting the
                              cut in the run; auto steps; core's penultimate-discarding samplers), radial_profile,
                              roundtrip_error_density (an upscale's loss estimated one scale down), auto_sigma (the start
                              sigma whose flow noise covers it, r / (1 + r)); Dual Sampler
libs/flow_shift.py            the official Qwen-Image flow shift: image_seq_len (the latent's 2x2-patch tokens), mu
                              (diffusers' calculate_shift line), stretch_to_terminal (the schedule's stretch to a
                              terminal sigma); Qwen Image Shift. flow_sampling (the model_sampling ModelSamplingAuraFlow
                              makes), refine_pass, check_model_sampling, run_at_shift (the shift wrappers' refine rule,
                              model_sampling check, run at a shift; multiplier None for ModelSamplingFlux): Qwen Image
                              Shift, Dual Sampling Shift, Krea 2 Shift
libs/dype/                    DyPE's 1-D rotary frequency tables (vision_yarn, yarn, ntk; the decaying attention scale),
                              float64 as core's rope, and embed.py (core's EmbedND layout with the ntk / pi / base tables,
                              which each model's embedder subclasses); derived from ComfyUI-DyPE, Apache-2.0, LICENSE +
                              NOTICE
libs/detail_boost.py          Detail Boost: the sigma a model call is told (each mode's lowered sigma, where the call
                              sits in the run's schedule, the step range, the weight blend), flow_input_scale (a flow
                              model's latent scaled to the told sigma's image strength); the node hangs it on a
                              model clone as a PREDICT_NOISE wrapper
web/js/preflight.js           PreFlight Outcome's record list: GET /bcnodes/preflight/records on creation / load, the
                              bcnodes.preflight.records event after Report logs; a saved value never rewritten
web/js/krea2_sampler.js       Krea 2 Sampler's preset: a user change fills steps and cfg (turbo 8 / 1.0, raw 52 / 4.5),
                              never on load
web/js/edited_fields.js       a config node's hidden `edited` widget, fields marked on a user change and greyed until then,
                              the un-edited fields shown a set of automatic values (LM Config in lm.js, DyPE Config in
                              dype.js: the selected model's)
web/js/grow_inputs.js         growing input slots (<prefix>1, <prefix>2, ...: one empty after the last linked one):
                              Join Image Lists, Claude
web/js/claude.js              Claude's image slots and its API key setting (a field of its own, posted to the
                              downloader's token route; never in the settings file, never shown back)
web/js/claude_chat.js         Claude Chat, the Claude sidebar tab: sessions, settings, streamed turns (NDJSON from
                              /bcnodes/claude/chats/{id}/send, routes in nodes/claude.py), the frontend's Markdown
```

## Process Monitor

Not a node. Its placement follows the layers:
- `nodes/process_monitor.py` is the ComfyUI surface, like the downloader's routes: the
  `/bcnodes/monitor/*` routes, the `bcnodes.monitor` live event, and the adapters that hand the
  pipeline ComfyUI's prompt queue and prompt worker (`ServerProbe`: what runs, ComfyUI's own free
  asked for and waited for), folders and node classes (`ComfyEnv`; the node classes through
  `execution.nodes`, since an absolute `import nodes` is banned here). It registers only when
  `PromptServer.instance` exists; `server`, `aiohttp`, `folder_paths`, PIL and PyAV are imported
  inside functions. At the server's startup (aiohttp `on_startup`, every custom node loaded) it reads
  the full clear's baseline, monitor on or off.
- `pipelines/process_monitor/` holds the flows: the sampler thread and runs (`monitor.py`), the
  hook (`hook.py`), the run logs and reports (`blackbox.py`), the estimate (`emulate.py`) and its
  per-node-type cost profiles (`profiles.py`), the full clear (`clear.py`). Nothing there imports
  ComfyUI at module level.
- `libs/` holds what any flow could use: the RAM / VRAM readers, the tensor census and the
  safetensors header reader.

Rules that keep it cheap and safe:
- Off means no thread, no hook and no file write. Run boundaries come from the prompt queue
  (every ComfyUI version); the per-node layers need the hook on `execution.execute`, detected by
  feature (ComfyUI 0.17.0+). The wrapper always awaits the original and returns its result
  untouched; an error in the monitor turns the measurement off with a message.
- Counters only, never tensor copies: cgroup files, allocator statistics, shape x dtype. The scans
  over all objects are the threshold snapshot's census, once per run, and the full clear's report,
  once per click. That pass is one C-level call with the collector paused
  (`libs/tensor_census.census`) and must stay one: a Python loop over `gc.get_objects()` breaks other
  threads' tuple builds. The census keeps weak references, each tensor held only while its row is made.
- Only ComfyUI's execution thread frees what it owns. Whatever another thread holds of it (a frame, a
  tensor, a model patcher) becomes the last reference when the execution thread drops its own, and is
  then freed on the holding thread, a CUDA tensor during the execution thread's CUDA graph capture too:
  an abort (owner, 2026-10-11, RTX 3090: the sampler's loop over `f_back` held a frame of the LM's
  decode when its call returned). So a stack is read only by `thread_stack` / `thread_stacks`
  (`monitor.py`): its frames are taken and dropped inside one C-level call that runs no bytecode, so no
  other thread runs meanwhile, and only strings and ints leave it (the dict `sys._current_frames()`
  returns stays inside it: bound to a name it is a cycle with the caller's frame, the 2026-10-03
  SeedVR2 encode OOM). The threshold's census and `loaded_models()` run on the execution thread between
  nodes (through the hook) or with the prompt queue held and empty (the full clear); at the threshold
  the sampler writes only the stack record. No `gc.collect()` on the sampler.
- The sampler thread never breaks a CUDA graph capture: torch captures in CUDA's global mode, where an
  allocator counter under cudaMallocAsync (cudaMemPoolGetAttribute) or cudaMemGetInfo from any other
  thread invalidates the capture and the process aborts. The sampler switches itself to the relaxed
  capture mode before its first read (`CudaMemory.enter_thread`, the mode torch's own allocator takes
  during a capture) and makes no other CUDA call; never call it from ComfyUI's prompt worker. Every
  other CUDA read runs on the execution thread between nodes or with the queue held and empty (the
  full clear and its baseline); a run ended by turning the monitor off is ended on the sampler.
- The full clear frees each part with the call that owns it, each step measured on its own:
  ComfyUI's own free (the `/free` flags, run by its prompt worker and waited for), the packs' own
  model caches (every hook in `bc_full_clear_hooks`, this pack's `release_pack_models` among them),
  `gc.collect`, ComfyUI's cast buffers and torch's allocator caches, glibc's `malloc_trim`. It runs
  only with the prompt queue empty. Page cache is reported, never dropped. A hook that raises is
  reported by name and the clear goes on.
- Emulate profiles are derived from the node's code. A part that cannot be derived is
  "not counted" with a note, never guessed. A profile keyed by another pack's class name is data;
  its comments describe what the node does to memory, not the other pack's code.
- Run logs, settings and calibration measurements live in `user/BCNodes/process_monitor/`, never in
  a workflow. A workflow id names a file only when it is a plain token.

## The layer rule

Allowed import edges (source -> target):
- root `__init__.py` -> `nodes.*` only.
- `nodes.X` -> `nodes.common`, `pipelines.*`, `models.*`, `libs.*`. `nodes.common` imports nothing from the pack.
- `pipelines.U` -> the same `U` (module or package), `models.*`, `libs.*`. Never another pipeline.
- `models.P` -> the same `P`, `models.common`, `libs.*`. `models.common` -> `models.common`, `libs.*`. `models/__init__.py` imports each model package (the registration hub).
- `libs.X` -> `libs.*` only.

Every import inside the pack is relative (`from ..libs.image import fit_image`). An absolute import
of `nodes`, `pipelines`, `models`, `libs`, `birefnet` or `tests` is an error: under ComfyUI those
names reach ComfyUI's own modules or nothing. Two permanent exceptions: `nodes/image_comparer.py` lazily
imports `PreviewImage` from ComfyUI's `nodes` module, and `nodes/downloader.py` imports
`server`/`aiohttp` at module level inside a guarded `try`. `tests/test_layers.py` enforces all of
this statically; its `TRANSITIONAL` list stays empty (fix a violation, never allowlist it).

## Import-time rule

At module level only the standard library, `torch`, `numpy` and relative pack modules. Everything
else (`scipy`, `PIL`, `cv2`, `safetensors`, `torchvision`, `folder_paths`, `comfy.*`,
`comfy_extras.*`, `av`, `postfx`, `caption_audit`, `yaml`, `anthropic`) is imported inside the function that
uses it. The only exception is the downloader's guarded `server`/`aiohttp`.

A node module imports only `nodes.common` at module level: its pipeline, model and lib modules are
imported inside the methods that use them, and a widget list or default inside `INPUT_TYPES`
(model names, checkpoint choices, colour methods). The package import then reads and compiles
little more than `nodes/`; on a cold start every module read is compiled first. The one exception
is the Process Monitor (`nodes/process_monitor.py`), which registers its routes and the full-clear
hook at import and starts there when it is on: its own modules are listed in `EAGER` in
`tests/test_import_time.py`, and nothing else may be added there.

Gates: `tests/test_import_time.py` (package import under 0.1 s with torch and numpy preloaded; no
module of its HEAVY list loaded; every layer module cold-imported with `PYTHONSAFEPATH=1`; every
node module loading no pack module outside `nodes/` beyond its `EAGER` entry) and the static check
in `tests/test_layers.py`.

A lazy import that looks unused can be an order lock: `from PIL import Image` in
`nodes/save_image.py` `save_images` makes a missing Pillow fail before any other work. Keep it
where it is.

## How to add a node

- Key `BC_<Name>`, a display name, and a `CATEGORY` under `BCNodes/`. The groups today:
  `analysis`, `detailer`, `image`, `krea2`, `latent`, `lm`, `loaders`, `logic`, `mask`, `model`, `postfx`, `preflight`, `sampling`, `seedvr2` (with
  its subcategory `seedvr2/compact`), `text`, `workflow`. A new group is added when a new kind of node needs one.
- A literal `INPUT_TYPES` in the node class. The node file holds the surface only; the work goes
  to a pipeline (or straight to libs/models when there is no flow).
- Import the module in the root `__init__.py` and add it to the registration loop (order = menu
  order). Add it to `NODE_MODULES` and its keys to `expected` in `tests/test_import_time.py`, and
  to the eager tuple of `tests/_harness.py` `load_package`.
- Add unit tests for its behaviour under `tests/layers/<layer>/`.
- Document it in its category's page, `docs/<category>.md`, under a heading `` `BC_<Name>` — Display Name ``:
  what it does, its inputs and widgets with their defaults, its outputs. A new group gets its own page and one
  line in README's Documentation list. README lists no nodes.
- Frontend code goes under `web/js/`, loaded by path.
- A whole-batch IMAGE or MASK output the node makes, among two or more outputs (or on an output
  node), is a heavy output: list it in `HEAVY_OUTPUTS` (names from `RETURN_NAMES`), add
  `"hidden": dict(LINK_INPUTS)` to `INPUT_TYPES` (`prompt_graph`, `unique_id`; not `prompt`, which a
  widget may be called), read `wanted = heavy_wanted(type(self), prompt_graph, unique_id)` and return
  through `drop_unwanted(type(self), outputs, wanted)`. When the output is a step of its own that no
  other output reads, pass `wants(wanted, name)` down so the step does not run; when the other
  outputs need it, it is only dropped at return. A pass-through (the input tensor itself) or a
  one-image output is not heavy, and neither is the output of a single-output node that is not an
  output node: it runs only when that output is linked. Test it in
  `tests/layers/nodes/test_node_unused_outputs.py` (its `HEAVY` table, the dropped output empty with
  the full one's dtype and trailing shape, the linked ones equal, the skipped step not run); the
  mechanism through ComfyUI's executor is in `tests/test_runtime.py` (`unused_outputs`).
- A CONDITIONING output that needs an encode of its own is heavy too (Krea 2 Sampler's `positive`
  and `negative`): `drop_unwanted` leaves a non-tensor as it is, so the node returns `[]` for it
  when it is not wanted and skips the encode.

## How to add a model

- Which models download themselves: a model that only the pack's nodes load or apply (their own
  loader, no core loader node in between, and the files it needs; a LoRA a node applies itself) is
  downloaded automatically when its file is missing, from the owner's `beycanai/*` Hugging Face
  repositories, into its ComfyUI model folder, and the node's model widget lists its default file
  before the first download. A model published upstream is copied into a beycanai repository and
  the code's download URL points there, never upstream. A model the user loads with core's loader nodes (diffusion models, VAEs, text
  encoders, CLIP vision, LoRAs through Load LoRA) is never downloaded: the docs name where to get it.
- A family exists only when there is a real choice between models. Its key lives in
  `models/common/registry.py`.
- A `models/<name>/` package: architecture, weights (a file in a ComfyUI model folder through
  `models.common.download.model_file`, any other download through `fetch_with_progress`), a single-slot cache as in
  `models/birefnet/loader.py`: the module in a ModelPatcher (core's `CoreModelPatcher`, the compute device and
  `unet_offload_device`) that `load_models_gpu` loads before every use, so ComfyUI's free and its memory pressure can
  offload it (never a module moved to the GPU by hand), with its `unload()` (drops the slot, returns {name: bytes of its
  weights} through `libs/tensor_census.module_bytes`, {} when empty), which the full clear calls (add
  it to `release_pack_models` in `pipelines/process_monitor/clear.py`), model-specific
  pre/post-processing.
- Register each member with `register(FAMILY, name, entry)` in the package, and add one import
  line to `models/__init__.py` so the registry is filled before any lookup. A node combo is
  `registry.names(FAMILY)`, a lookup `registry.get(FAMILY, name)`.
- Matting has one implementation: `pipelines/matting.py` calls `models/birefnet/inference.matte`
  directly, and `models/birefnet/loader.load` evicts the cached model before an unknown name
  raises `KeyError`. A second matting implementation needs the owner's decision on dispatch.
- Vendored code keeps its LICENSE in its own subdirectory (as `models/birefnet/arch/`).
- An LM family is a `models/<name>/` package with its own `models.yaml` (its built-in catalog),
  registered as an `LMFamily` under `LM_FAMILY` (as `models/qwen_lm/`), served by one LM node (its
  entry in `nodes/lm.py` `FAMILY_NODES`) and offered by LM Loader. A wrapper node (PreFlight
  Observe) lists no model and names no family: it takes a required `BC_LM` input
  (`pipelines/lm.LMSpec`, from LM Loader) and reaches the family only through `pipelines/lm` (`prepare`,
  `generate`, `unload_backends`). A backend registers under `LM_BACKEND` (as `models/common/lm/` registers
  `core`); `release_pack_models` unloads every registered backend.

## Coding style

- A MODEL the pack samples with is one clone below a model ComfyUI keeps alive (the node's
  input, a cached output): clone once and patch that clone in place, never a clone of a clone
  the pack made itself. ComfyUI's record of a loaded model (`model_management.LoadedModel`)
  follows a dead patcher to its parent only while the parent lives; an interrupt frees the
  patcher through the garbage collector, a temporary parent dies in the same collection, and
  every later model load then warns "memory leak with model ..." and runs a full collection
  (~0.35 s each on a 5090; found in ComfyUI-BCVideoNodes' long-video samplers). Test it with
  core's own ModelPatcher and LoadedModel.
- Before writing new code, search the pack for code that already does the same work (grep for
  the operation, not only the name). If it exists, call it. If the same code would end up in
  two places, move it into one function and call that from both. Never write a second copy.
- Small functions with one job; explicit data contracts (a dataclass inside, a TypedDict for a
  dict that goes over the wire or into tests).
- A new function exists only when identical code already lives in 2+ places (reduce it to one)
  or future nodes of this pack are likely (~70-80%) to reuse it. Otherwise the code stays inline.
  SeedVR2-only code stays in the SeedVR2 packages.
- "Identical code" means code with work of its own, written the same at sites that are not
  alternative arms of one branch. Bare calls of an existing function, equal literal values, and
  conditions whose action is the caller's `return`/`continue` do not count.
- Two near-copies are merged only after they are proven identical; a difference is a question
  for the owner. One-caller helpers live next to their caller. Converters (float <-> uint8,
  PIL <-> tensor) that differ in any detail are never unified without the owner's word.

## Optimization principles

- Speed and RAM are equal priorities. No RAM saving that makes generation slower.
- A port of a third-party node does the same job in our style: preallocated outputs, no
  list -> stack/cat, no clones of read-only inputs, no leaks. Read the original first and never
  reproduce its bugs. Take the logic only: no import of, dependency on or reference to the
  original.
- Three sources, never mixed up in code, docs, reports or commit messages:
  - **Core**: ComfyUI itself (`comfy/`, `comfy_extras/` and its built-in nodes). It is a port of each
    model, with its own bugs; it is never the reference for how a model behaves.
  - **Official**: the code and configs of the team that made the model (e.g. `Wan-Video/Wan2.2`,
    `vita-epfl/Stable-Video-Infinity`). The reference: defaults reproduce it, and where core departs
    from it, core is the bug.
  - **Community**: third-party custom nodes and workflows (e.g. Kijai, rzgar). Read for logic only.
- Precision is decided per tensor, by measurement, never globally.
- A half-precision input (float16 or bfloat16) is read a frame (or a few frames) at a time through
  `libs/image.float_frame`; the work runs in float32 and the IMAGE / MASK output keeps the input's
  dtype (`libs/image.output_dtype`), written frame by frame into a preallocated output. No float16
  arithmetic on the CPU (comparisons and copies are not arithmetic), and the input is never widened as
  a whole (that holds both copies). The read is decided per frame: a float16 frame whose values all lie
  within 1/16 of an 8-bit level (|255x - round(255x)| <= 1/16) is 8-bit data and is read as round(255x)
  / 255, exactly its float32 source (float16 keeps every level within 0.0623 of it); any other float16
  frame, and every bfloat16 frame (its 0.498 error on a level leaves nothing to test), is read as its
  exact values (`.float()`). BCVideoNodes requantizes every half clip because its half clips are always
  8-bit frames (its Load Video); BCNodes' half inputs are not (SeedVR2 PostProcess gives continuous
  float16 that feeds PostFx, Skin Texture, Save Image and Frequency Merge), hence the per-frame test. A
  continuous frame taken for 8-bit data has every value within 1/16 of a level by the test itself, so
  rounding moves each value by at most 1/16 of a level; a frame of real continuous values practically
  never passes (each value has a 1 in 8 chance). Every float -> uint8 conversion goes through the same
  read (`tensor_to_u8`), then the float32 conversion unchanged, so an 8-bit clip given as float16 gives
  exactly its float32 source's uint8 (float16(1/255) x 255 is 0.99998, which a plain cast truncates to
  0); bfloat16 adds BF16_U8_MARGIN (1/2) before truncating for the same reason. Float32 converts as it
  always did. SeedVR2 Resize keeps its own requantize: its input is the source video.
- Unused heavy outputs are not kept. ComfyUI's cache key holds a node's inputs and ancestors only,
  so an on_prompt handler (`LinkStamp` in `nodes/common.py`, registered by the root `__init__`)
  writes the linked heavy outputs of each heavy node into its inputs as `bc_linked_heavy`; the node
  returns an unlinked one as a 0-frame tensor (or never computes it). No stamp (no server, a direct
  executor call): every output full. A link the stamp missed: full, with a warning. At server
  startup (aiohttp `on_startup`, after every custom node has loaded) `stamps_last` moves every
  `bc_link_stamp` handler to the end of the list; a handler added later still turns the saving off
  for that prompt, with a console line (no toast).
- A node never resizes itself to its content; previews and widgets scale to the node.
- Values that can differ between uses are widgets, not constants.

## Tests and gates

A change runs the tests it can affect, not the whole suite: the test files of the modules it
touches and of the modules that import them (grep for the import), plus a gate below only when
the change reaches what that gate checks (imports: test_import_time; node surface: test_nodes;
the executor path: test_runtime; web/js: the node tests in tests/web). The whole suite runs only for a change to shared code
(`libs/`, `models/common/`, `nodes/common.py`) or one that spans many modules. A docs-only
change runs nothing.

Every test is light and runs on the CPU: tiny configs, synthetic inputs, no real model file, no GPU,
no download. The same suite runs on the owner's machine and in CI (`.github/workflows/tests.yml`, a
runner without a GPU), so a test that needs a GPU, a real checkpoint or a download does not belong
in it. Real-model and GPU checks run on a pod during development, outside the suite.

test_runtime runs in sections (`SECTIONS` at the end of the file, each a function): a change runs the
sections that run the code it touches (grep the section functions for its node keys and modules), by
name; all of them (no name) for a change to shared code or to the file's setup and helpers.

`postfx`, `caption-audit` and `anthropic` must be importable: `pip install -r requirements.txt`, or
`PYTHONPATH=/path/to/postfx:/path/to/caption-audit` for local checkouts of the first two (without
`anthropic`, `tests/test_runtime.py` fails at its Claude sections and pytest skips the Claude tests).
From the repo root:

```
python tests/test_import_time.py                      # import budget, no heavy module, every module cold
python tests/test_nodes.py                            # node smoke and spot checks (None / empty inputs)
COMFYUI_DIR=../ComfyUI python tests/test_runtime.py [section ...]   # through ComfyUI's validate_prompt + PromptExecutor; a SKIP is red
python -m pytest tests -q                             # layer rule, unit tests
node --test "tests/web/*.test.mjs"                    # web/js modules under stand-ins for ComfyUI's app (Node 22+)
```

- A case lives in `tests/layers/<layer>/` of the code it calls directly; a case entered through a
  node method lives in `tests/layers/nodes/`. Basenames carry the layer prefix (`test_node_`,
  `test_pipe_`, `test_model_`, `test_lib_`). Never a `tests/nodes/` or `tests/models/`: pytest
  would make it an importable top-level `nodes` / `models`.
- `tests/test_runtime.py` holds two LM sections: `lm_core` (core's own Qwen code, no weights: the
  prompt's tokens against core's tokenizers and the official ids, every LoRA key form in the key maps
  of core models built on the meta device, the base-model and tied-head checks) and `lm_nodes` (the
  catalog route, the Qwen-LM folder, LM Config -> Qwen LM through `validate_prompt` +
  `PromptExecutor` with a stand-in backend).
- `tests/_krea2edit_original.py` is lbouaraba/comfyui-krea2edit v2.0.0's code (Apache-2.0), with lint fixes that
  change no behaviour: the oracle the Krea 2 Edit tests compare the port against (the `krea2edit_original` fixture in
  `tests/conftest.py` loads it under stand-ins; `tests/test_runtime.py`'s `krea2_identity_edit` on core). It passes
  the same gate as the pack's code; never imported by the pack.
- `tests/parity_seedvr2_video.py` compares the SeedVR2 nodes with ComfyUI's own and needs a GPU
  for the VAE; it is not part of the suite.
- `tests/compare_sage_attention.py` measures Patch Sage Attention's kernels against torch SDPA on a
  CUDA GPU, LSE calls included (no ComfyUI needed; SKIP without CUDA); it is not part of the suite.

## Compatibility locks

A node's surface is locked once the owner declares it done (a release, or "the node is finished"). Until then
it changes freely: inputs inserted where they belong, moved, renamed, outputs too.

Saved workflows must load and run unchanged. For a node declared done, never change: node keys, display names, categories,
`INPUT_TYPES` names, types, order, defaults and ranges, the existing outputs' `RETURN_TYPES`/`RETURN_NAMES`
(their names, types and order; a new output is appended after the last one, which keeps every saved link's
slot), `OUTPUT_NODE`, `web/js` paths, the `/bcnodes/downloader/*` routes and the `bcnodes.downloader`
event name, the location of `nodes/social_specs.json` and of `luts/`. Also locked: the stamp key
`bc_linked_heavy` (part of every heavy node's cache key) and the `bc_link_stamp` marker on the
stamping handler, which ComfyUI-BCVideoNodes' handler reads to leave ours out of "another pack" and
`stamps_last` reads to move it last (and ours reads on its). Also locked, shared with
ComfyUI-BCVideoNodes: `bc_full_clear_hooks`, a list attribute on `PromptServer.instance`. Whichever
pack registers first creates it (`getattr(server, "bc_full_clear_hooks", None)`, a new list when
None). Each entry is a zero-argument callable that drops that pack's cached models and returns
{model name: bytes it held} (counted from the tensors it dropped; {} when nothing was loaded),
idempotent; the next node call loads the model again. This pack registers `release_pack_models`
(`nodes/process_monitor.py`); the full clear's `pack_models` step calls every entry.

## Decisions

The owner's decisions for this pack as they stand.
- `BC_` keys; Logic Boolean takes a FLOAT; mask nodes return zeros on empty input.
- BiRefNet: vendored architecture; the authors' weights under `models/background_removal/`; an
  unknown name evicts the cached model before the `KeyError`.
- Downloader: tokens are set in the UI only and never echoed; `Authorization` never follows a
  redirect to another host; a stored token is sent over https only; host restriction;
  final-path confinement.
- Image Quality Gate clips to [0, 1] before the uint8 cast. No SeedVR2 registry.
- The SeedVR2 5090 retest is parked.

## Git

Pull requests go to `alpha`; `main` takes `alpha` once its `Tests` check has passed. A release is
cut from `main`.

`.github/workflows/tests.yml` runs the full gate on each pull request to `main` and on demand: ruff,
ty at Python 3.10 and 3.14, the whole pytest suite (a skipped test is red there), test_nodes, every
test_runtime section, test_import_time and the web/js tests. Its job container is the published
ComfyUI Mac image (`beycanai/comfyui:mac-*`, linux/arm64, torch on the CPU) on an ARM runner; the
pack is checked out as `bcnodes` and linked into the image's ComfyUI in place of its baked copy, as
ComfyUI-Docker's `dev/` environment does. A release does not run the gate again: its commit was
tested when it was merged. The image tag names the ComfyUI the pack is tested on, the version
`requires-comfyui` in pyproject.toml names: a tag with another ComfyUI changes both together.
