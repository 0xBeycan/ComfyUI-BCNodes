"""ComfyUI-BCNodes — utility nodes for ComfyUI.

Every node module only touches torch / numpy / stdlib at import time; PIL,
cv2, safetensors, torchvision, the BiRefNet, Depth Anything and pose architectures and the pip
dependencies (postfx, caption-audit, anthropic) are imported inside the functions that
use them. tests/test_import_time.py holds the package to that.

Nodes:

    BC_AutoBypass                frontend-only virtual node, lives in web/js
    BC_LogicBoolean              0-1 float -> BOOLEAN / NUMBER / INT / FLOAT
    BC_IsMaskEmpty               MASK -> BOOLEAN
    BC_MaskFillHoles             fill enclosed holes in a mask
    BC_MaskGrow                  grow / shrink + blur a mask
    BC_DrawMaskOnImage           paint a colour through a mask onto an image
    BC_BlockifyMask              a mask as the blocks of its bounding box that hold it
    BC_RepeatMaskBatch           a mask batch repeated n times
    BC_SAM3Detect                SAM 3: text / box / point prompts -> masks, boxes; the checkpoint loaded inside
    BC_ImageScaleByAspectRatio   scale image / mask to an aspect ratio and side length
    BC_ImageResize               resize image / mask: stretch, keep proportion, pad or crop
    BC_VAEDeGrid                 the faint 2-px grid a VAE leaves in flat areas, removed by a notch at the Nyquist frequency
    BC_JoinImageLists            concatenate image lists, unbounded inputs
    BC_BiRefNetRemoveBackground  BiRefNet matting, plain torch
    BC_DepthAnythingV2           Depth Anything V2 Small or Depth Anything 3 (core) depth map, near = white
    BC_PoseConfig                Pose Detection's tunables (box switches, draw rules), BCVideoNodes' fields and defaults
    BC_PoseDetection             YOLOv10x person box + ViTPose-H wholebody keypoints -> pose images (skeleton on black), pose data
    BC_KandinskyImageUpscale     Kandinsky ImageSR 2.0: x1 / x2 / x4 one-step upscale, tiled, on core's Kandinsky 5 layers
    BC_AutoModelDownloader       fetch a workflow's models into models/
    BC_MathExpression            arithmetic over a, b, c without eval()
    BC_PromptList                one prompt per line, as a list
    BC_AspectPromptList          prompts under [WxH] headers -> prompt / width / height lists
    BC_AnySwitch                 first connected non-None input, any type
    BC_SelectSwitch              input of the selected named option, only that branch runs
    BC_SamplerSelect             sampler and scheduler names from lists, as COMBO outputs (a preset for Select Switch)
    BC_Seed                      seed widget; -1 = new random seed every run
    BC_ShowText                  show incoming text on the node, pass it on
    BC_QwenLM                    Qwen chat model (+ one LoRA, images) -> text, thinking; ComfyUI core runs it
    BC_LMConfig                  sampling settings for an LM node, only the edited fields
    BC_LMLoader                  the chat model a wrapper node runs (BC_LM): family, model, precision, LoRA, keep
    BC_Claude                    Claude through the Messages API, own API key: prompt + images -> text, thinking
    BC_ClaudeConfig              the Claude node's other settings (model ID, stop sequences, fallback, ...)
    BC_ImageComparer             two images, divider comparison on the node
    BC_PowerLoraLoader           MODEL + LoRA rows -> MODEL (no CLIP)
    BC_UnmergedPowerLoraLoader   Power Lora Loader's rows in bypass mode (quantized models: LoRAs beside the weights)
    BC_LoraLoaderKeyFix          MODEL + one LoRA -> MODEL, keys core's loader drops renamed first
    BC_UnmergedLoraLoader        Lora Loader (Key Fix) in bypass mode: LoRA beside the weights, fused-weight slices too
    BC_ScheduledLoraLoader       MODEL + one LoRA whose strength follows the run's sigma (early / mid / late), block weights
    BC_ScheduledLoraStack        up to 4 scheduled LoRAs onto one clone of the model, in slot order
    BC_VAELoader                 VAE file for the model picked; Wan 2.1's packed-decoder (upscale 2x) VAEs decode larger
    BC_LatentUpscale             LATENT -> a model-upscaled LATENT (Wan 2.1 2x: Wan 2.1, Wan 2.2 A14B, Qwen-Image)
    BC_PatchSageAttention        MODEL -> MODEL whose attention runs one SageAttention kernel, per model
    BC_DetailBoost               MODEL -> MODEL told a lower sigma in a step range: more fine detail
    BC_QwenImageShift            MODEL -> MODEL with the official Qwen-Image-2512 shift (per latent size), replaces ModelSamplingAuraFlow
    BC_DualSamplingShift         MODEL -> MODEL with two flow shifts: shift_1 from full noise, shift_2 for refine passes (denoise < 1)
    BC_Krea2Shift                MODEL -> MODEL with Krea 2's official shift (turbo mu 1.15, raw from the latent size), replaces ModelSamplingAuraFlow
    BC_Krea2ProjectorScale       MODEL -> MODEL whose text-fusion projector output is scaled: more prompt adherence
    BC_DyPEPatcher               MODEL -> MODEL with DyPE on its rotary positions (Z-Image, Qwen-Image), image size from the latent, shift kept
    BC_DyPEConfig                DyPE Patcher's / Dual Sampler's automatic DyPE values for one model, only the edited fields
    BC_DualSampler               two-pass hires fix, any model: pass 1, latent / pixel upscale blend, pass 2 with DyPE
    BC_KreaDualResolutionSelector  base and final width / height of one aspect ratio by megapixels (Random modes by seed)
    BC_KreaTwoStageSampler       two models on one schedule, handed off at a sigma (Krea 2 Raw -> Turbo), resize between
    BC_KreaThreeStageSampler     stage 1 -> stage 2 (resized) -> stage 1's model finishes its schedule
    BC_TextEncodeKrea2OstrisEdit prompt + up to 3 images -> Krea 2 edit conditioning (Qwen3-VL pictures, reference latents)
    BC_Krea2OstrisEditModelPatch MODEL -> Krea 2 taking reference latents at timestep 0; kv_cache: one cached reference pass per run
    BC_Krea2EditModelPatch       MODEL + source image(s) -> Krea 2 seeing them as clean reference tokens (Identity Edit LoRAs)
    BC_Krea2EditGroundedEncode   prompt + source image(s) -> Krea 2 conditioning with the images in the Qwen3-VL prompt
    BC_Krea2ControlLoRALoader    MODEL + a Krea 2 control LoRA (block LoRA, expanded input projection) -> MODEL
    BC_Krea2ControlImageEncode   control image (depth map, ...) -> control latent for a latent's size, each image its own
    BC_Krea2ControlApply         MODEL + control latent -> MODEL whose every model call sees the control
    BC_Krea2Control              MODEL + CLIP + VAE + control image -> MODEL + positive: depth, pose or none, the LoRA its own
    BC_Krea2Sampler              MODEL + CLIP + VAE + LATENT -> IMAGE, LATENT, MODEL, positive, negative: the whole Krea 2
                                 generation (shift, depth / pose control, style reference, one encode, sample, decode, DeGrid)
    BC_AnythingEverywhere        feeds unconnected inputs of a type at prompt time
    BC_FastGroupsBypasser        one bypass toggle per group
    BC_CondPipePack              positive / negative / cn_positive / cn_negative -> one BC_COND_PIPE link
    BC_CondPipeUnpack            BC_COND_PIPE -> the four conditionings; an empty slot blocks the node it feeds
    BC_SeedVR2FramingDownscale   SeedVR2 Resize's downscale_factor from the face size (SAM 3)
    BC_SeedVR2Resize             SeedVR2 resize: shortest edge, antialiased bicubic, bf16 path
    BC_SeedVR2VAEEncode          SeedVR2 VAE encode, frames streamed from RAM
    BC_SeedVR2ChunkSize          the frames per chunk the card holds, for the temporal Split
    BC_SeedVR2TemporalSplit      SeedVR2 temporal chunks, the last one aligned to the end of the clip
    BC_SeedVR2TemporalMerge      SeedVR2 temporal chunks back into one latent
    BC_SeedVR2VAEDecode          SeedVR2 VAE decode, frames streamed to RAM
    BC_SeedVR2PostProcess        SeedVR2 post-process, one frame at a time
    BC_SeedVR2PreprocessCompact  SeedVR2 resize + VAE encode, no clip-sized output
    BC_SeedVR2PostProcessCompact SeedVR2 VAE decode + post-process into one buffer
    BC_PostFxApply               apply a postfx film-emulation look (+ condition, strength, mask)
    BC_PostFxTheme               built-in postfx theme -> POSTFX_LOOK
    BC_PostFxCustomLook          build / override a look from common controls
    BC_PostFxLut                 3D .cube LUT as a look, standalone or layered
    BC_PostFxSignatureSheet      labeled contact sheet of every theme in a category
    BC_CameraLook                an image or video as a chosen phone camera would record it (look, noise, held per shot)
    BC_CaptionAudit              caption-audit over a dataset folder, card drawn on the node
    BC_SocialMediaExport         per-platform derivatives of a master image, spec-driven
    BC_ImageQualityGate          blur / sharpness / noise / clipping / entropy -> PASS / SO-SO / FAIL
    BC_SaveImage                 save images, folder / file names from prompt values, gallery-only preview
    BC_SaveImageWithCaption      save images as PNG, a caption file next to each (datasets)
    BC_SkinTexture               micro-texture on skin inside a SAM 3 mask, before upscale and grain
    BC_FrequencyMerge            low frequencies of one image + high frequencies of another
    BC_Detailer                  each mask region cropped, sampled at the model's size, pasted back
    BC_FaceDetailer              SAM 3 faces detailed: the character with the LoRA model, others with model_no_lora; then eyes
    BC_PreFlightObserve          the LM Loader's chat model as an observation sensor: image / frames -> observations JSON
    BC_PreFlightReport           rules engine: observations + caption -> IG / TikTok / X verdict ranges, logged
    BC_PreFlightOutcome          what a platform did to a post, into the feedback store
    BC_PreFlightCalibrate        the feedback store's calibration tables, as text

Frontend-only pieces in web/js: BC_AutoBypass, Join Image Lists' growing
slots, the downloader's node UI and first-open prompt, the Align buttons
in the selection toolbox, Claude's growing image slots and API key setting, and
the Claude sidebar tab (Claude Chat).

Not a node: the Process Monitor (nodes/process_monitor.py, web/js/process_monitor.js),
on by default; its ComfyUI setting turns it off.
"""

from .nodes import (
    any_switch, birefnet, camera, caption_audit, claude, cond_pipe, depth_anything, detail_boost, detailer, downloader, dype, everywhere, frequency_merge,
    image_comparer, image_quality_gate, image_scale, kandinsky, latent_upscale, lists, lm, logic, lora_key_fix, mask, math_expression, postfx,
    power_lora_loader, preflight, prompt_list, qwen_image_shift, sage_attention, save_image, save_image_with_caption, scheduled_lora, seed, seedvr2,
    sampler_select, select_switch, show_text, skin_texture, social_media_export, vae_loader, dual_sampler, dual_sampling_shift, krea2_shift, krea2_projector,
    krea2_stages, krea2_edit, krea2_identity_edit, krea2_control, krea2_sampler, vae_degrid, pose,
)
from .nodes.common import register_link_stamp
from .nodes import process_monitor  # noqa: F401  (no nodes: the monitor's routes and, when on, its sampler)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _module in (logic, mask, image_scale, vae_degrid, lists, birefnet, depth_anything, pose, kandinsky, downloader, math_expression, prompt_list, any_switch, select_switch, sampler_select, seed, show_text,
                lm, claude, image_comparer, power_lora_loader, lora_key_fix, scheduled_lora, vae_loader, latent_upscale, sage_attention, detail_boost, qwen_image_shift,
                krea2_shift, krea2_projector, dual_sampling_shift, dype, dual_sampler, krea2_stages, krea2_edit, krea2_identity_edit, krea2_control, krea2_sampler, everywhere,
                cond_pipe, seedvr2, postfx, camera, caption_audit, social_media_export, image_quality_gate, save_image, save_image_with_caption, skin_texture,
                frequency_merge, detailer, preflight):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

# writes the link state of the heavy outputs into each prompt (nodes/common.py)
register_link_stamp(NODE_CLASS_MAPPINGS)
# GET /bcnodes/lm/catalog, the LM catalog web/js/lm.js reads (inside a running server only)
lm.register_routes()
# /bcnodes/claude/chats*, Claude Chat's sessions and turns (web/js/claude_chat.js; inside a running server only)
claude.register_routes()
# GET /bcnodes/preflight/records, the Outcome record list web/js/preflight.js reads (inside a running server only)
preflight.register_routes()

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
