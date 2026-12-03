"""The Krea 2 LoRA files Krea 2 Control and Krea 2 Sampler use: one per kind, the pack's own name in ComfyUI's loras
folder, downloaded there when missing from beycanai/image-models, which mirrors them unchanged:

- depth: Patil/Krea-2-depth-controlnet's depth-control-lora.safetensors (Krea 2 Community License): a block LoRA
  (blocks.N.<linear>.A / .B) and the expanded input projection first.weight (features, 128), first.bias;
- pose: thedeoxen/Krea-2-pose-controlnet's krea2_turbo_openpose_controlnet.safetensors (Apache-2.0): an ai-toolkit
  LoRA, every key diffusion_model.<module>.lora_A.weight / .lora_B.weight, no projection of its own;
- style: Comfy-Org/Krea-2's loras/krea2_style_reference.safetensors (Krea 2 Community License): the same plain LoRA
  layout as pose (its header: 512 tensors, lora_A / lora_B only, rank 64).

Every file, present or just downloaded, is checked against its kind from its safetensors header (no tensor is read): a
file of another kind, or no LoRA of either, stops with an error naming it and the node. folder_paths and safetensors
are imported inside the functions.
"""

import logging

FOLDER = "loras"
FILES = {"depth": "krea_2/krea2_depth_controlnet.safetensors", "pose": "krea_2/krea2_pose_controlnet.safetensors",
         "style": "krea_2/krea2_style_reference.safetensors"}
PLAIN = {"pose": "the pose LoRA", "style": "the style reference LoRA"}  # the plain LoRA kinds, as messages name them
REPO = "https://huggingface.co/beycanai/image-models/resolve/main/loras"
CONTROL_FEATURES = 128  # first's input: 64 noisy + 64 control features per patch token
POSE_SUFFIXES = (".lora_A.weight", ".lora_B.weight")


def _shapes(path, node):
    """{key: shape} of the safetensors file at `path`, from its header; `node` names the node in the error."""
    from safetensors import safe_open

    try:
        with safe_open(path, framework="pt") as f:
            return {key: tuple(f.get_slice(key).get_shape()) for key in f.keys()}
    except Exception as e:  # noqa: BLE001 - any unreadable file is the same error for the user
        raise ValueError(f"{node}: {path} is not a readable safetensors file ({e}). Delete it: the node "
                         "downloads the official file again.") from e


def check(mode, path, node="Krea 2 Control"):
    """Stop with an error naming `path` and `node` when the file is not `mode`'s kind: depth has the expanded input
    projection first.weight (features, 128); pose and style are plain ai-toolkit LoRAs (lora_A / lora_B keys only, no
    first)."""
    from ...libs.lora_keys import first_names

    shapes = _shapes(path, node)
    if mode == "depth":
        first = shapes.get("first.weight")
        if first is None or len(first) != 2 or first[1] != CONTROL_FEATURES:
            found = "no first.weight" if first is None else f"first.weight {first}"
            raise ValueError(f"{node}: {path} is not the depth control LoRA: it has {found}, the depth "
                             f"control's input projection is first.weight (features, {CONTROL_FEATURES}). Delete it: "
                             "the node downloads the official file again.")
        return
    other = [key for key in shapes if not key.endswith(POSE_SUFFIXES)]
    if other or not shapes:
        found = f"keys a plain LoRA does not: {first_names(other)}" if other else "no tensors"
        raise ValueError(f"{node}: {path} is not {PLAIN[mode]}: it has {found}. Delete it: the node downloads the "
                         "official file again.")


def lora_path(mode, node="Krea 2 Control"):
    """The path of `mode`'s LoRA file in ComfyUI's loras folders, downloaded there when missing, checked for its kind;
    a console line, prefixed with `node`, names the file used."""
    from ..common.download import model_file

    name = FILES[mode]
    path = model_file(FOLDER, name, f"{REPO}/{name}")
    check(mode, path, node)
    logging.info("[BCNodes] %s: %s LoRA %s", node, mode, path)
    return path
