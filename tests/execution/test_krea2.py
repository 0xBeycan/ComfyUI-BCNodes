"""The Krea 2 nodes on the real server, on the test pack's tiny Krea 2 with a tiny control LoRA in the server's loras
folder: the errors a client sees, of the control LoRA (nodes/krea2_control.py) and of Krea 2 Edit Model Patch
(nodes/krea2_identity_edit.py). A control LoRA loaded without Krea 2 Control Apply stops naming the missing control latent; Apply on a model
without the LoRA stops; a reference latent in the conditioning beside Krea 2 Edit Model Patch's stops naming it. The
model calls themselves: tests/unit/nodes/test_node_krea2_control_runtime.py and
test_node_krea2_identity_edit_runtime.py."""

import pytest

import _tiny_krea2
from _prompt import N

LORA = "tiny_krea2_errors_control_lora.safetensors"
BESIDE = "beside (right of target)"  # Krea 2 Edit Model Patch's ref_position


@pytest.fixture(scope="module")
def control_lora(comfy_server):
    """The tiny control LoRA in the server's loras folder -> its name."""
    folder = comfy_server.base / "models" / "loras"
    folder.mkdir(parents=True, exist_ok=True)
    _tiny_krea2.write_control_lora(str(folder / LORA))
    return LORA


def sampled(model, positive, seed):
    """KSampler on a 96 x 128 px Krea 2 latent (3 steps, cfg 1), its latent shown."""
    return {"3": N("EmptyHunyuanLatentVideo", width=128, height=96, length=1, batch_size=1),
            "2": N("BCTest_RandomConditioning", tokens=8, width=_tiny_krea2.KREA2_WIDTH, seed=seed),
            "10": N("KSampler", model=model, seed=seed, steps=3, cfg=1.0, sampler_name="euler", scheduler="simple",
                    positive=positive, negative=["2", 0], latent_image=["3", 0], denoise=1.0),
            "11": N("PreviewAny", source=["10", 0])}


def test_the_loader_without_apply_stops_naming_the_missing_control_latent(comfy_server, control_lora):
    result = comfy_server.run({"1": N("BCTest_TinyKrea2"),
                               "8": N("BC_Krea2ControlLoRALoader", model=["1", 0], lora_name=control_lora, strength=1.0),
                               **sampled(["8", 0], ["2", 0], 101)})
    message = (result.error or {}).get("exception_message", "")
    assert "no control latent" in message and "Krea 2 Control Apply" in message, result.error


def test_apply_without_the_loader_stops(comfy_server):
    result = comfy_server.run({"1": N("BCTest_TinyKrea2"), "4": N("BCTest_TinyWanVAE", seed=3),
                               "5": N("EmptyImage", width=128, height=96, batch_size=1, color=0),
                               "6": N("BC_Krea2ControlImageEncode", vae=["4", 0], image=["5", 0], latent=["3", 0],
                                      channel_mode="grayscale", normalize="per_image_minmax", invert=False),
                               "9": N("BC_Krea2ControlApply", model=["1", 0], control_latent=["6", 0], strength=1.0),
                               **sampled(["9", 0], ["2", 0], 102)})
    message = (result.error or {}).get("exception_message", "")
    assert message.startswith("Krea 2 Control Apply: the model has no Krea 2 control LoRA"), result.error


def test_edit_model_patch_stops_on_a_reference_latent_in_the_conditioning(comfy_server, control_lora):
    result = comfy_server.run({"1": N("BCTest_TinyKrea2"),
                               "4": N("BCTest_RandomLatent", channels=16, frames=1, height=12, width=16, seed=104),
                               "5": N("BCTest_RandomLatent", channels=16, frames=1, height=12, width=16, seed=105),
                               "7": N("BC_Krea2Shift", model=["1", 0], mode="turbo", mu=1.15),
                               "8": N("BC_Krea2ControlLoRALoader", model=["7", 0], lora_name=control_lora, strength=0.7),
                               "9": N("BC_Krea2ControlApply", model=["8", 0], control_latent=["5", 0], strength=0.8),
                               "12": N("BC_Krea2EditModelPatch", model=["9", 0], source_latent=["4", 0], ref_boost=2.0,
                                       ref_position=BESIDE, fit_mode="crop (legacy)"),
                               "13": N("ReferenceLatent", conditioning=["2", 0], latent=["4", 0]),
                               **sampled(["12", 0], ["13", 0], 103)})
    message = (result.error or {}).get("exception_message", "")
    assert "the conditioning carries reference latents" in message, result.error
