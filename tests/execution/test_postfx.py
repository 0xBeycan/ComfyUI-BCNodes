"""PostFx on the real server: the POSTFX_LOOK socket links and validates through a whole chain (Theme -> LUT -> Custom
Look -> Apply), every node deterministic; the Signature Sheet; and PostFx reading only the files a workflow may name:
ComfyUI passes a JSON literal on a POSTFX_LOOK input through as the look, and a link from Any Switch reaches a list
widget unchecked (it validates only typed values). A relative lut_path is read under the server's base directory, not
the folder the server runs from (ComfyUI's own, as a container runs it with --base-directory elsewhere)."""

import os
from pathlib import Path

import pytest
from _prompt import N

LUTS = Path(__file__).resolve().parents[2] / "luts"


def test_the_postfx_chain_runs_and_is_cached_on_the_second_queue(comfy_server, run_twice):
    theme = comfy_server.get("/object_info/BC_PostFxTheme")["BC_PostFxTheme"]["input"]["required"]["theme"][1]["default"]
    first, executed = run_twice({
        "1": N("EmptyImage", width=32, height=24, batch_size=2, color=8355711),
        "2": N("BC_PostFxTheme", theme=theme),
        "3": N("BC_PostFxLut", lut="none", intensity=1.0, look=["2", 0]),
        "4": N("BC_PostFxCustomLook", temp=0.2, tint=0.0, exposure=0.5, contrast=0.3, vibrance=0.0, saturation=1.0,
               grain=0.02, grain_size=1.5, vignette=0.3, halation=0.0, clarity=0.0, look=["3", 0]),
        "5": N("BC_PostFxApply", image=["1", 0], theme="none", condition="day_outdoor", strength=1.0, seed=3,
               batch_seed="increment", look=["4", 0]),
        "6": N("BC_MathExpression", expression="a.width * 1000 + a.height", a=["5", 0]),
    })
    # Theme -> LUT -> Custom Look -> Apply validates and runs
    assert first.outputs["6"]["value"] == [32024]
    # the whole chain is cached on the second queue
    assert executed == []


def test_the_signature_sheet_renders_an_image(comfy_server):
    result = comfy_server.run({
        "1": N("EmptyImage", width=48, height=32, batch_size=1, color=8355711),
        "2": N("BC_PostFxSignatureSheet", image=["1", 0], category="signature", condition="neutral", strength=1.0,
               columns=5),
        "3": N("BC_MathExpression", expression="a.width", a=["2", 0]),
    })
    assert result.error is None, result.error
    assert result.outputs["3"]["value"][0] > 48


def test_validation_rejects_image_into_postfx_look(comfy_server):
    # an output node below Apply: a prompt without one is refused for that alone, before any link is checked
    result = comfy_server.run({"1": N("EmptyImage", width=32, height=24, batch_size=1, color=0),
                               "2": N("BC_PostFxApply", image=["1", 0], theme="none", condition="neutral", strength=1.0,
                                      seed=0, batch_seed="fixed", look=["1", 0]),
                               "9": width_of("2")})
    assert result.prompt_id is None and "2" in result.node_errors, (result.error, result.node_errors)


IMAGE = N("EmptyImage", width=8, height=8, batch_size=1, color=0)
APPLY = dict(image=["1", 0], theme="none", condition="neutral", strength=1.0, seed=0, batch_seed="fixed")


def width_of(node):
    """The output node that makes the prompt run its image node."""
    return N("BC_MathExpression", expression="a.width", a=[node, 0])


def outside(tmp_path):
    """A folder beside the server's (its base directory holds input/, output/, temp/ and user/): outside every folder a
    LUT is read from; -> (the folder, a .cube file in it)."""
    elsewhere = tmp_path / "postfx_outside"
    elsewhere.mkdir()
    lut = elsewhere / "outside.cube"
    lut.write_text("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8)
    return str(elsewhere), str(lut)


def literal_look(elsewhere, lut):
    # The look as a JSON literal: the LUT entry alone (apply_look checks the look's LUT before it reads anything else).
    prompt = {"1": IMAGE, "2": N("BC_PostFxApply", **APPLY, look={"lut": {"file": lut, "intensity": 1.0}}),
              "9": width_of("2")}
    return prompt, f"PostFx Apply: the look's LUT {lut!r} is outside the folders a LUT is read from"


def linked_lut(elsewhere, lut):
    traversal = os.path.relpath(lut, LUTS)  # luts/<this> is the file
    prompt = {"1": IMAGE, "2": N("PrimitiveString", value=traversal), "3": N("BC_AnySwitch", any_01=["2", 0]),
              "4": N("BC_PostFxLut", lut=["3", 0], intensity=1.0), "5": N("BC_PostFxApply", **APPLY, look=["4", 0]),
              "9": width_of("5")}
    return prompt, f"PostFx LUT: lut {traversal!r} is not in its list"


def linked_category(elsewhere, lut):
    prompt = {"1": IMAGE, "2": N("PrimitiveString", value=elsewhere), "3": N("BC_AnySwitch", any_01=["2", 0]),
              "4": N("BC_PostFxSignatureSheet", image=["1", 0], category=["3", 0], condition="neutral", strength=1.0,
                     columns=5),
              "9": width_of("4")}
    return prompt, f"PostFx Signature Sheet: category {elsewhere!r} is not in its list"


@pytest.mark.parametrize("make", [literal_look, linked_lut, linked_category],
                         ids=["postfx-literal-look", "postfx-linked-lut", "postfx-linked-category"])
def test_a_path_a_workflow_may_not_name_passes_validation_and_stops_at_the_node_naming_what_to_pick(comfy_server,
                                                                                                    tmp_path, make):
    prompt, message = make(*outside(tmp_path))
    result = comfy_server.run(prompt)
    # validated (queued), then stopped at the node
    assert result.prompt_id is not None and result.error is not None
    assert result.error["exception_message"].startswith(message), result.error


def test_a_relative_lut_path_is_read_under_the_servers_base_directory(comfy_server):
    (comfy_server.base / "input" / "postfx_relative.cube").write_text("LUT_3D_SIZE 2\n" + "1 0 0\n" * 8)
    result = comfy_server.run({"1": IMAGE, "2": N("BC_PostFxLut", lut="none", intensity=1.0,
                                                  lut_path="input/postfx_relative.cube"),
                               "3": N("BC_PostFxApply", **APPLY, look=["2", 0]), "9": width_of("3")})
    assert result.error is None, result.error
    assert result.outputs["9"]["value"] == [8]
