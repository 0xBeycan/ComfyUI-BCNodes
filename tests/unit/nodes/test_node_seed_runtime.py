"""Seed through ComfyUI's executor in this process (comfy_runtime): -1 from the API becomes a concrete seed, written
back into the prompt and the workflow the executor runs with, which the savers embed as metadata. The server keeps
the prompt as it was queued (its history holds a copy taken before the run), so only the executor's own objects show
the record."""

from _prompt import N


def test_minus_one_is_recorded_in_the_prompt_and_the_workflow_for_metadata(comfy_runtime):
    workflow = {"nodes": [{"id": 1, "type": "BC_Seed", "widgets_values": [-1]},
                          {"id": 2, "type": "PreviewAny", "widgets_values": []}]}
    prompt = {"1": N("BC_Seed", seed=-1), "2": N("PreviewAny", source=["1", 0])}
    executor, valid = comfy_runtime.run(prompt, extra_data={"extra_pnginfo": {"workflow": workflow}})
    assert valid[0] and executor.success, valid[1]
    drawn = int(executor.history_result["outputs"]["2"]["text"][0])
    assert drawn != -1
    # prompt input rewritten for metadata
    assert prompt["1"]["inputs"]["seed"] == drawn
    # workflow widgets_values rewritten for metadata
    assert workflow["nodes"][0]["widgets_values"] == [drawn]
