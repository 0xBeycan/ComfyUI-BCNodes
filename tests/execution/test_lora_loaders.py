"""The LoRA loaders on the real server, as a client sees them: a Power Lora Loader with nothing on its optional model
input and no row runs because its output is used, and stops with its message instead of handing the next node None."""

import pytest

from _prompt import N


@pytest.mark.parametrize("key, name", [("BC_PowerLoraLoader", "Power Lora Loader"),
                                       ("BC_UnmergedPowerLoraLoader", "Power Lora Loader (Unmerged)")])
def test_nothing_on_model_stops_the_node_with_its_message(comfy_server, key, name):
    result = comfy_server.run({"1": N(key), "2": N("PreviewAny", source=["1", 0])})
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"].strip()) == (
        "1", f"{name}: the model input got no MODEL: it is not connected, or the node feeding it gave none.")
