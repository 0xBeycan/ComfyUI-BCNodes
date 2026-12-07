"""Frequency Merge on the real server: a flat red base and a flat blue detail merge to red (a flat detail has no high
frequencies); the output validates downstream and is cached; another size stops the run."""

from _prompt import N


def test_frequency_merge_keeps_the_bases_red_and_is_cached(run_twice):
    first, executed = run_twice({
        "1": N("EmptyImage", width=96, height=64, batch_size=2, color=0xFF0000),
        "2": N("EmptyImage", width=96, height=64, batch_size=2, color=0x0000FF),
        "3": N("BC_FrequencyMerge", base=["1", 0], detail=["2", 0], split_sigma=3.0, detail_strength=1.0),
        "4": N("BC_MathExpression", expression="a.width", a=["3", 0]),
        "5": N("ImageToMask", image=["3", 0], channel="red"),
        "6": N("BC_IsMaskEmpty", mask=["5", 0]),
        "7": N("PreviewAny", source=["6", 0]),
    })
    # runs, 96 wide, base's red kept
    assert first.outputs["4"]["value"] == [96] and first.outputs["7"]["text"] == ["False"]
    # cached on the second queue
    assert executed == []


def test_frequency_merge_of_another_size_stops_the_run(comfy_server):
    result = comfy_server.run({
        "1": N("EmptyImage", width=96, height=64, batch_size=1, color=0),
        "2": N("EmptyImage", width=64, height=64, batch_size=1, color=0),
        "3": N("BC_FrequencyMerge", base=["1", 0], detail=["2", 0], split_sigma=3.0, detail_strength=1.0),
        "4": N("PreviewImage", images=["3", 0]),
    })
    assert result.error is not None
