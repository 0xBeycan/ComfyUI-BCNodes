"""Cond Pipe Pack -> Unpack on the real server, with the test pack's makers (BCTest_MakeCond: a CONDITIONING holding
its tag) and keepers (BCTest_KeepCond: an output node showing the tag it got). A slot left unlinked on Pack whose
Unpack output is linked stops the keeper it feeds with Unpack's message (core's ExecutionBlocker: an execution_error
naming the keeper, which never runs); one whose Unpack output is unlinked does nothing."""

from _prompt import N

SLOTS = ("positive", "negative", "cn_positive", "cn_negative")


def pipe(packed, linked):
    """A maker (node i + 1, tag i + 1) linked into Pack per slot in `packed`, a keeper (node i + 21) on Unpack's output
    per slot in `linked`."""
    p = {"10": N("BC_CondPipePack", **{name: [str(i + 1), 0] for i, name in enumerate(SLOTS) if name in packed}),
         "11": N("BC_CondPipeUnpack", pipe=["10", 0])}
    for i, name in enumerate(SLOTS):
        if name in packed:
            p[str(i + 1)] = N("BCTest_MakeCond", tag=i + 1)
        if name in linked:
            p[str(i + 21)] = N("BCTest_KeepCond", conditioning=["11", i], name=name)
    return p


def test_pack_to_unpack_validates_and_executes_every_slot_reaching_its_keeper(comfy_server):
    result = comfy_server.run(pipe(SLOTS, SLOTS))
    assert result.error is None, (result.error, result.node_errors)
    assert {result.outputs[str(i + 21)]["text"][0]: result.outputs[str(i + 21)]["text"][1]
            for i in range(len(SLOTS))} == {name: str(i + 1) for i, name in enumerate(SLOTS)}


def test_a_linked_empty_slot_stops_its_keeper_with_unpacks_message_and_an_unlinked_one_does_nothing(comfy_server):
    result = comfy_server.run(pipe(("positive", "negative"), ("positive", "negative", "cn_positive")))
    assert result.error is not None
    assert (result.error["node_id"], result.error["exception_message"]) == (
        "23", "Execution Blocked: Cond Pipe Unpack: the pipe holds no cn_positive. Link cn_positive on Cond Pipe Pack, "
              "or unlink Cond Pipe Unpack's cn_positive output.")
    # the keeper of the empty slot never runs, the others do: their outputs (the executor announces the keeper before
    # it finds the blocked input)
    assert "23" not in result.outputs and {"21", "22"} <= set(result.outputs), result.outputs
