"""The PreFlight nodes (nodes/preflight.py) through ComfyUI's validate_prompt + PromptExecutor, in this process (the
comfy_runtime fixture), the "core" LM backend replaced by a recording stand-in that answers with an observation (no
weights), the user folder a temporary one: EmptyImage + LM Loader -> PreFlight Observe -> PreFlight Report -> Show Text
validates and runs, the backend gets the frames then the prompt and greedy params (seed 42, 300 tokens) and unloads once
with the loader's keep_model_loaded off, the prediction lands in <user dir>/BCNodes/preflight/feedback.jsonl (its
observation stamped with the loader's model), the record list goes to the browsers (bcnodes.preflight.records, the
server's send_sync recorded) and GET /bcnodes/preflight/records (its handler, registered on a route table of its own)
answers it, the image passes through; the same prompt queued again comes from the cache (no second model run, nothing
logged again). PreFlight Outcome logs on every queue, by the list's label and by record_id_override with a label the
list does not hold (it validates). PreFlight Calibrate -> Show Text runs once, comes from the cache while the store is
unchanged and runs again after an outcome is logged."""

import copy
import json
import os

import pytest

from _prompt import N, node_class

ANSWER = json.dumps({"subject_appears_under_18": False, "garment": "bikini", "setting": "beach_pool", "framing": "full_body",
                     "pose": "neutral", "see_through_or_wet": False, "exposure": "mild", "nudity_or_sexual_act": False,
                     "motion_flags": "none", "visible_text": "", "confidence": "high"})

FLOW = {
    "1": N("EmptyImage", width=96, height=64, batch_size=3, color=0x808080),
    "8": N("BC_LMLoader", family="Qwen LM", model="Qwen3.5-9B", precision="INT8 ConvRot", lora="None", lora_strength=1.0,
           keep_model_loaded=False),
    "2": N("BC_PreFlightObserve", image=["1", 0], lm=["8", 0], max_frames=6),
    "3": N("BC_PreFlightReport", observations_json=["2", 0], caption="summer drop", log_prediction=True, image=["1", 0]),
    "4": N("BC_ShowText", text=["3", 1]),
    "5": N("PreviewAny", source=["3", 2]),
    "6": N("BC_MathExpression", expression="a.width", a=["3", 3]),
    "7": N("PreviewAny", source=["6", 0]),
}


@pytest.fixture(scope="module")
def preflight(bcnodes, comfy_runtime, tmp_path_factory):
    """Every queue of the section, in order -> what each answered, the backend's calls, the record lists sent, the
    route's answer and the store's lines after each step."""
    import folder_paths
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    registry = bcnodes["models.common.registry"]
    user = tmp_path_factory.mktemp("preflight_user")
    store = os.path.join(user, "BCNodes", "preflight", "feedback.jsonl")
    qwen = tmp_path_factory.mktemp("preflight_qwen_lm")
    open(os.path.join(qwen, "Qwen3.5-9B_int8_convrot.safetensors"), "wb").close()
    calls, sent = [], []

    class StandIn:
        name = "core"

        def load(self, path, lora):
            calls.append(("load", path, lora))
            return "handle"

        def generate(self, handle, prompt, images, params):
            calls.append(("generate", prompt, images, params))
            return ANSWER

        def unload(self):
            calls.append(("unload",))
            return {}

    server = comfy_runtime.server
    real_send = server.send_sync

    def send_sync(event, data, sid=None):
        if event == "bcnodes.preflight.records":
            sent.append(data)
        else:
            real_send(event, data, sid)

    def lines():
        with open(store, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def queue(executor, prompt):
        """One queue on `executor`: (outputs or None, node ids executed, validation tuple)."""
        executor, valid = comfy_runtime.run(copy.deepcopy(prompt), executor, {"client_id": "test"})
        if not (valid[0] and executor.success):
            return None, None, valid
        return executor.history_result["outputs"], executor.server.executed(), valid

    r = {"calls": calls, "sent": sent, "store": store}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(folder_paths, "user_directory", str(user))
        node_class("BC_QwenLM").INPUT_TYPES()  # registers the Qwen-LM folder
        paths, extensions = folder_paths.folder_names_and_paths["Qwen-LM"]
        mp.setitem(folder_paths.folder_names_and_paths, "Qwen-LM", ([str(qwen), *paths], extensions))
        mp.setitem(registry._FAMILIES[registry.LM_BACKEND], "core", StandIn())
        mp.setattr(server, "send_sync", send_sync)
        routes = web.RouteTableDef()
        mp.setattr(server, "routes", routes)
        bcnodes["preflight"].register_routes()
        handler = next(route.handler for route in routes if isinstance(route, web.RouteDef) and route.method == "GET" and route.path == "/bcnodes/preflight/records")

        executor = comfy_runtime.executor()
        r["flow"] = queue(executor, FLOW)
        r["flow_calls"] = list(calls)
        r["flow_lines"] = lines() if os.path.isfile(store) else []
        r["route"] = json.loads(comfy_runtime.loop.run_until_complete(handler(make_mocked_request("GET", "/bcnodes/preflight/records"))).body)
        r["again"] = queue(executor, FLOW)
        r["again_lines"] = lines()

        label = r["route"].get("records", [""])[0]
        outcome = {"1": N("BC_PreFlightOutcome", record=label, platform="tiktok", result="removed", record_id_override=""),
                   "2": N("PreviewAny", source=["1", 0])}
        executor = comfy_runtime.executor()
        out, _, _ = queue(executor, outcome)
        _, executed, _ = queue(executor, outcome)
        r["outcome"] = (out, executed, [line["type"] for line in lines()])
        rid = r["flow"][0]["5"]["text"][0] if r["flow"][0] else ""
        stale = {"1": N("BC_PreFlightOutcome", record="ffff0000 · a label the list does not hold", platform="x",
                        result="clean", record_id_override=rid),
                 "2": N("PreviewAny", source=["1", 0])}
        r["stale"] = queue(comfy_runtime.executor(), stale)

        calibrate = {"1": N("BC_PreFlightCalibrate"), "2": N("BC_ShowText", text=["1", 0])}
        executor = comfy_runtime.executor()
        r["calibrate"] = queue(executor, calibrate)
        r["calibrate_cached"] = queue(executor, calibrate)[1]
        queue(comfy_runtime.executor(), outcome)
        r["calibrate_after"] = queue(executor, calibrate)[1]
    return r


def test_observe_report_show_text_runs_and_the_summary_holds_the_verdicts_and_the_record(preflight):
    out, _, valid = preflight["flow"]
    rid = out["5"]["text"][0] if out else ""
    summary = out["4"]["text"][0] if out else ""
    assert out is not None and len(rid) == 8 and summary.startswith("Instagram:") and summary.endswith("record: " + rid) \
        and out["6"]["value"] == [96], valid[1] if not valid[0] else out


def test_the_backend_gets_the_frames_then_the_prompt_greedy_and_unloads_once(bcnodes, preflight):
    """3 frames, no system turn, thinking off; greedy, seed 42, 300 tokens; one unload (the loader's keep_model_loaded
    off)."""
    calls = preflight["flow_calls"]
    observe = bcnodes["pipelines.preflight.observe"]
    generated = [c for c in calls if c[0] == "generate"]
    params = generated[0][3] if generated else None
    assert len(generated) == 1 and params is not None and generated[0][2].shape[0] == 3 \
        and generated[0][1] == ("<|im_start|>user\n" + "<|vision_start|><|image_pad|><|vision_end|>" * 3
                                + observe.prompts.OBSERVATION_PROMPT + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") \
        and (params.do_sample, params.presence_penalty, params.repetition_penalty, params.seed, params.max_new_tokens) \
        == (False, 0.0, 1.0, 42, 300) and [c[0] for c in calls] == ["load", "generate", "unload"], \
        ([c[0] for c in calls], params)


def test_the_prediction_is_in_the_feedback_store_its_observation_stamped(preflight):
    """<user dir>/BCNodes/preflight/feedback.jsonl."""
    out = preflight["flow"][0]
    rid = out["5"]["text"][0] if out else ""
    lines = preflight["flow_lines"]
    assert [line["id"] for line in lines] == [rid] \
        and {k: lines[0]["observations"]["meta"][k] for k in ("model_name", "precision", "lora")} \
        == {"model_name": "Qwen3.5-9B", "precision": "INT8 ConvRot", "lora": "None"}, preflight["store"]


def test_the_record_list_goes_to_the_browsers_once_the_new_prediction_first(preflight):
    out, sent = preflight["flow"][0], preflight["sent"]
    rid = out["5"]["text"][0] if out else ""
    assert len(sent) == 1 and sent[0]["records"][0].startswith(rid + " "), sent


def test_the_records_route_answers_the_same_list(preflight):
    sent = preflight["sent"]
    assert sent and preflight["route"] == sent[0], preflight["route"]


def test_the_same_prompt_queued_again_comes_from_the_cache(preflight):
    """No model run, nothing logged again."""
    out, executed, _ = preflight["again"]
    assert out is not None and executed == [] and len([c for c in preflight["calls"] if c[0] == "generate"]) == 1 \
        and len(preflight["again_lines"]) == 1, (executed, len(preflight["again_lines"]))


def test_outcome_logs_the_lists_record_on_every_queue(preflight):
    out, executed, types = preflight["outcome"]
    rid = preflight["flow"][0]["5"]["text"][0]
    assert out is not None and out["2"]["text"] == [f"logged: {rid} tiktok=removed"] and "1" in (executed or []) \
        and types == ["prediction", "outcome", "outcome"], (out, executed)


def test_a_record_label_the_list_does_not_hold_validates_and_record_id_override_wins(preflight):
    out, _, valid = preflight["stale"]
    rid = preflight["flow"][0]["5"]["text"][0]
    assert out is not None and out["2"]["text"] == [f"logged: {rid} x=clean"], valid[1] if not valid[0] else out


def test_calibrate_gives_the_calibration_tables_of_the_store(preflight):
    out, executed, valid = preflight["calibrate"]
    text = out["2"]["text"][0] if out else ""
    assert "predictions: 1   with at least one outcome: 1" in text and "base.bikini" in text and executed == ["1", "2"], \
        (valid[1] if not valid[0] else text[:200], executed)


def test_calibrate_comes_from_the_cache_while_the_store_is_unchanged_and_runs_again_after_an_outcome(preflight):
    assert preflight["calibrate_cached"] == [] and preflight["calibrate_after"] == ["1", "2"], \
        (preflight["calibrate_cached"], preflight["calibrate_after"])
