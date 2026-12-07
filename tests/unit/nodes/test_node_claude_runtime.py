"""Claude, Claude Config and Claude Chat's routes (nodes/claude.py) in this process on the real ComfyUI (the comfy_runtime
fixture), the SDK client replaced by a recording stand-in (no network, no key):
  - a prompt Claude Config -> Claude with image_1 and image_2 (a slot the node does not declare, as web/js/claude.js adds
    it) validates and runs; the stand-in gets every frame labelled in slot order before the prompt, the config's fields,
    no system field for an empty system prompt and no fallback with on_refusal error; text and thinking reach the
    outputs; queued again with the seed fixed, the answer comes from the cache;
  - Claude Chat's routes, registered on the PromptServer's route table and served by aiohttp's test server: create, list
    (with the settings' choices), send (the NDJSON events as they come: thinking, text, done; the turn saved with the
    thinking signature), get, update, a bad setting (400), a second turn sending the history first, an error in the
    send worker (an error event and a console line, the traceback for an unexpected one), delete.
The Anthropic key through the token route, as a client sends it: tests/execution/test_lm_claude_routes.py."""

import copy
import json
import types

import pytest

from _prompt import N


@pytest.fixture(scope="module")
def node_runs(bcnodes, comfy_runtime):
    """The prompt queued twice on one executor: (the first run went through, its outputs, the nodes the second ran, the
    requests the stand-in got)."""
    calls = []
    final = types.SimpleNamespace(
        content=[types.SimpleNamespace(type="thinking", thinking="Two colours.", signature="s"),
                 types.SimpleNamespace(type="text", text="A red image and two green ones.")],
        model="claude-haiku-5-5", stop_reason="end_turn", stop_details=None,
        usage=types.SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                                    cache_creation_input_tokens=0))

    class StandIn:
        request_id = "req_runtime"

        def __init__(self):
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=self.stream))

        def stream(self, **params):
            calls.append(params)
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            yield types.SimpleNamespace(type="message_start")

        def get_final_message(self):
            return final

    prompt = {
        "1": N("EmptyImage", width=64, height=48, batch_size=1, color=0xFF0000),
        "2": N("EmptyImage", width=32, height=32, batch_size=2, color=0x00FF00),
        "3": N("BC_ClaudeConfig", model_id="", stop_sequences="END", on_refusal="error", speed="standard",
               image_format="png", timeout=600, max_retries=2),
        "4": N("BC_Claude", prompt="Describe.", model="Haiku 5.5", max_tokens=1000, effort="low", seed=0,
               system_prompt="", config=["3", 0], image_1=["1", 0], image_2=["2", 0]),
        "5": N("PreviewAny", source=["4", 0]),
        "6": N("PreviewAny", source=["4", 1]),
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bcnodes["pipelines.claude.messages"], "make_client", lambda config: StandIn())
        executor = comfy_runtime.executor()
        first, valid = comfy_runtime.run(copy.deepcopy(prompt), executor, {"client_id": "test"})
        out = first.history_result.get("outputs") if valid[0] and first.success else None
        second, _ = comfy_runtime.run(copy.deepcopy(prompt), executor, {"client_id": "test"})
        return out, second.server.executed(), calls


def test_claude_config_to_claude_with_a_grown_image_2_runs_text_and_thinking_reach_the_outputs(node_runs):
    out, _, _ = node_runs
    assert out is not None and out["5"]["text"] == ["A red image and two green ones."] \
        and out["6"]["text"] == ["Two colours."], out


def test_every_frame_is_labelled_in_slot_order_before_the_prompt_with_the_configs_fields(node_runs):
    """No system, no fallback, no tools."""
    _, _, calls = node_runs
    params = calls[0] if calls else {}
    content = params.get("messages", [{}])[0].get("content", [])
    assert [b.get("text") for b in content if b["type"] == "text"] == ["Image 1:", "Image 2:", "Image 3:", "Describe."] \
        and [b["type"] for b in content].count("image") == 3 and params.get("model") == "claude-haiku-5-5" \
        and params.get("stop_sequences") == ["END"] and params.get("output_config") == {"effort": "low"} \
        and not {"system", "fallbacks", "tools", "temperature"} & set(params), str(params)[:400]


def test_the_same_prompt_queued_again_comes_from_the_cache(node_runs):
    """No second request."""
    _, executed, calls = node_runs
    assert executed == [] and len(calls) == 1, (executed, len(calls))


@pytest.fixture(scope="module")
def chat(bcnodes, comfy_runtime):
    """Claude Chat's routes on a route table of their own (the server's, replaced for the module), served by aiohttp's
    test server; the SDK client replaced by a stand-in streaming thinking then text. -> (the client, the requests the
    stand-in got, the stand-in's class, the messages module)."""
    import anthropic.types.beta as bt
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    messages = bcnodes["pipelines.claude.messages"]
    calls = []

    class StandIn:
        def __init__(self):
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=self.stream))

        def stream(self, **params):
            calls.append(params)
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def __iter__(self):
            yield types.SimpleNamespace(type="content_block_delta",
                                        delta=types.SimpleNamespace(type="thinking_delta", thinking="Hmm."))
            yield types.SimpleNamespace(type="content_block_delta", delta=types.SimpleNamespace(type="text_delta", text="Hi."))

        def get_final_message(self):
            return types.SimpleNamespace(
                content=[bt.BetaThinkingBlock(type="thinking", thinking="Hmm.", signature="sig"),
                         bt.BetaTextBlock(type="text", text="Hi.")],
                model="claude-opus-5-5", stop_reason="end_turn", stop_details=None,
                usage=types.SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                                            cache_creation_input_tokens=10))

    loop = comfy_runtime.loop
    with pytest.MonkeyPatch.context() as mp:
        routes = web.RouteTableDef()
        mp.setattr(comfy_runtime.server, "routes", routes)
        bcnodes["claude"].register_routes()
        app = web.Application()
        app.router.add_routes(routes)

        async def start():
            client = TestClient(TestServer(app))
            await client.start_server()
            return client

        client = loop.run_until_complete(start())
        mp.setattr(messages, "make_client", lambda config: StandIn())
        try:
            yield client, calls, StandIn, messages
        finally:
            loop.run_until_complete(client.close())


@pytest.fixture(scope="module")
def session(chat, comfy_runtime):
    """One chat session through the routes: created, listed, a turn sent, read back, a setting changed and a bad one, a
    second turn. -> what each step answered."""
    client, calls, _, _ = chat

    async def steps():
        r = {}
        r["created"] = await (await client.post("/bcnodes/claude/chats", json={"system": "Be brief."})).json()
        sid = r["sid"] = r["created"].get("id", "")
        r["listed"] = await (await client.get("/bcnodes/claude/chats")).json()
        res = await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": "Hello", "images": []})
        r["send"] = (res.headers.get("Content-Type", ""), [json.loads(line) for line in (await res.text()).splitlines() if line.strip()])
        r["saved"] = await (await client.get(f"/bcnodes/claude/chats/{sid}")).json()
        r["changed"] = await (await client.post(f"/bcnodes/claude/chats/{sid}", json={"effort": "low"})).json()
        bad = await client.post(f"/bcnodes/claude/chats/{sid}", json={"effort": "huge"})
        r["bad"] = (bad.status, await bad.json())
        # read the whole stream: the turn runs on a worker thread after the response has started
        await (await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": "Again", "images": []})).text()
        return r

    return comfy_runtime.loop.run_until_complete(steps())


def test_a_session_is_created_and_listed_with_the_settings_choices(session):
    created, listed = session["created"], session["listed"]
    assert created.get("system") == "Be brief." and [s["id"] for s in listed.get("sessions", [])][:1] == [session["sid"]] \
        and listed.get("models", [None])[0] == "Opus 5.5" and listed.get("max_tokens") == 128000, listed


def test_a_turn_streams_its_events_as_ndjson(session):
    """thinking, text, done."""
    content_type, lines = session["send"]
    assert content_type.startswith("application/x-ndjson") and [e["type"] for e in lines] == ["thinking", "text", "done"] \
        and lines[1]["text"] == "Hi.", lines


def test_the_turn_is_saved_with_the_thinking_signature_and_the_title_from_the_message(session):
    saved = session["saved"]
    assert saved.get("title") == "Hello" and saved["messages"][1]["content"][0] == {
        "type": "thinking", "thinking": "Hmm.", "signature": "sig"}, str(saved)[:300]


def test_a_setting_changes_and_an_unknown_value_is_a_400_naming_the_choices(session):
    status, body = session["bad"]
    assert session["changed"].get("effort") == "low" and status == 400 and "no effort" in body["error"], \
        (session["changed"].get("effort"), status)


def test_the_second_turn_sends_the_saved_history_first_then_the_new_message(chat, session):
    _, calls, _, _ = chat
    assert len(calls) == 2 and calls[1]["messages"][:2] == session["saved"]["messages"] \
        and calls[1]["messages"][2]["content"] == [{"type": "text", "text": "Again"}] \
        and calls[1]["output_config"] == {"effort": "low"} and calls[1]["cache_control"] == {"type": "ephemeral"}, \
        str(calls[1:])[:300]


def test_an_error_in_the_send_worker_is_an_error_event_and_a_console_line(chat, session, comfy_runtime, caplog, monkeypatch):
    """A warning for the empty message; the traceback for an unexpected error."""
    import logging

    client, _, _, messages = chat
    sid = session["sid"]

    def broken(config):
        raise RuntimeError("a bug in the turn")

    async def send(text):
        return await (await client.post(f"/bcnodes/claude/chats/{sid}/send", json={"text": text, "images": []})).text()

    caplog.set_level(logging.INFO)
    empty = comfy_runtime.loop.run_until_complete(send(" "))
    monkeypatch.setattr(messages, "make_client", broken)
    failed = comfy_runtime.loop.run_until_complete(send("Hi"))
    empty, failed = ([json.loads(line) for line in text.splitlines() if line.strip()] for text in (empty, failed))
    warned = [r for r in caplog.records if "Claude Chat" in r.getMessage() and "message is empty" in r.getMessage()]
    traced = [r for r in caplog.records if "Claude Chat" in r.getMessage() and r.exc_info
              and "a bug in the turn" in str(r.exc_info[1])]
    assert [e["type"] for e in empty] == ["error"] and "message is empty" in empty[0]["error"] \
        and [e["type"] for e in failed] == ["error"] and "a bug in the turn" in failed[0]["error"] \
        and len(warned) == 1 and not warned[0].exc_info and len(traced) == 1, \
        (empty, failed, [r.getMessage() for r in caplog.records])


def test_a_deleted_session_is_gone(chat, session, comfy_runtime):
    """Its read is then a 400."""
    client, _, _, _ = chat
    sid = session["sid"]

    async def delete():
        gone = await client.post(f"/bcnodes/claude/chats/{sid}/delete", json={})
        missing = await client.get(f"/bcnodes/claude/chats/{sid}")
        return gone.status, missing.status

    assert comfy_runtime.loop.run_until_complete(delete()) == (200, 400)
