"""The LM and Claude routes on the real server, as a client calls them: GET /bcnodes/lm/catalog (nodes/lm.py), the
catalog web/js/lm.js reads, and the Anthropic key through the downloader's token route (nodes/downloader.py), whose
answer says only that a key is stored. The nodes' runs, their backends replaced: tests/unit/nodes/test_node_lm_runtime.py
and test_node_claude_runtime.py."""

import json


def test_the_lm_catalog_route_answers_per_family_and_names_the_config_and_loader_nodes(comfy_server):
    """Each family: name, node, error, models with thinking / mtp / precisions / defaults, loras."""
    body = comfy_server.get("/bcnodes/lm/catalog")
    family = body.get("families", {}).get("qwen_lm", {})
    assert body.get("config_node") == "BC_LMConfig" and body.get("loader_node") == "BC_LMLoader" \
        and family.get("name") == "Qwen LM" and family.get("node") == "BC_QwenLM" and family.get("error") is None \
        and family.get("models", {}).get("Qwen3.8-27B", {}).get("precisions") == ["BF16", "INT8 ConvRot", "W4A8"] \
        and list(family["models"]["Qwen3-VL-8B Instruct"]["defaults"]) == ["thinking_off"] \
        and family.get("loras", [None])[0] == "None", str(body)[:300]


def test_the_token_route_stores_the_anthropic_key_and_answers_only_that_one_is_stored(post):
    try:
        status, body = post("/bcnodes/downloader/tokens", {"anthropic": "sk-ant-runtime"})
        assert status == 200 and body.get("tokens", {}).get("anthropic") is True \
            and "sk-ant-runtime" not in json.dumps(body), (status, body)
    finally:
        post("/bcnodes/downloader/tokens", {"anthropic": ""})  # an empty string removes it: the server as it was
