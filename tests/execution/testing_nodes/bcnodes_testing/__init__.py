"""The execution tests' own nodes, as ComfyUI's tests/execution/testing_nodes: loaded by the test server beside the
pack (tests/execution/conftest.py), never by a user's ComfyUI. A node here gives a prompt what no core node gives (a
value of a pack type, a probe of what the pack passes on)."""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
