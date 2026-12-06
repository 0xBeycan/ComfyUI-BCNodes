// web/js/power_lora_loader.js under the frontend stand-ins (stand_ins.mjs): a real slot's right-click menu is the
// canvas's own default, read through the public connection API (isInputConnected / isOutputConnected, the slot's
// widget), never input.link, output.links or `"link" in slot`; rows leave the node through node.removeWidget, so
// the frontend's widget store drops their values. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, api, load, makeNode, nodeType } from "./stand_ins.mjs";

api.responses["/object_info/LoraLoader"] = { LoraLoader: { input: { required: { lora_name: [["style.safetensors"]] } } } };
await load("power_lora_loader.js");
const PowerLoraLoader = nodeType("BC_PowerLoraLoader");

function loader() {
	const graph = new Graph();
	const node = graph.add(makeNode("BC_PowerLoraLoader", {
		inputs: [["model", "MODEL"], ["strength", "FLOAT", { widget: { name: "strength" } }], ["clip", "CLIP", { removable: true }]],
		outputs: [["MODEL", "MODEL"], ["CLIP", "CLIP"]],
	}, PowerLoraLoader));
	node.onNodeCreated();
	const source = graph.add(makeNode("CheckpointLoader", { outputs: [["MODEL", "MODEL"], ["FLOAT", "FLOAT"]] }));
	const target = graph.add(makeNode("KSampler", { inputs: [["model", "MODEL"]] }));
	return { graph, node, source, target };
}

const contents = (menu) => menu.map((o) => (o === null ? null : (o.content ?? o)));
const rows = (node) => node.widgets.filter((w) => w.type === "BC_LORA_ROW");
const add = (node) => node.widgets.find((w) => w.name === "add_lora").callback();

test("the slot menu of a linked input: disconnect and rename", () => {
	const { graph, node, source } = loader();
	graph.connect(source, 0, node, 0);
	assert.deepEqual(contents(node.getSlotMenuOptions({ input: node.inputs[0], slot: 0 })), ["Disconnect Links", "Rename Slot"]);
});

test("the slot menu of a linked widget input: disconnect, no rename", () => {
	const { graph, node, source } = loader();
	graph.connect(source, 1, node, 1);
	assert.deepEqual(contents(node.getSlotMenuOptions({ input: node.inputs[1], slot: 1 })), ["Disconnect Links"]);
});

test("the slot menu of a free removable input: rename and remove", () => {
	const { node } = loader();
	assert.deepEqual(contents(node.getSlotMenuOptions({ input: node.inputs[2], slot: 2 })), ["Rename Slot", null, "Remove Slot"]);
});

test("the slot menu of an output: disconnect only when it has links", () => {
	const { graph, node, target } = loader();
	assert.deepEqual(contents(node.getSlotMenuOptions({ output: node.outputs[0], slot: 0 })), ["Rename Slot"]);
	graph.connect(node, 0, target, 0);
	assert.deepEqual(contents(node.getSlotMenuOptions({ output: node.outputs[0], slot: 0 })), ["Disconnect Links", "Rename Slot"]);
});

test("a row removed from its menu leaves through node.removeWidget; the add button stays last", () => {
	const { node } = loader();
	add(node);
	add(node);
	assert.deepEqual(node.widgets.map((w) => w.name), ["lora_1", "lora_2", "add_lora"]);
	const first = rows(node)[0];
	const menu = [];
	node.getExtraMenuOptions(null, menu);
	const remove = menu.find((o) => o?.content === "LoRA 1: None").submenu.options.find((o) => o.content.endsWith("Remove"));
	remove.callback();
	assert.deepEqual(node.widgets.map((w) => w.name), ["lora_2", "add_lora"]);
	assert.deepEqual(node.removedWidgets, [first]);
});

test("loading a workflow replaces the rows through node.removeWidget", () => {
	const { node } = loader();
	add(node);
	const old = rows(node);
	node.configure({ widgets_values: [{ on: true, lora: "a.safetensors", strength: 0.5 }, { on: false, lora: "b.safetensors", strength: 1 }] });
	assert.deepEqual(node.removedWidgets, old);
	assert.deepEqual(rows(node).map((w) => w.value), [{ on: true, lora: "a.safetensors", strength: 0.5 }, { on: false, lora: "b.safetensors", strength: 1 }]);
	assert.equal(node.widgets.at(-1).name, "add_lora");
});
