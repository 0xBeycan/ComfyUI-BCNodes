// web/js/any_switch.js and web/js/wildcard_type.js under the frontend stand-ins (stand_ins.mjs): the slots and the
// followed type come from the public connection API (isInputConnected, LGraphNode's getInputLink, getOutputNodes),
// never input.link / output.links, and a subgraph node's getInputLink override is never what is read; a node
// without a graph (onNodeCreated) settles without calling getInputLink.
// Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, SubgraphNode, captureErrors, captureWarnings, load, makeNode, nodeType, tick } from "./stand_ins.mjs";

await load("any_switch.js");
const AnySwitch = nodeType("BC_AnySwitch");

const anySwitch = (names = ["any_01", "any_02"]) =>
	makeNode("BC_AnySwitch", { inputs: names.map((n) => [n, "*"]), outputs: [["*", "*"]] }, AnySwitch);
const names = (node) => node.inputs.map((i) => i.name);
const types = (node) => [...node.inputs.map((i) => i.type), node.outputs[0].type];

test("a new node without a graph keeps two wildcard slots", () => {
	const errors = captureErrors();
	const node = anySwitch();
	node.onNodeCreated();
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["any_01", "any_02"]);
	assert.deepEqual(types(node), ["*", "*", "*"]);
});

test("a typed input link sets the type; a link on the last slot adds one", async () => {
	const errors = captureErrors();
	const graph = new Graph();
	const source = graph.add(makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]] }));
	const node = graph.add(anySwitch());
	graph.connect(source, 0, node, 0);
	graph.connect(source, 0, node, 1);
	node.onConnectionsChange();
	await tick();
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["any_01", "any_02", "any_03"]);
	assert.deepEqual(types(node), ["IMAGE", "IMAGE", "IMAGE", "IMAGE"]);
	assert.equal(node.outputs[0].label, "IMAGE");
});

test("with no typed input the type follows the first typed target of the output, in link order", async () => {
	const errors = captureErrors();
	const graph = new Graph();
	const node = graph.add(anySwitch());
	const a = graph.add(makeNode("A", { inputs: [["anything", "*"], ["latent", "LATENT"]] }));
	const b = graph.add(makeNode("B", { inputs: [["mask", "MASK"]] }));
	graph.connect(node, 0, a, 0); // link 1: a wildcard target, skipped
	graph.connect(node, 0, b, 0); // link 2: MASK
	graph.connect(node, 0, a, 1); // link 3: LATENT, later than MASK
	node.onConfigure({});
	assert.deepEqual(errors, []);
	assert.deepEqual(types(node), ["MASK", "MASK", "MASK"]);
	await tick();
});

test("an empty slot in the middle closes up and the names stay contiguous", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const source = graph.add(makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]] }));
	const node = graph.add(anySwitch(["any_01", "any_02", "any_03", "any_04"]));
	graph.connect(source, 0, node, 0);
	graph.connect(source, 0, node, 2);
	node.onConfigure({});
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["any_01", "any_02", "any_03"]);
	assert.equal(node.isInputConnected(1), true);
	assert.equal(node.isInputConnected(2), false);
});

// A subgraph node in `graph` with inputs mask_in (MASK) and latent_in (LATENT), and `outputs` IMAGE outputs, the
// first `linkedOutputs` of them linked inside.
function subgraphNode(graph, { outputs, linkedOutputs = outputs }) {
	const sub = new Graph("sub");
	sub.outputs = Array.from({ length: outputs }, (_, i) => ({ name: `image_${i}`, type: "IMAGE" }));
	graph.subgraphs.set(sub.id, sub);
	const inner = sub.add(makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]] }));
	for (let i = 0; i < linkedOutputs; i++) sub.connectToOutput(inner, 0, i);
	const node = graph.add(new SubgraphNode(sub));
	node.addInput("mask_in", "MASK");
	node.addInput("latent_in", "LATENT");
	for (const output of sub.outputs) node.addOutput(output.name, output.type);
	return node;
}

// SubgraphNode.getInputLink(n) throws when n is at or past the subgraph's output count, gives the inner link into
// output n when that output is linked inside, and warns and gives null when it is not.
for (const [label, shape, slot, type] of [
	["its getInputLink would throw", { outputs: 1 }, 1, "LATENT"],
	["its getInputLink would give an inner link", { outputs: 1 }, 0, "MASK"],
	["its getInputLink would warn and give null", { outputs: 1, linkedOutputs: 0 }, 0, "MASK"],
]) {
	test(`the type follows a subgraph node's input fed from the output (${label})`, async () => {
		const errors = captureErrors();
		const warnings = captureWarnings();
		const graph = new Graph();
		const node = graph.add(anySwitch());
		const target = subgraphNode(graph, shape);
		graph.connect(node, 0, target, slot);
		node.onConfigure({});
		assert.deepEqual(errors, []);
		assert.deepEqual(warnings, []);
		assert.deepEqual(types(node), [type, type, type]);
		node.onConnectionsChange();
		await tick();
		assert.deepEqual(types(node), [type, type, type]);
	});
}
