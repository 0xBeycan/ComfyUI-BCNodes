// web/js/grow_inputs.js under the frontend stand-ins (stand_ins.mjs): the slots settle through the node's public
// connection API, never input.link. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, Node, captureErrors, load, makeNode } from "./stand_ins.mjs";

const { growInputs } = await load("grow_inputs.js");

function joinNode(names) {
	class JoinImageLists extends Node {}
	growInputs(JoinImageLists, { prefix: "In", type: "IMAGE", min: 2 });
	return makeNode("BC_JoinImageLists", { inputs: names.map((n) => [n, "IMAGE"]), outputs: [["images", "IMAGE"]] }, JoinImageLists);
}

const names = (node) => node.inputs.map((i) => i.name);

test("a new node without a graph keeps its two declared slots", () => {
	const errors = captureErrors();
	const node = joinNode(["In1", "In2"]);
	node.onNodeCreated();
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["In1", "In2"]);
});

test("a link on the last slot adds one; an empty slot in the middle closes up", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const source = graph.add(makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]] }));
	const node = graph.add(joinNode(["In1", "In2", "In3"]));
	const first = graph.connect(source, 0, node, 0);
	const third = graph.connect(source, 0, node, 2);
	node.onConnectionsChange();
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["In1", "In2", "In3"]);
	assert.equal(node.getInputLink(0), first);
	assert.equal(node.getInputLink(1), third);
	assert.equal(node.isInputConnected(2), false);
});

test("a loaded workflow settles on configure", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const source = graph.add(makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]] }));
	const node = graph.add(joinNode(["In1", "In2"]));
	graph.connect(source, 0, node, 0);
	graph.connect(source, 0, node, 1);
	node.onConfigure({});
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["In1", "In2", "In3"]);
	assert.equal(node.inputs[2].type, "IMAGE");
});
