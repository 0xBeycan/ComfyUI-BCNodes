// web/js/select_switch.js under the frontend stand-ins (stand_ins.mjs): the option slots' type follows what is
// connected through the public connection API (wildcard_type.js), never input.link / output.links, and a subgraph
// node's getInputLink override is never what is read; a node without a graph (onNodeCreated) settles without calling
// getInputLink. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, SubgraphNode, app, captureErrors, captureWarnings, load, makeNode, nodeType, tick } from "./stand_ins.mjs";

await load("select_switch.js");
const SelectSwitch = nodeType("BC_SelectSwitch");

const selectSwitch = () =>
	makeNode("BC_SelectSwitch", {
		inputs: [["option_a", "*"], ["option_b", "*"]],
		outputs: [["*", "*"]],
		widgets: [{ type: "combo", name: "selected", value: "", options: { values: [] } }],
	}, SelectSwitch);

const types = (node) => [...node.inputs.map((i) => i.type), node.outputs[0].type];

test("a new node without a graph lists its options and stays a wildcard", () => {
	const errors = captureErrors();
	const node = selectSwitch();
	node.onNodeCreated();
	assert.deepEqual(errors, []);
	assert.deepEqual(node.widgets.find((w) => w.name === "selected").options.values, ["option_a", "option_b"]);
	assert.deepEqual(types(node), ["*", "*", "*"]);
});

test("a typed input link sets the type of every option and the output", async () => {
	const errors = captureErrors();
	const graph = new Graph();
	const source = graph.add(makeNode("CLIPTextEncode", { outputs: [["CONDITIONING", "CONDITIONING"]] }));
	const node = graph.add(selectSwitch());
	node.onNodeCreated();
	graph.connect(source, 0, node, 1);
	node.onConnectionsChange();
	await tick();
	assert.deepEqual(errors, []);
	assert.deepEqual(types(node), ["CONDITIONING", "CONDITIONING", "CONDITIONING"]);
});

test("with no input linked the type follows the output's target", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const node = graph.add(selectSwitch());
	const target = graph.add(makeNode("VAEDecode", { inputs: [["samples", "LATENT"]] }));
	graph.connect(node, 0, target, 0);
	node.onConfigure({});
	assert.deepEqual(errors, []);
	assert.deepEqual(types(node), ["LATENT", "LATENT", "LATENT"]);
});

test("+ Add option: a new option takes the type of the subgraph node input the output feeds", () => {
	const errors = captureErrors();
	const warnings = captureWarnings();
	const graph = new Graph();
	const node = graph.add(selectSwitch());
	node.onNodeCreated();
	// A subgraph without outputs: its node's getInputLink(0) would throw.
	const sub = new Graph("sub");
	graph.subgraphs.set(sub.id, sub);
	const target = graph.add(new SubgraphNode(sub));
	target.addInput("latent_in", "LATENT");
	graph.connect(node, 0, target, 0);
	app.canvas.prompt = (title, value, callback) => callback(value);
	node.widgets.find((w) => w.name === "add_option").callback();
	assert.deepEqual(errors, []);
	assert.deepEqual(warnings, []);
	assert.deepEqual(node.inputs.map((i) => [i.name, i.type]), [["option_a", "LATENT"], ["option_b", "LATENT"], ["option_3", "LATENT"]]);
	assert.equal(node.outputs[0].type, "LATENT");
});
