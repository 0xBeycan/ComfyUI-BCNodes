// web/js/seed.js under the frontend stand-ins (stand_ins.mjs): the three buttons follow the seed widget, kept out of
// the saved workflow and the prompt. The node def declares control_after_generate False for the seed input, which
// frontend 1.59.15 honours (useIntWidget.ts), so no combo comes before them and none is removed.
// Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, captureErrors, load, makeNode, nodeType } from "./stand_ins.mjs";

await load("seed.js");
const Seed = nodeType("BC_Seed");

test("the buttons follow the seed widget, kept out of the workflow and the prompt", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const node = graph.add(makeNode("BC_Seed", {
		outputs: [["seed", "INT"]],
		widgets: [{ type: "number", name: "seed", value: 0 }],
	}, Seed));
	node.onNodeCreated();
	assert.deepEqual(errors, []);
	assert.deepEqual(node.removedWidgets, []);
	assert.deepEqual(node.widgets.map((w) => w.name), ["seed", "randomize_each_time", "new_fixed_random", "use_last_seed"]);
	assert.deepEqual(node.widgets.slice(1).map((w) => [w.serialize, w.options.serialize]), [[false, false], [false, false], [false, false]]);
});
