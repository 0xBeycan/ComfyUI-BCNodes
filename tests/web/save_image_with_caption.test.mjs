// web/js/save_image_with_caption.js under the frontend stand-ins (stand_ins.mjs): filename_prefix goes into the
// prompt through the frontend's text replacements, window.comfyAPI.utils.applyTextReplacements(app, value): frontend
// 1.59.15 has no public one (its core save nodes use the internal utils/searchAndReplace).
// Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, app, captureWarnings, load, makeNode, nodeType } from "./stand_ins.mjs";

const replaced = [];
window.comfyAPI = {
	utils: {
		applyTextReplacements: (from, value) => {
			replaced.push([from, value]);
			return value.replace("%date:yyyy%", "2026");
		},
	},
};

await load("save_image_with_caption.js");
const SaveImageWithCaption = nodeType("BC_SaveImageWithCaption");

test("filename_prefix is serialized through the frontend's text replacements, with the app", () => {
	const warnings = captureWarnings();
	const graph = new Graph();
	const node = graph.add(makeNode("BC_SaveImageWithCaption", {
		widgets: [{ type: "text", name: "filename_prefix", value: "out/%date:yyyy%/img" }],
	}, SaveImageWithCaption));
	node.onNodeCreated();
	assert.equal(node.widgets[0].serializeValue(), "out/2026/img");
	assert.deepEqual(replaced, [[app, "out/%date:yyyy%/img"]]);
	assert.deepEqual(warnings, []);
});
