// web/js/auto_model_downloader.js under the frontend stand-ins (stand_ins.mjs): the model lines leave the node through
// node.removeWidget ("Remove last line", and the lines rebuilt from a loaded workflow's entries), so the widget
// store drops their values; the remaining widgets keep their order. Run from the repo root:
// node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, captureErrors, load, makeNode, nodeType } from "./stand_ins.mjs";

await load("auto_model_downloader.js");
const Downloader = nodeType("BC_AutoModelDownloader");

const CONTROLS = ["add_line", "remove_line", "download", "status"];

function downloader() {
	const graph = new Graph();
	const node = graph.add(makeNode("BC_AutoModelDownloader", { widgets: [{ type: "text", name: "entries", value: "[]" }] }, Downloader));
	node.onNodeCreated();
	return node;
}

const names = (node) => node.widgets.map((w) => w.name);
const press = (node, name) => node.widgets.find((w) => w.name === name).callback();
const line = (n) => [`model_${n}`, `dir_${n}`, `hf_${n}`, `civitai_${n}`];

test("Remove last line takes the line's four widgets off through node.removeWidget", () => {
	const errors = captureErrors();
	const node = downloader();
	press(node, "add_line");
	assert.deepEqual(names(node), ["entries", "hf_token", "civitai_token", ...line(1), ...line(2), ...CONTROLS]);
	const second = node.widgets.filter((w) => line(2).includes(w.name));
	press(node, "remove_line");
	clearTimeout(node.bc.refreshTimer);
	assert.deepEqual(errors, []);
	assert.deepEqual(names(node), ["entries", "hf_token", "civitai_token", ...line(1), ...CONTROLS]);
	assert.deepEqual(node.removedWidgets, second);
});

test("a loaded workflow's entries rebuild the lines; the old lines leave through node.removeWidget", () => {
	const errors = captureErrors();
	const node = downloader();
	const first = node.widgets.filter((w) => line(1).includes(w.name));
	node.widgets.find((w) => w.name === "entries").value = JSON.stringify([
		{ url: "https://example.com/a.safetensors", dir: "loras", hf: false, civitai: false },
		{ url: "https://example.com/b.safetensors", dir: "vae", hf: true, civitai: false },
	]);
	node.onConfigure({});
	clearTimeout(node.bc.refreshTimer);
	assert.deepEqual(errors, []);
	assert.deepEqual(node.removedWidgets, first);
	assert.deepEqual(names(node), ["entries", "hf_token", "civitai_token", ...line(1), ...line(2), ...CONTROLS]);
	assert.deepEqual(node.widgets.filter((w) => w.name.startsWith("dir_")).map((w) => w.value), ["loras", "vae"]);
});
