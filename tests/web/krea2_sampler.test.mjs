// web/js/krea2_sampler.js under node --test, with stand-ins for ComfyUI's app and a node's widgets:
// a user change of preset fills steps and cfg (turbo 8 / 1.0, raw 52 / 4.5); the same value again fills nothing;
// loading a workflow (onConfigure, values set without callbacks) keeps its saved steps and cfg, and a later user
// change still fills. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const extensions = [];
globalThis.__bcnodesApp = { registerExtension: (extension) => extensions.push(extension) };

// The module with its app import pointed at the stand-in and its helper import at the real file.
const helpers = pathToFileURL(join(root, "web", "js", "edited_fields.js")).href;
const source = readFileSync(join(root, "web", "js", "krea2_sampler.js"), "utf8")
	.replace(/^import \{ app \} from .*$/m, "const app = globalThis.__bcnodesApp;")
	.replace("./edited_fields.js", helpers);
const module = await import(`data:text/javascript,${encodeURIComponent(source)}`);

function nodeType() {
	function Node() {}
	Node.prototype.onNodeCreated = function () {};
	Node.prototype.onConfigure = function () {};
	Node.prototype.setDirtyCanvas = function () {};
	for (const extension of extensions) extension.beforeRegisterNodeDef?.(Node, { name: "BC_Krea2Sampler" });
	return Node;
}

function created(values = { preset: "turbo", steps: 8, cfg: 1.0 }) {
	const node = new (nodeType())();
	node.widgets = Object.entries(values).map(([name, value]) => ({ name, value, callback: null }));
	node.onNodeCreated();
	return node;
}

const value = (node, name) => node.widgets.find((w) => w.name === name).value;

// The frontend sets the value, then calls the widget's callback with it.
function choose(node, preset) {
	const w = node.widgets.find((x) => x.name === "preset");
	w.value = preset;
	w.callback?.(preset);
}

test("the presets are the documented ones", () => {
	assert.deepEqual(module.PRESETS, { turbo: { steps: 8, cfg: 1.0 }, raw: { steps: 52, cfg: 4.5 } });
});

test("a user change of preset fills steps and cfg", () => {
	const node = created();
	choose(node, "raw");
	assert.equal(value(node, "steps"), 52);
	assert.equal(value(node, "cfg"), 4.5);
	choose(node, "turbo");
	assert.equal(value(node, "steps"), 8);
	assert.equal(value(node, "cfg"), 1.0);
});

test("the same preset again fills nothing: hand-edited steps and cfg stay", () => {
	const node = created();
	node.widgets.find((w) => w.name === "steps").value = 12;
	node.widgets.find((w) => w.name === "cfg").value = 1.5;
	choose(node, "turbo");
	assert.equal(value(node, "steps"), 12);
	assert.equal(value(node, "cfg"), 1.5);
});

test("loading a workflow keeps its saved steps and cfg", () => {
	const node = created();
	// LiteGraph's configure: widgets_values written without callbacks, then onConfigure
	for (const [name, saved] of Object.entries({ preset: "raw", steps: 30, cfg: 3.0 }))
		node.widgets.find((w) => w.name === name).value = saved;
	node.onConfigure({});
	assert.equal(value(node, "steps"), 30);
	assert.equal(value(node, "cfg"), 3.0);
	choose(node, "raw"); // the loaded preset chosen again: nothing filled
	assert.equal(value(node, "steps"), 30);
	choose(node, "turbo"); // a real change after loading fills
	assert.equal(value(node, "steps"), 8);
	assert.equal(value(node, "cfg"), 1.0);
});

test("other nodes are left alone", () => {
	function Other() {}
	const created = function () {};
	Other.prototype.onNodeCreated = created;
	for (const extension of extensions) extension.beforeRegisterNodeDef?.(Other, { name: "KSampler" });
	assert.equal(Other.prototype.onNodeCreated, created);
});
