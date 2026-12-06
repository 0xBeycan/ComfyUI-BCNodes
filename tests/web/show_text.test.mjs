// web/js/show_text.js under the frontend stand-ins (stand_ins.mjs): the boxes are DOM widgets of type "customtext"
// (node.addDOMWidget, the public path; the Vue renderer draws that type with its own textarea from the value the
// widget store registered when the box was added), read-only, kept in the saved workflow's widgets_values and out of
// the API prompt, recreated on load; old boxes leave through node.removeWidget, and the callbacks each box chained on
// the node (onAdded, onRemoved, onResize) leave with them. No internal frontend module is imported and no
// widget.inputEl is read. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, app, captureErrors, captureWarnings, dispatch, flushFrames, load, makeNode, nodeType, settings } from "./stand_ins.mjs";

await load("show_text.js");
const ShowText = nodeType("BC_ShowText");

function showText() {
	const graph = new Graph();
	app.rootGraph = graph;
	return graph.add(makeNode("BC_ShowText", { inputs: [["text", "STRING"]], outputs: [["STRING", "STRING"]] }, ShowText));
}

const boxes = (node) => node.widgets.filter((w) => w.name.startsWith("text_"));

// What the frontend saves (widgets_values: every widget whose serialize is not false) and what it sends (the API
// prompt: every widget whose options.serialize is not false).
const saved = (node) => node.widgets.filter((w) => w.serialize !== false).map((w) => w.value);
const sent = (node) => node.widgets.filter((w) => w.options.serialize !== false).map((w) => w.name);

test("each element of the executed text gets a read-only customtext box", () => {
	const errors = captureErrors();
	const node = showText();
	node.onExecuted({ text: ["first", "second"] });
	flushFrames();
	assert.deepEqual(errors, []);
	assert.deepEqual(boxes(node).map((w) => [w.name, w.type, w.value]), [["text_0", "customtext", "first"], ["text_1", "customtext", "second"]]);
	for (const w of boxes(node)) {
		assert.equal(w.element.tagName, "TEXTAREA");
		assert.equal(w.element.readOnly, true);
		assert.equal(w.element.style.opacity, 0.6);
		assert.equal(w.options.read_only, true); // the Vue renderer's textarea
	}
});

test("the Vue renderer's value: the store registered the text when the box was added", () => {
	const node = showText();
	node.onExecuted({ text: ["first", "second"] });
	assert.deepEqual([...node.store.entries()], [["text_0", "first"], ["text_1", "second"]]);
});

test("the text is saved with the workflow and kept out of the API prompt", () => {
	const node = showText();
	node.onExecuted({ text: ["first", "second"] });
	assert.deepEqual(saved(node), ["first", "second"]);
	assert.deepEqual(sent(node), []);
});

test("a new run replaces the boxes; the old ones leave through node.removeWidget", () => {
	const node = showText();
	node.onExecuted({ text: ["first", "second"] });
	const old = boxes(node);
	node.onExecuted({ text: "third" });
	assert.deepEqual(boxes(node).map((w) => w.value), ["third"]);
	assert.deepEqual(node.removedWidgets, old);
	assert.deepEqual(node.store.get("text_0"), "third");
});

// Each callback the boxes chained on the node, run once: [callback name, box value].
function chainedCalls(node) {
	node.chainCalls.length = 0;
	node.onAdded?.(node.graph);
	node.onResize?.([200, 100]);
	node.onRemoved?.();
	return node.chainCalls.map(([name, w]) => [name, w.value]);
}

test("repeated runs do not grow the callbacks the boxes chain on the node; the node's own stay", () => {
	const errors = captureErrors();
	const warnings = captureWarnings();
	const node = showText();
	const own = [];
	node.onRemoved = () => own.push("onRemoved");
	for (const text of [["a", "b"], "c", ["d", "e", "f"], "g"]) node.onExecuted({ text });
	flushFrames();
	assert.deepEqual(chainedCalls(node), [["onAdded", "g"], ["onResize", "g"], ["onRemoved", "g"]]);
	assert.deepEqual(own, ["onRemoved"]);
	assert.deepEqual(errors, []);
	assert.deepEqual(warnings, []);
});

test("after a rerun, removing the node and adding it again unregisters and registers the current box only", () => {
	const node = showText();
	node.onExecuted({ text: ["a", "b"] });
	node.onExecuted({ text: "c" });
	node.onRemoved();
	assert.deepEqual([...node.domWidgets], []);
	node.onAdded(node.graph);
	assert.deepEqual([...node.domWidgets].map((w) => w.value), ["c"]);
});

test("a callback chained on the node after the boxes stays, with a warning that their callbacks stay too", () => {
	const warnings = captureWarnings();
	const node = showText();
	node.onExecuted({ text: "a" });
	const chained = node.onResize;
	const theirs = [];
	node.onResize = function (...args) {
		chained.apply(this, args);
		theirs.push("onResize");
	};
	node.onExecuted({ text: "b" });
	assert.equal(warnings.length, 1);
	assert.match(warnings[0], /onResize/);
	node.onResize([200, 100]);
	assert.deepEqual(theirs, ["onResize"]);
});

test("loading a workflow recreates the boxes from its saved values", () => {
	const errors = captureErrors();
	const node = showText();
	node.configure({ widgets_values: ["saved one", "saved two"] });
	flushFrames();
	assert.deepEqual(errors, []);
	assert.deepEqual(boxes(node).map((w) => w.value), ["saved one", "saved two"]);
	assert.deepEqual([...node.store.values()], ["saved one", "saved two"]);
});

test("canvas gestures over a box reach the canvas as over the frontend's own multiline boxes", () => {
	const node = showText();
	node.onExecuted({ text: "first" });
	const element = boxes(node)[0].element;
	const canvas = [];
	app.canvas.processMouseWheel = (e) => canvas.push(["wheel", e]);
	app.canvas.processMouseDown = (e) => canvas.push(["down", e]);
	app.canvas.processMouseMove = (e) => canvas.push(["move", e]);
	app.canvas.processMouseUp = (e) => canvas.push(["up", e]);
	const wheel = (fields) => {
		canvas.length = 0;
		const e = dispatch(element, "wheel", { deltaX: 0, deltaY: 100, ctrlKey: false, ...fields });
		return [canvas.length, e.prevented, e.stopped];
	};
	assert.deepEqual(wheel({ ctrlKey: true }), [1, true, true]); // zoom
	assert.deepEqual(wheel({ deltaX: 120, deltaY: 10 }), [1, true, true]); // sideways
	assert.deepEqual(wheel({}), [1, true, false]); // a box that cannot scroll
	element.scrollHeight = 300;
	element.clientHeight = 100;
	assert.deepEqual(wheel({}), [0, false, true]); // a box that can scroll scrolls
	assert.deepEqual(wheel({ deltaY: 10 }), [0, false, true]); // a trackpad with its gestures off
	settings["LiteGraph.Pointer.TrackpadGestures"] = true;
	assert.deepEqual(wheel({ deltaY: 10 }), [1, true, true]); // ... and on
	canvas.length = 0;
	dispatch(element, "pointerdown", { button: 1, buttons: 4 });
	dispatch(element, "pointermove", { button: -1, buttons: 4 });
	dispatch(element, "pointerup", { button: 1, buttons: 0 });
	dispatch(element, "pointerdown", { button: 0, buttons: 1 });
	dispatch(element, "pointermove", { button: -1, buttons: 1 });
	assert.deepEqual(canvas.map(([what]) => what), ["down", "move", "up"]);
});
