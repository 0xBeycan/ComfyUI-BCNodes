// web/js/fast_groups_bypasser.js under the frontend stand-ins (stand_ins.mjs): when the group list changes the rows
// are rebuilt and the old ones leave through node.removeWidget, so the widget store drops their values. A graph's
// groups and a group's bounds are read through the public graph.groups and group.boundingRect. A row sets the modes of
// the nodes in its group; a subgraph node there gets its own mode only, as the frontend's own Bypass sets it, and the
// body 2.1.1 left bypassed is switched on with it.
// Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, SubgraphNode, captureErrors, captureInfo, load, makeNode, nodeType } from "./stand_ins.mjs";

await load("fast_groups_bypasser.js");
const FastGroupsBypasser = nodeType("BC_FastGroupsBypasser");

// A group 100 x 100 at (x, 0); its internal `_bounding` banned.
const group = (graph, title, x) => ({
	title,
	graph,
	pos: [x, 0],
	size: [100, 100],
	boundingRect: [x, 0, 100, 100],
	color: "#335",
	get _bounding() {
		throw new Error("deprecated or internal read: group._bounding");
	},
});
const rowNames = (node) => node.widgets.map((w) => w.name);

test("a row click bypasses the nodes inside its group, and enables them again", () => {
	const errors = captureErrors();
	const graph = new Graph();
	graph.groups = [group(graph, "Upscale", 0)];
	const inside = graph.add(makeNode("KSampler"));
	inside.pos = [10, 40];
	inside.size = [50, 20];
	const outside = graph.add(makeNode("KSampler"));
	outside.pos = [300, 40];
	const node = graph.add(makeNode("BC_FastGroupsBypasser", {}, FastGroupsBypasser));
	node.pos = [500, 500];
	node.onNodeCreated();
	node.onDrawForeground();
	const row = node.widgets[0];
	assert.equal(row.value, true);
	row.mouse({ type: "pointerdown", button: 0 }, [10, 10], node);
	assert.deepEqual([inside.mode, outside.mode, row.value], [4, 0, false]);
	row.mouse({ type: "pointerdown", button: 0 }, [10, 10], node);
	assert.deepEqual([inside.mode, outside.mode, row.value], [0, 0, true]);
	assert.deepEqual(errors, []);
});

// `node` placed inside a group at x.
function inGroupAt(node, x) {
	node.pos = [x + 10, 40];
	node.size = [50, 20];
	return node;
}

// A Fast Groups Bypasser in `graph`, its rows made.
function bypasser(graph) {
	const node = graph.add(makeNode("BC_FastGroupsBypasser", {}, FastGroupsBypasser));
	node.pos = [500, 500];
	node.onNodeCreated();
	node.onDrawForeground();
	return node;
}

const click = (node, row) => row.mouse({ type: "pointerdown", button: 0 }, [10, 10], node);

// The nodes in a subgraph's body belong to the subgraph, which every instance of it shares; the frontend leaves the
// body of a bypassed subgraph node in the root graph out of the prompt (executionUtil.ts graphToPrompt).
test("a subgraph node in a group gets its own mode only: the other instance and the modes in its body stay", () => {
	const errors = captureErrors();
	const info = captureInfo();
	const graph = new Graph();
	const sub = new Graph("sub");
	graph.subgraphs.set(sub.id, sub);
	const inner = sub.add(makeNode("KSampler"));
	const muted = sub.add(makeNode("KSampler"));
	muted.mode = 2; // muted by the user
	graph.groups = [group(graph, "Upscale", 0)];
	const inside = inGroupAt(graph.add(new SubgraphNode(sub)), 0);
	const other = inGroupAt(graph.add(new SubgraphNode(sub)), 300);
	const node = bypasser(graph);
	const modes = () => [inside.mode, other.mode, inner.mode, muted.mode];
	assert.deepEqual(rowNames(node), ["Upscale"]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [4, 0, 0, 2]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [0, 0, 0, 2]);
	assert.deepEqual(info, [`[BCNodes] Fast Groups Bypasser: subgraph node #${inside.id} "Subgraph" switched on; nodes in its body left as they are: 0 bypassed, 1 muted`]);
	assert.deepEqual(errors, []);
});

test("a group inside a subgraph is listed from the root; its row sets the nodes in it, a subgraph node there its own mode", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const sub = new Graph("sub");
	const nested = new Graph("nested");
	graph.subgraphs.set(sub.id, sub);
	graph.subgraphs.set(nested.id, nested);
	const deep = nested.add(makeNode("SaveImage"));
	sub.groups = [group(sub, "Face", 0)];
	const plain = inGroupAt(sub.add(makeNode("KSampler")), 0);
	const wrapper = inGroupAt(sub.add(new SubgraphNode(nested)), 0);
	graph.add(new SubgraphNode(sub));
	const node = bypasser(graph);
	const modes = () => [plain.mode, wrapper.mode, deep.mode];
	assert.deepEqual(rowNames(node), ["Face"]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [4, 4, 0]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [0, 0, 0]);
	assert.deepEqual(errors, []);
});

// A subgraph in `graph` whose body holds two samplers and a nested subgraph node with a SaveImage in its own body:
// {sub, body: [sampler, sampler, nested subgraph node, SaveImage]}.
function nestedBody(graph) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	graph.subgraphs.set(sub.id, sub);
	const nested = new Graph(`sub_${graph.subgraphs.size + 1}`);
	graph.subgraphs.set(nested.id, nested);
	const deep = nested.add(makeNode("SaveImage"));
	const body = [sub.add(makeNode("KSampler")), sub.add(makeNode("KSampler")), sub.add(new SubgraphNode(nested, "Nested")), deep];
	return { sub, body };
}

// BCNodes 2.1.1 set the mode of every node in a subgraph node's body, nested bodies included, with the subgraph node's
// own, so a workflow it saved with the group off keeps the whole body bypassed.
test("a subgraph node switched on whose body 2.1.1 left bypassed, nested bodies included: the body is switched on too, once, with a console line", () => {
	const errors = captureErrors();
	const info = captureInfo();
	const graph = new Graph();
	graph.groups = [group(graph, "Upscale", 0)];
	const { sub, body } = nestedBody(graph);
	const inside = inGroupAt(graph.add(new SubgraphNode(sub, "Upscaler")), 0);
	inside.mode = 4;
	for (const n of body) n.mode = 4;
	const node = bypasser(graph);
	const modes = () => [inside.mode, ...body.map((n) => n.mode)];
	assert.equal(node.widgets[0].value, false);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [0, 0, 0, 0, 0]);
	assert.deepEqual(info, [
		`[BCNodes] Fast Groups Bypasser: subgraph node #${inside.id} "Upscaler" switched on with every node in its body bypassed, as BCNodes 2.1.1 saved it; its body is switched on too`,
	]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [4, 0, 0, 0, 0]);
	click(node, node.widgets[0]);
	assert.deepEqual(modes(), [0, 0, 0, 0, 0]);
	assert.equal(info.length, 1);
	assert.deepEqual(errors, []);
});

test("a subgraph node switched on whose body has only some nodes bypassed or muted, nested bodies included: the body stays, a console line counts them", () => {
	const errors = captureErrors();
	const info = captureInfo();
	const graph = new Graph();
	graph.groups = [group(graph, "Upscale", 0)];
	const first = nestedBody(graph);
	const second = nestedBody(graph);
	const one = inGroupAt(graph.add(new SubgraphNode(first.sub)), 0);
	const two = inGroupAt(graph.add(new SubgraphNode(second.sub)), 0);
	one.mode = 4;
	two.mode = 4;
	[4, 2, 4, 4].forEach((mode, i) => (first.body[i].mode = mode));
	[4, 4, 4, 0].forEach((mode, i) => (second.body[i].mode = mode));
	const node = bypasser(graph);
	click(node, node.widgets[0]);
	assert.deepEqual([one.mode, two.mode], [0, 0]);
	assert.deepEqual(first.body.map((n) => n.mode), [4, 2, 4, 4]);
	assert.deepEqual(second.body.map((n) => n.mode), [4, 4, 4, 0]);
	assert.deepEqual(info, [
		`[BCNodes] Fast Groups Bypasser: subgraph node #${one.id} "Subgraph" switched on; nodes in its body left as they are: 3 bypassed, 1 muted`,
		`[BCNodes] Fast Groups Bypasser: subgraph node #${two.id} "Subgraph" switched on; nodes in its body left as they are: 3 bypassed, 0 muted`,
	]);
	click(node, node.widgets[0]);
	assert.equal(info.length, 2);
	assert.deepEqual(errors, []);
});

// LGraph.ts (frontend 1.59.15) `get subgraphs()`: a subgraph's subgraphs are the root graph's. BCNodes 2.1.1 listed the
// same groups (its allGroups is this one's).
test("inside a subgraph it lists its own graph's groups and every other subgraph's, not the root graph's", () => {
	const errors = captureErrors();
	const graph = new Graph();
	const sub = new Graph("sub");
	const other = new Graph("other");
	sub.subgraphs = graph.subgraphs;
	other.subgraphs = graph.subgraphs;
	graph.subgraphs.set(sub.id, sub);
	graph.subgraphs.set(other.id, other);
	graph.groups = [group(graph, "Root", 0)];
	sub.groups = [group(sub, "Own", 0)];
	other.groups = [group(other, "Other", 0)];
	graph.add(new SubgraphNode(sub));
	assert.deepEqual(rowNames(bypasser(sub)), ["Own", "Other"]);
	assert.deepEqual(rowNames(bypasser(graph)), ["Root", "Own", "Other"]);
	assert.deepEqual(errors, []);
});

test("a changed group list rebuilds the rows; the old rows leave through node.removeWidget", () => {
	const errors = captureErrors();
	const graph = new Graph();
	graph.groups = [group(graph, "Upscale", 0), group(graph, "Face", 200)];
	const node = graph.add(makeNode("BC_FastGroupsBypasser", {}, FastGroupsBypasser));
	node.onNodeCreated();
	node.onDrawForeground();
	assert.deepEqual(rowNames(node), ["Upscale", "Face"]);
	const old = [...node.widgets];

	graph.groups = [graph.groups[1]];
	node.bcLastRefresh = 0;
	node.onDrawForeground();
	assert.deepEqual(errors, []);
	assert.deepEqual(rowNames(node), ["Face"]);
	assert.deepEqual(node.removedWidgets, old);
});

test("no groups: the rows give way to the message row", () => {
	const errors = captureErrors();
	const graph = new Graph();
	graph.groups = [group(graph, "Upscale", 0)];
	const node = graph.add(makeNode("BC_FastGroupsBypasser", {}, FastGroupsBypasser));
	node.onNodeCreated();
	node.onDrawForeground();
	const old = [...node.widgets];
	graph.groups = [];
	node.bcLastRefresh = 0;
	node.onDrawForeground();
	assert.deepEqual(errors, []);
	assert.deepEqual(rowNames(node), ["no groups in this graph"]);
	assert.deepEqual(node.removedWidgets, old);
});
