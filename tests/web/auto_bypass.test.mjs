// web/js/auto_bypass.js under the frontend stand-ins (stand_ins.mjs): the target slots (stabilizeTargets), the
// sources it follows (resolveInputSource: a plain link, a pass-through node, the hop out of a subgraph to the
// wrapping node's input or its promoted widget) and the decision (decide) read links through the public connection
// API (isInputConnected, LGraphNode's getInputLink), never input.link or graph.links / graph._links. A subgraph node
// is a node of its own, never a pass-through, and its getInputLink override is never what is read: as a target only
// its own mode is set, as the source of watch, force or mode it is read through its body; a PrimitiveNode is a source
// with its value.
// Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, SubgraphNode, app, captureErrors, captureInfo, captureWarnings, extensions, load, makeNode, registeredNodeTypes, widget } from "./stand_ins.mjs";

await load("auto_bypass.js");
extensions.find((e) => e.name === "BCNodes.AutoBypass").registerCustomNodes();
const AutoBypass = registeredNodeTypes.BC_AutoBypass;

const WATCH = 0;
const FORCE = 1;
const MODE = 2;
const TARGET_1 = 3;

const loadImage = (image) => makeNode("LoadImage", { outputs: [["IMAGE", "IMAGE"]], widgets: [{ type: "combo", name: "image", value: image }] });
const sampler = () => makeNode("KSampler", { outputs: [["LATENT", "LATENT"]] });
const status = (node) => node.widgets.find((w) => w.name === "status").value;

// A root graph: an image loader watched, a sampler as the target.
function scene(image) {
	const graph = new Graph();
	app.rootGraph = graph;
	const loader = graph.add(loadImage(image));
	const target = graph.add(sampler());
	const bypass = graph.add(new AutoBypass());
	graph.connect(target, 0, bypass, TARGET_1);
	return { graph, loader, target, bypass };
}

test("a node without a graph: nothing is connected, nothing is read", () => {
	const node = new AutoBypass();
	assert.deepEqual(node.decide([]), { active: false, reason: "watch not connected" });
	assert.deepEqual(node.readMode(), { mode: "auto", note: "" });
});

test("an empty file widget on the watched node bypasses the targets; a file set enables them", () => {
	const { graph, loader, target, bypass } = scene("");
	graph.connect(loader, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(target.mode, 4);
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	loader.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(target.mode, 0);
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

test("stabilizeTargets: one empty target slot at the end, the names contiguous", () => {
	const { graph, target, bypass } = scene("");
	const second = graph.add(sampler());
	bypass.addInput("target_2", "*");
	bypass.addInput("target_3", "*");
	graph.connect(second, 0, bypass, 5);
	assert.equal(bypass.stabilizeTargets(), true);
	assert.deepEqual(bypass.inputs.map((i) => i.name), ["watch", "force", "mode", "target_1", "target_2", "target_3"]);
	assert.deepEqual([3, 4, 5].map((i) => bypass.isInputConnected(i)), [true, true, false]);
	assert.deepEqual(bypass.getTargets(), [target, second]);
});

test("a pass-through node (Reroute) is followed to the real source", () => {
	const { graph, loader, bypass } = scene("");
	const reroute = graph.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "*"]] }));
	graph.connect(loader, 0, reroute, 0);
	graph.connect(reroute, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
});

test("force: a linked boolean widget wins over the watch check", () => {
	const { graph, target, bypass } = scene("");
	const toggle = graph.add(makeNode("PrimitiveBoolean", { outputs: [["BOOLEAN", "BOOLEAN"]], widgets: [{ type: "toggle", name: "value", value: true }] }));
	graph.connect(toggle, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(target.mode, 0);
	assert.equal(status(bypass), "ACTIVE (force true) -> 1 target");
});

// The Auto Bypass node inside a subgraph whose subgraph node sits in the root graph. The subgraph's inputs: image_in
// (the root loader wired into it), mode (a promoted widget), latent_in (the root sampler `outer` wired into it); its
// `outputs` outputs, the first `linkedOutputs` of them linked inside from the inner sampler.
function subgraphScene({ outputs = 0, linkedOutputs = outputs } = {}) {
	const root = new Graph();
	app.rootGraph = root;
	const sub = new Graph("sub");
	sub.inputs = [{ name: "image_in", type: "IMAGE" }, { name: "mode", type: "COMBO" }, { name: "latent_in", type: "LATENT" }];
	sub.outputs = Array.from({ length: outputs }, (_, i) => ({ name: `latent_${i}`, type: "LATENT" }));
	root.subgraphs.set(sub.id, sub);
	const loader = root.add(loadImage(""));
	const outer = root.add(sampler());
	const wrapper = root.add(new SubgraphNode(sub));
	wrapper.addInput("image_in", "IMAGE");
	wrapper.addInput("mode", "COMBO", { widget: { name: "mode" } });
	wrapper.addInput("latent_in", "LATENT");
	wrapper.addCustomWidget(widget({ type: "combo", name: "mode", value: "force_bypass" }));
	for (const output of sub.outputs) wrapper.addOutput(output.name, output.type);
	root.connect(loader, 0, wrapper, 0);
	root.connect(outer, 0, wrapper, 2);
	const target = sub.add(sampler());
	const bypass = sub.add(new AutoBypass());
	sub.connect(target, 0, bypass, TARGET_1);
	for (let i = 0; i < linkedOutputs; i++) sub.connectToOutput(target, 0, i);
	return { root, sub, loader, outer, wrapper, target, bypass };
}

// SubgraphNode.getInputLink(n) throws when n is at or past the subgraph's output count, gives the inner link into
// output n when that output is linked inside, and warns and gives null when it is not. The slots read here are the
// subgraph node's inputs 0 (image_in) and 2 (latent_in).
const SUBGRAPH_CASES = [
	["no outputs (its getInputLink would throw)", { outputs: 0 }],
	["outputs linked inside (its getInputLink would give an inner link)", { outputs: 3 }],
	["outputs not linked inside (its getInputLink would warn and give null)", { outputs: 3, linkedOutputs: 0 }],
];

for (const [label, shape] of SUBGRAPH_CASES) {
	test(`a source behind a subgraph input is found through the subgraph node's linked input: ${label}`, () => {
		const errors = captureErrors();
		const warnings = captureWarnings();
		const { sub, loader, bypass } = subgraphScene(shape);
		sub.connectFromInput(0, bypass, WATCH);
		bypass.evaluate();
		assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
		loader.widgets[0].value = "photo.png";
		bypass.evaluate();
		assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
		assert.deepEqual(errors, []);
		assert.deepEqual(warnings, []);
	});

	test(`a target behind a subgraph input is the node wired into the subgraph node's input: ${label}`, () => {
		const warnings = captureWarnings();
		const { sub, outer, target, bypass } = subgraphScene(shape);
		bypass.addInput("target_2", "*");
		sub.connectFromInput(2, bypass, TARGET_1 + 1);
		bypass.evaluate();
		assert.deepEqual(bypass.getTargets(), [target, outer]);
		assert.equal(outer.mode, 4);
		assert.equal(status(bypass), "BYPASS (watch not connected) -> 2 targets");
		assert.deepEqual(warnings, []);
	});
}

test("a mode behind a subgraph input whose outer slot is not linked comes from the promoted widget", () => {
	const { sub, loader, target, bypass } = subgraphScene();
	loader.widgets[0].value = "photo.png";
	sub.connectFromInput(0, bypass, WATCH);
	sub.connectFromInput(1, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "force_bypass", note: "" });
	bypass.evaluate();
	assert.equal(target.mode, 4);
	assert.equal(status(bypass), "BYPASS (mode force_bypass) -> 1 target");
});

// A subgraph node in `graph` with one LATENT output linked inside from a sampler; `widgets` its promoted widgets.
function subgraphNode(graph, widgets = []) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.outputs = [{ name: "LATENT", type: "LATENT" }];
	graph.subgraphs.set(sub.id, sub);
	const inner = sub.add(sampler());
	sub.connectToOutput(inner, 0, 0);
	const node = graph.add(new SubgraphNode(sub));
	node.addOutput("LATENT", "LATENT");
	for (const fields of widgets) node.addCustomWidget(widget(fields));
	return { node, inner, sub };
}

// The frontend's own Bypass and Mute set the selected node's mode only, and it leaves the body of a bypassed or muted
// subgraph node out of the prompt itself (executionUtil.ts graphToPrompt).
test("a subgraph node wired into a target slot is a target: its own mode is set, the nodes in its body keep theirs", () => {
	const warnings = captureWarnings();
	const graph = new Graph();
	app.rootGraph = graph;
	const { node, inner } = subgraphNode(graph);
	const bypass = graph.add(new AutoBypass());
	graph.connect(node, 0, bypass, TARGET_1);
	bypass.evaluate();
	assert.deepEqual(bypass.getTargets(), [node]);
	assert.deepEqual([node.mode, inner.mode], [4, 0]);
	assert.equal(status(bypass), "BYPASS (watch not connected) -> 1 target");
	assert.deepEqual(warnings, []);
});

// The nodes in a subgraph's body belong to the subgraph, which every instance of it shares.
test("a subgraph node target: the other instance of its subgraph and the modes the user set in the body stay", () => {
	const warnings = captureWarnings();
	const info = captureInfo();
	const graph = new Graph();
	app.rootGraph = graph;
	const { node: first, inner, sub } = subgraphNode(graph);
	const muted = sub.add(sampler());
	muted.mode = 2;
	const second = graph.add(new SubgraphNode(sub));
	second.addOutput("LATENT", "LATENT");
	const bypass = graph.add(new AutoBypass());
	graph.connect(first, 0, bypass, TARGET_1);
	const modes = () => [first.mode, second.mode, inner.mode, muted.mode];
	bypass.evaluate();
	assert.deepEqual(modes(), [4, 0, 0, 2]);
	bypass.modeWidget.value = "force_enable";
	bypass.evaluate();
	assert.deepEqual(modes(), [0, 0, 0, 2]);
	inner.mode = 4; // the user bypasses a node in the body while the targets are active
	bypass.evaluate();
	assert.deepEqual(modes(), [0, 0, 4, 2]);
	assert.deepEqual(info, []);
	assert.deepEqual(warnings, []);
});

// A root graph holding a subgraph whose body is one node made by `inner(sub)`, linked to the output IMAGE; an
// instance of it is both watched and target_1 of an Auto Bypass.
function watchedTarget(inner) {
	const graph = new Graph();
	app.rootGraph = graph;
	const sub = new Graph("sub_1");
	sub.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	const body = inner(sub);
	sub.connectToOutput(body, 0, 0);
	const node = instance(graph, sub);
	const bypass = graph.add(new AutoBypass());
	graph.connect(node, 0, bypass, WATCH);
	graph.connect(node, 0, bypass, TARGET_1);
	return { graph, node, body, bypass, modes: () => [node.mode, body.mode] };
}

// The owner's rule: a watched source bypassed or muted bypasses the targets. A target on the watch path does not exempt
// the nodes in its body.
test("a target on the watch path whose body the user bypasses whole: the target stays bypassed, the body as the user set it", () => {
	const info = captureInfo();
	const { node, body, bypass, modes } = watchedTarget((sub) => sub.add(loadImage("photo.png")));
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
	body.mode = 4;
	bypass.evaluate();
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (LoadImage bypassed) -> 1 target");
	assert.deepEqual(modes(), [4, 4]);
	body.mode = 0;
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
	assert.deepEqual(modes(), [0, 0]);
	assert.deepEqual(info, []);
});

// BCNodes 2.1.1's Auto Bypass never had a subgraph node as a target: a body bypassed whole in a saved workflow is read as
// it is, never switched on.
test("a self-target wrapper whose body the user bypassed, saved and reloaded: it stays BYPASS, the body is not switched on", () => {
	const info = captureInfo();
	const session = watchedTarget((sub) => sub.add(loadImage("photo.png")));
	session.bypass.evaluate();
	session.body.mode = 4;
	session.bypass.evaluate();
	const saved = session.modes();
	assert.deepEqual(saved, [4, 4]);
	// the reload: new nodes with the saved modes
	const { node, body, bypass, modes } = watchedTarget((sub) => sub.add(loadImage("photo.png")));
	[node.mode, body.mode] = saved;
	for (let tick = 0; tick < 2; tick++) {
		bypass.evaluate();
		assert.equal(status(bypass), "BYPASS (LoadImage bypassed) -> 1 target");
		assert.deepEqual(modes(), [4, 4]);
	}
	assert.deepEqual(info, []);
});

// A subgraph whose body holds a LoadImage linked to its output IMAGE. With `promoted`, the loader's image widget is
// promoted: its socket is linked to the subgraph's input `image`, and each instance keeps the value in its own `image`
// widget (the frontend's widget store); the loader's own widget keeps the value it had when promoted.
function loaderSubgraph(graph, { image = "", promoted = false } = {}) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.inputs = promoted ? [{ name: "image", type: "COMBO" }] : [];
	sub.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	const loader = sub.add(makeNode("LoadImage", {
		inputs: [["image", "COMBO", { widget: { name: "image" } }]],
		outputs: [["IMAGE", "IMAGE"]],
		widgets: [{ type: "combo", name: "image", value: image }],
	}));
	sub.connectToOutput(loader, 0, 0);
	if (promoted) sub.connectFromInput(0, loader, 0);
	return { sub, loader };
}

// An instance of `sub` in `graph`: an input per subgraph input, `image` the value of its promoted widget.
function instance(graph, sub, image) {
	const node = graph.add(new SubgraphNode(sub));
	for (const input of sub.inputs) node.addInput(input.name, input.type, input.type === "COMBO" ? { widget: { name: input.name } } : {});
	if (image !== undefined) node.addCustomWidget(widget({ type: "combo", name: "image", value: image }));
	for (const output of sub.outputs) node.addOutput(output.name, output.type);
	return node;
}

test("a subgraph node as the watched source is read through its body: the inner LoadImage's file widget", () => {
	const warnings = captureWarnings();
	const { graph, target, bypass } = scene("photo.png");
	const { sub, loader } = loaderSubgraph(graph);
	graph.connect(instance(graph, sub), 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	assert.equal(target.mode, 4);
	loader.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
	assert.equal(target.mode, 0);
	assert.deepEqual(warnings, []);
});

test("the watched subgraph node and the node in its body count with their own modes", () => {
	const { graph, bypass } = scene("");
	const { sub, loader } = loaderSubgraph(graph, { image: "photo.png" });
	const node = instance(graph, sub);
	graph.connect(node, 0, bypass, WATCH);
	loader.mode = 2;
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (LoadImage muted) -> 1 target");
	loader.mode = 0;
	node.mode = 4;
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (Subgraph bypassed) -> 1 target");
	node.mode = 0;
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

test("a promoted file widget is read on the watched subgraph node, the instance wired into watch", () => {
	const warnings = captureWarnings();
	const { graph, bypass } = scene("");
	const { sub } = loaderSubgraph(graph, { image: "stale.png", promoted: true });
	const empty = instance(graph, sub, "");
	const set = instance(graph, sub, "photo.png");
	graph.connect(set, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
	graph.connect(empty, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	assert.deepEqual(warnings, []);
});

test("a subgraph node in the watched subgraph's body is read through its own body", () => {
	const { graph, bypass } = scene("");
	const outer = new Graph("outer");
	outer.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(outer.id, outer);
	const { sub, loader } = loaderSubgraph(graph);
	outer.connectToOutput(instance(outer, sub), 0, 0);
	graph.connect(instance(graph, outer), 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	loader.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

test("an output the body passes straight through from an input is read from the source wired into that instance", () => {
	const { graph, bypass } = scene("");
	const sub = new Graph("through");
	sub.inputs = [{ name: "image_in", type: "IMAGE" }];
	sub.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	sub.passInputToOutput(0, 0);
	const first = instance(graph, sub);
	const second = instance(graph, sub);
	graph.connect(graph.add(loadImage("")), 0, first, 0);
	graph.connect(graph.add(loadImage("photo.png")), 0, second, 0);
	graph.connect(second, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
	graph.connect(first, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
});

test("a watched subgraph output not linked in the body gives no value: the targets are bypassed, nothing warned", () => {
	const warnings = captureWarnings();
	const { graph, bypass } = scene("");
	const sub = new Graph("unlinked");
	sub.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	sub.add(loadImage("photo.png"));
	graph.connect(instance(graph, sub), 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (watch source missing) -> 1 target");
	assert.deepEqual(warnings, []);
});

// The frontend's PrimitiveNode (extensions/core/widgetInputs.ts): a virtual node with no input whose one widget is
// the value; the frontend copies it into the widget it is linked to.
function primitive(graph, type, fields) {
	const node = graph.add(makeNode("PrimitiveNode", { outputs: [[type, type]], widgets: [{ name: "value", ...fields }] }));
	node.isVirtualNode = true;
	return node;
}

test("force: a PrimitiveNode wired into it resolves to its value", () => {
	const { graph, loader, target, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const toggle = primitive(graph, "BOOLEAN", { type: "toggle", value: false });
	graph.connect(toggle, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(target.mode, 4);
	assert.equal(status(bypass), "BYPASS (force false) -> 1 target");
});

test("mode: a PrimitiveNode wired into it gives its value", () => {
	const { graph, bypass } = scene("");
	const mode = primitive(graph, "COMBO", { type: "combo", value: "force_enable" });
	graph.connect(mode, 0, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "force_enable", note: "" });
});

// A node of `type` in `graph` whose widget ([widgetType, name, value]) has a socket, with one output of `socket` type.
function socketNode(graph, type, [widgetType, name, value], socket) {
	return graph.add(makeNode(type, {
		inputs: [[name, socket, { widget: { name } }]],
		outputs: [[socket, socket]],
		widgets: [{ type: widgetType, name, value }],
	}));
}

// A node that makes a value of `type` at run time: no widget to read.
const runTime = (graph, type) => graph.add(makeNode(`Make${type}`, { outputs: [[type, type]] }));

// A widget whose socket is linked is replaced in the prompt by what the link resolves to (executionUtil.ts
// graphToPrompt); a PrimitiveNode copies its value into the widget it is linked to (widgetInputs.ts applyToGraph).
test("force: a BOOL constant whose value socket is linked from a node that makes it at run time is unresolved", () => {
	const { graph, loader, target, bypass } = scene("");
	graph.connect(loader, 0, bypass, WATCH);
	const constant = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", true], "BOOLEAN");
	graph.connect(runTime(graph, "BOOLEAN"), 0, constant, 0);
	graph.connect(constant, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force unresolved, image empty) -> 1 target");
	assert.equal(target.mode, 4);
});

test("force: a BOOL constant whose value socket is linked from a PrimitiveNode gives the PrimitiveNode's value", () => {
	const { graph, loader, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const constant = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", true], "BOOLEAN");
	graph.connect(primitive(graph, "BOOLEAN", { type: "toggle", value: false }), 0, constant, 0);
	graph.connect(constant, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force false) -> 1 target");
});

test("mode: a mode widget whose socket is linked from a node that makes it at run time gives no mode; the status says so", () => {
	const { graph, target, bypass } = scene("");
	const constant = socketNode(graph, "ModeConstant", ["combo", "value", "force_bypass"], "COMBO");
	graph.connect(runTime(graph, "COMBO"), 0, constant, 0);
	graph.connect(constant, 0, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "auto", note: "mode unresolved, " });
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (mode unresolved, watch not connected) -> 1 target");
	bypass.modeWidget.value = "force_enable";
	assert.deepEqual(bypass.readMode(), { mode: "force_enable", note: "mode unresolved, " });
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (mode unresolved, mode force_enable) -> 1 target");
	assert.equal(target.mode, 0);
});

test("mode unresolved and force: both notes in the status, force decides", () => {
	const { graph, bypass } = scene("");
	graph.connect(runTime(graph, "COMBO"), 0, bypass, MODE);
	graph.connect(primitive(graph, "BOOLEAN", { type: "toggle", value: true }), 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (mode unresolved, force true) -> 1 target");
	graph.connect(runTime(graph, "BOOLEAN"), 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (mode unresolved, force unresolved, watch not connected) -> 1 target");
});

test("watch: a file widget whose socket is linked from a node that makes it at run time is unresolved, not empty", () => {
	const { graph, target, bypass } = scene("");
	const loader = socketNode(graph, "LoadImage", ["combo", "image", ""], "COMBO");
	graph.connect(runTime(graph, "COMBO"), 0, loader, 0);
	graph.connect(loader, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image unresolved) -> 1 target");
	assert.equal(target.mode, 0);
});

test("watch: a promoted file widget whose slot on the subgraph node is linked from a node that makes it at run time is unresolved", () => {
	const { graph, bypass } = scene("");
	const { sub } = loaderSubgraph(graph, { image: "", promoted: true });
	const node = instance(graph, sub, "");
	graph.connect(runTime(graph, "COMBO"), 0, node, 0);
	graph.connect(node, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image unresolved) -> 1 target");
});

// A link that resolves to nothing leaves the widget's own value in the prompt (ExecutableNodeDTO resolveOutput: a
// virtual node without a linked input gives nothing).
test("watch: a file widget whose socket is linked from a Reroute fed by nothing keeps its own value", () => {
	const { graph, bypass } = scene("");
	const loader = socketNode(graph, "LoadImage", ["combo", "image", ""], "COMBO");
	graph.connect(graph.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "*"]] })), 0, loader, 0);
	graph.connect(loader, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	loader.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

// applyFirstWidgetValueToGraph (widgetValuePropagation.ts) copies a PrimitiveNode's value only into the widgets of the
// inputs its own links go into, and the link through the Reroute resolves to nothing (a PrimitiveNode has no input):
// the prompt keeps the widget's own value.
test("watch: a file widget whose socket is linked from a PrimitiveNode behind a Reroute keeps its own value", () => {
	const { graph, bypass } = scene("");
	const loader = socketNode(graph, "LoadImage", ["combo", "image", ""], "COMBO");
	const reroute = graph.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "*"]] }));
	graph.connect(primitive(graph, "COMBO", { type: "combo", value: "photo.png" }), 0, reroute, 0);
	graph.connect(reroute, 0, loader, 0);
	graph.connect(loader, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	loader.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

// Core's primitive nodes (comfy_extras/nodes_primitive.py: Text, Text (Multiline), Int, Float, Boolean) give their
// `value` widget as their output.
test("force: a BOOL constant whose value socket is linked from another of core's constants gives that one's value; muted, none", () => {
	const { graph, loader, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const first = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", false], "BOOLEAN");
	const second = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", true], "BOOLEAN");
	graph.connect(first, 0, second, 0);
	graph.connect(second, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force false) -> 1 target");
	first.mode = 2; // a muted node gives no output
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (force unresolved, image set) -> 1 target");
});

test("force: two BOOL constants whose value sockets are linked from each other are unresolved, the walk stops", () => {
	const { graph, loader, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const first = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", false], "BOOLEAN");
	const second = socketNode(graph, "PrimitiveBoolean", ["toggle", "value", false], "BOOLEAN");
	graph.connect(first, 0, second, 0);
	graph.connect(second, 0, first, 0);
	graph.connect(second, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (force unresolved, image set) -> 1 target");
});

test("watch: a file widget whose socket is linked from core's Text constant is read through it", () => {
	const { graph, bypass } = scene("");
	const loader = socketNode(graph, "LoadImage", ["combo", "image", "stale.png"], "COMBO");
	const text = socketNode(graph, "PrimitiveString", ["text", "value", ""], "STRING");
	graph.connect(text, 0, loader, 0);
	graph.connect(loader, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
	text.widgets[0].value = "photo.png";
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
});

// An instance of `sub` in `graph` whose promoted widgets are `widgets` ([type, name, value]), each on the input of its
// name; an input per subgraph input and an output per subgraph output.
function instanceWith(graph, sub, widgets) {
	const node = graph.add(new SubgraphNode(sub));
	for (const input of sub.inputs) {
		const promoted = widgets.some(([, name]) => name === input.name);
		node.addInput(input.name, input.type, promoted ? { widget: { name: input.name } } : {});
	}
	for (const [type, name, value] of widgets) node.addCustomWidget(widget({ type, name, value }));
	for (const output of sub.outputs) node.addOutput(output.name, output.type);
	return node;
}

// A node of `type` in `sub`'s body whose widget ([widgetType, name, value]) is promoted: its socket is linked to a
// subgraph input of the widget's name, added for it. The node keeps the value it had when promoted.
function promotedNode(sub, type, [widgetType, name, value], outputs = []) {
	const socket = widgetType === "toggle" ? "BOOLEAN" : "COMBO";
	sub.inputs.push({ name, type: socket });
	const node = sub.add(makeNode(type, { inputs: [[name, socket, { widget: { name } }]], outputs, widgets: [{ type: widgetType, name, value }] }));
	sub.connectFromInput(sub.inputs.length - 1, node, 0);
	return node;
}

// A subgraph in `graph` with one output of `type`, made in the body by whatever the test links to it. Its first input
// is a promoted widget of a node in the body that feeds no output: the subgraph node carries it, but it is not the value.
function outputSubgraph(graph, type, unrelated) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.outputs = [{ name: type, type }];
	graph.subgraphs.set(sub.id, sub);
	promotedNode(sub, "Consumer", unrelated);
	return sub;
}

test("force from a subgraph node is the node in its body that makes the output: made at run time, it is unresolved", () => {
	const { graph, loader, target, bypass } = scene("");
	graph.connect(loader, 0, bypass, WATCH);
	const sub = outputSubgraph(graph, "BOOLEAN", ["toggle", "enabled", true]);
	sub.connectToOutput(sub.add(makeNode("IsMaskEmpty", { outputs: [["BOOLEAN", "BOOLEAN"]] })), 0, 0);
	graph.connect(instanceWith(graph, sub, [["toggle", "enabled", true]]), 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force unresolved, image empty) -> 1 target");
	assert.equal(target.mode, 4);
});

test("force from a subgraph node: the toggle of the node in its body that makes the output, promoted, read per instance", () => {
	const { graph, loader, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const sub = outputSubgraph(graph, "BOOLEAN", ["toggle", "enabled", true]);
	sub.connectToOutput(promotedNode(sub, "PrimitiveBoolean", ["toggle", "value", true], [["BOOLEAN", "BOOLEAN"]]), 0, 0);
	const off = instanceWith(graph, sub, [["toggle", "enabled", true], ["toggle", "value", false]]);
	const on = instanceWith(graph, sub, [["toggle", "enabled", false], ["toggle", "value", true]]);
	graph.connect(off, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force false) -> 1 target");
	graph.connect(on, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (force true) -> 1 target");
});

test("mode from a subgraph node: the widget of the node in its body that makes the output, promoted, read per instance", () => {
	const { graph, bypass } = scene("");
	const sub = outputSubgraph(graph, "COMBO", ["combo", "choice", "force_bypass"]);
	sub.connectToOutput(promotedNode(sub, "ModeConstant", ["combo", "value", "auto"], [["COMBO", "COMBO"]]), 0, 0);
	const enable = instanceWith(graph, sub, [["combo", "choice", "force_bypass"], ["combo", "value", "force_enable"]]);
	const other = instanceWith(graph, sub, [["combo", "choice", "force_bypass"], ["combo", "value", "not a mode"]]);
	graph.connect(enable, 0, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "force_enable", note: "" });
	graph.connect(other, 0, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "auto", note: "mode unresolved, " });
});

// Two instances of one subgraph, the other one's output wired into the watched one's `first`. Reading the body node's
// `first` walks out to the other instance and back into the body; its `value` still leads out to the watched instance.
test("mode from a subgraph node: a widget read through another instance of the same subgraph leaves the next widget's instance", () => {
	const { graph, bypass } = scene("");
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.inputs = [{ name: "first", type: "COMBO" }, { name: "value", type: "COMBO" }];
	sub.outputs = [{ name: "COMBO", type: "COMBO" }];
	graph.subgraphs.set(sub.id, sub);
	const constant = sub.add(makeNode("ModeConstant", {
		inputs: [["first", "COMBO", { widget: { name: "first" } }], ["value", "COMBO", { widget: { name: "value" } }]],
		outputs: [["COMBO", "COMBO"]],
		widgets: [{ type: "combo", name: "first", value: "auto" }, { type: "combo", name: "value", value: "auto" }],
	}));
	sub.connectFromInput(0, constant, 0);
	sub.connectFromInput(1, constant, 1);
	sub.connectToOutput(constant, 0, 0);
	const watched = instanceWith(graph, sub, [["combo", "value", "force_enable"]]);
	const other = instanceWith(graph, sub, [["combo", "value", "force_bypass"]]);
	graph.connect(other, 0, watched, 0);
	graph.connect(watched, 0, bypass, MODE);
	assert.deepEqual(bypass.readMode(), { mode: "force_enable", note: "" });
});

// ExecutableNodeDTO.resolvePassThroughOutput: an output passed straight through from an input not linked outside gives
// the value of the widget promoted to that input, as mode reads it.
test("force from a subgraph node whose output passes straight through from an input with a promoted toggle: that instance's toggle", () => {
	const { graph, loader, bypass } = scene("photo.png");
	graph.connect(loader, 0, bypass, WATCH);
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.outputs = [{ name: "BOOLEAN", type: "BOOLEAN" }];
	graph.subgraphs.set(sub.id, sub);
	promotedNode(sub, "Consumer", ["toggle", "value", true]);
	sub.passInputToOutput(0, 0);
	const off = instanceWith(graph, sub, [["toggle", "value", false]]);
	const on = instanceWith(graph, sub, [["toggle", "value", true]]);
	graph.connect(off, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (force false) -> 1 target");
	graph.connect(on, 0, bypass, FORCE);
	bypass.evaluate();
	assert.equal(status(bypass), "ACTIVE (force true) -> 1 target");
});

// A subgraph in `graph` with one IMAGE input and one IMAGE output; `forward(sub)` links the input to the output.
function forwardSubgraph(graph, forward) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.inputs = [{ name: "image_in", type: "IMAGE" }];
	sub.outputs = [{ name: "IMAGE", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	forward(sub);
	return sub;
}

// The nodes in a subgraph's body are shared by every instance, so the walk reaches the same node once per instance.
// Frontend 1.59.15 itself cannot build a prompt from these graphs: its own walk keys a node in a body by the subgraph's
// id and the node's (ExecutableNodeDTO resolveOutput), not by the instance, so the second instance reaches a key the first
// one left and graphToPrompt stops with a RecursionError. Auto Bypass still reads each instance.
const FORWARDS = [
	["a pass-through node", (graph) => (sub) => {
		const reroute = sub.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "*"]] }));
		sub.connectFromInput(0, reroute, 0);
		sub.connectToOutput(reroute, 0, 0);
	}],
	["a subgraph node", (graph) => (sub) => {
		const nested = instance(sub, forwardSubgraph(graph, (inner) => inner.passInputToOutput(0, 0)));
		sub.connectFromInput(0, nested, 0);
		sub.connectToOutput(nested, 0, 0);
	}],
];

for (const [label, forward] of FORWARDS) {
	test(`chained instances of one subgraph whose body forwards its input through ${label}: the walk goes through each`, () => {
		const warnings = captureWarnings();
		const { graph, loader, bypass } = scene("photo.png");
		const sub = forwardSubgraph(graph, forward(graph));
		const first = instance(graph, sub);
		const second = instance(graph, sub);
		graph.connect(loader, 0, second, 0);
		graph.connect(second, 0, first, 0);
		graph.connect(first, 0, bypass, WATCH);
		bypass.evaluate();
		assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
		loader.widgets[0].value = "";
		bypass.evaluate();
		assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
		assert.deepEqual(warnings, []);
	});
}

// A subgraph in `graph` with two lanes: each output passed straight through from the input of its index.
function busSubgraph(graph) {
	const sub = new Graph(`sub_${graph.subgraphs.size + 1}`);
	sub.inputs = [{ name: "in_0", type: "IMAGE" }, { name: "in_1", type: "IMAGE" }];
	sub.outputs = [{ name: "out_0", type: "IMAGE" }, { name: "out_1", type: "IMAGE" }];
	graph.subgraphs.set(sub.id, sub);
	sub.passInputToOutput(0, 0);
	sub.passInputToOutput(1, 1);
	return sub;
}

// What links one output of `from` to one input of `to` in `graph`: [label, link(graph, from, fromSlot, to, toSlot)].
const LANE_LINKS = [
	["a pass-through node", (graph, from, fromSlot, to, toSlot) => {
		const reroute = graph.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "*"]] }));
		graph.connect(from, fromSlot, reroute, 0);
		graph.connect(reroute, 0, to, toSlot);
	}],
	["a subgraph node that passes its input through", (graph, from, fromSlot, to, toSlot) => {
		const through = instance(graph, forwardSubgraph(graph, (sub) => sub.passInputToOutput(0, 0)));
		graph.connect(from, fromSlot, through, 0);
		graph.connect(through, 0, to, toSlot);
	}],
];

// The frontend keys its own guard by node and slot (ExecutableNodeDTO: [I]slot / [O]slot), so it resolves this chain.
for (const [label, link] of LANE_LINKS) {
	test(`one subgraph node reached again through another output (${label}) is not a cycle`, () => {
		const warnings = captureWarnings();
		const { graph, loader, bypass } = scene("photo.png");
		const bus = instance(graph, busSubgraph(graph));
		graph.connect(loader, 0, bus, 1);
		link(graph, bus, 1, bus, 0);
		graph.connect(bus, 0, bypass, WATCH);
		bypass.evaluate();
		assert.equal(status(bypass), "ACTIVE (image set) -> 1 target");
		loader.widgets[0].value = "";
		bypass.evaluate();
		assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
		assert.deepEqual(warnings, []);
	});
}

test("a subgraph node fed by its own output: the walk stops, watch source missing", () => {
	const { graph, bypass } = scene("");
	const node = instance(graph, forwardSubgraph(graph, (sub) => sub.passInputToOutput(0, 0)));
	graph.connect(node, 0, node, 0);
	graph.connect(node, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (watch source missing) -> 1 target");
});

test("a virtual node that forwards its input (a Set/Get pair's node, not a Reroute by name) is followed", () => {
	const { graph, loader, bypass } = scene("");
	const forward = graph.add(makeNode("SetNode", { inputs: [["IMAGE", "IMAGE"]], outputs: [["*", "*"]] }));
	forward.isVirtualNode = true;
	graph.connect(loader, 0, forward, 0);
	graph.connect(forward, 0, bypass, WATCH);
	bypass.evaluate();
	assert.equal(status(bypass), "BYPASS (image empty) -> 1 target");
});
