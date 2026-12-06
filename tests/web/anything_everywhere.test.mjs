// web/js/anything_everywhere.js under the frontend stand-ins (stand_ins.mjs): the node's own slots (fixInputs,
// isEmptySlot), its sources (collectSources) and the free inputs it reaches (isFreeInput) are read through the
// public connection API (slot.isConnected, getInputLink), never input.link or graph.links, and its settings through
// app.extensionManager.setting. The connections are cached for 100 ms; an invalidation drops the cache whatever the
// clock says. A source it cannot resolve (a subgraph or virtual node) is warned about once per link, not at every
// rebuild. Run from the repo root: node --test "tests/web/*.test.mjs"
import assert from "node:assert/strict";
import { test } from "node:test";

import { Graph, SubgraphNode, app, captureErrors, captureWarnings, extensions, load, makeNode, nodeType, recordingContext, settings } from "./stand_ins.mjs";

await load("anything_everywhere.js");
const extension = extensions.find((e) => e.name === "BCNodes.AnythingEverywhere");
const Everywhere = nodeType("BC_AnythingEverywhere");
const KSampler = nodeType("KSampler");

let fullPrompt = {};
app.graphToPrompt = async () => ({ output: structuredClone(fullPrompt), workflow: {} });
extension.setup();

// A loader feeding an Anything Everywhere node; a sampler with a free model input, a linked one, a widget socket.
function workflow({ freeSlots = ["anything11", "anything12"] } = {}) {
	const graph = new Graph();
	app.rootGraph = graph;
	const loader = graph.add(makeNode("CheckpointLoader", { outputs: [["MODEL", "MODEL"], ["CLIP", "CLIP"]] }));
	const everywhere = graph.add(makeNode("BC_AnythingEverywhere", { inputs: [["anything", "*"], ...freeSlots.map((n) => [n, "*"])] }, Everywhere));
	everywhere.properties = { title_regex: "", input_regex: "" };
	graph.connect(loader, 0, everywhere, 0);
	const sampler = graph.add(makeNode("KSampler", {
		inputs: [["model", "MODEL"], ["clip", "CLIP"], ["seed", "INT", { widget: { name: "seed" } }], ["latent", "LATENT"]],
	}, KSampler));
	graph.connect(loader, 1, sampler, 1);
	fullPrompt = { [sampler.id]: { class_type: "KSampler", inputs: { clip: [String(loader.id), 1], seed: 5 } } };
	return { graph, loader, everywhere, sampler };
}

test("fixInputs: a linked slot takes its link's type, one free slot stays at the bottom", () => {
	const errors = captureErrors();
	const { everywhere } = workflow();
	extension.afterConfigureGraph();
	assert.deepEqual(errors, []);
	assert.deepEqual(everywhere.inputs.map((i) => [i.name, i.type, i.label]), [["anything", "MODEL", "MODEL"], ["anything12", "*", "anything"]]);
});

test("fixInputs: a free slot is added when every slot is linked", () => {
	const errors = captureErrors();
	const { everywhere } = workflow({ freeSlots: [] });
	extension.afterConfigureGraph();
	assert.deepEqual(errors, []);
	assert.deepEqual(everywhere.inputs.map((i) => i.name), ["anything", "anything11"]);
});

test("the prompt: every free input of the source's type is filled, linked inputs and widget sockets are not", async () => {
	const errors = captureErrors();
	const { loader, sampler } = workflow();
	extension.afterConfigureGraph();
	const { output } = await app.graphToPrompt();
	assert.deepEqual(errors, []);
	assert.deepEqual(output[sampler.id].inputs, { clip: [String(loader.id), 1], seed: 5, model: [String(loader.id), 0] });
});

test("the canvas: a ring on a fed input, a dot on a free one, nothing on linked inputs or widget sockets", () => {
	const errors = captureErrors();
	settings["BCNodes.AnythingEverywhere.Highlight"] = true;
	const { sampler } = workflow();
	extension.afterConfigureGraph();
	const { ctx, calls } = recordingContext();
	LGraphCanvas.prototype.drawNode.call(new LGraphCanvas(), sampler, ctx);
	assert.deepEqual(errors, []);
	// model (slot 0) fed: rings of 6 and 5; latent (slot 3) free: a dot of 3
	assert.deepEqual(calls.filter(([m]) => m === "arc").map(([, x, y, r]) => [y, r]), [[10, 6], [10, 5], [70, 3]]);
});

test("the canvas follows the Highlight setting read from app.extensionManager.setting", () => {
	const errors = captureErrors();
	settings["BCNodes.AnythingEverywhere.Highlight"] = false;
	const { sampler } = workflow();
	extension.afterConfigureGraph();
	const { ctx, calls } = recordingContext();
	LGraphCanvas.prototype.drawNode.call(new LGraphCanvas(), sampler, ctx);
	settings["BCNodes.AnythingEverywhere.Highlight"] = true;
	assert.deepEqual(errors, []);
	assert.deepEqual(calls.filter(([m]) => m === "arc"), []);
});

test("the phantom links follow the Show links setting", () => {
	const errors = captureErrors();
	settings["BCNodes.AnythingEverywhere.ShowLinks"] = 4; // all on
	const { graph } = workflow();
	extension.afterConfigureGraph();
	const canvas = new LGraphCanvas();
	const links = [];
	Object.assign(canvas, { graph, renderLink: (...args) => links.push(args), default_link_color: "#fff" });
	const { ctx } = recordingContext();
	LGraphCanvas.prototype.drawConnections.call(canvas, ctx);
	assert.deepEqual(errors, []);
	assert.equal(links.length, 1);
	settings["BCNodes.AnythingEverywhere.ShowLinks"] = 0; // all off
	links.length = 0;
	LGraphCanvas.prototype.drawConnections.call(canvas, ctx);
	assert.equal(links.length, 0);
});

// The circles drawn on the sampler: [y, radius].
function circles(sampler) {
	const { ctx, calls } = recordingContext();
	LGraphCanvas.prototype.drawNode.call(new LGraphCanvas(), sampler, ctx);
	return calls.filter(([m]) => m === "arc").map(([, x, y, r]) => [y, r]);
}

// performance.now() pinned for `run`.
function at(clock, run) {
	const now = performance.now;
	performance.now = () => clock.ms;
	try {
		return run();
	} finally {
		performance.now = now;
	}
}

test("an invalidated cache is rebuilt on the next draw, even in a page's first 100 ms", () => {
	const errors = captureErrors();
	settings["BCNodes.AnythingEverywhere.Highlight"] = true;
	at({ ms: 50 }, () => {
		const { sampler } = workflow();
		extension.afterConfigureGraph();
		assert.deepEqual(circles(sampler), [[10, 6], [10, 5], [70, 3]]);
	});
	assert.deepEqual(errors, []);
});

test("a filled cache is reused for 100 ms, then rebuilt", () => {
	settings["BCNodes.AnythingEverywhere.Highlight"] = true;
	const clock = { ms: 1000 };
	at(clock, () => {
		const { graph, loader, sampler } = workflow();
		extension.afterConfigureGraph();
		assert.deepEqual(circles(sampler), [[10, 6], [10, 5], [70, 3]]);
		graph.connect(loader, 0, sampler, 0); // no connection callback runs here, so nothing invalidates
		clock.ms = 1099;
		assert.deepEqual(circles(sampler), [[10, 6], [10, 5], [70, 3]]);
		clock.ms = 1100;
		assert.deepEqual(circles(sampler), [[70, 3]]);
	});
});

test("a source from a subgraph or virtual node is warned about once per link, not at every cache rebuild", () => {
	const warnings = captureWarnings();
	settings["BCNodes.AnythingEverywhere.Highlight"] = true;
	const clock = { ms: 5000 };
	at(clock, () => {
		const { graph, everywhere, sampler } = workflow({ freeSlots: ["anything11", "anything12", "anything13"] });
		const subgraphNode = graph.add(new SubgraphNode(new Graph("sub")));
		subgraphNode.addOutput("LATENT", "LATENT");
		const reroute = graph.add(makeNode("Reroute", { inputs: [["", "*"]], outputs: [["", "CLIP"]] }));
		reroute.isVirtualNode = true;
		graph.connect(subgraphNode, 0, everywhere, 1);
		graph.connect(reroute, 0, everywhere, 2);
		extension.afterConfigureGraph();
		for (let rebuild = 0; rebuild < 3; rebuild++) {
			circles(sampler);
			clock.ms += 100;
		}
		extension.afterConfigureGraph(); // invalidates the cache
		circles(sampler);
	});
	assert.deepEqual(warnings, [
		"[BCNodes] Anything Everywhere #2: sources from subgraph or virtual nodes are not supported (anything11 from node #4)",
		"[BCNodes] Anything Everywhere #2: sources from subgraph or virtual nodes are not supported (anything12 from node #5)",
	]);
});
