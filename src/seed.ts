import type { ComfyApi, IBaseWidget, LGraph, LGraphNode, TWidgetValue } from "@comfyorg/comfyui-frontend-types";
import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";

// Seed — the seed widget plus three buttons:
//   🎲 Randomize Each Time      sets the widget to -1
//   🎲 New Fixed Random         writes a concrete random seed into the widget
//   ♻️ (Use Last Queued Seed)   puts the seed of the last queued run back
//
// -1 never reaches the server from here: right before a prompt is sent, every
// BC_Seed at -1 is swapped for a fresh seed in both the API prompt and the
// workflow copy that ends up in image metadata. The widget itself stays -1.
//
// The prompt and the workflow are read as `unknown` and narrowed where they are read.

const NODE_TYPE = "BC_Seed";
const RANDOM = -1;
const RANDOM_MAX = Number.MAX_SAFE_INTEGER; // 2**53 - 1: exact in JavaScript and in the metadata
const LAST_LABEL = "♻️ (Use Last Queued Seed)";

const randomSeed = () => Math.floor(Math.random() * RANDOM_MAX);

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
// What a widget can hold: any value a prompt's JSON can carry.
const isWidgetValue = (value: unknown): value is TWidgetValue =>
	value == null || ["string", "number", "boolean", "object"].includes(typeof value);

// A seed node's buttons and the seed of the last run that queued it.
type SeedState = { widget: IBaseWidget; lastButton: IBaseWidget; lastSeed: unknown };
const seeds = new WeakMap<LGraphNode, SeedState>();

// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------

function allGraphs(): LGraph[] {
	const root = app.rootGraph ?? app.graph?.rootGraph ?? app.graph;
	if (!root) return [];
	const graphs = [root];
	if (root.subgraphs?.values) for (const sg of root.subgraphs.values()) graphs.push(sg);
	return graphs;
}

// Prompt ids of nodes inside subgraphs look like "outer:inner"; the canvas
// node is the inner one, shared by every instance of that subgraph.
function canvasNode(promptId: string): LGraphNode | null {
	const wanted = String(promptId).split(":").pop();
	for (const g of allGraphs()) {
		const node = g.nodes.find((n) => String(n.id) === wanted);
		if (node?.type === NODE_TYPE) return node;
	}
	return null;
}

function workflowNode(workflow: unknown, promptId: string): Record<string, unknown> | null {
	const wanted = String(promptId).split(":").pop();
	const definitions = isRecord(workflow) ? workflow.definitions : undefined;
	const subgraphs = isRecord(definitions) ? definitions.subgraphs : undefined;
	const inner: unknown[] = Array.isArray(subgraphs) ? subgraphs : [];
	const graphs = [workflow, ...inner];
	for (const g of graphs) {
		const nodes = isRecord(g) ? g.nodes : undefined;
		const node: unknown = (Array.isArray(nodes) ? nodes : []).find(
			(n: unknown) => isRecord(n) && String(n.id) === wanted,
		);
		if (isRecord(node)) return node;
	}
	return null;
}

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

function setLastButton(node: LGraphNode, state: SeedState, seed: unknown): void {
	const b = state.lastButton;
	if (seed === undefined || seed === state.widget.value) {
		b.label = LAST_LABEL;
		b.disabled = true;
	} else {
		b.label = `♻️ ${typeof seed === "number" ? seed : JSON.stringify(seed)}`;
		b.disabled = false;
	}
	node.setDirtyCanvas?.(true, false);
}

function setup(node: LGraphNode): void {
	const widget = node.widgets?.find((w) => w.name === "seed");
	if (!widget) return;
	const widgets = node.widgets ?? [];
	// Older frontends add a control_after_generate combo for any input named
	// "seed" regardless of the node def; the buttons replace it.
	const control = widgets.findIndex((w) => w.name === "control_after_generate");
	if (control >= 0) widgets.splice(control, 1);

	const uiOnly = (w: IBaseWidget) => {
		w.serialize = false;
		w.options = w.options ?? {};
		w.options.serialize = false;
		return w;
	};
	const randomize = uiOnly(
		node.addWidget("button", "randomize_each_time", undefined, () => {
			widget.value = RANDOM;
			setLastButton(node, state, state.lastSeed);
		}),
	);
	randomize.label = "🎲 Randomize Each Time";
	const fixed = uiOnly(
		node.addWidget("button", "new_fixed_random", undefined, () => {
			widget.value = randomSeed();
			setLastButton(node, state, state.lastSeed);
		}),
	);
	fixed.label = "🎲 New Fixed Random";
	const last = uiOnly(
		node.addWidget("button", "use_last_seed", undefined, () => {
			const seed = state.lastSeed;
			if (seed === undefined) return;
			if (isWidgetValue(seed)) widget.value = seed;
			setLastButton(node, state, seed);
		}),
	);
	const state: SeedState = { widget, lastButton: last, lastSeed: undefined };
	seeds.set(node, state);
	setLastButton(node, state, undefined);
	node.setSize(node.computeSize());
}

// ---------------------------------------------------------------------------
// Prompt rewrite
// ---------------------------------------------------------------------------

function rewriteSeeds(data: unknown): void {
	const output = isRecord(data) ? data.output : undefined;
	if (!isRecord(output)) return;
	for (const [id, entry] of Object.entries(output)) {
		if (!isRecord(entry) || entry.class_type !== NODE_TYPE) continue;
		const inputs = entry.inputs;
		if (!isRecord(inputs) || !("seed" in inputs)) continue;
		const node = canvasNode(id);
		const original = inputs.seed;
		let seed = original;
		if (original === RANDOM) {
			seed = randomSeed();
			inputs.seed = seed;
			const wnode = workflowNode(isRecord(data) ? data.workflow : undefined, id);
			if (wnode) {
				if (Array.isArray(wnode.widgets_values)) {
					wnode.widgets_values = wnode.widgets_values.map((v: unknown) => (v === RANDOM ? seed : v));
				}
				const named = wnode.widgets_values_named;
				if (isRecord(named) && named.seed === RANDOM) {
					named.seed = seed;
				}
			}
		}
		const state = node && seeds.get(node);
		if (node && state) {
			state.lastSeed = seed;
			setLastButton(node, state, seed);
		}
	}
}

// The API call chained here, typed as a function property rather than a method: the original is read apart from
// the api and called on it with apply, which the lint (unbound-method) cannot see for a method.
type Queue = { queuePrompt: ComfyApi["queuePrompt"] };

app.registerExtension({
	name: "BCNodes.Seed",

	setup() {
		const target: Queue = api;
		const original = target.queuePrompt;
		target.queuePrompt = function (this: ComfyApi, number, data, ...rest) {
			try {
				rewriteSeeds(data);
			} catch (e) {
				console.error("[BCNodes] Seed: could not rewrite seeds", e);
			}
			return original.call(this, number, data, ...rest);
		};
	},

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;
		type Hooks = { onNodeCreated?: LGraphNode["onNodeCreated"] };
		const proto: Hooks = nodeType.prototype;
		const onNodeCreated = proto.onNodeCreated;
		proto.onNodeCreated = function (this: LGraphNode) {
			const r = onNodeCreated?.apply(this);
			try {
				setup(this);
			} catch (e) {
				console.error("[BCNodes]", e);
			}
			return r;
		};
	},
});
