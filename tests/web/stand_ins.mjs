// Stand-ins for the ComfyUI frontend surfaces the web/js modules use (frontend 1.59.15), for node --test.
// The deprecated and internal reads throw: an input slot's `link` and an output slot's `links` (read, written or
// tested with `in`), a widget's `inputEl`, a graph's `links`, `_links`, `_nodes` and `_groups`, `app.graph`, and an
// import of a frontend module other than scripts/app.js and scripts/api.js. Nodes implement the public slot and
// widget API the frontend documents (its docs/extensions/connection-callbacks-migration.md and widgets-migration.md):
// isInputConnected, getInputLink (a NullGraphError without a graph), isOutputConnected, getOutputNodes,
// slot.isConnected, getWidgetFromSlot, getSlotFromWidget, removeWidget (each removed widget recorded in `removedWidgets`) and addDOMWidget (its value
// registered in `store` when it is added, as the widget store does, the Vue renderer reads it there; the node's
// onAdded, onRemoved and onResize chained once per DOM widget, as domWidget.ts addWidget does). SubgraphNode copies
// 1.59.15's subgraph node, whose getInputLink means something else. Not a test file: the *.test.mjs files import it.
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const webJs = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "web", "js");

class NullGraphError extends Error {}

function banned(what) {
	throw new Error(`deprecated or internal read: ${what}`);
}

// ---------------------------------------------------------------------------
// Loading a web/js module
// ---------------------------------------------------------------------------

// The module's source as a data: URL: its app and api imports pointed at the stand-ins, its own relative imports
// loaded the same way. Any other frontend import is an error.
function moduleUrl(name) {
	const source = readFileSync(join(webJs, name), "utf8")
		.replace(/^import \{ app \} from "\.\.\/\.\.\/\.\.\/scripts\/app\.js";$/m, "const app = globalThis.__bcnodesApp;")
		.replace(/^import \{ api \} from "\.\.\/\.\.\/\.\.\/scripts\/api\.js";$/m, "const api = globalThis.__bcnodesApi;")
		.replace(/from "\.\/([\w.]+\.js)"/g, (_, file) => `from "${moduleUrl(file)}"`);
	const internal = /from "\.\.\/\.\.\/\.\.\/scripts\/[^"]+"/.exec(source);
	if (internal) throw new Error(`${name} imports an internal frontend module: ${internal[0]}`);
	// Stack traces name the file instead of printing the whole data: URL.
	return `data:text/javascript,${encodeURIComponent(`${source}\n//# sourceURL=web/js/${name}`)}`;
}

export const load = (name) => import(moduleUrl(name));

// ---------------------------------------------------------------------------
// Slots, links, graphs, nodes, widgets
// ---------------------------------------------------------------------------

// A slot: its fields as given, `isConnected` read from the node, the legacy link mirror banned.
function slot(node, kind, fields) {
	const mirror = kind === "input" ? "link" : "links";
	const list = kind === "input" ? "inputs" : "outputs";
	const target = { ...fields };
	Object.defineProperty(target, "isConnected", {
		get() {
			const index = node[list].indexOf(this);
			return kind === "input" ? node.isInputConnected(index) : node.isOutputConnected(index);
		},
	});
	return new Proxy(target, {
		get: (t, key, receiver) => (key === mirror ? banned(`${kind}.${mirror}`) : Reflect.get(t, key, receiver)),
		set: (t, key, value, receiver) => (key === mirror ? banned(`${kind}.${mirror} =`) : Reflect.set(t, key, value, receiver)),
		has: (t, key) => (key === mirror ? banned(`"${mirror}" in ${kind}`) : Reflect.has(t, key)),
	});
}

// useChainCallback (frontend 1.59.15): the original callback, then the new one.
function chain(original, callback) {
	return function (...args) {
		if (typeof original === "function") original.call(this, ...args);
		callback.call(this, ...args);
	};
}

// A widget object with its fields; `inputEl` banned.
export function widget(fields) {
	const w = { options: {}, ...fields };
	Object.defineProperty(w, "inputEl", { get: () => banned("widget.inputEl") });
	return w;
}

const SUBGRAPH_INPUT_ID = -10;

export class Graph {
	constructor(id = "root") {
		this.id = id;
		this.nodes = [];
		this.subgraphs = new Map();
		this.inputs = []; // a subgraph's own inputs: [{ name, type }]
		this.outputs = []; // a subgraph's own outputs: [{ name, type }]
		this.groups = [];
		this.lastNodeId = 0;
		this.lastLinkId = 0;
		this.byTarget = new Map(); // input slot -> link
		this.byOutput = new Map(); // a subgraph's output index -> the links into it from its body
	}

	get links() {
		return banned("graph.links");
	}

	get _links() {
		return banned("graph._links");
	}

	get _nodes() {
		return banned("graph._nodes");
	}

	get _groups() {
		return banned("graph._groups");
	}

	// A subgraph's output node: one slot per output, getLinks() the links into it from the body.
	get outputNode() {
		return { slots: this.outputs.map((_, i) => ({ getLinks: () => this.byOutput.get(i) ?? [] })) };
	}

	// A link from `origin`'s output into this subgraph's own output `outputSlot`.
	connectToOutput(origin, originSlot, outputSlot) {
		const type = this.outputs[outputSlot].type;
		const link = { id: ++this.lastLinkId, origin_id: origin.id, origin_slot: originSlot, target_id: -20, target_slot: outputSlot, type };
		this.byOutput.set(outputSlot, [...(this.byOutput.get(outputSlot) ?? []), link]);
		return link;
	}

	// A link from this subgraph's own input `inputSlot` straight into its own output `outputSlot`.
	passInputToOutput(inputSlot, outputSlot) {
		const type = this.inputs[inputSlot].type;
		const link = { id: ++this.lastLinkId, origin_id: SUBGRAPH_INPUT_ID, origin_slot: inputSlot, target_id: -20, target_slot: outputSlot, type, originIsIoNode: true };
		this.byOutput.set(outputSlot, [...(this.byOutput.get(outputSlot) ?? []), link]);
		return link;
	}

	add(node) {
		node.graph = this;
		node.id = ++this.lastNodeId;
		this.nodes.push(node);
		return node;
	}

	getNodeById(id) {
		return this.nodes.find((n) => String(n.id) === String(id)) ?? null;
	}

	// A link from `origin`'s output into `target`'s input; its target slot follows the input when slots move.
	connect(origin, originSlot, target, targetSlot, type = origin.outputs[originSlot].type) {
		return this.#link(target, targetSlot, { origin_id: origin.id, origin_slot: originSlot, type });
	}

	// A link from this subgraph's own input `inputSlot`.
	connectFromInput(inputSlot, target, targetSlot) {
		const type = this.inputs[inputSlot].type;
		return this.#link(target, targetSlot, { origin_id: SUBGRAPH_INPUT_ID, origin_slot: inputSlot, type, originIsIoNode: true });
	}

	#link(target, targetSlot, fields) {
		const input = target.inputs[targetSlot];
		const link = {
			id: ++this.lastLinkId,
			...fields,
			target_id: target.id,
			get target_slot() {
				return target.inputs.indexOf(input);
			},
		};
		this.byTarget.set(input, link);
		return link;
	}

	linksFrom(node, outputSlot) {
		return [...this.byTarget.values()]
			.filter((l) => !l.originIsIoNode && String(l.origin_id) === String(node.id) && l.origin_slot === outputSlot)
			.sort((a, b) => a.id - b.id);
	}

	setDirtyCanvas() {}
}

export class Node {
	constructor(title) {
		this.title = title;
		this.type = new.target.type ?? title;
		this.graph = null;
		this.id = -1;
		this.inputs = [];
		this.outputs = [];
		this.widgets = [];
		this.removedWidgets = [];
		this.store = new Map(); // widget name -> value registered when the DOM widget was added
		this.domWidgets = new Set(); // the DOM widget store's entries for this node
		this.chainCalls = []; // [callback name, widget]: each run of a callback a DOM widget chained on the node
		this.properties = {};
		this.mode = 0;
		this.pos = [0, 0];
		this.size = [200, 100];
	}

	addInput(name, type, extra = {}) {
		const input = slot(this, "input", { name, type, ...extra });
		this.inputs.push(input);
		return input;
	}

	addOutput(name, type, extra = {}) {
		const output = slot(this, "output", { name, type, ...extra });
		this.outputs.push(output);
		return output;
	}

	removeInput(index) {
		const [input] = this.inputs.splice(index, 1);
		this.graph?.byTarget.delete(input);
	}

	isSubgraphNode() {
		return false;
	}

	isInputConnected(index) {
		return index < this.inputs.length && !!this.graph && this.graph.byTarget.has(this.inputs[index]);
	}

	getInputLink(index) {
		if (index < this.inputs.length) {
			if (!this.graph) throw new NullGraphError("getInputLink on a node without a graph");
			return this.graph.byTarget.get(this.inputs[index]) ?? null;
		}
		return null;
	}

	isOutputConnected(index) {
		if (!this.graph) return false;
		return index < this.outputs.length && this.graph.linksFrom(this, index).length > 0;
	}

	getOutputNodes(index) {
		if (this.outputs.length === 0 || index >= this.outputs.length || !this.graph) return null;
		const links = this.graph.linksFrom(this, index);
		if (!links.length) return null;
		return links.map((l) => this.graph.getNodeById(l.target_id)).filter(Boolean);
	}

	getWidgetFromSlot(input) {
		return input.widget ? this.widgets.find((w) => w.name === input.widget.name) : undefined;
	}

	// The input slot of a widget: the one whose `widget` names it (LGraphNode.ts getSlotFromWidget).
	getSlotFromWidget(w) {
		return w ? this.inputs.find((input) => input.widget?.name === w.name) : undefined;
	}

	addWidget(type, name, value, callback, options = {}) {
		return this.addCustomWidget(widget({ type, name, value, callback, options }));
	}

	addCustomWidget(w) {
		this.widgets.push(w);
		return w;
	}

	removeWidget(w) {
		const index = this.widgets.indexOf(w);
		if (index === -1) throw new Error(`removeWidget: ${w?.name} is not on this node`);
		w.onRemove?.();
		this.widgets.splice(index, 1);
		this.store.delete(w.name);
		this.removedWidgets.push(w);
	}

	// domWidget.ts addWidget: the widget joins the DOM widget store, and three callbacks are chained on the node, never
	// unchained: onAdded registers it again (unless it is no longer on the node), onRemoved calls its onRemove, onResize
	// its resize hooks.
	addDOMWidget(name, type, element, options = {}) {
		const w = widget({ name, type, element, options: { hideOnZoom: true, ...options } });
		Object.defineProperty(w, "value", {
			get: () => w.options.getValue?.() ?? "",
			set: (v) => w.options.setValue?.(v),
		});
		w.onRemove = () => this.domWidgets.delete(w);
		this.addCustomWidget(w);
		this.store.set(name, w.value);
		if (this.graph) this.domWidgets.add(w);
		this.onAdded = chain(this.onAdded, () => {
			this.chainCalls.push(["onAdded", w]);
			if (this.widgets.includes(w)) this.domWidgets.add(w);
		});
		this.onRemoved = chain(this.onRemoved, () => {
			this.chainCalls.push(["onRemoved", w]);
			w.onRemove?.();
		});
		this.onResize = chain(this.onResize, () => {
			this.chainCalls.push(["onResize", w]);
			w.options.beforeResize?.call(w, this);
			w.options.afterResize?.call(w, this);
		});
		return w;
	}

	// LiteGraph's configure, down to its onConfigure call.
	configure(info) {
		this.onConfigure?.(info);
	}

	computeSize() {
		return [200, 30 + 20 * (this.inputs.length + this.widgets.length)];
	}

	setSize(size) {
		this.size = [...size];
	}

	setDirtyCanvas() {}

	arrange() {}

	getConnectionPos(isInput, index) {
		return [this.pos[0] + (isInput ? 0 : this.size[0]), this.pos[1] + 10 + 20 * index];
	}
}

// A subgraph node as frontend 1.59.15 makes it (src/lib/litegraph/src/subgraph/SubgraphNode.ts): a virtual node (:95)
// whose body is `subgraph`, with getInputLink overridden (:833) to mean something else: the link inside the body into
// the subgraph's output `slot`, its origin id prefixed with this node's id; null with a console.warn when that output
// is not linked inside; a TypeError when `slot` is at or past the subgraph's output count. LGraphNode's own
// getInputLink (Node's here) still gives the link into the node's input.
export class SubgraphNode extends Node {
	isVirtualNode = true;

	constructor(subgraph, title = "Subgraph") {
		super(title);
		this.subgraph = subgraph;
		this.type = subgraph.id;
	}

	isSubgraphNode() {
		return true;
	}

	getInputLink(slot) {
		const innerLink = this.subgraph.outputNode.slots[slot].getLinks().at(0);
		if (!innerLink) {
			console.warn(`SubgraphNode.getInputLink: no inner link found for slot ${slot}`);
			return null;
		}
		return { ...innerLink, origin_id: `${this.id}:${innerLink.origin_id}`, origin_slot: innerLink.origin_slot };
	}
}

// A node class for the node key `name`, passed through every registered extension's beforeRegisterNodeDef.
export function nodeType(name) {
	class NodeType extends Node {}
	for (const extension of extensions) extension.beforeRegisterNodeDef?.(NodeType, { name });
	return NodeType;
}

// A node of the given type with its definition's slots and widgets; `NodeType` is the class an extension's
// beforeRegisterNodeDef patched (see nodeType).
export function makeNode(type, { inputs = [], outputs = [], widgets = [] } = {}, NodeType = Node) {
	const node = new NodeType(type);
	node.type = type;
	for (const [name, slotType, extra] of inputs) node.addInput(name, slotType, extra);
	for (const [name, slotType] of outputs) node.addOutput(name, slotType);
	for (const fields of widgets) node.addCustomWidget(widget(fields));
	return node;
}

// ---------------------------------------------------------------------------
// The app, the api, the page
// ---------------------------------------------------------------------------

export const extensions = [];
export const registeredNodeTypes = {};
export const settings = {};

export const app = {
	registerExtension: (extension) => extensions.push(extension),
	configuringGraph: false,
	rootGraph: null,
	get graph() {
		return banned("app.graph");
	},
	canvas: {
		ds: { scale: 1 },
		graph: null,
		getCurrentGraph() {
			return this.graph;
		},
		prompt() {},
		setDirty() {},
		default_connection_color_byType: {},
	},
	extensionManager: { setting: { get: (id) => settings[id] }, toast: { add() {} } },
	graphToPrompt: async () => ({ output: {}, workflow: {} }),
};

export const api = {
	addEventListener() {},
	responses: {},
	async fetchApi(path) {
		const body = this.responses[path] ?? {};
		return { ok: true, status: 200, statusText: "OK", json: async () => body };
	},
};

const frames = [];
export function flushFrames() {
	while (frames.length) frames.shift()();
}

globalThis.__bcnodesApp = app;
globalThis.__bcnodesApi = api;
globalThis.window = globalThis;
globalThis.requestAnimationFrame = (fn) => frames.push(fn);
globalThis.document = {
	addEventListener() {},
	// An element with its listeners kept by event name: dispatch(element, name, event) calls them.
	createElement: (tagName) => ({
		tagName: tagName.toUpperCase(),
		value: "",
		readOnly: false,
		className: "",
		placeholder: "",
		spellcheck: true,
		style: {},
		scrollHeight: 0,
		clientHeight: 0,
		listeners: {},
		addEventListener(name, fn) {
			(this.listeners[name] ??= []).push(fn);
		},
	}),
};

// A DOM event on a stand-in element: its listeners run with an event that records preventDefault / stopPropagation.
export function dispatch(element, name, fields) {
	const event = { ...fields, prevented: false, stopped: false };
	event.preventDefault = () => (event.prevented = true);
	event.stopPropagation = () => (event.stopped = true);
	for (const fn of element.listeners[name] ?? []) fn(event);
	return event;
}

globalThis.LiteGraph = {
	INPUT: 1,
	OUTPUT: 2,
	UP: 1,
	DOWN: 2,
	LEFT: 3,
	RIGHT: 4,
	NODE_TITLE_HEIGHT: 30,
	NODE_WIDGET_HEIGHT: 20,
	vueNodesMode: false,
	LGraphNode: Node,
	registerNodeType: (type, cls) => (registeredNodeTypes[type] = cls),
	ContextMenu: class {},
};
globalThis.LGraphCanvas = class {
	drawNode() {}
	drawConnections() {}
};
globalThis.LGraphCanvas.link_type_colors = {};
globalThis.LGraphCanvas.node_colors = {};

// A 2D context that records every call.
export function recordingContext() {
	const calls = [];
	const ctx = new Proxy({}, {
		get: (t, key) => (key in t ? t[key] : (...args) => calls.push([key, ...args])),
		set: (t, key, value) => ((t[key] = value), true),
	});
	return { ctx, calls };
}

// The messages of console.error calls, which the modules use for the errors they catch.
export function captureErrors() {
	const errors = [];
	console.error = (...args) => errors.push(args.map((a) => a?.message ?? String(a)).join(" "));
	return errors;
}

// The messages of console.warn calls.
export function captureWarnings() {
	const warnings = [];
	console.warn = (...args) => warnings.push(args.map((a) => a?.message ?? String(a)).join(" "));
	return warnings;
}

// The messages of console.info calls.
export function captureInfo() {
	const lines = [];
	console.info = (...args) => lines.push(args.map(String).join(" "));
	return lines;
}

export const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
