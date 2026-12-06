import { app } from "../../../scripts/app.js";
import { inputLink } from "./input_link.js";

// Auto Bypass — a frontend-only (virtual) node. It never reaches the backend;
// it only rewrites `mode` on the nodes wired into its target_* slots based on
// whether the node wired into `watch` is "empty".
//
// Slots:
//   watch    (*)        the source being observed
//   force    (BOOLEAN)  overrides the watch check when it resolves to a value
//   mode     (COMBO)    widget input for the `mode` widget, so it can be wired
//                       or promoted out of a subgraph
//   target_N (*)        nodes to flip between ACTIVE and BYPASS (dynamic)
// Target slots are found by name, not index: workflows saved before the
// `mode` slot existed get it appended after their targets.

const NODE_TYPE = "BC_AutoBypass";
const NODE_TITLE = "Auto Bypass";
const NODE_CATEGORY = "BCNodes/workflow";
const NODE_DESCRIPTION = "Bypasses its targets automatically when a watched source is empty";

const MODE_ALWAYS = 0; // LiteGraph.ALWAYS
const MODE_MUTE = 2; // LiteGraph.NEVER
const MODE_BYPASS = 4; // ComfyUI bypass

// litegraph uses this origin_id for links that come from a subgraph's own input node.
// It is serialized as a string in current frontends, so compare via String().
const SUBGRAPH_INPUT_ID = "-10";

const WATCH_SLOT = 0;
const FORCE_SLOT = 1;
const MODE_SLOT_NAME = "mode";
const TARGET_PREFIX = "target_";

const MODES = ["auto", "force_enable", "force_bypass"];

// Widget names that hold a file reference on loader nodes (LoadImage.image,
// VHS_LoadVideo.video, LoadAudio.audio, ...). First match wins.
const FILE_WIDGET_NAMES = ["image", "video", "audio", "file", "filename", "model_file", "path", "url"];

const TICK_MS = 500;

const LGraphNode = LiteGraph.LGraphNode;

// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------

// Root graph plus every subgraph definition. Nodes inside a subgraph are shared
// by all of its instances, so visiting the definition once is enough.
function allGraphs() {
	const root = app.rootGraph;
	return [root, ...root.subgraphs.values()];
}

function isEmptyValue(value) {
	if (value == null) return true;
	if (typeof value !== "string") return false;
	const v = value.trim();
	return v === "" || v.toLowerCase() === "none";
}

// The SubgraphNode instance (in a parent graph) whose body is `subgraph`.
// If the same subgraph is instantiated more than once the first one wins.
function findSubgraphNodeFor(subgraph) {
	for (const graph of allGraphs()) {
		for (const n of graph.nodes) {
			if (n.isSubgraphNode() && (n.subgraph === subgraph || n.subgraph?.id === subgraph.id)) {
				return n;
			}
		}
	}
	return null;
}

// The SubgraphNode input that a link from `graph`'s input panel comes through:
// {wrapper, slot}. The wrapper is the instance `graph` was entered through
// (`entered`: subgraph -> SubgraphNode, see resolveSource), else the first
// one; its input of the same name, else of the same index.
function outerSlotOf(graph, link, entered) {
	const wrapper = entered.get(graph) ?? findSubgraphNodeFor(graph);
	if (!wrapper) return null;
	const innerName = graph.inputs[link.origin_slot]?.name;
	const named = wrapper.inputs.findIndex((i) => innerName != null && i.name === innerName);
	const slot = named >= 0 ? named : link.origin_slot;
	return wrapper.inputs[slot] ? { wrapper, slot } : null;
}

// Origin {node, slot} of a link in `graph` (inputLink of a node's input). Crosses
// a subgraph input boundary by hopping to the SubgraphNode that wraps the
// current graph and following the link into its matching input. If the outer
// slot is not linked but carries a promoted widget, the result is {value} — the
// value lives on the SubgraphNode, the inner widget is only a stale mirror.
function resolveLinkOrigin(graph, link, visitedGraphs = new Set(), entered = new Map()) {
	if (!link) return null;

	if (String(link.origin_id) === SUBGRAPH_INPUT_ID) {
		if (visitedGraphs.has(graph)) return null;
		visitedGraphs.add(graph);
		const outer = outerSlotOf(graph, link, entered);
		if (!outer) return null;
		const { wrapper, slot } = outer;
		if (!wrapper.isInputConnected(slot)) {
			const widget = wrapper.getWidgetFromSlot(wrapper.inputs[slot]);
			return widget ? { value: widget.value } : null;
		}
		return resolveLinkOrigin(wrapper.graph, inputLink(wrapper, slot), visitedGraphs, entered);
	}

	const node = graph.getNodeById(link.origin_id);
	return node ? { node, slot: link.origin_slot } : null;
}

// Reroutes and other virtual nodes (KJNodes Set/Get, rgthree's reroute) only
// forward a link; the real source is behind them. Two virtual nodes of the
// frontend are sources themselves: a subgraph node (as a target only its own
// mode is set; as the source of watch, force or mode it is read through its
// body, resolveSource) and a PrimitiveNode (its widget is the value, which the
// frontend copies into the widget it is linked to; widgetInputs.ts names it by
// this type). Our own node has no outputs so it can never be in a chain.
function isPassThrough(node) {
	if (!node || node.isSubgraphNode() || node.type === "PrimitiveNode") return false;
	const type = String(node.type ?? node.constructor?.type ?? "");
	if (type.includes("Reroute")) return true;
	return !!node.isVirtualNode;
}

// Walks a pass-through chain to the first real node. `visited` protects
// against cycles (a Reroute fed by its own output, Set/Get pairs pointing at
// each other, ...).
function followPassThrough(entry, visited = new Set(), entered = new Map()) {
	let current = entry;
	while (current?.node && isPassThrough(current.node)) {
		const n = current.node;
		if (visited.has(n)) return null;
		visited.add(n);

		let next = null;
		if (n.isInputConnected(0)) {
			next = resolveLinkOrigin(n.graph, inputLink(n, 0), new Set(), entered);
		} else if (typeof n.findSetter === "function") {
			// KJNodes GetNode: no input link, the source is its paired SetNode.
			const setter = n.findSetter(n.graph);
			if (setter) next = { node: setter, slot: 0 };
		}
		current = next;
	}
	if (!current) return null;
	return current.node || "value" in current ? current : null;
}

function resolveInputSource(node, slot) {
	if (!node.isInputConnected(slot)) return null;
	return followPassThrough(resolveLinkOrigin(node.graph, inputLink(node, slot)), new Set([node]));
}

// A subgraph node's id on a walk, written as the frontend writes ids in the
// prompt (ExecutableNodeDTO), from the graph the walk starts in: the ids of
// the instances it was entered through, outermost first, then its own. A node
// in a subgraph's body is shared by every instance, so each instance it is
// reached through makes it another node.
function executionId(node, entered) {
	const ids = [node.id];
	for (let host = entered.get(node.graph); host; host = entered.get(host.graph)) ids.unshift(host.id);
	return ids.join(":");
}

// The node that makes the value wired into input `slot` of `node` (watch,
// force, mode, a widget's socket), walked as the frontend walks it when it
// builds the prompt (ExecutableNodeDTO._resolveSubgraphOutput): a subgraph node
// makes its output in its body, so the link inside into that output leads on,
// to the node in the body or out through the subgraph node's input the body
// passes straight through. That link is the one resolveSubgraphOutputLink
// resolves, read here without its console warning for an output not linked
// inside, which would repeat every tick. Each instance entered is walked with
// its own `visited`: the pass-through nodes of a body are shared by every
// instance too. A cycle is an output of a subgraph node reached again with the
// same execution id; another output of it is another lane. The frontend keys
// its own guard by node and slot too, but a node in a body by the subgraph's id
// and not the instance's, so on chained instances of one subgraph whose body
// forwards through a node (a Reroute, a nested subgraph node) it stops with a
// RecursionError and builds no prompt; this walk reads each instance.
// `entered` (subgraph -> the SubgraphNode it was entered through) holds the
// instances `node` was reached through, when the walk starts in a body; the
// walk adds to a copy of it.
// Returns {wrappers, source, value, entered}: the subgraph nodes entered
// (outermost first), the node (null when the chain ends without one, e.g. an
// output not linked inside), the value of a promoted widget the chain ends on
// instead, and each subgraph mapped to its instance entered, so a link back
// out reaches that instance.
function resolveSource(node, slot, entered = new Map()) {
	const wrappers = [];
	entered = new Map(entered);
	const seen = new Set();
	let src = followPassThrough(resolveLinkOrigin(node.graph, inputLink(node, slot), new Set(), entered), new Set([node]), entered);
	while (src?.node?.isSubgraphNode()) {
		const wrapper = src.node;
		const id = `${executionId(wrapper, entered)}[${src.slot}]`;
		if (seen.has(id)) return { wrappers, source: null, value: undefined, entered };
		seen.add(id);
		wrappers.push(wrapper);
		entered.set(wrapper.subgraph, wrapper);
		const link = wrapper.subgraph.outputNode.slots[src.slot]?.getLinks().at(0);
		src = followPassThrough(resolveLinkOrigin(wrapper.subgraph, link, new Set(), entered), new Set(), entered);
	}
	return { wrappers, source: src?.node ?? null, value: src?.value, entered };
}

function findFileWidget(node) {
	const widgets = node.widgets ?? [];
	return widgets.find((w) => FILE_WIDGET_NAMES.includes(String(w.name ?? "").toLowerCase())) ?? null;
}

// The value of a widget whose socket is linked to a node that makes it at run
// time: the frontend cannot see it.
const UNRESOLVED = Symbol("unresolved");

// Core's primitive nodes (comfy_extras/nodes_primitive.py: Text, Text
// (Multiline), Int, Float, Boolean): their output is their `value` widget.
const CONSTANT_TYPES = ["PrimitiveString", "PrimitiveStringMultiline", "PrimitiveInt", "PrimitiveFloat", "PrimitiveBoolean"];

// A widget's value as the frontend puts it in the prompt (executionUtil.ts
// graphToPrompt): the widget's own value, replaced by what its socket's link
// resolves to. The link is followed as resolveSource follows it (`entered`: the
// instances the walk to `node` went through), to:
// - a widget promoted to the subgraph node the link leads out to, its slot
//   there not linked: that widget's value (the frontend keeps it per instance
//   in its widget store; the inner widget keeps the value it had when
//   promoted), level by level out of nested subgraphs;
// - a PrimitiveNode linked straight into the socket, or into the subgraph
//   node's input the link leads out to: its widget, which the frontend copies
//   into the widget its own link goes into (widgetValuePropagation.ts
//   applyFirstWidgetValueToGraph). Behind a pass-through node or in a subgraph
//   body it copies nothing, and the link resolves to nothing (a PrimitiveNode
//   has no input): the widget's own value;
// - one of core's primitive nodes, neither muted nor bypassed: its `value`
//   widget, read the same way (`reading`: those read on the way, by execution
//   id; one reached again is a cycle, UNRESOLVED);
// - any other node: UNRESOLVED;
// - nothing (a slot out with no promoted widget, an output not linked inside):
//   the widget's own value, which the frontend then leaves in the prompt.
function widgetValue(node, widget, entered, reading = new Set()) {
	const slot = node.inputs.indexOf(node.getSlotFromWidget(widget));
	if (slot < 0 || !node.isInputConnected(slot)) return widget.value;
	const { source, value, entered: inside } = resolveSource(node, slot, entered);
	if (!source) return value === undefined ? widget.value : value;
	if (source.type === "PrimitiveNode") {
		const origin = resolveLinkOrigin(node.graph, inputLink(node, slot), new Set(), entered);
		return origin?.node === source ? source.widgets?.[0]?.value : widget.value;
	}
	const own = source.widgets?.find((w) => w.name === "value");
	const id = executionId(source, inside);
	if (!CONSTANT_TYPES.includes(source.type) || source.mode !== MODE_ALWAYS || !own || reading.has(id)) return UNRESOLVED;
	reading.add(id);
	return widgetValue(source, own, inside, reading);
}

// The frontend cannot see execution-time values, so `force` only resolves when
// its source carries the boolean as a widget (PrimitiveNode, a BOOL constant
// node, ...), read through widgetValue. Anything else is reported as
// unresolved and ignored.
function readBooleanWidget(node, entered) {
	const widgets = node?.widgets ?? [];
	const w = widgets.find((w) => w.type === "toggle" || typeof w.value === "boolean");
	const value = w && widgetValue(node, w, entered);
	return typeof value === "boolean" ? value : null;
}

// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------

class AutoBypassNode extends LGraphNode {
	static title = NODE_TITLE;
	static category = NODE_CATEGORY;
	static type = NODE_TYPE;

	constructor(title) {
		super(title ?? NODE_TITLE);
		this.isVirtualNode = true;
		this.serialize_widgets = true;
		this.properties = this.properties ?? {};
		this.properties["Node name for S&R"] = NODE_TYPE;

		this.addInput("watch", "*");
		this.addInput("force", "BOOLEAN");
		this.addModeInput();
		this.addInput(`${TARGET_PREFIX}1`, "*");

		this.modeWidget = this.addWidget("combo", MODE_SLOT_NAME, "auto", () => scheduleEvaluateAll(0), {
			values: MODES,
		});
		this.statusWidget = this.addWidget("text", "status", "", () => {}, {});
		// Display only. `disabled` would hide the value in current frontends,
		// so the click is swallowed and any edit is reverted on the next tick.
		this.statusWidget.onClick = () => {};
		this.statusWidget.mouse = () => true;
		this.statusWidget.callback = () => scheduleEvaluateAll(0);

		this.size = this.computeSize();
	}

	// Workflows saved before the definition had its display name carry the key as the title.
	onConfigure() {
		if (this.title === NODE_TYPE) this.title = NODE_TITLE;
	}

	onConnectionsChange() {
		if (app.configuringGraph) return;
		scheduleEvaluateAll(50);
	}

	// `widget: { name }` ties the slot to the widget: the frontend draws the
	// socket on the widget row and lets it be linked or promoted.
	addModeInput() {
		return this.addInput(MODE_SLOT_NAME, "COMBO", { widget: { name: MODE_SLOT_NAME } });
	}

	targetSlots() {
		const slots = [];
		for (let i = 0; i < this.inputs.length; i++) {
			if (String(this.inputs[i]?.name ?? "").startsWith(TARGET_PREFIX)) slots.push(i);
		}
		return slots;
	}

	// Keeps exactly one empty target slot (the last one), target_N names
	// contiguous, and the mode slot present on nodes saved before it existed.
	stabilizeTargets() {
		let changed = false;
		const width = this.size[0];

		if (!this.inputs.some((i) => i?.name === MODE_SLOT_NAME)) {
			this.addModeInput();
			changed = true;
		}

		const slots = this.targetSlots();
		for (let k = slots.length - 2; k >= 0; k--) {
			if (!this.isInputConnected(slots[k])) {
				this.removeInput(slots[k]);
				changed = true;
			}
		}

		const remaining = this.targetSlots();
		const lastSlot = remaining[remaining.length - 1];
		if (lastSlot === undefined || this.isInputConnected(lastSlot)) {
			this.addInput(`${TARGET_PREFIX}1`, "*");
			changed = true;
		}

		this.targetSlots().forEach((slot, k) => {
			const name = `${TARGET_PREFIX}${k + 1}`;
			if (this.inputs[slot].name !== name) {
				this.inputs[slot].name = name;
				this.inputs[slot].label = undefined;
				changed = true;
			}
		});

		if (changed) {
			const computed = this.computeSize();
			this.setSize([Math.max(width, computed[0]), computed[1]]);
		}
		return changed;
	}

	getTargets() {
		const targets = [];
		for (const i of this.targetSlots()) {
			const src = resolveInputSource(this, i);
			if (src?.node && !targets.includes(src.node)) targets.push(src.node);
		}
		return targets;
	}

	// The mode slot, when linked, wins over the widget: a promoted widget keeps
	// its value on the SubgraphNode, a linked node (a PrimitiveNode too) keeps it
	// in its own widget. A link that gives no mode leaves the widget's value,
	// and `note` says so for the status: {mode, note}.
	readMode() {
		const slot = this.inputs.findIndex((i) => i?.name === MODE_SLOT_NAME);
		let note = "";
		if (slot >= 0 && this.isInputConnected(slot)) {
			const { source, value, entered } = resolveSource(this, slot);
			const values = source ? (source.widgets ?? []).map((w) => widgetValue(source, w, entered)) : [value];
			const linked = values.find((v) => MODES.includes(v));
			if (linked) return { mode: linked, note };
			note = "mode unresolved, ";
		}
		const value = this.modeWidget?.value;
		return { mode: MODES.includes(value) ? value : "auto", note };
	}

	// Decision order: mode > force input > watch source.
	decide(targets) {
		const { mode, note: modeNote } = this.readMode();
		if (mode === "force_enable") return { active: true, reason: modeNote + "mode force_enable" };
		if (mode === "force_bypass") return { active: false, reason: modeNote + "mode force_bypass" };

		let note = modeNote;
		if (this.isInputConnected(FORCE_SLOT)) {
			// A promoted widget the chain ends on is the value, as for mode.
			const { source, value: promoted, entered } = resolveSource(this, FORCE_SLOT);
			const value = source ? readBooleanWidget(source, entered) : promoted;
			if (typeof value === "boolean") return { active: value, reason: note + `force ${value}` };
			note += "force unresolved, ";
		}

		if (!this.isInputConnected(WATCH_SLOT)) {
			return { active: false, reason: note + "watch not connected" };
		}
		const { wrappers, source, entered } = resolveSource(this, WATCH_SLOT);

		// The subgraph nodes on the way count with their mode as the source does.
		// A source that is also a target would lock itself in BYPASS forever;
		// its mode is not a signal in that case.
		for (const node of source ? [...wrappers, source] : wrappers) {
			if (targets.includes(node)) continue;
			if (node.mode === MODE_MUTE) return { active: false, reason: note + `${node.title} muted` };
			if (node.mode === MODE_BYPASS) return { active: false, reason: note + `${node.title} bypassed` };
		}
		if (!source) return { active: false, reason: note + "watch source missing" };

		const fileWidget = findFileWidget(source);
		const file = fileWidget && widgetValue(source, fileWidget, entered);
		// A file made at run time is not empty as far as the frontend can tell.
		if (file === UNRESOLVED) return { active: true, reason: note + `${fileWidget.name} unresolved` };
		if (fileWidget && isEmptyValue(file)) {
			return { active: false, reason: note + `${fileWidget.name} empty` };
		}
		return { active: true, reason: note + (fileWidget ? `${fileWidget.name} set` : `${source.title} active`) };
	}

	evaluate() {
		if (!this.graph) return false;
		let changed = this.stabilizeTargets();
		const targets = this.getTargets();

		let status;
		if (this.mode === MODE_MUTE || this.mode === MODE_BYPASS) {
			status = `OFF (node ${this.mode === MODE_MUTE ? "muted" : "bypassed"}) -> ${targets.length} target${targets.length === 1 ? "" : "s"}`;
		} else {
			const { active, reason } = this.decide(targets);
			const mode = active ? MODE_ALWAYS : MODE_BYPASS;
			// A target's own mode only, as the frontend's own Bypass and Mute set
			// it. A subgraph node's body keeps its modes: its nodes belong to the
			// subgraph, which every instance shares, and the frontend leaves the
			// body of a bypassed or muted subgraph node in the root graph out of
			// the prompt itself (executionUtil.ts graphToPrompt). Frontend 1.59.15
			// does not do so for one nested in a subgraph (SubgraphNode.getInnerNodes).
			for (const target of targets) {
				if (target.mode !== mode) {
					target.mode = mode;
					changed = true;
				}
			}
			status = `${active ? "ACTIVE" : "BYPASS"} (${reason}) -> ${targets.length} target${targets.length === 1 ? "" : "s"}`;
		}

		if (this.statusWidget && this.statusWidget.value !== status) {
			this.statusWidget.value = status;
			changed = true;
		}
		return changed;
	}
}

// ---------------------------------------------------------------------------
// Global evaluation: every instance in every graph, on a debounced schedule.
// ---------------------------------------------------------------------------

let pending = null;

function evaluateAll() {
	if (app.configuringGraph) return;
	let changed = false;
	for (const graph of allGraphs()) {
		for (const node of graph.nodes) {
			if (node.type === NODE_TYPE && typeof node.evaluate === "function") {
				changed = node.evaluate() || changed;
			}
		}
	}
	if (changed) app.rootGraph.setDirtyCanvas(true, true);
}

function scheduleEvaluateAll(ms) {
	if (pending) clearTimeout(pending);
	pending = setTimeout(() => {
		pending = null;
		evaluateAll();
	}, ms);
}

app.registerExtension({
	name: "BCNodes.AutoBypass",

	registerCustomNodes() {
		LiteGraph.registerNodeType(NODE_TYPE, AutoBypassNode);
		AutoBypassNode.category = NODE_CATEGORY;
	},

	// With no backend definition the frontend makes one with the node key as its display name and
	// "Frontend only node for <key>" as its description; the search box and the node library show
	// them, and a node added from either gets the display name as its title.
	beforeRegisterVueAppNodeDefs(defs) {
		const def = defs.find((d) => d.name === NODE_TYPE);
		if (!def) return;
		def.display_name = NODE_TITLE;
		def.description = NODE_DESCRIPTION;
	},

	setup() {
		// Widget edits and mode changes on other nodes have no event we can hook,
		// so we poll.
		setInterval(evaluateAll, TICK_MS);

		// Make the target modes deterministic at the moment the prompt is built,
		// independent of the tick.
		const graphToPrompt = app.graphToPrompt;
		app.graphToPrompt = async function (...args) {
			evaluateAll();
			return graphToPrompt.apply(this, args);
		};
	},

	loadedGraphNode(node) {
		if (node.type === NODE_TYPE) scheduleEvaluateAll(0);
	},
});
