import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";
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
const LiteGraph = liteGraph();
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
const isMode = (value) => MODES.some((m) => m === value);
// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------
function getRootGraph() {
    return app.rootGraph ?? app.graph?.rootGraph ?? app.graph;
}
// Root graph plus every subgraph definition. Nodes inside a subgraph are shared
// by all of its instances, so visiting the definition once is enough.
function allGraphs() {
    const root = getRootGraph();
    if (!root)
        return [];
    const graphs = [root];
    const subgraphs = root.subgraphs;
    if (subgraphs?.values) {
        for (const sg of subgraphs.values())
            graphs.push(sg);
    }
    return graphs;
}
function graphNodes(graph) {
    return graph?.nodes ?? graph?._nodes ?? [];
}
function getLink(graph, linkId) {
    if (graph == null || linkId == null)
        return null;
    return graph.links.get(linkId) ?? null;
}
function isEmptyValue(value) {
    if (value == null)
        return true;
    if (typeof value !== "string")
        return false;
    const v = value.trim();
    return v === "" || v.toLowerCase() === "none";
}
// The SubgraphNode instance (in a parent graph) whose body is `subgraph`.
// If the same subgraph is instantiated more than once the first one wins.
function findSubgraphNodeFor(subgraph) {
    for (const graph of allGraphs()) {
        for (const n of graphNodes(graph)) {
            if (n.isSubgraphNode?.() && (n.subgraph === subgraph || n.subgraph?.id === subgraph.id)) {
                return n;
            }
        }
    }
    return null;
}
// Origin {node, slot} of an input link. Crosses a subgraph input boundary by
// hopping to the SubgraphNode that wraps the current graph and following the
// matching outer link. If the outer slot is not linked but carries a promoted
// widget, the result is {value} — the value lives on the SubgraphNode, the
// inner widget is only a stale mirror.
function resolveLinkOrigin(graph, linkId, visitedGraphs = new Set()) {
    const link = getLink(graph, linkId);
    if (!graph || !link)
        return null;
    if (String(link.origin_id) === SUBGRAPH_INPUT_ID) {
        if (!("inputs" in graph) || visitedGraphs.has(graph))
            return null;
        visitedGraphs.add(graph);
        const wrapper = findSubgraphNodeFor(graph);
        if (!wrapper)
            return null;
        const innerName = graph.inputs?.[link.origin_slot]?.name;
        const outerInput = (innerName != null && wrapper.inputs?.find((i) => i.name === innerName)) || wrapper.inputs?.[link.origin_slot];
        if (!outerInput)
            return null;
        const outerLink = wrapper.getInputLink(wrapper.inputs.indexOf(outerInput));
        if (!outerLink) {
            const widget = wrapper.getWidgetFromSlot?.(outerInput);
            return widget ? { value: widget.value } : null;
        }
        return resolveLinkOrigin(wrapper.graph, outerLink.id, visitedGraphs);
    }
    const node = graph.getNodeById?.(link.origin_id);
    return node ? { node, slot: link.origin_slot } : null;
}
// Reroutes and other virtual nodes only forward a link; the real source is
// behind them. Our own node has no outputs so it can never be in a chain.
function isPassThrough(node) {
    if (!node)
        return false;
    // The frontend marks a subgraph node virtual too (it expands it when the prompt is built), but it forwards
    // nothing: it is the source or the target itself.
    if (node.isSubgraphNode?.())
        return false;
    const type = String(node.type ?? node.constructor?.type ?? "");
    if (type.includes("Reroute"))
        return true;
    return !!node.isVirtualNode;
}
// KJNodes GetNode has no input link: the source is the SetNode it pairs with, which its findSetter (not part of the
// frontend's node type) returns.
function pairedSetter(node) {
    if (!("findSetter" in node))
        return null;
    const findSetter = node.findSetter;
    if (typeof findSetter !== "function")
        return null;
    const setter = findSetter.call(node, node.graph);
    return setter instanceof LiteGraph.LGraphNode ? setter : null;
}
// Walks a pass-through chain to the first real node. `visited` protects
// against cycles (a Reroute fed by its own output, Set/Get pairs pointing at
// each other, ...).
function followPassThrough(entry, visited = new Set()) {
    let current = entry;
    while (current && "node" in current && isPassThrough(current.node)) {
        const n = current.node;
        if (visited.has(n))
            return null;
        visited.add(n);
        let next = null;
        const inputLink = n.getInputLink?.(0);
        if (inputLink) {
            next = resolveLinkOrigin(n.graph, inputLink.id);
        }
        else {
            const setter = pairedSetter(n);
            if (setter)
                next = { node: setter, slot: 0 };
        }
        current = next;
    }
    return current;
}
function resolveInputSource(node, slot) {
    const link = node.getInputLink(slot);
    if (!link)
        return null;
    return followPassThrough(resolveLinkOrigin(node.graph, link.id), new Set([node]));
}
const sourceNode = (origin) => origin && "node" in origin ? origin.node : undefined;
function findFileWidget(node) {
    const widgets = node.widgets ?? [];
    return widgets.find((w) => FILE_WIDGET_NAMES.includes(String(w.name ?? "").toLowerCase())) ?? null;
}
// The frontend cannot see execution-time values, so `force` only resolves when
// its source carries the boolean as a widget (PrimitiveNode, a BOOL constant
// node, ...). Anything else is reported as unresolved and ignored.
function readBooleanWidget(node) {
    const widgets = node?.widgets ?? [];
    const w = widgets.find((w) => w.type === "toggle" || typeof w.value === "boolean");
    return typeof w?.value === "boolean" ? w.value : null;
}
// Sets `mode` on a node and, for subgraph nodes, on every node inside — the
// frontend does not propagate a SubgraphNode's mode into its body on its own.
function setModeDeep(node, mode) {
    let changed = false;
    const stack = [node];
    const seen = new Set();
    while (stack.length) {
        const n = stack.pop();
        if (!n || seen.has(n))
            continue;
        seen.add(n);
        if (n.mode !== mode) {
            n.mode = mode;
            changed = true;
        }
        if (n.isSubgraphNode?.() && n.subgraph) {
            stack.push(...graphNodes(n.subgraph));
        }
    }
    return changed;
}
// ---------------------------------------------------------------------------
// Node
// ---------------------------------------------------------------------------
class AutoBypassNode extends LiteGraph.LGraphNode {
    static title = NODE_TITLE;
    static category = NODE_CATEGORY;
    static type = NODE_TYPE;
    modeWidget;
    statusWidget;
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
            values: [...MODES],
        });
        const status = this.addWidget("text", "status", "", () => { }, {});
        this.statusWidget = status;
        // Display only. `disabled` would hide the value in current frontends,
        // so the click is swallowed and any edit is reverted on the next tick.
        if ("onClick" in status)
            status.onClick = () => { };
        status.mouse = () => true;
        status.callback = () => scheduleEvaluateAll(0);
        this.size = this.computeSize();
    }
    // Workflows saved before the definition had its display name carry the key as the title.
    onConfigure() {
        if (this.title === NODE_TYPE)
            this.title = NODE_TITLE;
    }
    onConnectionsChange() {
        if (app.configuringGraph)
            return;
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
            if (String(this.inputs[i]?.name ?? "").startsWith(TARGET_PREFIX))
                slots.push(i);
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
            const slot = slots[k];
            if (slot !== undefined && !this.isInputConnected(slot)) {
                this.removeInput(slot);
                changed = true;
            }
        }
        const remaining = this.targetSlots();
        const lastSlot = remaining[remaining.length - 1];
        const last = lastSlot === undefined ? undefined : this.inputs[lastSlot];
        if (!last || (lastSlot !== undefined && this.isInputConnected(lastSlot))) {
            this.addInput(`${TARGET_PREFIX}1`, "*");
            changed = true;
        }
        this.targetSlots().forEach((slot, k) => {
            const name = `${TARGET_PREFIX}${k + 1}`;
            const input = this.inputs[slot];
            if (input && input.name !== name) {
                input.name = name;
                input.label = undefined;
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
            const node = sourceNode(resolveInputSource(this, i));
            if (node && !targets.includes(node))
                targets.push(node);
        }
        return targets;
    }
    // The mode slot, when linked, wins over the widget: a promoted widget keeps
    // its value on the SubgraphNode, a linked node keeps it in its own widget.
    // A PrimitiveNode writes straight into our widget, so the fallback covers it.
    readMode() {
        const slot = this.inputs.findIndex((i) => i?.name === MODE_SLOT_NAME);
        if (slot >= 0 && this.isInputConnected(slot)) {
            const src = resolveInputSource(this, slot);
            const value = src && "node" in src ? src.node.widgets?.find((w) => isMode(w.value))?.value : src?.value;
            if (isMode(value))
                return value;
        }
        const value = this.modeWidget?.value;
        return isMode(value) ? value : "auto";
    }
    // Decision order: mode > force input > watch source.
    decide(targets) {
        const mode = this.readMode();
        if (mode === "force_enable")
            return { active: true, reason: "mode force_enable" };
        if (mode === "force_bypass")
            return { active: false, reason: "mode force_bypass" };
        let note = "";
        if (this.isInputConnected(FORCE_SLOT)) {
            const value = readBooleanWidget(sourceNode(resolveInputSource(this, FORCE_SLOT)));
            if (value !== null)
                return { active: value, reason: `force ${value}` };
            note = "force unresolved, ";
        }
        if (!this.isInputConnected(WATCH_SLOT)) {
            return { active: false, reason: note + "watch not connected" };
        }
        const source = sourceNode(resolveInputSource(this, WATCH_SLOT));
        if (!source)
            return { active: false, reason: note + "watch source missing" };
        // A source that is also a target would lock itself in BYPASS forever;
        // its mode is not a signal in that case.
        if (!targets.includes(source)) {
            if (source.mode === MODE_MUTE)
                return { active: false, reason: note + `${source.title} muted` };
            if (source.mode === MODE_BYPASS)
                return { active: false, reason: note + `${source.title} bypassed` };
        }
        const fileWidget = findFileWidget(source);
        if (fileWidget && isEmptyValue(fileWidget.value)) {
            return { active: false, reason: note + `${fileWidget.name} empty` };
        }
        return { active: true, reason: note + (fileWidget ? `${fileWidget.name} set` : `${source.title} active`) };
    }
    evaluate() {
        if (!this.graph)
            return false;
        let changed = this.stabilizeTargets();
        const targets = this.getTargets();
        let status;
        if (this.mode === MODE_MUTE || this.mode === MODE_BYPASS) {
            status = `OFF (node ${this.mode === MODE_MUTE ? "muted" : "bypassed"}) -> ${targets.length} target${targets.length === 1 ? "" : "s"}`;
        }
        else {
            const { active, reason } = this.decide(targets);
            const mode = active ? MODE_ALWAYS : MODE_BYPASS;
            for (const target of targets) {
                changed = setModeDeep(target, mode) || changed;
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
    if (app.configuringGraph)
        return;
    let changed = false;
    for (const graph of allGraphs()) {
        for (const node of graphNodes(graph)) {
            if (node.type === NODE_TYPE && node instanceof AutoBypassNode) {
                changed = node.evaluate() || changed;
            }
        }
    }
    if (changed)
        app.graph?.setDirtyCanvas(true, true);
}
function scheduleEvaluateAll(ms) {
    if (pending)
        clearTimeout(pending);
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
        if (!def)
            return;
        def.display_name = NODE_TITLE;
        def.description = NODE_DESCRIPTION;
    },
    setup() {
        // Widget edits and mode changes on other nodes have no event we can hook,
        // so we poll.
        setInterval(evaluateAll, TICK_MS);
        // Make the target modes deterministic at the moment the prompt is built,
        // independent of the tick.
        const builder = app;
        const graphToPrompt = builder.graphToPrompt;
        if (typeof graphToPrompt === "function") {
            builder.graphToPrompt = async function (...args) {
                evaluateAll();
                return graphToPrompt.apply(this, args);
            };
        }
    },
    loadedGraphNode(node) {
        if (node.type === NODE_TYPE)
            scheduleEvaluateAll(0);
    },
});
