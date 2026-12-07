import { app } from "../../../scripts/app.js";
import { after } from "./edited_fields.js";
import { liteGraph } from "./litegraph.js";
// Fast Groups Bypasser — one row per group, drawn as a canvas widget:
//   Enable <group title> ............ yes ●
// Click the row to toggle: on = the group's nodes are active, off =
// bypassed. Groups of the graph the node sits in and of every subgraph are
// listed; the list follows the graph (groups added, renamed, removed) on a
// half-second tick, and the toggles follow the nodes' real modes, however
// they were changed.
//
// Properties: sort ("position" | "alphanumeric" | "custom alphabet"),
// customSortAlphabet (letters or comma-separated prefixes, used by "custom
// alphabet"), matchColors (comma-separated group colours or colour names;
// only matching groups are listed), matchTitle (regex; same),
// showAllGraphs (off = only the groups of the graph on screen),
// toggleRestriction ("default" | "max one" | "always one").
// Context menu: Bypass all / Enable all / Toggle all.
const LiteGraph = liteGraph();
const NODE_TYPE = "BC_FastGroupsBypasser";
const ROW_TYPE = "BC_GROUP_ROW";
const MODE_ALWAYS = 0;
const MODE_BYPASS = 4;
const TICK_MS = 500;
const DEFAULTS = {
    sort: "position",
    customSortAlphabet: "",
    matchColors: "",
    matchTitle: "",
    showAllGraphs: true,
    toggleRestriction: "default",
};
const props = (node) => ({ ...DEFAULTS, ...(node.properties ?? {}) });
// A property's text: properties edited in the Properties Panel are strings.
function text(p, key) {
    const value = p[key];
    return typeof value === "string" ? value : "";
}
// ---------------------------------------------------------------------------
// Group membership and modes
// ---------------------------------------------------------------------------
// Membership is computed here from pos / size (title bar included) rather
// than through litegraph's recomputeInsideNodes, which depends on geometry
// that is only measured while the classic canvas draws the node.
function nodeRect(node) {
    const [x = 0, y = 0, w = 0, h = 0] = node.boundingRect;
    if (w > 0 && h > 0)
        return [x, y, w, h];
    const title = node.flags?.collapsed ? 0 : LiteGraph.NODE_TITLE_HEIGHT;
    return [node.pos[0], node.pos[1] - title, node.size[0], node.size[1] + title];
}
function groupNodes(group) {
    const graph = group.graph;
    const [gx = 0, gy = 0, gw = 0, gh = 0] = group.boundingRect;
    const out = [];
    for (const node of graph?._nodes ?? graph?.nodes ?? []) {
        if (typeof node.mode !== "number")
            continue;
        const [x, y, w, h] = nodeRect(node);
        const cx = x + w / 2;
        const cy = y + h / 2;
        if (cx >= gx && cx < gx + gw && cy >= gy && cy < gy + gh)
            out.push(node);
    }
    return out;
}
function setModeDeep(node, mode) {
    const stack = [node];
    const seen = new Set();
    while (stack.length) {
        const n = stack.pop();
        if (!n || seen.has(n))
            continue;
        seen.add(n);
        if (n.mode !== mode)
            n.mode = mode;
        if (n.isSubgraphNode?.() && n.subgraph)
            stack.push(...(n.subgraph.nodes ?? n.subgraph._nodes ?? []));
    }
}
function isActive(group) {
    const nodes = groupNodes(group);
    return nodes.length > 0 && nodes.some((n) => n.mode === MODE_ALWAYS);
}
function setGroup(group, on) {
    for (const n of groupNodes(group))
        setModeDeep(n, on ? MODE_ALWAYS : MODE_BYPASS);
    group.graph?.setDirtyCanvas(true, false);
}
// ---------------------------------------------------------------------------
// Listing
// ---------------------------------------------------------------------------
const groupLabel = (g) => g.title || "(untitled group)";
function currentGraph() {
    return app.canvas?.getCurrentGraph?.() ?? app.canvas?.graph ?? app.graph;
}
// This graph's groups plus the ones inside every subgraph definition, so a
// node at the root reaches groups that live in subgraphs too.
function allGroups(node) {
    const graph = node.graph ?? app.graph;
    const groups = [...(graph?._groups ?? graph?.groups ?? [])];
    for (const sub of graph?.subgraphs?.values?.() ?? []) {
        if (sub !== graph)
            groups.push(...(sub._groups ?? sub.groups ?? []));
    }
    return groups;
}
// "red" / "#f00" / "#ff0000" → "#ff0000"; colour names map to the palette's
// group colour, which is what a group picked from the menu carries.
function normalizeColor(value) {
    let color = (value ?? "").trim().toLowerCase();
    if (!color)
        return "";
    const named = LiteGraph.LGraphCanvas.node_colors?.[color];
    if (named)
        color = named.groupcolor;
    color = color.replace("#", "").toLowerCase();
    if (color.length === 3)
        color = color.replace(/(.)(.)(.)/, "$1$1$2$2$3$3");
    return `#${color}`;
}
function customAlphabet(p) {
    const raw = text(p, "customSortAlphabet").replace(/\n/g, "");
    if (!raw.trim())
        return null;
    const alphabet = raw.includes(",") ? raw.toLowerCase().split(",") : raw.toLowerCase().trim().split("");
    return alphabet.length ? alphabet : null;
}
function sortGroups(groups, p) {
    const alphabet = p.sort === "custom alphabet" ? customAlphabet(p) : null;
    if (alphabet) {
        const rank = (g) => alphabet.findIndex((a) => (g.title ?? "").toLowerCase().startsWith(a));
        return groups.sort((a, b) => {
            const ai = rank(a);
            const bi = rank(b);
            if (ai > -1 && bi > -1)
                return ai - bi || (a.title ?? "").localeCompare(b.title ?? "");
            if (ai > -1)
                return -1;
            if (bi > -1)
                return 1;
            return (a.title ?? "").localeCompare(b.title ?? "");
        });
    }
    if (p.sort === "alphanumeric" || p.sort === "custom alphabet") {
        return groups.sort((a, b) => (a.title ?? "").localeCompare(b.title ?? ""));
    }
    // By row, then column, snapped to 30px so slightly uneven groups keep a stable order.
    const cell = (v) => Math.floor(v / 30);
    return groups.sort((a, b) => cell(a.pos[1]) - cell(b.pos[1]) || cell(a.pos[0]) - cell(b.pos[0]));
}
function listGroups(node) {
    const p = props(node);
    let groups = allGroups(node);
    const colors = text(p, "matchColors").split(",").map(normalizeColor).filter(Boolean);
    if (colors.length)
        groups = groups.filter((g) => colors.includes(normalizeColor(g.color)));
    const pattern = text(p, "matchTitle").trim();
    if (pattern) {
        try {
            const re = new RegExp(pattern, "i");
            groups = groups.filter((g) => re.test(g.title ?? ""));
        }
        catch {
            // a half-typed regex: show everything until it parses
        }
    }
    if (!p.showAllGraphs) {
        const cur = currentGraph();
        groups = groups.filter((g) => g.graph === cur);
    }
    return sortGroups(groups, p);
}
const isRow = (w) => w.type === ROW_TYPE &&
    "group" in w &&
    w.group instanceof LiteGraph.LGraphGroup &&
    "node" in w &&
    w.node instanceof LiteGraph.LGraphNode;
const rows = (node) => (node.widgets ?? []).filter(isRow);
// Turn one row on or off, honouring toggleRestriction the way a click does:
// "max one" / "always one" switch the other rows off first, "always one"
// refuses to switch the last active row off.
function setRow(row, on, skipRestriction) {
    const restriction = text(props(row.node), "toggleRestriction");
    let value = on;
    if (!skipRestriction) {
        if (value && restriction.includes(" one")) {
            for (const other of rows(row.node))
                if (other !== row)
                    setRow(other, false, true);
        }
        else if (!value && restriction === "always one") {
            value = rows(row.node).every((other) => other === row || !other.value);
        }
    }
    setGroup(row.group, value);
    row.value = value;
    row.node.setDirtyCanvas(true, false);
    row.triggerDraw?.();
}
class GroupRow {
    type = ROW_TYPE;
    name;
    node;
    group;
    value;
    options = { on: "yes", off: "no", serialize: false };
    serialize = false;
    y = 0;
    constructor(node, group) {
        this.name = groupLabel(group);
        this.node = node;
        this.group = group;
        this.value = isActive(group);
    }
    computeSize(width = 0) {
        return [width, LiteGraph.NODE_WIDGET_HEIGHT];
    }
    draw(ctx, node, width, y, height, lowQuality = (app.canvas?.ds?.scale ?? 1) <= 0.5) {
        // On the node canvas the row spans the node. The Vue-nodes legacy renderer
        // leaves its own width on the widget (`widget.width || nodeWidth`), which
        // would otherwise stick after switching back to the classic canvas.
        if (ctx.canvas === app.canvas?.canvas)
            width = node.size[0];
        const margin = 15;
        const right = width - margin;
        const midY = y + height / 2;
        const on = !!this.value;
        ctx.save();
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        ctx.beginPath();
        ctx.roundRect(margin, y, right - margin, height, [height * 0.5]);
        ctx.fill();
        ctx.stroke();
        // Right to left: the label on the left takes what is left over.
        let x = right - margin - 7;
        const radius = height * 0.36;
        ctx.fillStyle = on ? "#89A" : "#333";
        ctx.beginPath();
        ctx.arc(x - radius, midY, radius, 0, Math.PI * 2);
        ctx.fill();
        x -= radius * 2;
        if (!lowQuality) {
            ctx.font = "12px sans-serif";
            x -= 4;
            ctx.textAlign = "right";
            ctx.fillStyle = on ? LiteGraph.WIDGET_TEXT_COLOR : LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
            ctx.fillText(on ? this.options.on : this.options.off, x, midY + 4);
            x -= Math.max(ctx.measureText(this.options.on).width, ctx.measureText(this.options.off).width) + 7;
            const labelX = margin + 10;
            const labelW = x - labelX;
            ctx.textAlign = "left";
            const full = `Enable ${groupLabel(this.group)}`;
            let label = full;
            while (label.length > 4 && ctx.measureText(label).width > labelW)
                label = label.slice(0, -2);
            if (label !== full)
                label += "…";
            ctx.fillText(label, labelX, midY + 4);
        }
        ctx.restore();
    }
    mouse(event, _pos, _node) {
        if (event.type !== "pointerdown" && event.type !== "mousedown")
            return false;
        if (event.button === 2)
            return false;
        setRow(this, !this.value);
        return true;
    }
}
// ---------------------------------------------------------------------------
// Refresh
// ---------------------------------------------------------------------------
// The "no groups" row, told apart from the group rows.
const infoRows = new WeakSet();
function refresh(node) {
    try {
        refreshUnsafe(node);
    }
    catch (e) {
        console.error("[BCNodes] Fast Groups Bypasser:", e);
    }
}
function refreshUnsafe(node) {
    if (app.configuringGraph)
        return;
    const groups = listGroups(node);
    const widgets = node.widgets ?? [];
    const current = rows(node);
    const inSync = groups.length === current.length &&
        groups.every((g, i) => current[i]?.group === g) &&
        (groups.length > 0 || widgets.some((w) => infoRows.has(w)));
    if (!inSync) {
        const width = node.size[0];
        if (node.widgets)
            node.widgets.splice(0, node.widgets.length);
        for (const group of groups)
            node.addCustomWidget(new GroupRow(node, group));
        if (!groups.length) {
            // The message is the label: a value would be right-aligned and
            // `disabled` would hide it in current frontends.
            const w = node.addWidget("text", "no groups in this graph", "", () => { }, {});
            if ("onClick" in w)
                w.onClick = () => { };
            w.mouse = () => true;
            infoRows.add(w);
            w.serialize = false;
            w.options.serialize = false;
        }
        const computed = node.computeSize();
        node.setSize([Math.max(width, computed[0]), computed[1]]);
        node.setDirtyCanvas(true, true);
        return;
    }
    let dirty = false;
    for (const w of current) {
        const active = isActive(w.group);
        const label = groupLabel(w.group);
        if (w.value === active && w.name === label)
            continue;
        if (w.value !== active)
            w.value = active;
        if (w.name !== label)
            w.name = label;
        dirty = true;
        // The Vue renderer paints each row in a canvas of its own, only on
        // triggerDraw; the node canvas repaints them all on setDirtyCanvas.
        w.triggerDraw?.();
    }
    if (dirty)
        node.setDirtyCanvas(true, false);
}
// Bypass all / Enable all / Toggle all, honouring toggleRestriction.
function applyAll(node, action) {
    const list = rows(node);
    const restriction = text(props(node), "toggleRestriction");
    const onlyOne = restriction.includes(" one");
    if (action === "bypass") {
        list.forEach((row, i) => setRow(row, restriction === "always one" && i === 0, true));
    }
    else if (action === "enable") {
        list.forEach((row, i) => setRow(row, !(onlyOne && i > 0), true));
    }
    else {
        let foundOne = false;
        for (const row of list) {
            const value = onlyOne && foundOne ? false : !row.value;
            foundOne = foundOne || value;
            setRow(row, value, true);
        }
        const last = list[list.length - 1];
        if (!foundOne && restriction === "always one" && last)
            setRow(last, true, true);
    }
}
// The tick each node refreshes on, and when its drawing last refreshed it.
const ticks = new WeakMap();
const lastRefresh = new WeakMap();
app.registerExtension({
    name: "BCNodes.FastGroupsBypasser",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE)
            return;
        Object.assign(nodeType, {
            "@sort": { type: "combo", values: ["position", "alphanumeric", "custom alphabet"] },
            "@customSortAlphabet": { type: "string" },
            "@matchColors": { type: "string" },
            "@matchTitle": { type: "string" },
            "@showAllGraphs": { type: "boolean" },
            "@toggleRestriction": { type: "combo", values: ["default", "max one", "always one"] },
        });
        after(nodeType.prototype, "onNodeCreated", function () {
            this.properties = { ...DEFAULTS, ...(this.properties ?? {}) };
            this.serialize_widgets = false;
            // No sockets: computeSize would still reserve a slot row that is
            // never drawn and leave a blank strip under the toggles.
            this.widgets_start_y = 6;
        });
        after(nodeType.prototype, "onAdded", function (..._args) {
            clearInterval(ticks.get(this));
            ticks.set(this, setInterval(() => refresh(this), TICK_MS));
            setTimeout(() => refresh(this), 0);
        });
        after(nodeType.prototype, "onRemoved", function () {
            clearInterval(ticks.get(this));
            ticks.delete(this);
        });
        after(nodeType.prototype, "onDrawForeground", function (..._args) {
            const now = performance.now();
            const last = lastRefresh.get(this);
            if (!last || now - last > 250) {
                lastRefresh.set(this, now);
                refresh(this);
            }
        });
        after(nodeType.prototype, "onPropertyChanged", function (..._args) {
            setTimeout(() => refresh(this), 0);
        });
        after(nodeType.prototype, "getExtraMenuOptions", function (_canvas, options) {
            options.push(null, { content: "Bypass all", callback: () => applyAll(this, "bypass") }, { content: "Enable all", callback: () => applyAll(this, "enable") }, { content: "Toggle all", callback: () => applyAll(this, "toggle") });
        });
    },
});
