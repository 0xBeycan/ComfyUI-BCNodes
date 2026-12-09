import type { LGraphCanvas } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";

// Align — alignment and distribution buttons for the selection toolbox.
// Works on whatever the canvas can select: nodes, groups, reroutes and
// subgraph nodes. Moving a group moves its contents; a node that sits inside a
// selected group is left to the group so it is not moved twice. Every action
// is one undo step.

const LiteGraph = liteGraph();

const PREFIX = "BCNodes.Align.";

type Item = LGraphCanvas["selectedItems"] extends Set<infer T> ? T : never;
type Axis = 0 | 1;
type Mode = "min" | "center" | "max" | "distribute";
type Action = { id: string; label: string; icon: string; axis: Axis; mode: Mode };
type Rect = [number, number, number, number];

const ACTIONS: Action[] = [
	{ id: "Left", label: "Align left", icon: "pi pi-align-left", axis: 0, mode: "min" },
	{ id: "CenterH", label: "Align horizontal centers", icon: "pi pi-align-center", axis: 0, mode: "center" },
	{ id: "Right", label: "Align right", icon: "pi pi-align-right", axis: 0, mode: "max" },
	{ id: "Top", label: "Align top", icon: "pi pi-align-left bcnodes-rot90", axis: 1, mode: "min" },
	{ id: "CenterV", label: "Align vertical centers", icon: "pi pi-align-center bcnodes-rot90", axis: 1, mode: "center" },
	{ id: "Bottom", label: "Align bottom", icon: "pi pi-align-right bcnodes-rot90", axis: 1, mode: "max" },
	{ id: "DistributeH", label: "Distribute horizontally", icon: "pi pi-arrows-h", axis: 0, mode: "distribute" },
	{ id: "DistributeV", label: "Distribute vertically", icon: "pi pi-arrows-v", axis: 1, mode: "distribute" },
];

function ensureStyle(): void {
	if (document.getElementById("bcnodes-align-style")) return;
	const style = document.createElement("style");
	style.id = "bcnodes-align-style";
	style.textContent = ".bcnodes-rot90{display:inline-block;transform:rotate(90deg)}";
	document.head.appendChild(style);
}

// A group's contents: `children`, or `_children` on frontends that named it so.
function contents(item: Item): ReadonlySet<Item> | undefined {
	if (item.children instanceof Set) return item.children;
	if ("_children" in item && item._children instanceof Set) return item._children;
	return undefined;
}

// Selected items minus those already carried by a selected group.
function topLevelSelection(canvas: LGraphCanvas | undefined): Item[] {
	const items = [...(canvas?.selectedItems ?? [])];
	const groups = items.filter((i) => contents(i));
	return items.filter((item) => !groups.some((g) => g !== item && contents(g)?.has(item)));
}

// [x, y, w, h] from pos / size (boundingRect is only refreshed while the
// canvas draws, so it can be stale right after a move). A node's rect
// includes its title bar; a group's pos already is its top-left corner.
function rectOf(item: Item): Rect {
	const w = item.size?.[0] ?? 0;
	const h = item.size?.[1] ?? 0;
	const title = item instanceof LiteGraph.LGraphNode && !item.flags.collapsed ? LiteGraph.NODE_TITLE_HEIGHT : 0;
	return [item.pos[0], item.pos[1] - title, w, h + title];
}

function moveBy(item: Item, dx: number, dy: number): void {
	if (!dx && !dy) return;
	item.move(dx, dy);
}

// Each item with how far it moves along the axis.
function deltas(items: Item[], axis: Axis, mode: Mode): [Item, number][] {
	const rects = items.map((item) => ({ item, r: rectOf(item) }));
	const start = (r: Rect) => r[axis];
	const size = (r: Rect) => (axis === 0 ? r[2] : r[3]);
	const end = (r: Rect) => start(r) + size(r);

	if (mode === "distribute") {
		if (items.length < 3) return [];
		const order = [...rects].sort((a, b) => start(a.r) - start(b.r));
		const first = order[0];
		const last = order[order.length - 1];
		if (!first || !last) return [];
		const span = end(last.r) - start(first.r);
		const total = order.reduce((sum, { r }) => sum + size(r), 0);
		const gap = (span - total) / (order.length - 1);
		let cursor = start(first.r);
		const out: [Item, number][] = [];
		for (const { item, r } of order) {
			out.push([item, cursor - start(r)]);
			cursor += size(r) + gap;
		}
		return out;
	}

	const lo = Math.min(...rects.map(({ r }) => start(r)));
	const hi = Math.max(...rects.map(({ r }) => end(r)));
	return rects.map(({ item, r }) => {
		if (mode === "min") return [item, lo - start(r)];
		if (mode === "max") return [item, hi - end(r)];
		return [item, (lo + hi) / 2 - (start(r) + size(r) / 2)];
	});
}

function run(action: Action): void {
	const canvas = app.canvas;
	const graph = canvas?.graph;
	const items = topLevelSelection(canvas);
	if (items.length < 2) return;
	const moves = deltas(items, action.axis, action.mode).filter(([, d]) => Math.abs(d) > 0.01);
	if (!moves.length) return;

	graph?.beforeChange?.();
	for (const [item, d] of moves) moveBy(item, action.axis === 0 ? d : 0, action.axis === 1 ? d : 0);
	graph?.afterChange?.();
	canvas.setDirty(true, true);
}

app.registerExtension({
	name: "BCNodes.Align",

	commands: ACTIONS.map((a) => ({
		id: PREFIX + a.id,
		label: a.label,
		icon: a.icon,
		function: () => run(a),
	})),

	// Shown when two or more items are selected; distribute needs three.
	getSelectionToolboxCommands() {
		const count = app.canvas?.selectedItems?.size ?? 0;
		if (count < 2) return [];
		return ACTIONS.filter((a) => a.mode !== "distribute" || count >= 3).map((a) => PREFIX + a.id);
	},

	setup() {
		ensureStyle();
	},
});
