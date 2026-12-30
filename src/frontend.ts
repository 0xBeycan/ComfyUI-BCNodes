import type {
	CanvasPointerEvent,
	IBaseWidget,
	IContextMenuValue,
	INodeOutputSlot,
	LGraphCanvas,
	LGraphNode,
	LiteGraphGlobal,
} from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { prop } from "./narrow.js";

// Everything the extensions take from inside ComfyUI's frontend: what it exposes to extensions but does not promise
// to keep (its canvas's own methods and menus, the Vue renderer's state, its stores). An extension reaches for none
// of it itself, so a frontend release that moves one of them is met here, once, for every node that uses it, and the
// frontends that differ are told apart here. The documented hooks (app.registerExtension, a node's or a widget's own
// callbacks) are used where they are needed. Not an extension: it only exports.

// The frontend's LiteGraph: the frontend puts it on window before it loads any extension (useGlobalLitegraph), and
// its types give it there as optional.
export function liteGraph(): LiteGraphGlobal {
	const { LiteGraph } = window;
	if (!LiteGraph) throw new Error("[BCNodes] the frontend's LiteGraph is not loaded");
	return LiteGraph;
}

// Whether the Vue renderer (Nodes 2.0) draws the nodes; the node canvas otherwise.
export function vueNodes(): boolean {
	return liteGraph().vueNodesMode;
}

// The colour the canvas gives links of a type, if it has one.
export function linkColor(type: unknown): string | undefined {
	return liteGraph().LGraphCanvas.link_type_colors[String(type)];
}

// The group colour of a named palette colour ("red"), if there is one.
export function groupColor(name: string): string | undefined {
	return liteGraph().LGraphCanvas.node_colors?.[name]?.groupcolor;
}

// The Vue renderer sizes a widget's own canvas from its arranged height and paints it only on triggerDraw; the node
// canvas paints the widget with its node.
export function repaintVueWidget(node: LGraphNode, widget: () => { triggerDraw?: () => void } | undefined): void {
	if (!vueNodes() || !node.graph) return;
	node.arrange();
	widget()?.triggerDraw?.();
}

// Whether the graph loaded was opened by the user: false for what the page loads by itself as it opens (the restored
// tabs, or ComfyUI's default workflow). tabsRestored is not in the published types: false until that load has ended,
// missing on an older frontend, which counts every graph as opened.
export function openedByUser(): boolean {
	return prop(app.extensionManager.workflow, "tabsRestored") !== false;
}

// The left end of the title bar's visible buttons on the node canvas (a subgraph node's "enter subgraph"), or its
// width without one: LGraphCanvas.drawNode draws them from the right end, each moved by its xOffset. A collapsed node
// shows none.
export function titleButtonsLeft(node: LGraphNode, ctx: CanvasRenderingContext2D): number {
	const width = node.renderingSize[0];
	let left = width;
	if (node.collapsed) return left;
	let x = width;
	for (const button of node.title_buttons) {
		if (!button.visible) continue;
		x -= button.getWidth(ctx);
		left = Math.min(left, x + button.xOffset);
		x -= 2;
	}
	return left;
}

// A list to pick from, opened at the pointer. "dark" is what the frontend's Comfy.ContextMenuFilter keys on: menus
// with that class and more than four entries get a filter box.
export function openList(title: string, entries: string[], event: CanvasPointerEvent, pick: (entry: unknown) => void) {
	const LiteGraph = liteGraph();
	new LiteGraph.ContextMenu(entries, {
		event,
		title,
		className: "dark",
		scale: Math.max(1, app.canvas.ds?.scale ?? 1),
		callback: pick,
	});
}

// A right click on a widget of the node canvas opens a menu of its own. The canvas asks getSlotInPosition first and,
// on a slot, shows the slot menu titled with the slot's type: a widget `menuOf` gives a menu for is reported as a
// pseudo slot (its type the menu's title, at no index), and the node answers getSlotMenuOptions with the menu's
// entries, which the canvas shows in place of its own (from frontend 1.62 its own look the slot up by its index and
// fail on a widget). The answer is set for that press alone: where the node has one, a real slot would get it too.
// The Vue renderer never asks: there the entries belong on the node's own menu (getExtraMenuOptions).
export function widgetMenus<W extends IBaseWidget>(
	proto: { getSlotInPosition?: LGraphNode["getSlotInPosition"] },
	widgets: (node: LGraphNode) => W[],
	menuOf: (node: LGraphNode, widget: W) => { title: string; entries: () => IContextMenuValue[] },
): void {
	type FoundSlot = NonNullable<ReturnType<LGraphNode["getSlotInPosition"]>>;
	const original = proto.getSlotInPosition;
	proto.getSlotInPosition = function (this: LGraphNode, canvasX, canvasY) {
		delete this.getSlotMenuOptions;
		const slot = original?.apply(this, [canvasX, canvasY]) ?? null;
		if (slot) return slot;
		const y = canvasY - this.pos[1];
		const height = liteGraph().NODE_WIDGET_HEIGHT;
		const widget = widgets(this).find((w) => w.last_y != null && y >= w.last_y && y < w.last_y + height);
		if (!widget) return slot;
		const menu = menuOf(this, widget);
		const output: INodeOutputSlot = {
			name: widget.name,
			type: menu.title,
			nameLocked: true,
			boundingRect: [0, 0, 0, 0],
		};
		const found: FoundSlot & { widget: W } = { widget, output, slot: -1, link_pos: [canvasX, canvasY] };
		this.getSlotMenuOptions = () => menu.entries();
		return found;
	};
}

// Runs `draw` after the canvas draws the links, at every frame, in both renderers; `name` labels its errors in the
// console. Called from an extension's setup.
export function drawAfterLinks(name: string, draw: (canvas: LGraphCanvas, ctx: CanvasRenderingContext2D) => void) {
	const proto: Pick<CanvasDrawing, "drawConnections"> = liteGraph().LGraphCanvas.prototype;
	const drawConnections = proto.drawConnections;
	proto.drawConnections = function (ctx, ...rest) {
		const r = drawConnections.call(this, ctx, ...rest);
		try {
			draw(this, ctx);
		} catch (e) {
			console.error(`[BCNodes] ${name}:`, e);
		}
		return r;
	};
}

// Drawing on the nodes in both renderers, for Anything Everywhere's markers and the Process
// Monitor's node times. The frontend's extension API has no hook that draws on every node in both
// renderers (a node's onDrawForeground runs on the node canvas only, for the node types an extension wraps), so the
// canvas's own drawing is wrapped. On the node canvas a drawer runs after the frontend draws the node
// (LGraphCanvas.drawNode). Vue nodes are elements above the node canvas, so what drawNode draws lies under them: there
// the drawers run on the overlay canvas the frontend keeps above them (for the links being dragged), which it clears
// on every frame before the canvas's onDrawForeground, with the transform the frontend draws on it with. Either way
// the context is at the node's origin: its body's top-left corner, the title bar above it (from -NODE_TITLE_HEIGHT to
// 0). Call drawOnNodes from an extension's setup, when the canvas
// exists.

export type NodeDrawer = (node: LGraphNode, ctx: CanvasRenderingContext2D, canvas: LGraphCanvas) => void;

// The frontend's methods wrapped here, read as function properties: each original is called with call.
type CanvasDrawing = {
	drawNode: (this: LGraphCanvas, ...args: Parameters<LGraphCanvas["drawNode"]>) => void;
	drawConnections: (this: LGraphCanvas, ...args: Parameters<LGraphCanvas["drawConnections"]>) => void;
};

const drawers: { name: string; draw: NodeDrawer }[] = [];

function drawAll(node: LGraphNode, ctx: CanvasRenderingContext2D, canvas: LGraphCanvas): void {
	for (const { name, draw } of drawers) {
		ctx.save();
		try {
			draw(node, ctx, canvas);
		} catch (e) {
			console.error(`[BCNodes] ${name}:`, e);
		} finally {
			ctx.restore();
		}
	}
}

function drawOverlay(canvas: LGraphCanvas): void {
	const ctx = canvas.overlayCtx;
	const overlay = canvas.overlayCanvas;
	if (!liteGraph().vueNodesMode || !ctx || !overlay) return;
	const scale = overlay.width / (overlay.clientWidth || 1);
	ctx.save();
	ctx.setTransform(scale, 0, 0, scale, 0, 0);
	canvas.ds.toCanvasContext(ctx);
	for (const node of canvas.visible_nodes) {
		ctx.save();
		ctx.translate(node.pos[0], node.pos[1]);
		drawAll(node, ctx, canvas);
		ctx.restore();
	}
	ctx.restore();
}

function install(): void {
	const LiteGraph = liteGraph();
	const proto: Pick<CanvasDrawing, "drawNode"> = LiteGraph.LGraphCanvas.prototype;
	const drawNode = proto.drawNode;
	proto.drawNode = function (node, ctx) {
		drawNode.call(this, node, ctx);
		if (!LiteGraph.vueNodesMode) drawAll(node, ctx, this); // Vue nodes: drawOverlay
	};
	const onDrawForeground = app.canvas.onDrawForeground;
	app.canvas.onDrawForeground = function (ctx, area) {
		onDrawForeground?.call(this, ctx, area);
		drawOverlay(this);
	};
}

// Adds a drawer, run on every visible node at every frame; `name` labels its errors in the console.
export function drawOnNodes(name: string, draw: NodeDrawer): void {
	if (!drawers.length) install();
	drawers.push({ name, draw });
}
