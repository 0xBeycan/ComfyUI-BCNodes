import type { LGraphCanvas, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";

// Drawing on the nodes in both renderers, for Anything Everywhere's markers (anything_everywhere.js) and the Process
// Monitor's node times (node_times.js). The frontend's extension API has no hook that draws on every node in both
// renderers (a node's onDrawForeground runs on the node canvas only, for the node types an extension wraps), so the
// canvas's own drawing is wrapped. On the node canvas a drawer runs after the frontend draws the node
// (LGraphCanvas.drawNode). Vue nodes are elements above the node canvas, so what drawNode draws lies under them: there
// the drawers run on the overlay canvas the frontend keeps above them (for the links being dragged), which it clears
// on every frame before the canvas's onDrawForeground, with the transform the frontend draws on it with. Either way
// the context is at the node's origin: its body's top-left corner, the title bar above it (from -NODE_TITLE_HEIGHT to
// 0). Not an extension: the modules that use it register their own and call drawOnNodes from their setup, when the
// canvas exists.

export type NodeDrawer = (node: LGraphNode, ctx: CanvasRenderingContext2D, canvas: LGraphCanvas) => void;

// The frontend's method wrapped here, read as a function property: the original is called with call.
type CanvasDrawing = { drawNode: (this: LGraphCanvas, ...args: Parameters<LGraphCanvas["drawNode"]>) => void };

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
	const proto: CanvasDrawing = LiteGraph.LGraphCanvas.prototype;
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
