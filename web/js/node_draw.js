import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";
const drawers = [];
function drawAll(node, ctx, canvas) {
    for (const { name, draw } of drawers) {
        ctx.save();
        try {
            draw(node, ctx, canvas);
        }
        catch (e) {
            console.error(`[BCNodes] ${name}:`, e);
        }
        finally {
            ctx.restore();
        }
    }
}
function drawOverlay(canvas) {
    const ctx = canvas.overlayCtx;
    const overlay = canvas.overlayCanvas;
    if (!liteGraph().vueNodesMode || !ctx || !overlay)
        return;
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
function install() {
    const LiteGraph = liteGraph();
    const proto = LiteGraph.LGraphCanvas.prototype;
    const drawNode = proto.drawNode;
    proto.drawNode = function (node, ctx) {
        drawNode.call(this, node, ctx);
        if (!LiteGraph.vueNodesMode)
            drawAll(node, ctx, this); // Vue nodes: drawOverlay
    };
    const onDrawForeground = app.canvas.onDrawForeground;
    app.canvas.onDrawForeground = function (ctx, area) {
        onDrawForeground?.call(this, ctx, area);
        drawOverlay(this);
    };
}
// Adds a drawer, run on every visible node at every frame; `name` labels its errors in the console.
export function drawOnNodes(name, draw) {
    if (!drawers.length)
        install();
    drawers.push({ name, draw });
}
