import type { IBaseWidget, IWidgetOptions, LGraphCanvas, LGraphNode, Size } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";

// Math Expression — shows the last result and narrows the a / b / c sockets
// to the types the expression can use. The node canvas draws the result in
// the node's corner (onDrawForeground); the Vue renderer never calls that, so
// there a result row shows it instead. The row is not serialized and takes no
// height on the node canvas.

const NODE_TYPE = "BC_MathExpression";
const INPUT_TYPES = "INT,FLOAT,IMAGE,LATENT";
const RESULT_TYPE = "BC_MATH_RESULT";

// The node's last result: the first of the `value` list its output carries (nodes/math_expression.py), a number.
function lastResult(node: LGraphNode): unknown {
	const value = app.nodeOutputs?.[String(node.id)]?.value;
	return Array.isArray(value) ? value[0] : undefined;
}

// A result as the node shows it.
function resultText(value: unknown): string {
	return typeof value === "string" ? value : JSON.stringify(value);
}

class ResultRow implements IBaseWidget {
	[key: symbol]: boolean;
	type = RESULT_TYPE;
	name = "result";
	value = null;
	options: IWidgetOptions = { serialize: false };
	serialize = false;
	declare y: number;

	// -4: the node canvas adds 4 per widget, so the row takes no space there.
	computeSize(width: number): Size {
		const LiteGraph = liteGraph();
		return [width, LiteGraph.vueNodesMode ? LiteGraph.NODE_WIDGET_HEIGHT : -4];
	}

	draw(ctx: CanvasRenderingContext2D, node: LGraphNode, width: number, y: number, height: number): void {
		const LiteGraph = liteGraph();
		if (!LiteGraph.vueNodesMode) return;
		const value = lastResult(node);
		ctx.save();
		ctx.font = "bold 12px sans-serif";
		ctx.textAlign = "right";
		ctx.fillStyle = value === undefined ? LiteGraph.WIDGET_SECONDARY_TEXT_COLOR : "dodgerblue";
		ctx.fillText(value === undefined ? "no result yet" : resultText(value), width - 15, y + height / 2 + 4);
		ctx.restore();
	}
}

// The node hooks chained here, typed as function properties rather than methods: each original is read apart from
// the prototype and called on the node with apply, which the lint (unbound-method) cannot see for a method.
type Hooks = { [K in "onNodeCreated" | "onExecuted" | "onDrawForeground"]?: LGraphNode[K] };

app.registerExtension({
	name: "BCNodes.MathExpression",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;
		const proto: Hooks = nodeType.prototype;

		const onNodeCreated = proto.onNodeCreated;
		proto.onNodeCreated = function (this: LGraphNode) {
			const r = onNodeCreated?.apply(this);
			try {
				for (const input of this.inputs ?? []) {
					if (["a", "b", "c"].includes(input.name)) input.type = INPUT_TYPES;
				}
				this.addCustomWidget(new ResultRow());
			} catch (e) {
				console.error("[BCNodes]", e);
			}
			return r;
		};

		// The Vue renderer paints the row in a canvas of its own, only on triggerDraw.
		const onExecuted = proto.onExecuted;
		proto.onExecuted = function (this: LGraphNode, output) {
			const r = onExecuted?.apply(this, [output]);
			this.widgets?.find((w) => w.type === RESULT_TYPE)?.triggerDraw?.();
			return r;
		};

		const onDrawForeground = proto.onDrawForeground;
		proto.onDrawForeground = function (
			this: LGraphNode,
			ctx: CanvasRenderingContext2D,
			canvas: LGraphCanvas,
			canvasElement: HTMLCanvasElement,
		) {
			const r = onDrawForeground?.apply(this, [ctx, canvas, canvasElement]);
			const value = lastResult(this);
			if (this.flags?.collapsed || value === undefined) return r;
			const text = resultText(value);
			ctx.save();
			ctx.font = "bold 12px sans-serif";
			ctx.fillStyle = "dodgerblue";
			ctx.textAlign = "right";
			ctx.fillText(text, this.size[0] - 6, liteGraph().NODE_SLOT_HEIGHT * 3);
			ctx.restore();
			return r;
		};
	},
});
