import { app } from "../../../scripts/app.js";

// Show Text — one read-only, growing text box per element of the incoming
// text (a list gives several boxes). The boxes are re-created from the saved
// widget values when a workflow is loaded.

const NODE_TYPE = "BC_ShowText";
const VALUES = Symbol("bcnodes.showtext.values");
const CHAINS = Symbol("bcnodes.showtext.chains");

// node.addDOMWidget chains these callbacks on the node once per box and never
// unchains them (the frontend's domWidget.ts addWidget). The node's own ones
// from before the boxes are put back when the boxes go, so a run does not
// leave the old boxes' callbacks behind.
const CHAINED = ["onAdded", "onRemoved", "onResize"];

// The node's own callbacks: undefined where it has none of its own.
const ownCallbacks = (node) => Object.fromEntries(CHAINED.map((key) => [key, Object.hasOwn(node, key) ? node[key] : undefined]));

function clearBoxes(node) {
	for (const w of node.widgets?.filter((w) => String(w.name ?? "").startsWith("text_")) ?? []) node.removeWidget(w);
	const chains = node[CHAINS];
	if (!chains) return;
	node[CHAINS] = undefined;
	const now = ownCallbacks(node);
	for (const key of CHAINED) {
		if (now[key] !== chains.after[key]) {
			console.warn(`[BCNodes] Show Text #${node.id}: node.${key} was chained again after the text boxes; the old boxes' ${key} callbacks stay on the node`);
		} else if (chains.before[key] === undefined) {
			delete node[key];
		} else {
			node[key] = chains.before[key];
		}
	}
}

function populate(node, text) {
	clearBoxes(node);
	const before = ownCallbacks(node);
	let values = Array.isArray(text) ? [...text] : [text];
	values = values.flatMap((v) => (Array.isArray(v) ? v : [v]));
	if (values.length > 1 && !values[0]) values.shift();
	for (const value of values) {
		// A "customtext" DOM widget, the type of the frontend's own multiline
		// boxes. The Vue renderer draws it with its own textarea, from the value
		// the widget store registers when the box is added: the text is in the
		// element before then.
		const name = `text_${node.widgets?.length ?? 0}`;
		const element = document.createElement("textarea");
		element.className = "comfy-multiline-input";
		element.placeholder = name;
		element.spellcheck = !!app.extensionManager.setting.get("Comfy.TextareaWidget.Spellcheck");
		element.readOnly = true;
		element.style.opacity = 0.6;
		element.value = value == null ? "" : String(value);
		// On the classic canvas, gestures over the box reach the canvas as over
		// the frontend's own multiline boxes: ctrl+wheel, a trackpad with its
		// gestures on and a sideways wheel go to the canvas, a vertical wheel
		// scrolls the box while it can scroll; the middle button pans.
		element.addEventListener("wheel", (event) => {
			const trackpad = Math.abs(event.deltaX) > 0 || Math.abs(event.deltaY) < 50;
			const gesture = event.ctrlKey || Math.abs(event.deltaX) > Math.abs(event.deltaY) ||
				(trackpad && !!app.extensionManager.setting.get("LiteGraph.Pointer.TrackpadGestures"));
			if (!gesture && element.scrollHeight > element.clientHeight) {
				event.stopPropagation();
				return;
			}
			event.preventDefault();
			if (gesture) event.stopPropagation();
			app.canvas.processMouseWheel(event);
		});
		element.addEventListener("pointerdown", (event) => {
			if (event.button === 1 || event.buttons === 4) app.canvas.processMouseDown(event);
		});
		element.addEventListener("pointermove", (event) => {
			if ((event.buttons & 4) === 4) app.canvas.processMouseMove(event);
		});
		element.addEventListener("pointerup", (event) => {
			if (event.button === 1) app.canvas.processMouseUp(event);
		});
		node.addDOMWidget(name, "customtext", element, {
			getValue: () => element.value,
			setValue: (v) => (element.value = v),
			// Saved with the workflow, kept out of the prompt: a box in the prompt
			// would change the node's cache key every time the shown text changes
			// and re-run everything below it once more.
			serialize: false,
			// The Vue renderer draws its own textarea, read-only through this option.
			read_only: true,
		});
	}
	node[CHAINS] = { before, after: ownCallbacks(node) };
	requestAnimationFrame(() => {
		const size = node.computeSize();
		size[0] = Math.max(size[0], node.size[0]);
		size[1] = Math.max(size[1], node.size[1]);
		node.setSize(size);
		app.rootGraph.setDirtyCanvas(true, false);
	});
}

app.registerExtension({
	name: "BCNodes.ShowText",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;

		const onExecuted = nodeType.prototype.onExecuted;
		nodeType.prototype.onExecuted = function (message, ...rest) {
			const r = onExecuted?.apply(this, [message, ...rest]);
			if (message?.text !== undefined) populate(this, message.text);
			return r;
		};

		// The frontend rebuilds widgets from the node def on configure, so the
		// saved values are captured first and the boxes recreated afterwards.
		const configure = nodeType.prototype.configure;
		nodeType.prototype.configure = function (info, ...rest) {
			this[VALUES] = info?.widgets_values;
			return configure?.apply(this, [info, ...rest]);
		};

		const onConfigure = nodeType.prototype.onConfigure;
		nodeType.prototype.onConfigure = function (...args) {
			const r = onConfigure?.apply(this, args);
			try {
				const values = this[VALUES];
				if (values?.length) requestAnimationFrame(() => populate(this, values));
			} catch (e) {
				console.error("[BCNodes]", e);
			}
			return r;
		};
	},
});
