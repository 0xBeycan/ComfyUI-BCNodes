import { app } from "../../../scripts/app.js";
import { ComfyWidgets } from "../../../scripts/widgets.js"; // deprecated-kept: frontend 1.59.15 names no public replacement for its multiline STRING widget
// Show Text — one read-only, growing text box per element of the incoming
// text (a list gives several boxes). The boxes are re-created from the saved
// widget values when a workflow is loaded.
const NODE_TYPE = "BC_ShowText";
// The widget values a node was configured with, kept until onConfigure recreates its boxes.
const savedValues = new WeakMap();
function clearBoxes(node) {
    const keep = node.widgets?.filter((w) => !String(w.name ?? "").startsWith("text_")) ?? [];
    for (const w of node.widgets ?? [])
        if (!keep.includes(w))
            w.onRemove?.();
    node.widgets?.splice(0, node.widgets.length, ...keep);
}
function populate(node, text) {
    clearBoxes(node);
    const items = (v) => {
        if (!Array.isArray(v))
            return [v];
        const list = v;
        return list;
    };
    const values = items(text).flatMap(items);
    if (values.length > 1 && !values[0])
        values.shift();
    for (const value of values) {
        const w = ComfyWidgets.STRING(node, `text_${node.widgets?.length ?? 0}`, ["STRING", { multiline: true }], app).widget;
        // Saved with the workflow, kept out of the prompt: a box in the prompt
        // would change the node's cache key every time the shown text changes
        // and re-run everything below it once more.
        w.options = w.options ?? {};
        w.options.serialize = false;
        // The Vue renderer draws its own textarea, read-only through this option.
        w.options.read_only = true;
        // The node canvas's box: the multiline widget's textarea (widget.element; frontend 1.59 deprecates
        // its old name, inputEl), which the widget's type does not name.
        const input = "element" in w ? w.element : undefined;
        if (input instanceof HTMLTextAreaElement) {
            input.readOnly = true;
            input.style.opacity = "0.6";
        }
        w.value = value == null ? "" : typeof value === "string" ? value : JSON.stringify(value);
    }
    requestAnimationFrame(() => {
        const size = node.computeSize();
        size[0] = Math.max(size[0], node.size[0]);
        size[1] = Math.max(size[1], node.size[1]);
        node.setSize(size);
        app.graph?.setDirtyCanvas(true, false);
    });
}
app.registerExtension({
    name: "BCNodes.ShowText",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE)
            return;
        const proto = nodeType.prototype;
        const onExecuted = proto.onExecuted;
        proto.onExecuted = function (message) {
            const r = onExecuted?.apply(this, [message]);
            if (message?.text !== undefined)
                populate(this, message.text);
            return r;
        };
        // The frontend rebuilds widgets from the node def on configure, so the
        // saved values are captured first and the boxes recreated afterwards.
        const configure = proto.configure;
        proto.configure = function (info) {
            savedValues.set(this, info?.widgets_values);
            return configure?.apply(this, [info]);
        };
        const onConfigure = proto.onConfigure;
        proto.onConfigure = function (info) {
            const r = onConfigure?.apply(this, [info]);
            try {
                const values = savedValues.get(this);
                if (Array.isArray(values) && values.length)
                    requestAnimationFrame(() => populate(this, values));
            }
            catch (e) {
                console.error("[BCNodes]", e);
            }
            return r;
        };
    },
});
