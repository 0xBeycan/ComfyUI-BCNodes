import { app } from "../../../scripts/app.js";
import { after } from "./edited_fields.js";
import { liteGraph } from "./litegraph.js";
import { applyType, followedType } from "./wildcard_type.js";
// Select Switch — one input per named option; `selected` (a combo listing the
// option names) picks the input that comes out. The options are the node's
// inputs that are not widget sockets, so they are saved and restored with the
// workflow like any other slot. Under the combo one canvas widget lists them:
//   ● option_a .......................... ✕
// click a name to rename it (the link stays: only the slot's name changes),
// ✕ to remove it; "+ Add option" appends one. Empty, duplicate and reserved
// names are refused. The socket type follows what is connected
// (wildcard_type.js).
const LiteGraph = liteGraph();
const NODE_TYPE = "BC_SelectSwitch";
const SELECTED = "selected";
// `selected` is the widget; `self` would collide with the backend method's
// first argument (nodes/select_switch.py).
const RESERVED = new Set([SELECTED, "self"]);
const ROWS_TYPE = "BC_SELECT_OPTION_ROWS";
const ROW_GAP = 4;
function optionSlots(node) {
    const slots = [];
    for (let i = 0; i < (node.inputs?.length ?? 0); i++) {
        const input = node.inputs[i];
        if (input && !input.widget && input.name !== SELECTED)
            slots.push(i);
    }
    return slots;
}
function optionNames(node) {
    return optionSlots(node).map((i) => node.inputs[i]?.name ?? "");
}
function selectedWidget(node) {
    return node.widgets?.find((w) => w.name === SELECTED);
}
function warn(detail) {
    const toast = app.extensionManager?.toast;
    if (toast?.add)
        toast.add({ severity: "warn", summary: "Select Switch", detail, life: 4000 });
    else
        window.alert(`Select Switch: ${detail}`);
}
// The trimmed name, or null (after telling the user why) when it cannot be used.
function checkName(node, raw, current) {
    const name = raw.trim();
    if (!name) {
        warn("An option name cannot be empty.");
        return null;
    }
    if (RESERVED.has(name)) {
        warn(`"${name}" is reserved; choose another option name.`);
        return null;
    }
    if (name !== current && (node.inputs ?? []).some((input) => input.name === name)) {
        warn(`An option named "${name}" already exists.`);
        return null;
    }
    return name;
}
function refresh(node) {
    const width = node.size[0];
    const slots = optionSlots(node);
    const names = slots.map((i) => node.inputs[i]?.name ?? "");
    for (const i of slots) {
        const input = node.inputs[i];
        if (!input)
            continue;
        // Renamed through the rows only, so the slot and the combo never disagree.
        input.nameLocked = true;
        input.label = undefined;
        input.localized_name = undefined;
    }
    const combo = selectedWidget(node);
    if (combo) {
        // A copy promoted out of a subgraph takes these values when the workflow
        // loads; the frontend does not pass later changes on to it.
        combo.options.values = names;
        if (typeof combo.value !== "string" || !names.includes(combo.value))
            combo.value = names[0] ?? "";
    }
    applyType(node, slots, followedType(node, slots));
    const computed = node.computeSize();
    node.setSize([Math.max(width, computed[0]), computed[1]]);
    node.setDirtyCanvas?.(true, true);
    // The Vue renderer paints the rows in a canvas of their own, sized from the
    // widget's arranged height and painted only on triggerDraw.
    if (LiteGraph.vueNodesMode && node.graph) {
        node.arrange();
        node.widgets?.find((w) => w.type === ROWS_TYPE)?.triggerDraw?.();
    }
}
// The canvas's prompt opens where the pointer event it is given happened. The Vue renderer calls a button's
// callback without one (WidgetButton), so there the frontend's own prompt dialog asks.
function askName(title, value, event, done) {
    if (event) {
        app.canvas.prompt(title, value, done, event);
        return;
    }
    void app.extensionManager.dialog
        .prompt({ title: "Select Switch", message: title, defaultValue: value })
        .then((answer) => answer != null && done(answer));
}
function addOption(node, event) {
    const taken = new Set(optionNames(node));
    let n = taken.size + 1;
    while (taken.has(`option_${n}`))
        n++;
    askName("Option name", `option_${n}`, event, (value) => {
        const name = checkName(node, value, null);
        if (name == null)
            return;
        node.addInput(name, followedType(node, optionSlots(node)));
        refresh(node);
    });
}
function renameOption(node, slot, event) {
    const input = node.inputs[slot];
    if (!input)
        return;
    const old = input.name;
    askName("Rename option", old, event, (value) => {
        const name = checkName(node, value, old);
        if (name == null || name === old)
            return;
        input.name = name;
        const combo = selectedWidget(node);
        if (combo && combo.value === old)
            combo.value = name;
        refresh(node);
    });
}
function removeOption(node, slot) {
    node.removeInput(slot);
    refresh(node);
}
class OptionRows {
    type = ROWS_TYPE;
    name = "option_rows";
    node;
    value = null;
    options = { serialize: false };
    serialize = false;
    y = 0;
    // Where the rows were drawn, for mouse(): the Vue renderer draws them in a canvas of their own, at its own y and
    // width.
    top = 0;
    right = 0;
    constructor(node) {
        this.node = node;
    }
    rowCount() {
        return Math.max(1, optionSlots(this.node).length);
    }
    computeSize(width = 0) {
        const h = LiteGraph.NODE_WIDGET_HEIGHT;
        return [width, this.rowCount() * (h + ROW_GAP) - ROW_GAP];
    }
    draw(ctx, node, width, y) {
        if (ctx.canvas === app.canvas?.canvas)
            width = node.size[0];
        const h = LiteGraph.NODE_WIDGET_HEIGHT;
        const left = 15;
        const right = width - 15;
        const slots = optionSlots(node);
        const selected = selectedWidget(node)?.value;
        this.top = y;
        this.right = right;
        ctx.save();
        ctx.font = "12px sans-serif";
        if (!slots.length) {
            ctx.fillStyle = LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
            ctx.textAlign = "center";
            ctx.fillText("No options yet: + Add option", width / 2, y + h / 2 + 4);
            ctx.restore();
            return;
        }
        slots.forEach((slot, k) => {
            const top = y + k * (h + ROW_GAP);
            const midY = top + h / 2;
            const name = node.inputs[slot]?.name ?? "";
            ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
            ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
            ctx.beginPath();
            ctx.roundRect(left, top, right - left, h, [h * 0.5]);
            ctx.fill();
            ctx.stroke();
            ctx.beginPath();
            ctx.arc(left + 14, midY, 5, 0, Math.PI * 2);
            ctx.fillStyle = name === selected ? "#7fbf6a" : "#555";
            ctx.fill();
            ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
            ctx.textAlign = "left";
            const nameW = right - 28 - (left + 28);
            let label = name;
            while (label.length > 4 && ctx.measureText(label).width > nameW)
                label = label.slice(0, -2);
            ctx.fillText(label === name ? name : `${label}…`, left + 28, midY + 4);
            ctx.fillStyle = LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
            ctx.textAlign = "center";
            ctx.fillText("✕", right - 14, midY + 4);
        });
        ctx.restore();
    }
    mouse(event, pos, node) {
        if (event.type !== "pointerdown" && event.type !== "mousedown")
            return false;
        if (event.button === 2)
            return false;
        const h = LiteGraph.NODE_WIDGET_HEIGHT;
        const k = Math.floor((pos[1] - this.top) / (h + ROW_GAP));
        const slots = optionSlots(node);
        const slot = slots[k];
        if (slot === undefined)
            return false;
        if (pos[0] >= this.right - 28)
            removeOption(node, slot);
        else
            renameOption(node, slot, event);
        return true;
    }
}
app.registerExtension({
    name: "BCNodes.SelectSwitch",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_TYPE)
            return;
        after(nodeType.prototype, "onNodeCreated", function () {
            this.addCustomWidget(new OptionRows(this));
            const add = this.addWidget("button", "add_option", undefined, (_value, _canvas, _node, _pos, event) => addOption(this, event));
            add.label = "+ Add option";
            add.serialize = false;
            add.options.serialize = false;
            refresh(this);
        });
        after(nodeType.prototype, "onConfigure", function (..._args) {
            refresh(this);
        });
        after(nodeType.prototype, "onConnectionsChange", function (..._args) {
            if (!app.configuringGraph)
                setTimeout(() => refresh(this), 0);
        });
    },
});
