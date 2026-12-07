import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import { after } from "./edited_fields.js";
import { liteGraph } from "./litegraph.js";
// Power Lora Loader and Quantized Power Lora Loader — one row per LoRA, drawn as a single canvas widget:
//   [●] lora file name ............ [◀ 1.00 ▶]
// Click the dot to toggle, the name to pick a file, the arrows to step the
// strength by 0.05, the number to type it. "+ Add LoRA" appends a row; a
// right click on a row (or the node menu's "LoRA N" entries) toggles, moves
// or removes it. Each row is serialized
// as {on, lora, strength} and reaches the backend as lora_N in row order. A
// row keeps the name it was created with (numbers may have gaps): current
// frontends route widget renames through a store that silently refuses a
// name already in use, so rows are never renamed.
//
// A row's value comes from a saved workflow as it was saved: its fields are `unknown`, read as the row draws and
// serializes them.
const NODE_TYPES = new Set(["BC_PowerLoraLoader", "BC_QuantizedPowerLoraLoader"]);
const ROW_TYPE = "BC_LORA_ROW";
const STEP = 0.05;
const NONE = "None";
const isRecord = (value) => typeof value === "object" && value !== null;
const isStrings = (value) => Array.isArray(value) && value.every((item) => typeof item === "string");
function isRow(w) {
    const value = w.value;
    return w.type === ROW_TYPE && isRecord(value) && "on" in value && "lora" in value && "strength" in value;
}
// The LoRA files (core's LoraLoader lists them): read on first use and again on ComfyUI's node-definition
// refresh (R / Refresh). A failed read is not kept, so the next use asks again.
let loraList = null;
async function getLoraList() {
    if (loraList)
        return loraList;
    try {
        const res = await api.fetchApi("/object_info/LoraLoader");
        const list = loraNames(await res.json());
        if (!list)
            throw new Error(`no LoRA list in the answer (HTTP ${res.status})`);
        loraList = list;
    }
    catch (e) {
        console.warn("[BCNodes] Power Lora Loader: could not list LoRAs", e);
        return [];
    }
    return loraList;
}
// LoraLoader's lora_name list in node definitions keyed by node type (/object_info's answer); null without one.
function loraNames(defs) {
    const loader = isRecord(defs) ? defs.LoraLoader : undefined;
    const input = isRecord(loader) ? loader.input : undefined;
    const required = isRecord(input) ? input.required : undefined;
    const spec = isRecord(required) ? required.lora_name : undefined;
    const list = Array.isArray(spec) ? spec[0] : undefined;
    return isStrings(list) ? list : null;
}
function fmt(v) {
    return (Math.round(v * 100) / 100).toFixed(2);
}
// The text a row shows for its LoRA.
function loraLabel(value) {
    const lora = value.lora || NONE;
    return typeof lora === "string" ? lora : JSON.stringify(lora);
}
// The node canvas repaints on setDirtyCanvas; the Vue renderer paints the
// row in a canvas of its own, only on triggerDraw.
function redraw(node, w) {
    node.setDirtyCanvas(true, false);
    w.triggerDraw?.();
}
class LoraRow {
    type = ROW_TYPE;
    name;
    node;
    value;
    options = { serialize: true };
    serialize = true;
    zones = {};
    constructor(node, name, value) {
        this.name = name;
        this.node = node;
        this.value = { on: true, lora: NONE, strength: 1.0, ...(value ?? {}) };
    }
    serializeValue() {
        return { on: !!this.value.on, lora: this.value.lora, strength: Number(this.value.strength) || 0 };
    }
    computeSize(width) {
        return [width, liteGraph().NODE_WIDGET_HEIGHT];
    }
    draw(ctx, node, widgetWidth, y, height) {
        const LiteGraph = liteGraph();
        // On the node canvas the row spans the node. The Vue-nodes legacy renderer
        // leaves its own width on the widget (`widget.width || nodeWidth`), which
        // would otherwise stick after switching back to the classic canvas.
        const width = ctx.canvas === app.canvas?.canvas ? node.size[0] : widgetWidth;
        const margin = 15;
        const left = margin;
        const right = width - margin;
        const midY = y + height / 2;
        const on = !!this.value.on;
        ctx.save();
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        ctx.beginPath();
        ctx.roundRect(left, y, right - left, height, [height * 0.5]);
        ctx.fill();
        ctx.stroke();
        // toggle
        const tx = left + 14;
        ctx.beginPath();
        ctx.arc(tx, midY, 6, 0, Math.PI * 2);
        ctx.fillStyle = on ? "#7fbf6a" : "#555";
        ctx.fill();
        this.zones.toggle = [left, left + 28];
        // strength box
        const boxW = 92;
        const bx = right - boxW - 6;
        ctx.fillStyle = on ? LiteGraph.WIDGET_TEXT_COLOR : LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
        ctx.font = "12px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("◀", bx + 10, midY + 4);
        ctx.fillText(fmt(Number(this.value.strength)), bx + boxW / 2, midY + 4);
        ctx.fillText("▶", bx + boxW - 10, midY + 4);
        this.zones.dec = [bx, bx + 20];
        this.zones.value = [bx + 20, bx + boxW - 20];
        this.zones.inc = [bx + boxW - 20, bx + boxW];
        // name
        const nameX = left + 30;
        const nameW = bx - nameX - 8;
        ctx.textAlign = "left";
        const full = loraLabel(this.value);
        let label = full;
        while (label.length > 4 && ctx.measureText(label).width > nameW)
            label = label.slice(0, -2);
        if (label !== full)
            label += "…";
        ctx.fillText(label, nameX, midY + 4);
        this.zones.name = [nameX, bx - 4];
        ctx.restore();
    }
    mouse(event, pos) {
        if (event.type !== "pointerdown" && event.type !== "mousedown")
            return false;
        if (event.button === 2)
            return false;
        const x = pos[0];
        const within = (z) => !!z && x >= z[0] && x <= z[1];
        if (within(this.zones.toggle)) {
            this.value.on = !this.value.on;
        }
        else if (within(this.zones.dec)) {
            this.value.strength = Math.round((Number(this.value.strength) - STEP) * 100) / 100;
        }
        else if (within(this.zones.inc)) {
            this.value.strength = Math.round((Number(this.value.strength) + STEP) * 100) / 100;
        }
        else if (within(this.zones.value)) {
            const strength = this.value.strength;
            app.canvas.prompt("Strength", typeof strength === "number" || typeof strength === "string" ? strength : String(strength), (v) => {
                const n = Number(v);
                if (!Number.isNaN(n))
                    this.value.strength = n;
                redraw(this.node, this);
            }, event);
        }
        else if (within(this.zones.name)) {
            void getLoraList().then((list) => {
                const LiteGraph = liteGraph();
                // "dark" is what the frontend's Comfy.ContextMenuFilter keys on:
                // menus with that class and more than four entries get a filter box.
                new LiteGraph.ContextMenu([NONE, ...list], {
                    event,
                    title: "Choose a LoRA",
                    className: "dark",
                    scale: Math.max(1, app.canvas.ds?.scale ?? 1),
                    callback: (v) => {
                        this.value.lora = v;
                        redraw(this.node, this);
                    },
                });
            });
        }
        else {
            return false;
        }
        redraw(this.node, this);
        return true;
    }
}
function rows(node) {
    return node.widgets?.filter(isRow) ?? [];
}
// Grows the node only when its rows no longer fit; a height the user gave it is kept.
function relayout(node) {
    node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
    node.setDirtyCanvas(true, true);
}
function nextRowName(node) {
    let n = 0;
    for (const w of rows(node)) {
        const m = /^lora_(\d+)$/.exec(w.name ?? "");
        if (m)
            n = Math.max(n, Number(m[1]));
    }
    return `lora_${n + 1}`;
}
function addRow(node, value) {
    const w = new LoraRow(node, nextRowName(node), value);
    node.addCustomWidget(w);
    // keep the add button last
    const widgets = node.widgets ?? [];
    const add = widgets.find((x) => x.name === "add_lora");
    if (add) {
        widgets.splice(widgets.indexOf(add), 1);
        widgets.push(add);
    }
    relayout(node);
    return w;
}
function moveRow(node, w, dir) {
    const list = rows(node);
    const widgets = node.widgets ?? [];
    const i = list.indexOf(w);
    const j = i + dir;
    const other = list[j];
    if (i < 0 || j < 0 || !other)
        return;
    const a = widgets.indexOf(w);
    const b = widgets.indexOf(other);
    [widgets[a], widgets[b]] = [other, w];
    relayout(node);
}
function toggleRow(node, w) {
    w.value.on = !w.value.on;
    redraw(node, w);
}
// Toggle / move / remove for one row.
function rowMenu(node, row) {
    const list = rows(node);
    const i = list.indexOf(row);
    return [
        {
            content: `${row.value.on ? "⚫" : "🟢"} Toggle ${row.value.on ? "Off" : "On"}`,
            callback: () => toggleRow(node, row),
        },
        { content: "⬆️ Move Up", disabled: i <= 0, callback: () => moveRow(node, row, -1) },
        { content: "⬇️ Move Down", disabled: i >= list.length - 1, callback: () => moveRow(node, row, 1) },
        { content: "🗑️ Remove", callback: () => removeRow(node, row) },
    ];
}
function removeRow(node, w) {
    const widgets = node.widgets ?? [];
    const i = widgets.indexOf(w);
    if (i >= 0)
        widgets.splice(i, 1);
    relayout(node);
}
// The node's row a slot reports, if it reports one.
function slotRow(node, slot) {
    const widget = "widget" in slot ? slot.widget : undefined;
    return rows(node).find((row) => row === widget);
}
app.registerExtension({
    name: "BCNodes.PowerLoraLoader",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!NODE_TYPES.has(nodeData?.name))
            return;
        const proto = nodeType.prototype;
        const onNodeCreated = proto.onNodeCreated;
        proto.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this);
            try {
                const add = this.addWidget("button", "add_lora", undefined, () => addRow(this));
                add.label = "➕ Add LoRA";
                add.serialize = false;
                add.options = add.options ?? {};
                add.options.serialize = false;
                void getLoraList();
                this.setSize([Math.max(this.size[0], 340), this.computeSize()[1]]);
            }
            catch (e) {
                console.error("[BCNodes]", e);
            }
            return r;
        };
        // Rows are recreated from the saved values before litegraph applies them.
        const configure = proto.configure;
        proto.configure = function (info) {
            const values = Array.isArray(info?.widgets_values)
                ? info.widgets_values
                : Object.values(info?.widgets_values_named ?? {});
            const widgets = this.widgets ?? [];
            for (const w of rows(this))
                widgets.splice(widgets.indexOf(w), 1);
            for (const v of values)
                if (isRecord(v) && "lora" in v)
                    addRow(this, v);
            return configure?.apply(this, [info]);
        };
        // Right-click on a row: its own menu. The canvas asks getSlotInPosition
        // first and, on a slot, shows the slot menu titled with the slot's type:
        // a row is reported as a pseudo slot (its type the row's LoRA, its name
        // locked, at no index, so the canvas offers neither Rename Slot nor
        // Disconnect Links) whose entries getExtraSlotMenuOptions adds.
        const getSlotInPosition = proto.getSlotInPosition;
        proto.getSlotInPosition = function (canvasX, canvasY) {
            const slot = getSlotInPosition?.apply(this, [canvasX, canvasY]) ?? null;
            if (slot)
                return slot;
            const y = canvasY - this.pos[1];
            const height = liteGraph().NODE_WIDGET_HEIGHT;
            const row = rows(this).find((w) => w.last_y != null && y >= w.last_y && y < w.last_y + height);
            if (!row)
                return slot;
            const output = {
                name: row.name,
                type: loraLabel(row.value),
                nameLocked: true,
                boundingRect: [0, 0, 0, 0],
            };
            const found = { widget: row, output, slot: -1, link_pos: [canvasX, canvasY] };
            return found;
        };
        const getExtraSlotMenuOptions = proto.getExtraSlotMenuOptions;
        proto.getExtraSlotMenuOptions = function (slot) {
            const options = getExtraSlotMenuOptions?.apply(this, [slot]) ?? [];
            const row = slotRow(this, slot);
            return row ? [...options, ...rowMenu(this, row)] : options;
        };
        // The same row menus on the node's own menu: the Vue renderer never asks
        // getSlotInPosition, so this is where its rows are moved and removed.
        after(nodeType.prototype, "getExtraMenuOptions", function (_canvas, options) {
            const list = rows(this);
            if (list.length)
                options.push(null);
            list.forEach((row, i) => {
                options.push({
                    content: `LoRA ${i + 1}: ${loraLabel(row.value)}`,
                    has_submenu: true,
                    submenu: { options: rowMenu(this, row) },
                });
            });
        });
    },
    // A node-definition refresh (R / Refresh) calls refreshComboInNodes(defs) with the new definitions: the list
    // is LoraLoader's lora_name there, or read again when the definitions do not carry it.
    refreshComboInNodes(defs) {
        loraList = loraNames(defs);
        if (!loraList)
            void getLoraList();
    },
});
