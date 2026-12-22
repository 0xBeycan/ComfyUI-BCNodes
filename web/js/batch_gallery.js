import { app } from "../../../scripts/app.js";
import { after } from "./edited_fields.js";
import { list, text } from "./narrow.js";
import { storedOutput, viewUrl } from "./node_output.js";
import { element, iconButton, viewerBar } from "./viewer_bar.js";
// Batch Gallery: the node's last output ({gallery: images, batch: [id]}, nodes/image_comparer.py) as a grid. A click
// picks an image or drops it; the picks live in the `selected` widget ("3, 17 @<batch id>"), numbers from 1 in the
// order picked. Picks made on another batch are dropped when a new one arrives, as the node itself does.
const NODE_TYPE = "BC_BatchGallery";
const EMPTY = "run the workflow to see the images";
// The colours, the fonts and the top row over a dark area are Image Comparer's (comparer.ts, draw and drawTopRow).
const STYLE = `
.bcn-gallery { display: flex; flex-direction: column; height: 100%; box-sizing: border-box; font: 13px sans-serif; color: #777; }
.bcn-gallery-top { position: relative; flex: none; display: flex; align-items: center; justify-content: center; height: 30px; }
.bcn-gallery-top.has-picks { color: #ddd; }
.bcn-gallery-top button { position: absolute; right: 0; }
.bcn-gallery-area { flex: 1; min-height: 0; overflow-y: auto; background: #111; }
.bcn-gallery-area:empty { display: flex; align-items: center; justify-content: center; font-size: 12px; color: #666; }
.bcn-gallery-area:empty::before { content: "${EMPTY}"; }
.bcn-gallery-area:not(:empty) { display: grid; gap: 4px; padding: 4px; align-content: start; grid-template-columns: repeat(auto-fill, minmax(96px, 1fr)); }
.bcn-gallery-item { position: relative; cursor: pointer; }
.bcn-gallery-item img { display: block; width: 100%; }
.bcn-gallery-item[aria-selected="true"] { outline: 2px solid #4a90e2; }
.bcn-gallery-item .badge { position: absolute; top: 6px; left: 6px; padding: 1px 6px; border-radius: 4px; background: #4a90e2; color: #fff; font-size: 12px; }
.bcn-gallery-item .badge:empty { display: none; }
.bcn-gallery-item button { position: absolute; top: 4px; right: 4px; opacity: 0; }
.bcn-gallery-item:hover button { opacity: 1; }
.bcn-gallery-viewer { width: 100vw; height: 100vh; max-width: none; max-height: none; margin: 0; padding: 0; border: 0; outline: none; background: #0c0c0c; }
.bcn-gallery-viewer[open] { display: flex; flex-direction: column; }
.bcn-gallery-viewer img { flex: 1; min-height: 0; object-fit: contain; }
`;
class Gallery {
    element = document.createElement("div");
    top = document.createElement("div");
    count = document.createElement("span");
    clear;
    grid = document.createElement("div");
    node;
    images = [];
    batch = "";
    preselected = "";
    constructor(node) {
        this.node = node;
        this.element.className = "bcn-gallery";
        this.grid.className = "bcn-gallery-area";
        this.top.className = "bcn-gallery-top";
        this.top.append(this.count);
        this.clear = iconButton(this.top, "Clear the picks", "close", () => this.write([]));
        this.element.append(this.top, this.grid);
        // the wheel scrolls the grid, not the graph's zoom, while the grid has something to scroll
        this.grid.addEventListener("wheel", (e) => {
            if (!e.ctrlKey && this.grid.scrollHeight > this.grid.clientHeight)
                e.stopPropagation();
        });
        this.paint();
    }
    get widget() {
        return this.node.widgets?.find((w) => w.name === "selected");
    }
    // The picked numbers, in order; with none, or ones picked on another batch, the numbers the node was given.
    picks() {
        const own = this.numbers(text(this.widget?.value ?? ""));
        return own.length ? own : this.numbers(this.preselected);
    }
    numbers(value) {
        const [numbers = "", batch] = value.split("@");
        if (batch !== undefined && batch.trim() !== this.batch)
            return [];
        return [...new Set((numbers.match(/\d+/g) ?? []).map(Number))].filter((n) => n >= 1 && n <= this.images.length);
    }
    write(picks) {
        if (this.widget)
            this.widget.value = picks.length ? `${picks.join(", ")} @${this.batch}` : "";
        this.paint();
        app.graph?.setDirtyCanvas(true, true);
    }
    toggle(n) {
        const picks = this.picks();
        this.write(picks.includes(n) ? picks.filter((p) => p !== n) : [...picks, n]);
    }
    show(output) {
        this.images = list(output, "gallery");
        this.batch = text(list(output, "batch")[0] ?? "");
        this.preselected = text(list(output, "preselected")[0] ?? "");
        this.grid.replaceChildren(...this.images.map((info, i) => this.item(info, i + 1)));
        const saved = text(this.widget?.value ?? "");
        if (this.images.length && saved.includes("@") && !this.numbers(saved).length)
            this.write([]);
        else
            this.paint();
    }
    item(info, n) {
        const item = document.createElement("div");
        item.className = "bcn-gallery-item";
        item.title = `Image ${n}`;
        item.onclick = () => this.toggle(n);
        const img = document.createElement("img");
        img.loading = "lazy";
        img.draggable = false;
        img.src = viewUrl(info, "webp;80");
        const badge = document.createElement("span");
        badge.className = "badge";
        item.append(img, badge);
        const open = iconButton(item, "Open large", "fullscreen", () => this.open(n));
        open.style.background = "rgba(0,0,0,.6)"; // the comparer's tags over an image
        open.addEventListener("click", (e) => e.stopPropagation());
        return item;
    }
    paint() {
        const picks = this.picks();
        const total = this.images.length;
        this.count.textContent = total ? `${picks.length} of ${total} picked` : "";
        this.top.classList.toggle("has-picks", picks.length > 0);
        this.clear.style.display = picks.length ? "flex" : "none";
        [...this.grid.children].forEach((item, i) => {
            const place = picks.indexOf(i + 1) + 1;
            item.setAttribute("aria-selected", String(place > 0));
            const badge = item.querySelector(".badge");
            if (badge)
                badge.textContent = place ? String(place) : "";
        });
    }
    // One image over the whole window, at its full quality, above Image Comparer's control bar. A modal dialog: the page
    // behind it gets no key or click.
    open(first) {
        let n = first;
        const total = this.images.length;
        const dialog = document.createElement("dialog");
        dialog.className = "bcn-gallery-viewer";
        dialog.tabIndex = -1;
        const img = element("img", {}, dialog);
        const bar = viewerBar(dialog);
        const state = element("span", { flex: "1" }, bar);
        const step = (by) => {
            n = Math.min(total, Math.max(1, n + by));
            draw();
        };
        const pick = () => {
            this.toggle(n);
            draw();
        };
        const previous = iconButton(bar, "Previous image (←)", "prev", () => step(-1));
        const place = element("span", { fontVariantNumeric: "tabular-nums" }, bar);
        const next = iconButton(bar, "Next image (→)", "next", () => step(1));
        const check = iconButton(bar, "Pick (Space)", "check", pick);
        iconButton(bar, "Close (Esc)", "close", () => dialog.close());
        if (total < 2)
            previous.style.display = next.style.display = "none";
        const draw = () => {
            const url = viewUrl(this.images[n - 1]);
            if (img.getAttribute("src") !== url)
                img.src = url;
            const picked = this.picks().indexOf(n) + 1;
            state.textContent = picked ? `Picked (${picked})` : "";
            place.textContent = `${n} / ${total}`;
            check.style.background = picked ? "#4a90e2" : "transparent";
        };
        dialog.addEventListener("keydown", (e) => {
            e.stopPropagation();
            if (e.key === "ArrowLeft")
                step(-1);
            else if (e.key === "ArrowRight")
                step(1);
            else if (e.key === " ")
                pick();
            else
                return;
            e.preventDefault();
        });
        dialog.onclose = () => dialog.remove();
        document.body.append(dialog);
        draw();
        dialog.showModal();
        dialog.focus(); // showModal focuses the first button, which then shows a ring
    }
}
app.registerExtension({
    name: "BCNodes.BatchGallery",
    setup() {
        const style = document.createElement("style");
        style.textContent = STYLE;
        document.head.append(style);
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE_TYPE)
            return;
        const gallery = new Gallery(node);
        const widget = node.addDOMWidget("gallery", "BC_GALLERY", gallery.element, {
            serialize: false, // not sent in the prompt
            getMinHeight: () => 160,
        });
        widget.serialize = false; // not written to the workflow file
        node.setSize([Math.max(node.size[0], 420), Math.max(node.size[1], 480)]);
        const hooks = node;
        const { onExecuted, onConfigure } = hooks;
        node.onExecuted = function (output) {
            onExecuted?.call(this, output);
            gallery.show(output);
        };
        // a loaded workflow or a tab switched to: the frontend puts the outputs back after the nodes
        node.onConfigure = function (info) {
            onConfigure?.call(this, info);
            requestAnimationFrame(() => gallery.show(storedOutput(node)));
        };
        const selected = node.widgets?.find((w) => w.name === "selected");
        if (selected)
            after(selected, "callback", (_value) => gallery.paint()); // typed by hand
    },
});
