import type {
	CanvasPointerEvent,
	IBaseWidget,
	IWidgetOptions,
	LGraphNode,
	Point,
	Size,
} from "@comfyorg/comfyui-frontend-types";
import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";

// Image Comparer — drawn straight onto the node canvas, so it moves with the
// node and never lags behind it.
//
// The Vue renderer draws the widget in a canvas of its own instead: there the
// widget is as tall as the top row plus the media at the widget's width, it is
// painted again only on triggerDraw, and the hover divider and the loupe
// follow pointer events on that canvas (the node's onMouse* callbacks are not
// called there).
//
// Slide mode: B (the first input) fills the node; while the pointer is over
// the node, A (the second input) is painted from the left edge up to the
// pointer, with a divider line and A/B tags. Leave the node and B is shown
// alone. The node keeps whatever size the user gives it; the media is
// letterboxed inside, each side fitted into the same box.
//
// The top row holds the pair selector (A1 A2 B1 …, when a side has more than
// one image) and, at its right, two buttons that show the real pixels of the
// images the node shows scaled down. The loupe (a magnifier, on until pressed
// again) shows, while the pointer is over the picture, a square beside the
// pointer with the source pixels around it at 1:1: one source pixel per device
// pixel (half a CSS pixel on a Retina screen, two per CSS pixel), unsmoothed
// (a side of another size, scaled with it, smoothed); A left of the pointer's pixel,
// B from it on. It is a page element
// of its own (Loupe below), so neither the graph's zoom nor the resolution of
// the canvas the node is drawn on changes it. The fullscreen button opens the
// viewer (Viewer below): the pair over the whole window, zoomed and panned
// from fit through 1:1 up to MAX_ZOOM times 1:1 (or fit, when fit is larger),
// split at the pointer as on the node.
//
// Images of different sizes: the side with more pixels (B on a tie) is the
// one shown at 1:1 in the loupe and the viewer; the other is placed as the
// node places it, both fitted into one box (in the viewer that box is the
// larger image's own frame), so it is scaled with it.
//
// What is shown comes from app.nodeOutputs, the frontend's record of every
// node's last output: filled by the "executed" event, restored with the
// workflow tab and by a click in the queue history, empty after a restart.
// Nothing is saved into the workflow file — like Preview Image, the
// comparison lives with the run; neither is the loupe's state or the viewer.
//
// The output is the node's JSON (nodes/image_comparer.py), read as `unknown` and narrowed where it is read.

const IMAGE_NODE = "BC_ImageComparer";
const WIDGET_TYPE = "BC_COMPARER";
const TAG_FONT = "bold 12px sans-serif";
// the top row: the pair selector, and the loupe and fullscreen buttons at its right
const TOP_H = 22;
const BUTTON_W = 26;
// the loupe's side in CSS pixels, and its distance from the pointer
const LOUPE = 200;
const LOUPE_GAP = 24;
// the viewer: its control bar's height, its largest zoom (times 1:1), the page
// layer it opens on (the loupe one above)
const VIEWER_BAR_H = 44;
const MAX_ZOOM = 8;
const LAYER = 10000;

// [x, y, w, h]
type Box = [number, number, number, number];
// One image entry: its label (A, B, A1, …), its URL, its element once loading, whether it failed to load.
type Entry = { name: string; url: string; failed: boolean; el?: HTMLImageElement };
// What to paint for one side: the element and its size.
type Src = { el: HTMLImageElement; w: number; h: number };
// One side as drawn: its image and the rect it is drawn into.
type Side = { src: Src; rect: Box };
type Pair = { a: Side | null; b: Side | null };
type Hit = { x: number; y: number; w: number; h: number; action: () => void };

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

function viewUrl(info: unknown): string {
	// The node writes each as a string; one that is not is left out, as a missing one is.
	const get = (key: string, otherwise: string): string => {
		const value = isRecord(info) ? info[key] : undefined;
		return typeof value === "string" ? value : otherwise;
	};
	const q = new URLSearchParams({
		filename: get("filename", ""),
		subfolder: get("subfolder", ""),
		type: get("type", "temp"),
	});
	return api.apiURL(`/view?${q}`);
}

// The node's last output, keyed the way the frontend stores it: the node id
// at the root, "<subgraph id>:<node id>" inside a subgraph.
function storedOutput(node: LGraphNode): unknown {
	const g = node.graph;
	const key = !g || g === (g.rootGraph ?? g) ? String(node.id) : `${g.id}:${node.id}`;
	return app.nodeOutputs?.[key];
}

// ---------------------------------------------------------------------------
// Media entries: {name, url, el}
// ---------------------------------------------------------------------------

// A source that fails to load (a temp file gone after a restart, typically)
// is marked and drawn as "not available" instead of loading forever.
function loadMedia(entry: Entry, widget: ComparerWidget): HTMLImageElement {
	if (entry.el) return entry.el;
	const img = new Image();
	img.src = entry.url;
	img.onload = () => widget.redraw();
	img.onerror = () => {
		entry.failed = true;
		widget.redraw();
	};
	entry.el = img;
	return entry.el;
}

function mediaSize(el: HTMLImageElement | undefined, entry: Entry | null): [number, number] {
	if (!el || entry?.failed) return [0, 0];
	return el.complete ? [el.naturalWidth, el.naturalHeight] : [0, 0];
}

// Letterbox [w, h] into the box [x, y, bw, bh].
function fitRect(w: number, h: number, x: number, y: number, bw: number, bh: number): Box | null {
	if (!w || !h) return null;
	const scale = Math.min(bw / w, bh / h);
	const dw = w * scale;
	const dh = h * scale;
	return [x + (bw - dw) / 2, y + (bh - dh) / 2, dw, dh];
}

// ---------------------------------------------------------------------------
// The pair as drawn: { a, b }, each side null or { src, rect }: its image
// ({ el, w, h }) and the rect it is drawn into
// ---------------------------------------------------------------------------

// Each side fitted into the same box; null without an image.
function fitPair(srcA: Src | null, srcB: Src | null, box: Box): Pair | null {
	if (!srcA && !srcB) return null;
	const side = (src: Src | null): Side | null => {
		const rect = src && fitRect(src.w, src.h, ...box);
		return src && rect ? { src, rect } : null;
	};
	return { a: side(srcA), b: side(srcB) };
}

// The side shown at 1:1 in the loupe and the viewer: the one with more
// pixels, B on a tie, or the only one.
function refKey(srcA: Src | null | undefined, srcB: Src | null | undefined): "a" | "b" {
	if (!srcA || !srcB) return srcA ? "a" : "b";
	return srcA.w * srcA.h > srcB.w * srcB.h ? "a" : "b";
}

function refOf(pair: Pair): Side | null {
	return pair[refKey(pair.a?.src, pair.b?.src)];
}

// Whether `side` of `pair` shows at 1:1 with the side shown at 1:1: that side
// itself, or one of its size (fitted the same way). Only a side of another
// size is scaled with it.
function exactSide(pair: Pair, side: Side): boolean {
	const ref = refOf(pair)?.src;
	return !!ref && side.src.w === ref.w && side.src.h === ref.h;
}

// Draws one side. A side shown at 1:1 (`exact`, see exactSide), with `ratio`
// (device pixels per unit of ctx), is drawn without smoothing where it shows at
// 1:1 or larger, else with high-quality smoothing; without `ratio`, ctx's
// smoothing is kept. A side of another size, scaled with it, is always drawn
// with high-quality smoothing: as a plain upscale shows it, never as blocks of
// its pixels.
function drawSide(ctx: CanvasRenderingContext2D, side: Side, ratio?: number, exact = true): void {
	const { src, rect } = side;
	ctx.save();
	if (!exact) {
		ctx.imageSmoothingEnabled = true;
		ctx.imageSmoothingQuality = "high";
	} else if (ratio) {
		ctx.imageSmoothingEnabled = (rect[2] * ratio) / src.w < 1 - 1e-6;
		ctx.imageSmoothingQuality = "high";
	}
	ctx.drawImage(src.el, 0, 0, src.w, src.h, ...rect);
	ctx.restore();
}

// B fills its rect; with `splitX`, A is drawn from the area's left edge up to
// it, with the divider and the tags at the area's top corners. One side alone
// is drawn with its tag. The node and the viewer draw through it.
function drawPair(
	ctx: CanvasRenderingContext2D,
	{ a, b }: Pair,
	[bx, by, bw, bh]: Box,
	splitX: number | null,
	ratio?: number,
) {
	if (!a || !b) {
		const one = a ?? b;
		if (one) drawSide(ctx, one, ratio);
		drawTag(ctx, a ? "A" : "B", bx + bw - 8, by + 8, "right");
		return;
	}
	drawSide(ctx, b, ratio, exactSide({ a, b }, b));
	if (splitX == null) return;
	const x = Math.min(Math.max(splitX, bx), bx + bw);
	ctx.save();
	ctx.beginPath();
	ctx.rect(bx, by, x - bx, bh);
	ctx.clip();
	drawSide(ctx, a, ratio, exactSide({ a, b }, a));
	ctx.restore();
	ctx.fillStyle = "rgba(255,255,255,.9)";
	ctx.fillRect(x - 1, by, 2, bh);
	drawTag(ctx, "A", bx + 8, by + 8, "left");
	drawTag(ctx, "B", bx + bw - 8, by + 8, "right");
}

function drawTag(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, align: "left" | "right"): void {
	ctx.font = TAG_FONT;
	ctx.textBaseline = "top";
	ctx.textAlign = align;
	const w = ctx.measureText(text).width + 10;
	ctx.fillStyle = "rgba(0,0,0,.6)";
	ctx.fillRect(align === "left" ? x - 2 : x - w + 2, y - 2, w, 17);
	ctx.fillStyle = "#fff";
	ctx.fillText(text, align === "left" ? x + 3 : x - 3, y);
}

// ⛶: four corner brackets around (cx, cy).
function drawFullscreenIcon(ctx: CanvasRenderingContext2D, cx: number, cy: number): void {
	const r = 6;
	const k = 3.5;
	ctx.strokeStyle = "#ddd";
	ctx.lineWidth = 1.5;
	ctx.beginPath();
	for (const [sx, sy] of [
		[-1, -1],
		[1, -1],
		[1, 1],
		[-1, 1],
	] as const) {
		ctx.moveTo(cx + sx * r, cy + sy * (r - k));
		ctx.lineTo(cx + sx * r, cy + sy * r);
		ctx.lineTo(cx + sx * (r - k), cy + sy * r);
	}
	ctx.stroke();
}

// A magnifier, a lens and its handle, on a blue key while the loupe is on.
function drawLoupeIcon(ctx: CanvasRenderingContext2D, cx: number, cy: number, on: boolean): void {
	if (on) {
		ctx.fillStyle = "#4a90e2";
		ctx.beginPath();
		ctx.roundRect(cx - 11, cy - 9, 22, 18, 4);
		ctx.fill();
	}
	ctx.strokeStyle = on ? "#fff" : "#ddd";
	ctx.lineWidth = 1.5;
	ctx.beginPath();
	ctx.arc(cx - 1.5, cy - 1.5, 4.5, 0, Math.PI * 2);
	ctx.moveTo(cx + 1.8, cy + 1.8);
	ctx.lineTo(cx + 6, cy + 6);
	ctx.stroke();
}

// ---------------------------------------------------------------------------
// Widget
// ---------------------------------------------------------------------------

class ComparerWidget implements IBaseWidget {
	[key: symbol]: boolean;
	type = WIDGET_TYPE;
	name = "comparer";
	node: LGraphNode;
	value: { entries: Entry[] } = { entries: [] };
	serialize = false; // not written to the workflow file
	options: IWidgetOptions = { serialize: false }; // not sent in the prompt
	seen: unknown = undefined; // the stored output the entries were built from
	a: Entry | null = null;
	b: Entry | null = null;
	hover: number | null = null; // local x while the pointer is over the node
	hits: Hit[] = [];
	shown: Pair | null = null; // the pair as the last paint drew it, in the coordinates the pointer comes in
	magnify = false; // the loupe is on
	pointer: { pos: Point; page: Point } | null = null; // while the pointer is over the media box: its point there and on the page
	moved: PointerEvent | null = null; // the last pointer event move() got
	surface: HTMLCanvasElement | null = null; // the canvas of the last paint: the node canvas, or the Vue renderer's own
	// Set by the frontend: the row's y, and the Vue renderer's repaint.
	declare y: number;
	declare triggerDraw?: () => void;
	// The Vue renderer's canvas, the width it last drew at, and the media box there (null on the node canvas).
	declare vueCanvas?: HTMLCanvasElement;
	declare vueWidth?: number;
	declare vueBox?: Box | null;

	constructor(node: LGraphNode) {
		this.node = node;
	}

	// ---- entries ------------------------------------------------------------

	// Rebuild the entries whenever the stored output is a different object:
	// a new run, a tab switch, a history click, a fresh workflow.
	sync(): void {
		const out = storedOutput(this.node);
		if (out === this.seen) return;
		this.seen = out;
		this.fromExecuted(out);
	}

	setEntries(entries: { name: string; url: string }[]): void {
		this.value = { entries: entries.map((e) => ({ name: e.name, url: e.url, failed: false })) };
		const all = this.value.entries;
		this.select(
			all.find((e) => e.name.startsWith("A")),
			all.find((e) => e.name.startsWith("B")),
		);
	}

	select(a: Entry | null | undefined, b: Entry | null | undefined): void {
		this.a = a ?? null;
		this.b = b ?? null;
		for (const e of [this.a, this.b]) if (e) loadMedia(e, this);
		this.redraw();
	}

	// The node canvas repaints on setDirtyCanvas. The Vue renderer sizes its
	// canvas from the arranged height and paints it only on triggerDraw. An
	// open viewer of this widget draws the change too.
	redraw(): void {
		this.node.setDirtyCanvas(true, false);
		if (liteGraph().vueNodesMode && this.node.graph) {
			this.node.arrange();
			this.triggerDraw?.();
		}
		if (viewer?.widget === this) viewer.request();
	}

	fromExecuted(message: unknown): void {
		const entries: { name: string; url: string }[] = [];
		const list = (key: string): unknown[] => {
			const value = isRecord(message) ? message[key] : undefined;
			return Array.isArray(value) ? value : [];
		};
		const a = list("a_images");
		const b = list("b_images");
		const many = a.length > 1 || b.length > 1;
		a.forEach((info, i) => entries.push({ name: many ? `A${i + 1}` : "A", url: viewUrl(info) }));
		b.forEach((info, i) => entries.push({ name: many ? `B${i + 1}` : "B", url: viewUrl(info) }));
		this.setEntries(entries);
	}

	// The A and the B entries, each in batch order.
	lists(): [Entry[], Entry[]] {
		const all = this.value.entries;
		return [all.filter((e) => e.name.startsWith("A")), all.filter((e) => e.name.startsWith("B"))];
	}

	// The pair shown, [index, count]: its index is the larger of its sides'.
	pairIndex(): [number, number] {
		const [as, bs] = this.lists();
		return [
			Math.max(this.a ? as.indexOf(this.a) : -1, this.b ? bs.indexOf(this.b) : -1, 0),
			Math.max(as.length, bs.length),
		];
	}

	// The previous (-1) or the next (1) pair: both sides step together, a side
	// with fewer images stays on its last one. Nothing past either end.
	step(d: number): void {
		const [as, bs] = this.lists();
		const [i, n] = this.pairIndex();
		const k = Math.min(Math.max(i + d, 0), n - 1);
		if (k !== i) this.select(as[Math.min(k, as.length - 1)], bs[Math.min(k, bs.length - 1)]);
	}

	// ---- layout -------------------------------------------------------------

	// On the node canvas the widget is a 20 px row and draws down to the node's
	// bottom. In the Vue renderer its height is its own: the top row plus the
	// media at the widget's width (4:3 until an image has loaded).
	computeSize(width: number): Size {
		if (!liteGraph().vueNodesMode) return [width, 20];
		const w = this.vueCanvas?.clientWidth || this.node.size[0];
		const src = this.source(this.b) ?? this.source(this.a);
		const ratio = src ? src.h / src.w : 0.75;
		return [width, TOP_H + Math.round((w - 8) * ratio) + 4];
	}

	inBox(pos: Point): boolean {
		if (typeof this.y !== "number") return false;
		return within(this.box(this.y, this.node.size[0], this.node.size[1] - 4), pos[0], pos[1]);
	}

	// The media box: below the top row.
	box(y: number, width: number, bottom: number): Box {
		const top = y + TOP_H;
		return [4, top, width - 8, Math.max(20, bottom - top)];
	}

	// What to paint for one side: the element and its size.
	source(entry: Entry | null): Src | null {
		if (!entry) return null;
		const el = loadMedia(entry, this);
		const [w, h] = mediaSize(el, entry);
		if (!w || !h) return null;
		return { el, w, h };
	}

	// The pair in the viewer's frame: the side shown at 1:1 at [0, 0, w, h],
	// the other fitted into it as the node fits both into one box; null
	// without an image.
	framePair(): Pair | null {
		const srcA = this.source(this.a);
		const srcB = this.source(this.b);
		if (!srcA && !srcB) return null;
		const ref = refKey(srcA, srcB) === "a" ? srcA : srcB;
		if (!ref) return null;
		return fitPair(srcA, srcB, [0, 0, ref.w, ref.h]);
	}

	draw(ctx: CanvasRenderingContext2D, node: LGraphNode, widgetWidth: number, y: number, height: number): void {
		// On the node canvas the widget spans the node. The Vue-nodes legacy renderer
		// leaves its own width on the widget (`widget.width || nodeWidth`), which
		// would otherwise stick after switching back to the classic canvas.
		const onNodeCanvas = ctx.canvas === app.canvas?.canvas;
		const width = onNodeCanvas ? node.size[0] : widgetWidth;
		if (!onNodeCanvas) this.watchVueCanvas(ctx.canvas, width);
		// The pointer's point is in the last canvas's coordinates: on another
		// canvas (the renderer switched, the Vue canvas remounted after a
		// collapse) the widget starts without it, until a move there.
		if (this.surface && ctx.canvas !== this.surface) this.hover = this.pointer = null;
		this.surface = ctx.canvas;
		guard(() => this.sync());
		this.hits = [];
		ctx.save();
		const srcA = this.source(this.a);
		const srcB = this.source(this.b);
		this.drawTopRow(ctx, width, y, !!(srcA || srcB));
		const box = this.box(y, width, onNodeCanvas ? node.size[1] - 4 : y + height);
		const [bx, by, bw, bh] = box;
		this.vueBox = onNodeCanvas ? null : box;
		ctx.fillStyle = "#111";
		ctx.fillRect(bx, by, bw, bh);

		this.shown = fitPair(srcA, srcB, box);
		if (this.shown) drawPair(ctx, this.shown, box, this.hover);
		else {
			const pending = [this.a, this.b].some((e) => e && !e.failed);
			ctx.fillStyle = "#666";
			ctx.font = "12px sans-serif";
			ctx.textAlign = "center";
			ctx.textBaseline = "middle";
			ctx.fillText(pending ? "loading…" : "run the workflow to compare", bx + bw / 2, by + bh / 2);
		}
		ctx.restore();
		guard(() => this.magnifier());
	}

	// The top row: at the right the fullscreen button and the loupe toggle,
	// drawn while there is a picture; the pair selector, when a side has more
	// than one image, centred over the node and kept clear of the buttons' place.
	drawTopRow(ctx: CanvasRenderingContext2D, width: number, y: number, buttons: boolean): void {
		const cy = y + TOP_H / 2;
		let right = width - 4;
		const button = (draw: (x: number) => void, action: () => void) => {
			right -= BUTTON_W;
			if (!buttons) return;
			draw(right + BUTTON_W / 2);
			this.hits.push({ x: right, y, w: BUTTON_W, h: TOP_H, action });
		};
		button(
			(x) => drawFullscreenIcon(ctx, x, cy),
			() => openViewer(this),
		);
		button(
			(x) => drawLoupeIcon(ctx, x, cy, this.magnify),
			() => this.toggleLoupe(),
		);
		const [as, bs] = this.lists();
		if (as.length > 1 || bs.length > 1) this.drawSelector(ctx, width, y, right - 6);
	}

	// The labels end before `limit`; a row too long for it is cut there.
	drawSelector(ctx: CanvasRenderingContext2D, width: number, y: number, limit: number): void {
		ctx.font = "13px sans-serif";
		ctx.textBaseline = "middle";
		ctx.textAlign = "left";
		const gap = 8;
		const items = this.value.entries.map((e) => ({ e, w: ctx.measureText(e.name).width }));
		const total = items.reduce((sum, { w }) => sum + w + gap, -gap);
		let x = Math.max(4, Math.min((width - total) / 2, limit - total));
		ctx.save();
		ctx.beginPath();
		ctx.rect(0, y, limit, TOP_H);
		ctx.clip();
		for (const { e, w } of items) {
			if (x >= limit) break;
			const on = e === this.a || e === this.b;
			ctx.fillStyle = on ? "#ddd" : "#777";
			ctx.fillText(e.name, x, y + TOP_H / 2);
			this.hits.push({ x, y, w: Math.min(w, limit - x), h: TOP_H, action: () => this.pick(e) });
			x += w + gap;
		}
		ctx.restore();
	}

	pick(e: Entry): void {
		if (e.name.startsWith("A")) this.select(e, this.b);
		else this.select(this.a, e);
	}

	toggleLoupe(): void {
		this.magnify = !this.magnify;
		this.redraw();
	}

	// ---- pointer ------------------------------------------------------------

	// The pointer moved over the widget: `pos` in the coordinates the widget
	// draws in, `inside` while it is over the media box.
	move(event: PointerEvent, pos: Point, inside: boolean): void {
		this.moved = event;
		this.hover = inside ? pos[0] : null;
		this.pointer = inside ? { pos: [pos[0], pos[1]], page: [event.clientX, event.clientY] } : null;
		this.magnifier();
	}

	// The pointer left the widget: B alone again, the loupe hidden.
	leave(): void {
		const split = this.hover != null;
		this.hover = null;
		this.pointer = null;
		this.magnifier();
		if (split) this.redraw();
	}

	// Whether the pointer left this widget without a leave (Loupe.watch):
	// `latest`, the page's last pointer move, did not reach it (the pointer is
	// elsewhere); its node is not in the graph on screen; or the canvas it
	// paints on is gone (the Vue renderer unmounted it).
	stale(latest: PointerEvent | null): boolean {
		return (!!latest && latest !== this.moved) || this.node.graph !== app.canvas?.graph || !this.surface?.isConnected;
	}

	// The loupe, shown at the pointer while it is on and the pointer is over
	// the picture shown at 1:1, else hidden. Called on every move and every
	// paint, so it follows a new image or pair. The loupe gets the pair in
	// that picture's source pixels.
	magnifier(): void {
		const p = this.pointer;
		const pair = this.shown;
		if (!this.magnify || !p || !pair) return loupe.hide(this);
		const ref = refOf(pair);
		if (!ref) return loupe.hide(this);
		const { src, rect } = ref;
		const [rx, ry, rw, rh] = rect;
		const kx = src.w / rw;
		const ky = src.h / rh;
		const sx = (p.pos[0] - rx) * kx;
		const sy = (p.pos[1] - ry) * ky;
		if (!(sx >= 0 && sx < src.w && sy >= 0 && sy < src.h)) return loupe.hide(this);
		const toRef = (side: Side | null): Side | null =>
			side && {
				src: side.src,
				rect:
					side.src === src
						? [0, 0, src.w, src.h]
						: [(side.rect[0] - rx) * kx, (side.rect[1] - ry) * ky, side.rect[2] * kx, side.rect[3] * ky],
			};
		loupe.show(this, { a: toRef(pair.a), b: toRef(pair.b) }, sx, sy, ...p.page);
	}

	// Vue renderer: the divider and the loupe follow the pointer over the
	// widget's own canvas. Event offsets are CSS pixels of the element; the
	// drawing uses the width the renderer passed to draw().
	watchVueCanvas(canvas: HTMLCanvasElement, width: number): void {
		this.vueWidth = width;
		if (this.vueCanvas === canvas) return;
		this.vueCanvas = canvas;
		canvas.addEventListener("pointermove", (e) =>
			guard(() => {
				const vueWidth = this.vueWidth ?? width;
				const k = vueWidth / (canvas.clientWidth || vueWidth);
				const pos: Point = [e.offsetX * k, e.offsetY * k];
				const before = this.hover;
				this.move(e, pos, !!this.vueBox && within(this.vueBox, ...pos));
				if (this.hover !== before) this.triggerDraw?.();
			}),
		);
		canvas.addEventListener("pointerleave", () => guard(() => this.leave()));
	}

	// The top row's hit areas are routed from the node's onMouseDown,
	// not from the widget row litegraph would limit `mouse` to.
	click(pos: Point): boolean {
		const h = this.hits.find((h) => pos[0] >= h.x && pos[0] <= h.x + h.w && pos[1] >= h.y && pos[1] <= h.y + h.h);
		if (!h) return false;
		h.action();
		return true;
	}

	// Clicks inside the widget's own row arrive here instead.
	mouse(event: CanvasPointerEvent, pos: Point): boolean {
		if (event.type !== "pointerdown" && event.type !== "mousedown") return false;
		return this.click(pos);
	}
}

// ---------------------------------------------------------------------------
// Loupe
// ---------------------------------------------------------------------------

// The loupe's page element, one for the page, shown for one owner at a time
// (a widget, or the viewer). It holds LOUPE x LOUPE CSS pixels, an even number
// of device pixels, each one source pixel of the side shown at 1:1: the
// pointer's source pixel is the first of its right half. It sits beside the
// pointer, above and to the right, flipped to stay inside the window, on whole
// device pixels so the page never resamples it.
class Loupe {
	canvas: HTMLCanvasElement | null = null;
	owner: ComparerWidget | Viewer | null = null;
	watched: ComparerWidget | null = null; // the widget whose loupe is being watched (watch)

	// `pair`'s pixels (in the source pixels of its side shown at 1:1) around
	// its point (sx, sy), beside the page point (cx, cy). The canvas is sized
	// by its bitmap and its CSS size both: at a ratio of 1.5, n is 300, a new
	// canvas's default width.
	show(owner: ComparerWidget | Viewer, pair: Pair, sx: number, sy: number, cx: number, cy: number): void {
		if (!Number.isFinite(cx) || !Number.isFinite(cy)) return;
		const r = window.devicePixelRatio || 1;
		const n = 2 * Math.round((LOUPE * r) / 2);
		const side = n / r;
		this.owner = owner;
		const c = (this.canvas ??= this.create());
		if (c.width !== n || c.height !== n || c.style.width !== `${side}px`) {
			c.width = c.height = n;
			c.style.width = c.style.height = `${side}px`;
		}
		let x = cx + LOUPE_GAP;
		let y = cy - LOUPE_GAP - side;
		if (x + side > window.innerWidth) x = cx - LOUPE_GAP - side;
		if (y < 0) y = cy + LOUPE_GAP;
		c.style.left = `${Math.round(x * r) / r}px`;
		c.style.top = `${Math.round(y * r) / r}px`;
		const ctx = c.getContext("2d");
		if (!ctx) return;
		ctx.setTransform(1, 0, 0, 1, 0, 0);
		ctx.imageSmoothingEnabled = false;
		ctx.fillStyle = "#000";
		ctx.fillRect(0, 0, n, n);
		drawLoupe(ctx, pair, Math.floor(sx) - n / 2, Math.floor(sy) - n / 2, n, r);
		this.watch();
	}

	// A widget's loupe is hidden only by the widget (a move off the picture, a
	// leave, a paint, the node's removal), so one the widget stops hearing from
	// would stay on the page (the Vue renderer unmounts a collapsed node's
	// canvas without a pointerleave): while a widget shows it, each frame asks
	// the widget whether the pointer left it without a leave (stale) and, if
	// so, gives the widget that leave. The viewer hides its own.
	watch(): void {
		const owner = this.owner;
		if (this.watched === owner || !owner || !("stale" in owner)) return;
		this.watched = owner;
		let latest: PointerEvent | null = null;
		const seen = (e: PointerEvent) => (latest = e);
		window.addEventListener("pointermove", seen, true);
		const check = () => {
			if (this.owner === owner) {
				let gone = false;
				guard(() => (gone = owner.stale(latest)));
				if (gone) {
					guard(() => owner.leave());
					this.hide(owner);
				}
			}
			if (this.owner === owner) return requestAnimationFrame(check);
			window.removeEventListener("pointermove", seen, true);
			if (this.watched === owner) this.watched = null;
		};
		requestAnimationFrame(check);
	}

	hide(owner: ComparerWidget | Viewer | undefined): void {
		if (owner !== this.owner) return;
		this.canvas?.remove();
		this.canvas = null;
		this.owner = null;
	}

	create(): HTMLCanvasElement {
		const c = document.createElement("canvas");
		Object.assign(c.style, {
			position: "fixed",
			zIndex: String(LAYER + 1),
			pointerEvents: "none",
			background: "#000",
			boxShadow: "0 0 0 1px rgba(255,255,255,.85), 0 4px 18px rgba(0,0,0,.6)",
		});
		document.body.append(c);
		return c;
	}
}

const loupe = new Loupe();

// The loupe's pixels: the n x n pixels of `pair` from (x0, y0), one per pixel
// of `ctx` (device pixels, `ratio` to a CSS pixel). The side shown at 1:1, and
// one of its size, is copied as it is; one of another size is scaled with it,
// smoothed. With both sides, A to the left of the pointer's pixel and B from
// it on, with the tags and a notch at the split's ends.
function drawLoupe(ctx: CanvasRenderingContext2D, pair: Pair, x0: number, y0: number, n: number, ratio: number): void {
	const local = (s: Side | null): Side | null =>
		s && { src: s.src, rect: [s.rect[0] - x0, s.rect[1] - y0, s.rect[2], s.rect[3]] };
	const a = local(pair.a);
	const b = local(pair.b);
	if (!a || !b) {
		const one = a ?? b;
		if (one) drawSide(ctx, one);
		return;
	}
	const m = n / 2;
	for (const [side, x, w] of [
		[a, 0, m],
		[b, m, n - m],
	] as const) {
		ctx.save();
		ctx.beginPath();
		ctx.rect(x, 0, w, n);
		ctx.clip();
		drawSide(ctx, side, undefined, exactSide({ a, b }, side));
		ctx.restore();
	}
	const size = n / ratio;
	ctx.save();
	ctx.scale(ratio, ratio);
	ctx.fillStyle = "rgba(255,255,255,.9)";
	ctx.fillRect(size / 2 - 1, 0, 2, 6);
	ctx.fillRect(size / 2 - 1, size - 6, 2, 6);
	drawTag(ctx, "A", 8, 8, "left");
	drawTag(ctx, "B", size - 8, 8, "right");
	ctx.restore();
}

// ---------------------------------------------------------------------------
// Fullscreen viewer
// ---------------------------------------------------------------------------

// The viewer: a page layer over the whole window, the pair on a canvas above a
// control bar. The canvas has one pixel per device pixel: its bitmap takes
// the device-pixel box a ResizeObserver reports (Chromium), the size the
// compositor shows it at, so it is never rescaled and 1:1 stays 1:1 at a
// fractional pixel ratio too; else, or when that box disagrees with the pixel
// ratio by more than a pixel (a ratio emulated in DevTools reports CSS pixels
// there), its CSS size times the ratio, rounded. It draws through the node's
// widget (its images, its pair, the split of drawPair), so it looks as the
// node does at every zoom, and follows a new run while it is open.
//
// It opens at fit, and stays at fit when the window changes size. The wheel
// zooms around the pointer, from fit through 1:1 up to MAX_ZOOM times 1:1 or
// fit, whichever is larger (from 1:1 when the image is smaller than the
// window; one smaller than an eighth of it opens at fit above MAX_ZOOM), a
// drag pans, a double-click toggles fit and 1:1. 1:1 is one source pixel of
// the side shown at 1:1 per device pixel. At or above 1:1 that side lies on
// whole device pixels and is drawn without smoothing, so at 1:1 the canvas
// holds its pixels exactly; below, with high-quality smoothing. The other
// side, of the same size, is drawn the same way; of another size, it is scaled
// with it, always with high-quality smoothing. Keys: 1 = 1:1, 0 = fit, M =
// loupe, Left / Right = the previous / next pair (the selector's pick, when a side has more than one
// image), Esc = close. No key reaches the graph while it is open, and neither
// does a paste, a copy or a cut; Tab and ComfyUI's own Ctrl / Cmd and Alt
// shortcuts (APP_SHORTCUTS) are kept from the browser, as ComfyUI keeps them,
// while browser zoom stays the browser's. The bar names the images shown with
// their sizes, the pair's place with its buttons, the zoom, the loupe and the
// close button. Closing removes the layer; the node shows the pair the viewer
// left.

let viewer: Viewer | null = null; // the open viewer: one at a time

// The Ctrl / Cmd and the Alt shortcuts of ComfyUI's core keybindings (frontend
// 1.57, e.key lowercased), whose browser default ComfyUI prevents (Ctrl / Cmd
// + S would open the browser's Save dialog). The viewer prevents it too, as
// the graph never gets them while it is open.
const APP_SHORTCUTS = {
	mod: new Set(["enter", "s", "o", "g", ",", "b", "m", "`", "e", "k", "a"]),
	alt: new Set(["m", "µ", "=", "+", "-", "c"]),
};

function openViewer(widget: ComparerWidget): void {
	viewer?.close();
	viewer = new Viewer(widget);
}

const ICONS = {
	prev: '<path d="M10 3L5 8L10 13" fill="none" stroke="currentColor" stroke-width="1.8"/>',
	next: '<path d="M6 3L11 8L6 13" fill="none" stroke="currentColor" stroke-width="1.8"/>',
	loupe:
		'<circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10 10L14 14" stroke="currentColor" stroke-width="1.8"/>',
	close: '<path d="M3.5 3.5l9 9M12.5 3.5l-9 9" stroke="currentColor" stroke-width="1.8"/>',
};

// An element with inline style, appended to `parent`.
function element<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	style: Partial<CSSStyleDeclaration>,
	parent?: Element,
): HTMLElementTagNameMap[K] {
	const e = document.createElement(tag);
	Object.assign(e.style, style);
	parent?.append(e);
	return e;
}

function setText(e: HTMLElement, text: string): void {
	if (e.textContent !== text) e.textContent = text;
}

class Viewer {
	widget: ComparerWidget;
	magnify: boolean;
	fit = true; // the view follows the window at fit
	scale = 1; // CSS pixels per source pixel of the side shown at 1:1
	x = 0; // that side's top left in the canvas, CSS pixels
	y = 0;
	area: [number, number] = [0, 0]; // the canvas's CSS size
	size: [number, number] = [0, 0]; // that side's size in source pixels, [0, 0] without a picture
	pointer: { x: number; y: number; cx: number; cy: number } | null = null; // while the pointer is over the canvas: { x, y } there, { cx, cy } on the page
	pan: { x: number; y: number; cx: number; cy: number } | null = null; // during a drag: the view and the pointer at the press
	device: [number, number] | null = null; // the canvas's device-pixel box, when the browser reports it
	raf = 0; // a frame is due
	// The layer and its controls (build), and what removes its listeners (listen).
	declare root: HTMLDivElement;
	declare canvas: HTMLCanvasElement;
	declare names: HTMLSpanElement;
	declare prevButton: HTMLButtonElement;
	declare pairText: HTMLSpanElement;
	declare nextButton: HTMLButtonElement;
	declare zoomText: HTMLSpanElement;
	declare loupeButton: HTMLButtonElement;
	declare off: AbortController;

	constructor(widget: ComparerWidget) {
		this.widget = widget;
		this.magnify = widget.magnify; // the loupe, at first as the node has it
		this.build();
		this.listen();
		this.request();
	}

	build(): void {
		this.root = element(
			"div",
			{
				position: "fixed",
				inset: "0",
				zIndex: String(LAYER),
				display: "flex",
				flexDirection: "column",
				background: "#0c0c0c",
				userSelect: "none",
			},
			document.body,
		);
		const stage = element("div", { position: "relative", flex: "1", minHeight: "0", overflow: "hidden" }, this.root);
		this.canvas = element(
			"canvas",
			{ position: "absolute", inset: "0", width: "100%", height: "100%", cursor: "grab", touchAction: "none" },
			stage,
		);
		const bar = element(
			"div",
			{
				height: `${VIEWER_BAR_H}px`,
				flex: "none",
				display: "flex",
				alignItems: "center",
				gap: "10px",
				padding: "0 10px",
				background: "#181818",
				borderTop: "1px solid #2a2a2a",
				color: "#bbb",
				font: "12px sans-serif",
				whiteSpace: "nowrap",
			},
			this.root,
		);
		this.names = element(
			"span",
			{ flex: "1", minWidth: "0", overflow: "hidden", textOverflow: "ellipsis", fontVariantNumeric: "tabular-nums" },
			bar,
		);
		this.prevButton = this.button(bar, "Previous pair (←)", () => this.widget.step(-1), "prev");
		this.pairText = element("span", { fontVariantNumeric: "tabular-nums" }, bar);
		this.nextButton = this.button(bar, "Next pair (→)", () => this.widget.step(1), "next");
		this.zoomText = element("span", { minWidth: "96px", textAlign: "right", fontVariantNumeric: "tabular-nums" }, bar);
		this.zoomText.title = "Wheel: zoom at the pointer · drag: pan · double-click or 1 / 0: 1:1 / fit";
		this.loupeButton = this.button(
			bar,
			"Loupe: the pixels at the pointer at 1:1 (M)",
			() => this.toggleLoupe(),
			"loupe",
		);
		this.button(bar, "Close (Esc)", () => this.close(), "close");
	}

	button(parent: Element, title: string, action: () => void, icon: keyof typeof ICONS): HTMLButtonElement {
		const b = element(
			"button",
			{
				width: "30px",
				height: "30px",
				flex: "none",
				display: "flex",
				alignItems: "center",
				justifyContent: "center",
				padding: "0",
				border: "none",
				borderRadius: "4px",
				background: "transparent",
				color: "#ddd",
				cursor: "pointer",
			},
			parent,
		);
		b.title = title;
		b.tabIndex = -1;
		b.innerHTML = `<svg viewBox="0 0 16 16" width="16" height="16">${ICONS[icon]}</svg>`;
		b.addEventListener("mousedown", (e) => e.preventDefault()); // keeps the focus off the button
		b.addEventListener("click", () =>
			guard(() => {
				action();
				if (viewer === this) this.request();
			}),
		);
		return b;
	}

	// Every event asks for a frame; the frame draws whatever changed.
	listen(): void {
		this.off = new AbortController();
		const signal = this.off.signal;
		const handle =
			<E extends Event>(fn: (e: E) => void) =>
			(e: E) =>
				guard(() => {
					fn(e);
					if (viewer === this) this.request();
				});
		const c = this.canvas;
		window.addEventListener(
			"keydown",
			handle((e: KeyboardEvent) => this.key(e)),
			{ capture: true, signal },
		);
		c.addEventListener(
			"pointerdown",
			handle((e: PointerEvent) => this.press(e)),
			{ signal },
		);
		c.addEventListener(
			"pointermove",
			handle((e: PointerEvent) => this.move(e)),
			{ signal },
		);
		c.addEventListener(
			"pointerup",
			handle(() => this.release()),
			{ signal },
		);
		c.addEventListener(
			"pointercancel",
			handle(() => this.release()),
			{ signal },
		);
		c.addEventListener(
			"pointerleave",
			handle(() => {
				if (!this.pan) this.pointer = null;
			}),
			{ signal },
		);
		c.addEventListener(
			"wheel",
			handle((e: WheelEvent) => this.wheel(e)),
			{ passive: false, signal },
		);
		c.addEventListener(
			"dblclick",
			handle((e: MouseEvent) => this.toggleZoom(this.at(e))),
			{ signal },
		);
		// ComfyUI pastes nodes into the graph behind on a paste, and copies its selection on a copy
		const clipboard = (e: Event) => {
			e.stopPropagation();
			e.preventDefault();
		};
		for (const type of ["paste", "copy", "cut"])
			window.addEventListener(type, handle(clipboard), { capture: true, signal });
		const resize = new ResizeObserver(([entry]) =>
			guard(() => {
				const box = entry?.devicePixelContentBoxSize?.[0];
				this.device = box ? [box.inlineSize, box.blockSize] : null;
				this.request();
			}),
		);
		try {
			resize.observe(c, { box: "device-pixel-content-box" });
		} catch {
			resize.observe(c); // a browser without the device-pixel box
		}
		this.off.signal.addEventListener("abort", () => resize.disconnect());
	}

	key(e: KeyboardEvent): void {
		e.stopPropagation(); // nothing reaches the graph while the viewer is open
		const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
		if (key === "Tab") return e.preventDefault(); // the focus never moves to the page behind
		if (e.ctrlKey || e.metaKey || e.altKey) {
			if ((e.ctrlKey || e.metaKey ? APP_SHORTCUTS.mod : APP_SHORTCUTS.alt).has(key.toLowerCase())) e.preventDefault();
			return;
		}
		const acts: Record<string, () => unknown> = {
			Escape: () => this.close(),
			ArrowLeft: () => this.widget.step(-1),
			ArrowRight: () => this.widget.step(1),
			1: () => this.zoomTo(this.one(), this.anchor()),
			0: () => (this.fit = true),
			m: () => this.toggleLoupe(),
		};
		const act = acts[key];
		if (!act) return;
		e.preventDefault();
		act();
	}

	// ---- view -----------------------------------------------------------------

	// CSS pixels per source pixel at 1:1 (one source pixel per device pixel).
	one(): number {
		return 1 / (window.devicePixelRatio || 1);
	}

	fitScale(): number {
		const [vw, vh] = this.area;
		const [fw, fh] = this.size;
		return Math.min(vw / fw, vh / fh);
	}

	// The pointer's point on the canvas, or the canvas's centre.
	anchor(): Point {
		return this.pointer ? [this.pointer.x, this.pointer.y] : [this.area[0] / 2, this.area[1] / 2];
	}

	at(e: MouseEvent): Point {
		const r = this.canvas.getBoundingClientRect();
		return [e.clientX - r.left, e.clientY - r.top];
	}

	// Zooms to `scale` around the canvas point [px, py] (it stays over the same source pixel).
	zoomTo(scale: number, [px, py]: Point): void {
		if (!this.size[0]) return;
		const fit = this.fitScale();
		const s = Math.min(Math.max(scale, Math.min(fit, this.one())), Math.max(MAX_ZOOM * this.one(), fit));
		this.x = px - ((px - this.x) * s) / this.scale;
		this.y = py - ((py - this.y) * s) / this.scale;
		this.scale = s;
		this.fit = s === fit;
	}

	toggleZoom(point: Point): void {
		if (!this.fit && this.scale === this.one()) this.fit = true;
		else this.zoomTo(this.one(), point);
	}

	// Places the picture: at fit centred; else a picture smaller than the canvas
	// centred and a larger one covering it; at or above 1:1 on whole device pixels.
	layout(): void {
		const [vw, vh] = this.area;
		const [fw, fh] = this.size;
		if (this.fit) this.scale = this.fitScale();
		const w = fw * this.scale;
		const h = fh * this.scale;
		this.x = w <= vw ? (vw - w) / 2 : Math.min(Math.max(this.x, vw - w), 0);
		this.y = h <= vh ? (vh - h) / 2 : Math.min(Math.max(this.y, vh - h), 0);
		if (this.scale < this.one()) return;
		const r = window.devicePixelRatio || 1;
		this.x = Math.round(this.x * r) / r;
		this.y = Math.round(this.y * r) / r;
	}

	toggleLoupe(): void {
		this.magnify = !this.magnify;
	}

	// ---- pointer --------------------------------------------------------------

	press(e: PointerEvent): void {
		if (e.button !== 0) return;
		this.canvas.setPointerCapture(e.pointerId);
		this.pan = { x: this.x, y: this.y, cx: e.clientX, cy: e.clientY };
		this.canvas.style.cursor = "grabbing";
	}

	move(e: PointerEvent): void {
		const [x, y] = this.at(e);
		this.pointer = { x, y, cx: e.clientX, cy: e.clientY };
		if (!this.pan || !(e.buttons & 1)) return;
		this.x = this.pan.x + e.clientX - this.pan.cx;
		this.y = this.pan.y + e.clientY - this.pan.cy;
	}

	release(): void {
		this.pan = null;
		this.canvas.style.cursor = "grab";
	}

	wheel(e: WheelEvent): void {
		e.preventDefault();
		const d = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
		this.zoomTo(this.scale * Math.exp(-d * 0.002), this.at(e));
	}

	// ---- drawing --------------------------------------------------------------

	// One frame after a change: the view, the pointer, the window, the widget's
	// images or pair (its redraw asks for one).
	request(): void {
		if (this.raf) return;
		this.raf = requestAnimationFrame(() => {
			this.raf = 0;
			guard(() => this.render());
		});
	}

	render(): void {
		const w = this.widget;
		w.sync();
		const c = this.canvas;
		const r = window.devicePixelRatio || 1;
		const box = c.getBoundingClientRect();
		this.area = [box.width, box.height];
		const bitmap = (x: number, d: number | undefined) => (d && Math.abs(d - x * r) <= 1 ? d : Math.round(x * r));
		const pw = bitmap(this.area[0], this.device?.[0]);
		const ph = bitmap(this.area[1], this.device?.[1]);
		if (c.width !== pw || c.height !== ph) {
			c.width = pw;
			c.height = ph;
		}
		const pair = w.framePair();
		const ref = pair && refOf(pair)?.src;
		this.size = ref ? [ref.w, ref.h] : [0, 0];
		if (ref) this.layout();
		this.bar(r, pair);

		const ctx = c.getContext("2d");
		if (!ctx) return;
		ctx.setTransform(r, 0, 0, r, 0, 0);
		ctx.fillStyle = "#0c0c0c";
		ctx.fillRect(0, 0, ...this.area);
		if (!pair) {
			const pending = [w.a, w.b].some((e) => e && !e.failed);
			const failed = [w.a, w.b].some((e) => e?.failed);
			ctx.fillStyle = "#666";
			ctx.font = "12px sans-serif";
			ctx.textAlign = "center";
			ctx.textBaseline = "middle";
			ctx.fillText(
				pending ? "loading…" : failed ? "not available" : "nothing to show",
				this.area[0] / 2,
				this.area[1] / 2,
			);
			loupe.hide(this);
			return;
		}
		const s = this.scale;
		const onScreen = (side: Side | null): Side | null =>
			side && {
				src: side.src,
				rect: [this.x + side.rect[0] * s, this.y + side.rect[1] * s, side.rect[2] * s, side.rect[3] * s],
			};
		const q = this.pointer;
		const split = q ? Math.round(q.x * r) / r : null; // on a device pixel's edge: A and B never blend
		drawPair(ctx, { a: onScreen(pair.a), b: onScreen(pair.b) }, [0, 0, ...this.area], split, r);
		this.magnifier(pair);
	}

	// The bar: the images shown with their sizes, the pair's place among
	// several, the zoom (100% is 1:1), the loupe's state.
	bar(r: number, pair: Pair | null): void {
		const w = this.widget;
		const named = (e: Entry | null, side: Side | null | undefined) =>
			e && side ? [`${e.name} ${side.src.w}×${side.src.h}`] : [];
		setText(this.names, [...named(w.a, pair?.a), ...named(w.b, pair?.b)].join(" · "));
		const [i, n] = w.pairIndex();
		this.prevButton.style.display = this.nextButton.style.display = n > 1 ? "flex" : "none";
		this.pairText.style.display = n > 1 ? "" : "none";
		setText(this.pairText, `${i + 1} / ${n}`);
		const zoom = Math.round(this.scale * r * 100);
		setText(this.zoomText, this.size[0] ? `${this.fit ? "fit · " : ""}${zoom}%${zoom === 100 ? " (1:1)" : ""}` : "");
		this.loupeButton.style.background = this.magnify ? "#4a90e2" : "transparent";
	}

	// The loupe at the pointer while it is on and the pointer is over the
	// picture shown at 1:1.
	magnifier(pair: Pair): void {
		const q = this.pointer;
		if (!this.magnify || !q) return loupe.hide(this);
		const sx = (q.x - this.x) / this.scale;
		const sy = (q.y - this.y) / this.scale;
		const [fw, fh] = this.size;
		if (!(sx >= 0 && sx < fw && sy >= 0 && sy < fh)) return loupe.hide(this);
		loupe.show(this, pair, sx, sy, q.cx, q.cy);
	}

	close(): void {
		cancelAnimationFrame(this.raf);
		this.raf = 0;
		this.off.abort();
		loupe.hide(this);
		this.root.remove();
		if (viewer === this) viewer = null;
		this.widget.redraw();
	}
}

// ---------------------------------------------------------------------------
// Node wiring
// ---------------------------------------------------------------------------

function within([x, y, w, h]: Box, px: number, py: number): boolean {
	return px >= x && px <= x + w && py >= y && py <= y + h;
}

function guard(fn: () => void): void {
	try {
		fn();
	} catch (e) {
		console.error("[BCNodes] comparer:", e);
	}
}

// Each comparer node's widget.
const comparers = new WeakMap<LGraphNode, ComparerWidget>();

// The node hooks chained here, typed as function properties rather than methods: each original is read apart from
// the prototype and called on the node with apply, which the lint (unbound-method) cannot see for a method.
type Hooks = {
	[K in "onNodeCreated" | "onExecuted" | "onMouseMove" | "onMouseLeave" | "onMouseDown" | "onRemoved"]?: LGraphNode[K];
};

function install(nodeType: typeof LGraphNode): void {
	const proto: Hooks = nodeType.prototype;
	const onNodeCreated = proto.onNodeCreated;
	proto.onNodeCreated = function (this: LGraphNode) {
		const r = onNodeCreated?.apply(this);
		const widget = new ComparerWidget(this);
		comparers.set(this, widget);
		this.addCustomWidget(widget);
		this.setSize([Math.max(this.size[0], 320), Math.max(this.size[1], 260)]);
		return r;
	};

	// The divider follows the pointer only while it is over the media box;
	// over the title or the top row the node shows B alone.
	// A new run: the Vue renderer does not repaint the widget by itself.
	const onExecuted = proto.onExecuted;
	proto.onExecuted = function (this: LGraphNode, output) {
		const r = onExecuted?.apply(this, [output]);
		if (liteGraph().vueNodesMode) guard(() => comparers.get(this)?.sync());
		return r;
	};

	const onMouseMove = proto.onMouseMove;
	proto.onMouseMove = function (this: LGraphNode, event, pos, canvas) {
		const r = onMouseMove?.apply(this, [event, pos, canvas]);
		const cmp = comparers.get(this);
		if (cmp) {
			guard(() => cmp.move(event, pos, cmp.inBox(pos)));
			this.setDirtyCanvas(true, false);
		}
		return r;
	};

	const onMouseLeave = proto.onMouseLeave;
	proto.onMouseLeave = function (this: LGraphNode, event) {
		const r = onMouseLeave?.apply(this, [event]);
		const cmp = comparers.get(this);
		if (cmp) {
			guard(() => cmp.leave());
			this.setDirtyCanvas(true, false);
		}
		return r;
	};

	const onMouseDown = proto.onMouseDown;
	proto.onMouseDown = function (this: LGraphNode, event, pos, canvas) {
		if (comparers.get(this)?.click(pos)) return true;
		return onMouseDown?.apply(this, [event, pos, canvas]) ?? false;
	};

	// A removed node closes its viewer and hides its loupe.
	const onRemoved = proto.onRemoved;
	proto.onRemoved = function (this: LGraphNode) {
		guard(() => {
			const w = comparers.get(this);
			if (viewer && viewer.widget === w) viewer.close();
			loupe.hide(w);
		});
		return onRemoved?.apply(this);
	};
}

app.registerExtension({
	name: "BCNodes.Comparers",
	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name === IMAGE_NODE) install(nodeType);
	},
});
