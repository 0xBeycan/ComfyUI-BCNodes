// Helpers of the specs for Anything Everywhere, Auto Bypass, Fast Groups Bypasser, Select Switch, Any Switch, Align,
// Join Image Lists and Claude: what the screen shows (its pixels, as the browser composited them, in either
// renderer), a node's widgets and properties, and a node's title bar.
import type { Comfy, NodeId, Point, Rect } from "./fixtures.ts";

export type Rgb = [number, number, number];
export type Pixels = { x: number; y: number; w: number; h: number; data: number[] };

// The screen's pixels in a rectangle (RGBA, row by row): a screenshot of the page, decoded by the browser.
export async function pixels(comfy: Comfy, rect: Rect): Promise<Pixels> {
	const x = Math.round(rect.x);
	const y = Math.round(rect.y);
	const w = Math.round(rect.w);
	const h = Math.round(rect.h);
	const png = await comfy.page.screenshot({ clip: { x, y, width: w, height: h } });
	const data = await comfy.page.evaluate(async (b64) => {
		const image = new Image();
		image.src = `data:image/png;base64,${b64}`;
		await image.decode();
		const canvas = document.createElement("canvas");
		canvas.width = image.width;
		canvas.height = image.height;
		const ctx = canvas.getContext("2d");
		if (!ctx) throw new Error("no 2d context");
		ctx.drawImage(image, 0, 0);
		return [...ctx.getImageData(0, 0, image.width, image.height).data];
	}, png.toString("base64"));
	return { x, y, w, h, data };
}

// The pixels of a square around a point, `radius` pixels each way.
export const around = (comfy: Comfy, p: Point, radius: number) =>
	pixels(comfy, { x: p.x - radius, y: p.y - radius, w: 2 * radius + 1, h: 2 * radius + 1 });

// How many pixels at a distance from `centre` between `inner` and `outer` (screen pixels) pass `test`.
export function countRing(
	px: Pixels,
	centre: Point,
	inner: number,
	outer: number,
	test: (rgb: Rgb) => boolean,
): number {
	let n = 0;
	for (let j = 0; j < px.h; j++) {
		for (let i = 0; i < px.w; i++) {
			const d = Math.hypot(px.x + i + 0.5 - centre.x, px.y + j + 0.5 - centre.y);
			if (d < inner || d > outer) continue;
			const k = (j * px.w + i) * 4;
			if (test([px.data[k] ?? 0, px.data[k + 1] ?? 0, px.data[k + 2] ?? 0])) n++;
		}
	}
	return n;
}

// How many pixels of a rectangle pass `test`.
export const count = (px: Pixels, test: (rgb: Rgb) => boolean) => countRing(px, { x: 0, y: 0 }, 0, Infinity, test);

// "#rgb" / "#rrggbb" as [r, g, b].
export function hexRgb(hex: string): Rgb {
	const h = hex.replace("#", "");
	const full =
		h.length === 3
			? h
					.split("")
					.map((c) => c + c)
					.join("")
			: h.slice(0, 6);
	return [parseInt(full.slice(0, 2), 16), parseInt(full.slice(2, 4), 16), parseInt(full.slice(4, 6), 16)];
}

// Within `tolerance` of a colour on every channel.
export const near =
	(colour: Rgb, tolerance: number) =>
	(rgb: Rgb): boolean =>
		rgb.every((v, i) => Math.abs(v - (colour[i] ?? 0)) <= tolerance);

// The screen rectangle of a node's title bar: its header element in Vue nodes, the title strip above node.pos on the
// node canvas.
export function titleRect(comfy: Comfy, id: NodeId): Promise<Rect> {
	return comfy.page.evaluate((id) => {
		const header = document.querySelector(`[data-testid="node-header-${id}"]`);
		if (header) {
			const r = header.getBoundingClientRect();
			return { x: r.left, y: r.top, w: r.width, h: r.height };
		}
		const { app, LiteGraph } = window;
		if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
		const node = app.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const canvas = app.canvas;
		const origin = canvas.canvas.getBoundingClientRect();
		const scale = canvas.ds.scale;
		return {
			x: (node.pos[0] + canvas.ds.offset[0]) * scale + origin.left,
			y: (node.pos[1] - LiteGraph.NODE_TITLE_HEIGHT + canvas.ds.offset[1]) * scale + origin.top,
			w: node.size[0] * scale,
			h: LiteGraph.NODE_TITLE_HEIGHT * scale,
		};
	}, id);
}

// A node property set through the frontend's own call, the one its Properties Panel makes.
export async function setProperty(comfy: Comfy, id: NodeId, name: string, value: string | number | boolean) {
	await comfy.page.evaluate(
		([id, name, value]) => {
			const node = window.app?.graph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			node.setProperty(name, value);
			window.app?.canvas.setDirty(true, true);
		},
		[id, name, value] as const,
	);
	await comfy.settle();
}

// A setting set through the frontend's own call, the one its Settings dialog makes.
export async function setSetting(comfy: Comfy, id: string, value: unknown) {
	await comfy.page.evaluate(
		([id, value]) => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			app.extensionManager.setting.set(id, value);
			app.canvas.setDirty(true, true);
		},
		[id, value] as const,
	);
	await comfy.settle();
}

// A point on a group's title bar, near its right end (away from the title text): groups are drawn by the node canvas
// in both renderers.
export function groupTitlePoint(comfy: Comfy, title: string): Promise<Point> {
	return comfy.page.evaluate((title) => {
		const { app } = window;
		const g = app?.graph.groups.find((group) => group.title === title);
		if (!app || !g) throw new Error(`no group ${title}`);
		const canvas = app.canvas;
		const origin = canvas.canvas.getBoundingClientRect();
		const scale = canvas.ds.scale;
		return {
			x: (g.pos[0] + g.size[0] - 20 + canvas.ds.offset[0]) * scale + origin.left,
			y: (g.pos[1] + 10 + canvas.ds.offset[1]) * scale + origin.top,
		};
	}, title);
}

// Selects a node by a click on its title, after a click on the empty canvas that clears the selection;
// the pause between the two keeps a click that came just before from making a double click, which opens the node
// search: it spaces two inputs, it waits for no state.
export async function select(comfy: Comfy, id: NodeId) {
	await comfy.clickEmptyCanvas();
	await comfy.page.waitForTimeout(600);
	await comfy.click(await comfy.titlePoint(id));
}
