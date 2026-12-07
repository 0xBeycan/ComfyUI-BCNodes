// Helpers of the UI tests of Comparer, Power Lora Loader, LM, Seed, Math Expression, Show Text, DyPE Config and
// Krea 2 Sampler that the fixture does not offer: errors from any frame, the folders ComfyUI reads models from, the
// text and the pixels the canvases show, a node output handed to the frontend as a run hands it, and a run queued
// as a user queues it.
import type { LGraphNode } from "@comfyorg/comfyui-frontend-types";
import type { Page } from "@playwright/test";
import type { Comfy, NodeId, Point, Rect } from "./fixtures.ts";

// A node's output as the frontend hands it to the node (the frontend's NodeExecutionOutput).
type NodeOutput = Parameters<NonNullable<LGraphNode["onExecuted"]>>[0];

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
const isStrings = (value: unknown): value is string[] =>
	Array.isArray(value) && value.every((item: unknown) => typeof item === "string");

// Every uncaught error on the page, whatever its frames: the fixture counts only those with a frame of the pack's
// files, and a pack hook that hands the frontend a value it cannot use fails inside the frontend's own code.
export function pageErrors(page: Page): string[] {
	const errors: string[] = [];
	page.on("pageerror", (error) => errors.push(error.stack ?? error.message));
	return errors;
}

// The folders ComfyUI reads a kind of model file from (its /internal/folder_paths route), the first one first.
export async function modelFolders(page: Page, kind: string): Promise<string[]> {
	const info: unknown = await (await page.request.get("/internal/folder_paths")).json();
	const folders = isRecord(info) ? info[kind] : undefined;
	if (!isStrings(folders)) throw new Error(`ComfyUI names no folder for ${kind}`);
	return folders;
}

// A text a canvas shows, where it was drawn on the page.
export type Drawn = { text: string; x: number; y: number };

declare global {
	interface Window {
		// Each canvas's texts of its last drawing (watchCanvasText).
		bcCanvasText?: Map<HTMLCanvasElement, { pass: object; texts: Drawn[] }>;
	}
}

// Records the text every canvas draws (fillText), as a user reads it: a canvas shows the texts of its last drawing,
// one synchronous run of drawing calls (the node canvas draws a frame, the Vue renderer's widget canvas a widget).
// The page's own drawing is left as it is.
export async function watchCanvasText(page: Page): Promise<void> {
	await page.evaluate(() => {
		if (window.bcCanvasText) return;
		const drawn = new Map<HTMLCanvasElement, { pass: object; texts: Drawn[] }>();
		window.bcCanvasText = drawn;
		let pass: object | null = null;
		type Calls = { fillText: CanvasRenderingContext2D["fillText"] };
		const proto: Calls = CanvasRenderingContext2D.prototype;
		const fillText = proto.fillText;
		proto.fillText = function (this: CanvasRenderingContext2D, text: string, x: number, y: number, maxWidth?: number) {
			const canvas = this.canvas;
			if (canvas instanceof HTMLCanvasElement) {
				if (!pass) {
					const current = {};
					pass = current;
					queueMicrotask(() => {
						if (pass === current) pass = null;
					});
				}
				const point = this.getTransform().transformPoint(new DOMPoint(x, y));
				const r = canvas.getBoundingClientRect();
				const entry = drawn.get(canvas);
				const texts = entry?.pass === pass ? entry.texts : [];
				texts.push({
					text: String(text),
					x: r.left + (point.x * r.width) / (canvas.width || 1),
					y: r.top + (point.y * r.height) / (canvas.height || 1),
				});
				drawn.set(canvas, { pass, texts });
			}
			if (maxWidth === undefined) fillText.call(this, text, x, y);
			else fillText.call(this, text, x, y, maxWidth);
		};
	});
}

// The texts the canvases on the page show inside `rect`. The node canvas is drawn once more first, as any pointer
// move draws it; a Vue node's widget canvas shows what its widget last drew.
export async function canvasText(comfy: Comfy, rect: Rect): Promise<string[]> {
	return comfy.page.evaluate(async (rect) => {
		const { app } = window;
		if (!app || !window.bcCanvasText) throw new Error("the canvas text is not watched");
		app.canvas.setDirty(true, true);
		await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
		const texts: string[] = [];
		for (const [canvas, { texts: drawn }] of window.bcCanvasText) {
			if (!canvas.isConnected) continue;
			for (const d of drawn) {
				if (d.x >= rect.x && d.x <= rect.x + rect.w && d.y >= rect.y && d.y <= rect.y + rect.h) texts.push(d.text);
			}
		}
		return texts;
	}, rect);
}

// A widget's rectangle once it stops moving: a node just added, or one whose rows changed, is still being laid out
// for a while (the Vue renderer mounts its elements after the node is in the graph).
export async function settledRect(comfy: Comfy, id: NodeId, name: string): Promise<Rect> {
	let rect = await comfy.widgetRect(id, name);
	for (let i = 0; i < 30; i++) {
		await comfy.page.waitForTimeout(100);
		const next = await comfy.widgetRect(id, name);
		if (JSON.stringify(next) === JSON.stringify(rect)) return next;
		rect = next;
	}
	return rect;
}

// A node's rectangle on the page, its title bar included: its element in Vue nodes, its bounds on the node canvas.
export function nodeRect(comfy: Comfy, id: NodeId): Promise<Rect> {
	return comfy.page.evaluate((id) => {
		const element = document.querySelector(`[data-node-id="${id}"]`);
		if (element) {
			const r = element.getBoundingClientRect();
			return { x: r.left, y: r.top, w: r.width, h: r.height };
		}
		const { app, LiteGraph } = window;
		if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
		const node = app.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const canvas = app.canvas;
		const origin = canvas.canvas.getBoundingClientRect();
		const scale = canvas.ds.scale;
		const title = LiteGraph.NODE_TITLE_HEIGHT;
		return {
			x: (node.pos[0] + canvas.ds.offset[0]) * scale + origin.left,
			y: (node.pos[1] - title + canvas.ds.offset[1]) * scale + origin.top,
			w: node.size[0] * scale,
			h: (node.size[1] + title) * scale,
		};
	}, id);
}

// The colour the page shows at a point, read from the topmost canvas there: [r, g, b, a].
export function pixel(comfy: Comfy, point: Point): Promise<number[]> {
	return comfy.page.evaluate(async ({ x, y }) => {
		await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
		const canvas = document.elementsFromPoint(x, y).find((e) => e instanceof HTMLCanvasElement);
		if (!(canvas instanceof HTMLCanvasElement)) throw new Error(`no canvas at ${x}, ${y}`);
		const r = canvas.getBoundingClientRect();
		const px = Math.floor(((x - r.left) * canvas.width) / r.width);
		const py = Math.floor(((y - r.top) * canvas.height) / r.height);
		const ctx = canvas.getContext("2d");
		if (!ctx) throw new Error("the canvas has no 2d context");
		return [...ctx.getImageData(px, py, 1, 1).data];
	}, point);
}

// A node's output handed to the frontend as a run hands it: the "executed" event, which stores the output where the
// frontend keeps every node's last output and calls the node's onExecuted.
export async function executed(comfy: Comfy, id: NodeId, output: NodeOutput): Promise<void> {
	await comfy.page.evaluate(
		([id, output]) => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			app.api.dispatchCustomEvent("executed", { node: id, display_node: id, output, prompt_id: "" });
		},
		[id, output] as const,
	);
	await comfy.page.waitForTimeout(300);
}

// What the frontend sent to queue a run: the API prompt and the workflow that goes into the images' metadata.
export type Queued = { prompt: Record<string, unknown>; workflow: unknown };

// The workflow queued as a user queues it (Ctrl+Enter on the canvas), and run to its end by the test ComfyUI.
export async function queueRun(comfy: Comfy): Promise<Queued> {
	const { page } = comfy;
	const request = page.waitForRequest((r) => new URL(r.url()).pathname === "/api/prompt" && r.method() === "POST");
	await comfy.clickEmptyCanvas();
	await page.keyboard.press("Control+Enter");
	const sent = await request;
	const body: unknown = sent.postDataJSON();
	const answer: unknown = await (await sent.response())?.json();
	const promptId = isRecord(answer) ? answer.prompt_id : undefined;
	if (typeof promptId !== "string") throw new Error(`the run was not queued: ${JSON.stringify(answer)}`);
	await expect_finished(page, promptId);
	const prompt = isRecord(body) ? body.prompt : undefined;
	const extra = isRecord(body) ? body.extra_data : undefined;
	const info = isRecord(extra) ? extra.extra_pnginfo : undefined;
	if (!isRecord(prompt)) throw new Error("the queued request holds no prompt");
	return { prompt, workflow: isRecord(info) ? info.workflow : undefined };
}

// Waits until ComfyUI's history holds the run, finished.
async function expect_finished(page: Page, promptId: string): Promise<void> {
	for (let i = 0; i < 120; i++) {
		const history: unknown = await (await page.request.get(`/api/history/${promptId}`)).json();
		const entry = isRecord(history) ? history[promptId] : undefined;
		const status = isRecord(entry) ? entry.status : undefined;
		if (isRecord(status) && status.completed === true) {
			await page.waitForTimeout(300);
			return;
		}
		if (isRecord(status) && status.status_str === "error") throw new Error(`the run failed: ${JSON.stringify(status)}`);
		await page.waitForTimeout(250);
	}
	throw new Error(`the run ${promptId} did not finish`);
}

// The widget values of a node in a workflow, as saved.
export function savedNode(workflow: unknown, id: NodeId): Record<string, unknown> | undefined {
	const nodes = isRecord(workflow) ? workflow.nodes : undefined;
	if (!Array.isArray(nodes)) return undefined;
	const node: unknown = nodes.find((n: unknown) => isRecord(n) && String(n.id) === String(id));
	return isRecord(node) ? node : undefined;
}
