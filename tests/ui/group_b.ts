// Helpers of the UI tests of Comparer, Power Lora Loader, LM, Seed, Math Expression, Show Text, DyPE Config, Krea 2
// Sampler and the Process Monitor's node times that the fixture does not offer: errors from any frame, the folders
// ComfyUI reads models from, the text and the pixels the canvases show, a node output handed to the frontend as a run
// hands it, and a run queued as a user queues it.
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

// A text a canvas shows, where it was drawn on the page (the point fillText was given), in its colour.
export type Drawn = { text: string; x: number; y: number; color: string };

declare global {
	interface Window {
		// Each canvas's texts of its last drawing (watchCanvasText).
		bcCanvasText?: Map<HTMLCanvasElement, { pass: object; texts: Drawn[] }>;
	}
}

// Records the text every canvas draws (fillText), as a user reads it: a canvas shows the texts of its last drawing,
// one synchronous run of drawing calls (the node canvas draws a frame, the Vue renderer's widget canvas a widget), and
// none after it is cleared whole (the overlay canvas above the Vue nodes, cleared on every frame, drawn on only when
// something is to be shown). The page's own drawing is left as it is.
export async function watchCanvasText(page: Page): Promise<void> {
	await page.evaluate(() => {
		if (window.bcCanvasText) return;
		const drawn = new Map<HTMLCanvasElement, { pass: object; texts: Drawn[] }>();
		window.bcCanvasText = drawn;
		let pass: object | null = null;
		const currentPass = (): object => {
			if (pass) return pass;
			const current = {};
			pass = current;
			queueMicrotask(() => {
				if (pass === current) pass = null;
			});
			return current;
		};
		type Calls = { fillText: CanvasRenderingContext2D["fillText"]; clearRect: CanvasRenderingContext2D["clearRect"] };
		const proto: Calls = CanvasRenderingContext2D.prototype;
		const fillText = proto.fillText;
		const clearRect = proto.clearRect;
		proto.fillText = function (this: CanvasRenderingContext2D, text: string, x: number, y: number, maxWidth?: number) {
			const canvas = this.canvas;
			if (canvas instanceof HTMLCanvasElement) {
				const now = currentPass();
				const point = this.getTransform().transformPoint(new DOMPoint(x, y));
				const r = canvas.getBoundingClientRect();
				const entry = drawn.get(canvas);
				const texts = entry?.pass === now ? entry.texts : [];
				texts.push({
					text: String(text),
					x: r.left + (point.x * r.width) / (canvas.width || 1),
					y: r.top + (point.y * r.height) / (canvas.height || 1),
					color: typeof this.fillStyle === "string" ? this.fillStyle : "a gradient or pattern",
				});
				drawn.set(canvas, { pass: now, texts });
			}
			if (maxWidth === undefined) fillText.call(this, text, x, y);
			else fillText.call(this, text, x, y, maxWidth);
		};
		proto.clearRect = function (this: CanvasRenderingContext2D, x: number, y: number, w: number, h: number) {
			clearRect.call(this, x, y, w, h);
			const canvas = this.canvas;
			if (!(canvas instanceof HTMLCanvasElement)) return;
			const transform = this.getTransform();
			const a = transform.transformPoint(new DOMPoint(x, y));
			const b = transform.transformPoint(new DOMPoint(x + w, y + h));
			const whole =
				Math.min(a.x, b.x) <= 0 &&
				Math.min(a.y, b.y) <= 0 &&
				Math.max(a.x, b.x) >= canvas.width &&
				Math.max(a.y, b.y) >= canvas.height;
			if (whole) drawn.set(canvas, { pass: currentPass(), texts: [] });
		};
	});
}

// The texts the canvases on the page show inside `rect`, with where and in which colour. The node canvas is drawn once
// more first, as any pointer move draws it; a Vue node's widget canvas shows what its widget last drew.
export async function canvasDrawn(comfy: Comfy, rect: Rect): Promise<Drawn[]> {
	return comfy.page.evaluate(async (rect) => {
		const { app } = window;
		if (!app || !window.bcCanvasText) throw new Error("the canvas text is not watched");
		app.canvas.setDirty(true, true);
		await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
		const texts: Drawn[] = [];
		for (const [canvas, { texts: drawn }] of window.bcCanvasText) {
			if (!canvas.isConnected) continue;
			for (const d of drawn) {
				if (d.x >= rect.x && d.x <= rect.x + rect.w && d.y >= rect.y && d.y <= rect.y + rect.h) texts.push(d);
			}
		}
		return texts;
	}, rect);
}

// The texts the canvases on the page show inside `rect` (canvasDrawn).
export async function canvasText(comfy: Comfy, rect: Rect): Promise<string[]> {
	return (await canvasDrawn(comfy, rect)).map((d) => d.text);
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

let fakeJobs = 0;

// A node's output handed to the frontend as a run hands it: the "executed" event, which stores the output where the
// frontend keeps every node's last output and calls the node's onExecuted. The event belongs to a job the frontend
// queued, as frontend 1.61 shows only the outputs of a job of the open workflow (executionStore): the workflow is
// queued as a user queues it, the server's answer to it stood in for with the job's id, then the job starts, gives
// the output and ends.
export async function executed(comfy: Comfy, id: NodeId, output: NodeOutput): Promise<void> {
	const { page } = comfy;
	fakeJobs += 1;
	const promptId = `bcnodes-ui-job-${fakeJobs}`;
	const route = /\/api\/prompt$/;
	await page.route(route, (r) =>
		r.request().method() === "POST"
			? r.fulfill({ json: { prompt_id: promptId, number: fakeJobs, node_errors: {} } })
			: r.fallback(),
	);
	const answered = page.waitForResponse(
		(r) => new URL(r.url()).pathname === "/api/prompt" && r.request().method() === "POST",
	);
	await comfy.clickEmptyCanvas();
	await page.keyboard.press("Control+Enter");
	await answered;
	await page.unroute(route);
	await comfy.settle();
	await page.evaluate(
		([id, output, promptId]) => {
			const { app } = window;
			if (!app) throw new Error("the frontend is not loaded");
			app.api.dispatchCustomEvent("execution_start", { prompt_id: promptId, timestamp: Date.now() });
			app.api.dispatchCustomEvent("executed", { node: id, display_node: id, output, prompt_id: promptId });
			app.api.dispatchCustomEvent("execution_success", { prompt_id: promptId, timestamp: Date.now() });
		},
		[id, output, promptId] as const,
	);
	await comfy.settle();
}

// Puts a prompt of core's nodes in the server's queue ahead of the next run (a blur of an image of its own, a fraction
// of a second on the CPU), queued on /prompt so queueRun's wait for /api/prompt does not take it, its node ids none of
// a test's. Frontend 1.61 drops the outputs of a run that ends before it has taken in the server's answer to the
// queueing (executionStore handleExecuted: an unknown job), which a run of a few small nodes does; behind this prompt
// the run starts after that answer.
export async function queueAhead(comfy: Comfy): Promise<void> {
	await comfy.page.evaluate(async () => {
		const prompt = {
			ahead_image: {
				class_type: "EmptyImage",
				inputs: { width: 1024, height: 1024, batch_size: 4, color: Math.floor(Math.random() * 0xffffff) },
			},
			ahead_blur: { class_type: "ImageBlur", inputs: { image: ["ahead_image", 0], blur_radius: 31, sigma: 10 } },
			ahead_preview: { class_type: "PreviewImage", inputs: { images: ["ahead_blur", 0] } },
		};
		const answer = await fetch("/prompt", { method: "POST", body: JSON.stringify({ prompt }) });
		if (!answer.ok) throw new Error(`the prompt ahead was refused: ${answer.status}`);
	});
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
		if (isRecord(status) && status.completed === true) return;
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
