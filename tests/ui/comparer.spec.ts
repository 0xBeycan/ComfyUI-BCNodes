// Image Comparer, fed its output as a run feeds it ({a_images, b_images}: the images nodes/image_comparer.py writes
// to ComfyUI's temp folder, here uploaded there). Before a run it asks for one. B fills the node; while the pointer is
// over the image, A is painted from the left edge up to the pointer; away from the node B shows alone. With more than
// one image on a side, the A1 A2 B1 labels pick the pair. The magnifier turns on the loupe, a square beside the
// pointer with the pixels around it (A left of the pointer's pixel, B from it on); ⛶ opens the viewer over the
// window, whose bar names the images and the zoom, whose keys 1 / 0 / Left / Right / Esc act, and which keeps keys
// from the graph. Nothing is saved with the workflow or sent in the prompt.
import { type Comfy, expect, type NodeId, type Point, type Rect, test } from "./fixtures.ts";
import { canvasText, executed, nodeRect, pageErrors, pixel, savedNode, watchCanvasText } from "./group_b.ts";

type ImageInfo = { filename: string; subfolder: string; type: "temp" };

// A PNG of one colour written to ComfyUI's temp folder through its upload route, as Preview Image writes its images.
function upload(comfy: Comfy, name: string, color: string, w: number, h: number): Promise<ImageInfo> {
	return comfy.page.evaluate(
		async ({ name, color, w, h }) => {
			const canvas = new OffscreenCanvas(w, h);
			const ctx = canvas.getContext("2d");
			if (!ctx) throw new Error("no 2d context");
			ctx.fillStyle = color;
			ctx.fillRect(0, 0, w, h);
			const blob = await canvas.convertToBlob({ type: "image/png" });
			const form = new FormData();
			form.append("image", new File([blob], name, { type: "image/png" }));
			form.append("type", "temp");
			form.append("overwrite", "true");
			const answer: unknown = await (await fetch("/api/upload/image", { method: "POST", body: form })).json();
			const filename = typeof answer === "object" && answer !== null && "name" in answer ? answer.name : undefined;
			if (typeof filename !== "string") throw new Error(`upload refused: ${JSON.stringify(answer)}`);
			return { filename, subfolder: "", type: "temp" as const };
		},
		{ name, color, w, h },
	);
}

// The colour at a point, named: the images are pure red, green and blue.
async function colorAt(comfy: Comfy, point: Point): Promise<string> {
	const [r = 0, g = 0, b = 0] = await pixel(comfy, point);
	if (r > 200 && g < 60 && b < 60) return "red";
	if (g > 200 && r < 60 && b < 60) return "green";
	if (b > 200 && r < 60 && g < 60) return "blue";
	return `rgb(${r}, ${g}, ${b})`;
}

// The widget's hit areas as it last drew them (its `hits`: the fullscreen button, the loupe button, then the pair
// labels), in page pixels.
async function hits(comfy: Comfy, id: NodeId): Promise<Rect[]> {
	const rect = await comfy.widgetRect(id, "comparer");
	const local = await comfy.page.evaluate((id) => {
		const widget = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "comparer");
		const list: unknown = widget && "hits" in widget ? widget.hits : undefined;
		if (!Array.isArray(list)) throw new Error("the comparer has no hit areas");
		return list.map((h: unknown) => {
			const get = (key: string): number => {
				const v: unknown =
					typeof h === "object" && h !== null ? Object.getOwnPropertyDescriptor(h, key)?.value : undefined;
				if (typeof v !== "number") throw new Error(`a hit area has no ${key}`);
				return v;
			};
			return { x: get("x"), y: get("y"), w: get("w"), h: get("h") };
		});
	}, id);
	// The node canvas draws the widget at its row (y is the row's), the Vue renderer on a canvas of its own, 1 px down.
	const top = comfy.renderer === "vue" ? rect.y : rect.y - (await rowY(comfy, id));
	const k = comfy.renderer === "vue" ? rect.w / (await vueWidth(comfy, id)) : 1;
	return local.map((h) => ({ x: rect.x + h.x * k, y: top + h.y * k, w: h.w * k, h: h.h * k }));
}

const rowY = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const w = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "comparer");
		return w?.last_y ?? 0;
	}, id);

const vueWidth = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const w = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "comparer");
		return w?.width ?? 1;
	}, id);

const centre = (r: Rect): Point => ({ x: r.x + r.w / 2, y: r.y + r.h / 2 });

// The centre of the picture: the middle of the area below the top row (22 px), down to the node's bottom on the node
// canvas or the widget canvas's bottom in Vue nodes. The images are letterboxed there, centred.
async function pictureCentre(comfy: Comfy, id: NodeId): Promise<Point> {
	const rect = await comfy.widgetRect(id, "comparer");
	const bottom =
		comfy.renderer === "vue" ? rect.y + rect.h : (await nodeRect(comfy, id)).y + (await nodeRect(comfy, id)).h;
	return { x: rect.x + rect.w / 2, y: (rect.y + 22 + bottom) / 2 };
}

const LOUPE = "body > canvas[style*='z-index: 10001']";
const loupeCanvas = (comfy: Comfy) => comfy.page.locator(LOUPE);

// The loupe's colours just left and just right of its middle, where the pointer's pixel is.
const loupeColors = (comfy: Comfy) =>
	comfy.page.evaluate((selector) => {
		const canvas = document.querySelector(selector);
		if (!(canvas instanceof HTMLCanvasElement)) throw new Error("the loupe is not on the page");
		const ctx = canvas.getContext("2d");
		if (!ctx) throw new Error("the loupe has no 2d context");
		const y = Math.floor(canvas.height / 2);
		const at = (x: number) => {
			const [r = 0, g = 0, b = 0] = ctx.getImageData(Math.floor(x), y, 1, 1).data;
			return r > 200 && g < 60 && b < 60 ? "red" : b > 200 && r < 60 && g < 60 ? "blue" : `rgb(${r}, ${g}, ${b})`;
		};
		return [at(canvas.width * 0.45), at(canvas.width * 0.55)];
	}, LOUPE);
const viewer = (comfy: Comfy) => comfy.page.locator("body > div[style*='z-index: 10000']");

test("Image Comparer", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	await watchCanvasText(page);
	const id = await comfy.addNode("BC_ImageComparer", [300, 150]);
	const away = { x: 1300, y: 850 };

	await test.step("before a run it asks for one", async () => {
		expect(await canvasText(comfy, await nodeRect(comfy, id))).toContain("run the workflow to compare");
	});

	const red = await upload(comfy, "bcnodes.compare.red.png", "#ff0000", 64, 48);
	const green = await upload(comfy, "bcnodes.compare.green.png", "#00ff00", 64, 48);
	const blue = await upload(comfy, "bcnodes.compare.blue.png", "#0000ff", 64, 48);

	await test.step("B fills the node; over the image A is painted up to the pointer; away, B alone", async () => {
		await executed(comfy, id, { a_images: [red], b_images: [blue] });
		const c = await pictureCentre(comfy, id);
		await page.mouse.move(away.x, away.y);
		await expect.poll(() => colorAt(comfy, { x: c.x - 40, y: c.y })).toBe("blue");
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect.poll(() => colorAt(comfy, { x: c.x - 40, y: c.y })).toBe("red");
		expect(await colorAt(comfy, { x: c.x + 40, y: c.y })).toBe("blue");
		expect(await canvasText(comfy, await nodeRect(comfy, id))).toEqual(expect.arrayContaining(["A", "B"]));
		await page.mouse.move(c.x - 70, c.y, { steps: 4 });
		await expect.poll(() => colorAt(comfy, { x: c.x - 40, y: c.y })).toBe("blue");
		await page.mouse.move(away.x, away.y, { steps: 4 });
		await expect.poll(() => colorAt(comfy, { x: c.x - 100, y: c.y })).toBe("blue");
	});

	await test.step("the loupe shows the pixels at the pointer, A left and B right, while it is on", async () => {
		const [, loupeButton] = await hits(comfy, id);
		if (!loupeButton) throw new Error("no loupe button");
		await comfy.click(centre(loupeButton));
		const c = await pictureCentre(comfy, id);
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect(loupeCanvas(comfy)).toHaveCount(1);
		expect(await loupeColors(comfy)).toEqual(["red", "blue"]);
		await page.mouse.move(away.x, away.y, { steps: 4 });
		await expect(loupeCanvas(comfy)).toHaveCount(0);
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect(loupeCanvas(comfy)).toHaveCount(1);
		const [, again] = await hits(comfy, id);
		if (!again) throw new Error("no loupe button");
		await page.mouse.move(again.x + again.w / 2, again.y + again.h / 2, { steps: 4 });
		await comfy.click(centre(again));
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect(loupeCanvas(comfy)).toHaveCount(0);
		await page.mouse.move(away.x, away.y, { steps: 4 });
	});

	await test.step("with more images on a side, the labels pick the pair", async () => {
		await executed(comfy, id, { a_images: [red, green], b_images: [blue] });
		await expect
			.poll(async () => (await canvasText(comfy, await nodeRect(comfy, id))).filter((t) => /^[AB]\d$/.test(t)))
			.toEqual(["A1", "A2", "B1"]);
		const labels = (await hits(comfy, id)).slice(2);
		const a2 = labels[1];
		if (!a2) throw new Error("no A2 label");
		await comfy.click(centre(a2));
		const c = await pictureCentre(comfy, id);
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect.poll(() => colorAt(comfy, { x: c.x - 40, y: c.y })).toBe("green");
		await page.mouse.move(away.x, away.y, { steps: 4 });
	});

	await test.step("the viewer: the pair over the window, its bar and keys; no key reaches the graph", async () => {
		const [fullscreen] = await hits(comfy, id);
		if (!fullscreen) throw new Error("no fullscreen button");
		await comfy.click(centre(fullscreen));
		await expect(viewer(comfy)).toHaveCount(1);
		const bar = viewer(comfy).locator("span");
		await expect(bar.first()).toHaveText("A2 64×48 · B1 64×48");
		await expect(bar.nth(1)).toHaveText("2 / 2");
		await expect(bar.nth(2)).toHaveText(/^fit · \d+%$/);
		await page.keyboard.press("1");
		await expect(bar.nth(2)).toHaveText("100% (1:1)");
		await page.keyboard.press("0");
		await expect(bar.nth(2)).toHaveText(/^fit · \d+%$/);
		await page.keyboard.press("ArrowLeft");
		await expect(bar.first()).toHaveText("A1 64×48 · B1 64×48");
		await expect(bar.nth(1)).toHaveText("1 / 2");
		await page.keyboard.press("Delete");
		await page.keyboard.press("Control+a");
		expect(await page.evaluate((id) => Boolean(window.app?.graph.getNodeById(id)), id)).toBe(true);
		await page.keyboard.press("Escape");
		await expect(viewer(comfy)).toHaveCount(0);
		const c = await pictureCentre(comfy, id);
		await page.mouse.move(c.x, c.y, { steps: 4 });
		await expect.poll(() => colorAt(comfy, { x: c.x - 40, y: c.y })).toBe("red");
		await page.mouse.move(away.x, away.y, { steps: 4 });
	});

	await test.step("nothing is saved with the workflow or sent in the prompt", async () => {
		const workflow = await page.evaluate(() => window.app?.graph.serialize());
		expect(savedNode(workflow, id)?.widgets_values ?? []).toEqual([]);
		expect(Object.keys((await comfy.apiPrompt())[id]?.inputs ?? {})).toEqual([]);
	});
	expect(errors).toEqual([]);
});
