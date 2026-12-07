// Anything Everywhere: whatever is wired into it is handed to every unconnected input of the same type when the
// prompt is built (queueing and Export (API) see the link); each connected slot takes its link's type and a fresh
// empty slot is kept at the bottom; an input wired by hand keeps its own link; a source unwired is handed on no more.
// A bypassed or muted node hands nothing on. The node properties title_regex and input_regex narrow the targets by
// node title and input name, and a node with a regex takes precedence over one without.
// On the screen, in both renderers: an input it feeds gets a ring in the link's colour, a free input it could feed a
// small green-glowing dot, the node a badge in its title bar (green while it feeds, dimmed when it feeds nothing,
// yellow when a regex restricts it); its phantom links show while it or the target is selected (the default of the
// Show links setting) and never with Show links "All off"; the Highlight setting turns the markers off.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import {
	around,
	count,
	countRing,
	hexRgb,
	near,
	pixels,
	type Rgb,
	setProperty,
	setSetting,
	titleRect,
} from "./group_a.ts";

const linkColour = async (comfy: Comfy, type: string): Promise<Rgb> =>
	hexRgb(
		await comfy.page.evaluate((type) => {
			const colour = window.LGraphCanvas?.link_type_colors[type];
			if (!colour) throw new Error(`no link colour for ${type}`);
			return colour;
		}, type),
	);

const select = async (comfy: Comfy, id: NodeId) => {
	await comfy.clickEmptyCanvas();
	await comfy.click(await comfy.titlePoint(id));
};

const key = async (comfy: Comfy, keys: string) => {
	await comfy.page.keyboard.press(keys);
	await comfy.page.waitForTimeout(300);
};

test("Anything Everywhere hands its source to every free input of the type", async ({ comfy }) => {
	const source = await comfy.addNode("EmptyImage", [60, 120]);
	const other = await comfy.addNode("EmptyImage", [60, 460]);
	const ae = await comfy.addNode("BC_AnythingEverywhere", [460, 160]);
	const free = await comfy.addNode("PreviewImage", [900, 120]);
	const wired = await comfy.addNode("PreviewImage", [900, 460]);
	await comfy.connect(other, 0, wired, 0);

	await comfy.connect(source, 0, ae, 0);
	const inputs = await comfy.inputs(ae);
	expect(inputs.map((i) => [i.type, i.linked])).toEqual([
		["IMAGE", true],
		["*", false],
	]);

	const prompt = await comfy.apiPrompt();
	expect(prompt[free]?.inputs.images).toEqual([String(source), 0]);
	expect(prompt[wired]?.inputs.images).toEqual([String(other), 0]);
	// The node stays in the prompt with its source; it has no outputs, so the executor never runs it (nodes/everywhere.py).
	expect(prompt[ae]?.class_type).toBe("BC_AnythingEverywhere");

	await test.step("a bypassed or muted node hands nothing on", async () => {
		await select(comfy, ae);
		await key(comfy, "Control+b");
		expect((await comfy.apiPrompt())[free]?.inputs.images).toBeUndefined();
		await key(comfy, "Control+b");
		expect((await comfy.apiPrompt())[free]?.inputs.images).toEqual([String(source), 0]);
		await key(comfy, "Control+m");
		expect((await comfy.apiPrompt())[free]?.inputs.images).toBeUndefined();
		await key(comfy, "Control+m");
		expect((await comfy.apiPrompt())[free]?.inputs.images).toEqual([String(source), 0]);
	});

	await test.step("the workflow saves and loads back with its sources", async () => {
		await comfy.saveAndLoad();
		expect((await comfy.inputs(ae)).map((i) => [i.type, i.linked])).toEqual([
			["IMAGE", true],
			["*", false],
		]);
		expect((await comfy.apiPrompt())[free]?.inputs.images).toEqual([String(source), 0]);
	});

	await test.step("a source unwired is handed on no more", async () => {
		await comfy.disconnect(ae, 0);
		expect((await comfy.apiPrompt())[free]?.inputs.images).toBeUndefined();
		expect((await comfy.inputs(ae)).map((i) => [i.type, i.linked])).toEqual([["*", false]]);
	});
});

test("Anything Everywhere's title_regex and input_regex narrow the targets", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [60, 60]);
	const b = await comfy.addNode("EmptyImage", [60, 380]);
	const everywhere = await comfy.addNode("BC_AnythingEverywhere", [420, 60]);
	const restricted = await comfy.addNode("BC_AnythingEverywhere", [420, 380]);
	const preview = await comfy.addNode("PreviewImage", [900, 60]);
	const save = await comfy.addNode("SaveImage", [900, 300]);
	const blend = await comfy.addNode("ImageBlend", [900, 640]);
	await comfy.connect(a, 0, everywhere, 0);
	await comfy.connect(b, 0, restricted, 0);

	await setProperty(comfy, restricted, "title_regex", "^save");
	let prompt = await comfy.apiPrompt();
	expect(prompt[save]?.inputs.images).toEqual([String(b), 0]);
	expect(prompt[preview]?.inputs.images).toEqual([String(a), 0]);
	expect(prompt[blend]?.inputs.image1).toEqual([String(a), 0]);
	expect(prompt[blend]?.inputs.image2).toEqual([String(a), 0]);

	await setProperty(comfy, restricted, "title_regex", "");
	await setProperty(comfy, restricted, "input_regex", "^image2$");
	prompt = await comfy.apiPrompt();
	expect(prompt[blend]?.inputs.image1).toEqual([String(a), 0]);
	expect(prompt[blend]?.inputs.image2).toEqual([String(b), 0]);
	expect(prompt[save]?.inputs.images).toEqual([String(a), 0]);
});

test("Anything Everywhere marks what it reaches on the screen", async ({ comfy }) => {
	const source = await comfy.addNode("EmptyImage", [60, 120]);
	const ae = await comfy.addNode("BC_AnythingEverywhere", [460, 160]);
	const target = await comfy.addNode("PreviewImage", [1100, 120]);
	const decode = await comfy.addNode("VAEDecode", [1100, 460]);
	const image = await linkColour(comfy, "IMAGE");
	const blue = near(image, 70);
	// The glow is faint: green a few steps above the grey around it.
	const greenGlow = ([r, g, b]: Rgb) => g >= r + 8 && g >= b + 8;
	const badgeGreen = near([72, 255, 72], 70);
	const badgeYellow = near([255, 255, 72], 70);

	// A ring around the fed input's dot: the link's colour just outside the dot.
	const ring = async () => {
		const p = await comfy.slotPoint(target, 0, true);
		return countRing(await around(comfy, p, 10), p, 5.5, 8.5, blue);
	};
	// The glow of a free input's dot (VAE Decode's vae, a VAE input: its own dot is red).
	const glow = async () => {
		const p = await comfy.slotPoint(decode, 1, true);
		return countRing(await around(comfy, p, 10), p, 0, 9, greenGlow);
	};
	// The badge sits at the left of the title bar.
	const badge = async (test: (rgb: Rgb) => boolean) => {
		const r = await titleRect(comfy, ae);
		return count(await pixels(comfy, { x: r.x, y: r.y, w: 40, h: r.h }), test);
	};
	// The phantom link's middle, on the empty canvas between the node and its target.
	const phantom = async () => {
		const a = await comfy.slotPoint(ae, 0, true);
		const b = await comfy.slotPoint(target, 0, true);
		const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
		return countRing(await around(comfy, mid, 6), mid, 0, 6, ([r, , b]) => b > r + 40);
	};

	await comfy.clickEmptyCanvas();
	expect(await ring(), "no ring before a source is wired").toBe(0);
	expect(await badge(badgeGreen), "a dimmed badge while the node feeds nothing").toBe(0);

	await comfy.connect(source, 0, ae, 0);
	await comfy.clickEmptyCanvas();
	await expect.poll(ring, { message: "a ring around the fed input" }).toBeGreaterThan(5);
	expect(await glow(), "a glowing dot on a free input it could feed").toBeGreaterThan(3);
	expect(await badge(badgeGreen), "a green badge while the node feeds").toBeGreaterThan(5);
	expect(await phantom(), "no phantom link while nothing is selected").toBe(0);

	await select(comfy, ae);
	await expect.poll(phantom, { message: "the phantom link while the node is selected" }).toBeGreaterThan(0);
	await setSetting(comfy, "BCNodes.AnythingEverywhere.ShowLinks", 0);
	expect(await phantom(), "no phantom link with Show links all off").toBe(0);
	await setSetting(comfy, "BCNodes.AnythingEverywhere.ShowLinks", 3);
	await comfy.clickEmptyCanvas();

	await setProperty(comfy, ae, "input_regex", "images");
	await expect
		.poll(() => badge(badgeYellow), { message: "a yellow badge when a regex restricts it" })
		.toBeGreaterThan(5);
	await setProperty(comfy, ae, "input_regex", "");

	await setSetting(comfy, "BCNodes.AnythingEverywhere.Highlight", false);
	expect(await ring(), "no ring with Highlight off").toBe(0);
	expect(await badge(badgeGreen), "no badge with Highlight off").toBe(0);
	await setSetting(comfy, "BCNodes.AnythingEverywhere.Highlight", true);
	await expect.poll(ring).toBeGreaterThan(5);
});
