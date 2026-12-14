// Seed: the seed widget and three buttons. "🎲 Randomize Each Time" sets -1, "🎲 New Fixed Random" writes a random
// seed below 2^53, "♻️ (Use Last Queued Seed)" stays greyed until a run used a seed other than the widget's, then
// reads "♻️ <seed>" and puts it back. A run queued with -1 sends a drawn seed in the prompt and in the workflow that
// goes into the images' metadata, while the widget stays -1; the node a seed feeds runs with that seed.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { canvasText, nodeRect, pageErrors, queueAhead, queueRun, savedNode, watchCanvasText } from "./group_b.ts";

const RANDOM_MAX = 2 ** 53 - 1;
const LAST_LABEL = "♻️ (Use Last Queued Seed)";

const seedValue = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const value = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "seed")?.value;
		if (typeof value !== "number") throw new Error(`node ${id} has no seed`);
		return value;
	}, id);

// A button as the user sees it: its label, and whether it is greyed out (disabled).
async function button(comfy: Comfy, id: NodeId, name: string): Promise<{ label: string; disabled: boolean }> {
	if (comfy.renderer === "vue") {
		const element = comfy.page.locator(`[data-node-id="${id}"] [data-widget-name="${name}"] button`);
		return { label: (await element.innerText()).trim(), disabled: await element.isDisabled() };
	}
	// The node canvas greys out a widget it last drew disabled (computedDisabled): read after the drawing.
	const label = (await canvasText(comfy, await comfy.widgetRect(id, name))).join(" ");
	const disabled = await comfy.page.evaluate(
		([id, name]) => Boolean(window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === name)?.computedDisabled),
		[id, name] as const,
	);
	return { label, disabled };
}

async function press(comfy: Comfy, id: NodeId, name: string) {
	const rect = await comfy.widgetRect(id, name);
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
}

test("Seed", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	await watchCanvasText(page);
	const seed = await comfy.addNode("BC_Seed", [100, 150]);
	const math = await comfy.addNode("BC_MathExpression", [600, 150]);

	await test.step("the seed and three buttons, the last greyed out", async () => {
		const names = await page.evaluate((id) => window.app?.graph.getNodeById(id)?.widgets?.map((w) => w.name), seed);
		expect(names).toEqual(["seed", "randomize_each_time", "new_fixed_random", "use_last_seed"]);
		expect(await button(comfy, seed, "randomize_each_time")).toEqual({
			label: "🎲 Randomize Each Time",
			disabled: false,
		});
		expect(await button(comfy, seed, "new_fixed_random")).toEqual({ label: "🎲 New Fixed Random", disabled: false });
		expect(await button(comfy, seed, "use_last_seed")).toEqual({ label: LAST_LABEL, disabled: true });
	});

	await test.step("New Fixed Random writes a seed below 2^53; Randomize Each Time sets -1", async () => {
		await press(comfy, seed, "new_fixed_random");
		const fixed = await seedValue(comfy, seed);
		expect(Number.isInteger(fixed) && fixed >= 0 && fixed < RANDOM_MAX).toBe(true);
		await press(comfy, seed, "new_fixed_random");
		expect(await seedValue(comfy, seed)).not.toBe(fixed);
		await press(comfy, seed, "randomize_each_time");
		expect(await seedValue(comfy, seed)).toBe(-1);
	});

	let drawn = 0;
	await test.step("a run at -1 sends a drawn seed in the prompt and the workflow; the widget stays -1", async () => {
		await comfy.connect(seed, 0, math, 0);
		const expression = page.locator(`[data-node-id="${math}"] textarea, textarea.comfy-multiline-input`).first();
		await expression.click();
		await page.keyboard.type("a");
		await queueAhead(comfy);
		const run = await queueRun(comfy);
		const sent: unknown = run.prompt[seed];
		const inputs = typeof sent === "object" && sent !== null && "inputs" in sent ? sent.inputs : undefined;
		const value = typeof inputs === "object" && inputs !== null && "seed" in inputs ? inputs.seed : undefined;
		if (typeof value !== "number") throw new Error(`the prompt sends no seed: ${JSON.stringify(sent)}`);
		drawn = value;
		expect(Number.isInteger(drawn) && drawn >= 0 && drawn < RANDOM_MAX).toBe(true);
		expect(savedNode(run.workflow, seed)?.widgets_values).toEqual([drawn]);
		expect(await seedValue(comfy, seed)).toBe(-1);
		await expect.poll(async () => canvasText(comfy, await nodeRect(comfy, math))).toContain(String(drawn));
	});

	await test.step("the last button reads the run's seed and puts it back", async () => {
		await expect.poll(() => button(comfy, seed, "use_last_seed")).toEqual({ label: `♻️ ${drawn}`, disabled: false });
		await press(comfy, seed, "use_last_seed");
		expect(await seedValue(comfy, seed)).toBe(drawn);
		expect(await button(comfy, seed, "use_last_seed")).toEqual({ label: LAST_LABEL, disabled: true });
	});

	await test.step("a run at a fixed seed sends that seed", async () => {
		const run = await queueRun(comfy);
		expect(run.prompt[seed]).toMatchObject({ inputs: { seed: drawn } });
		await expect.poll(() => button(comfy, seed, "use_last_seed")).toEqual({ label: LAST_LABEL, disabled: true });
	});
	expect(errors).toEqual([]);
});
