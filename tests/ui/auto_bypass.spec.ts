// Auto Bypass: the nodes wired into its target slots are bypassed while the source wired into `watch` is empty (a
// Load Image with no image) and active otherwise; `mode` force_enable and force_bypass override the watch; a new
// target slot appears once the last is wired. It never reaches the prompt.
import { type Comfy, expect, test } from "./fixtures.ts";

const mode = (comfy: Comfy, id: number) =>
	// biome-ignore lint: the frontend's globals carry no types in a page script
	comfy.page.evaluate((id) => (window as any).app.graph.getNodeById(id).mode as number, id);

test("Auto Bypass bypasses its targets while the watched source is empty", async ({ comfy }) => {
	const watched = await comfy.addNode("LoadImage", [60, 120]);
	const target = await comfy.addNode("EmptyImage", [60, 560]);
	const bypass = await comfy.addNode("BC_AutoBypass", [560, 200]);
	const names = (await comfy.inputs(bypass)).map((i) => i.name);
	const watch = names.indexOf("watch");
	const firstTarget = names.indexOf("target_1");
	expect(watch).toBeGreaterThanOrEqual(0);
	expect(firstTarget).toBeGreaterThanOrEqual(0);

	await comfy.connect(watched, 0, bypass, watch);
	await comfy.connect(target, 0, bypass, firstTarget);
	expect((await comfy.inputs(bypass)).map((i) => i.name)).toContain("target_2");

	await expect.poll(() => mode(comfy, target), { message: "a target of an empty watch is bypassed" }).toBe(4);

	await comfy.pickCombo(bypass, "mode", "force_enable");
	await expect.poll(() => mode(comfy, target)).toBe(0);
	await comfy.pickCombo(bypass, "mode", "force_bypass");
	await expect.poll(() => mode(comfy, target)).toBe(4);
	await comfy.pickCombo(bypass, "mode", "auto");
	await expect.poll(() => mode(comfy, target)).toBe(4);

	const prompt = await comfy.apiPrompt();
	expect(prompt[bypass]).toBeUndefined();
});
