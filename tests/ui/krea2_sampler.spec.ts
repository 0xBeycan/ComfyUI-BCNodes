// Krea 2 Sampler: a user change of `preset` fills steps and cfg with that preset's values (turbo 8 / 1.0, raw
// 52 / 4.5); a loaded workflow keeps its saved steps and cfg; a user change after the load still fills.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";

const values = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const get = (name: string) => node.widgets?.find((w) => w.name === name)?.value;
		return { preset: get("preset"), steps: get("steps"), cfg: get("cfg") };
	}, id);

test("Krea 2 Sampler presets", async ({ comfy }) => {
	const id = await comfy.addNode("BC_Krea2Sampler", [300, 150]);

	await test.step("picking raw fills 52 steps, cfg 4.5; picking turbo fills 8, 1.0", async () => {
		await comfy.pickCombo(id, "preset", "raw");
		expect(await values(comfy, id)).toEqual({ preset: "raw", steps: 52, cfg: 4.5 });
		await comfy.pickCombo(id, "preset", "turbo");
		expect(await values(comfy, id)).toEqual({ preset: "turbo", steps: 8, cfg: 1 });
	});

	await test.step("a loaded workflow keeps its steps and cfg; a later pick still fills", async () => {
		await comfy.pickCombo(id, "preset", "raw");
		await comfy.page.evaluate((id) => {
			const widgets = window.app?.graph.getNodeById(id)?.widgets;
			const steps = widgets?.find((w) => w.name === "steps");
			const cfg = widgets?.find((w) => w.name === "cfg");
			if (!steps || !cfg) throw new Error(`node ${id} has no steps or cfg`);
			steps.value = 30;
			cfg.value = 3;
		}, id);
		await comfy.saveAndLoad();
		expect(await values(comfy, id)).toEqual({ preset: "raw", steps: 30, cfg: 3 });
		await comfy.pickCombo(id, "preset", "turbo");
		expect(await values(comfy, id)).toEqual({ preset: "turbo", steps: 8, cfg: 1 });
	});
});
