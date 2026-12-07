// DyPE Config: the fields not changed on the node show the automatic values of the model selected in `model`
// (docs/guide/model.md, DyPE Patcher's table: base_resolution 1024 on Z-Image, 1328 on Qwen-Image; method vision_yarn,
// dype_scale 2.0, yarn_alt_scaling off on both; dype_exponent its widget default 1.0); a field the user changes is
// named in the hidden `edited` widget, which the prompt carries, and keeps its value; "Reset to automatic values"
// (node menu) clears `edited` and shows the selected model's values; a saved workflow loads back as saved.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { pageErrors } from "./group_b.ts";

const FIELDS = ["model", "method", "base_resolution", "dype_scale", "dype_exponent", "yarn_alt_scaling", "edited"];

const values = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate(
		([id, fields]) => {
			const node = window.app?.graph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			return Object.fromEntries(fields.map((name) => [name, node.widgets?.find((w) => w.name === name)?.value]));
		},
		[id, FIELDS] as const,
	);

const automatic = {
	"Z-Image": { method: "vision_yarn", base_resolution: 1024, dype_scale: 2, dype_exponent: 1, yarn_alt_scaling: false },
	"Qwen-Image": {
		method: "vision_yarn",
		base_resolution: 1328,
		dype_scale: 2,
		dype_exponent: 1,
		yarn_alt_scaling: false,
	},
};

test("DyPE Config shows the selected model's automatic values in the fields not changed", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const id = await comfy.addNode("BC_DyPEConfig", [300, 150]);

	await test.step("`edited` is hidden", async () => {
		if (comfy.renderer === "vue") {
			await expect(page.locator(`[data-node-id="${id}"] [data-widget-name="edited"]`)).toHaveCount(0);
		} else {
			await expect(comfy.widgetRect(id, "edited")).rejects.toThrow("not on the screen");
		}
	});

	await test.step("picking a model shows its automatic values", async () => {
		await comfy.pickCombo(id, "model", "Qwen-Image");
		expect(await values(comfy, id)).toEqual({ model: "Qwen-Image", ...automatic["Qwen-Image"], edited: "" });
	});

	await test.step("a field the user changes is edited, sent in the prompt and kept on a model change", async () => {
		await comfy.pickCombo(id, "method", "ntk");
		expect((await values(comfy, id)).edited).toBe("method");
		expect((await comfy.apiPrompt())[id]?.inputs).toMatchObject({ edited: "method", method: "ntk" });
		await comfy.pickCombo(id, "model", "Z-Image");
		expect(await values(comfy, id)).toEqual({
			model: "Z-Image",
			...automatic["Z-Image"],
			method: "ntk",
			edited: "method",
		});
	});

	await test.step("a saved workflow loads back as saved", async () => {
		const before = await values(comfy, id);
		await comfy.saveAndLoad();
		expect(await values(comfy, id)).toEqual(before);
	});

	await test.step("Reset to automatic values clears `edited` and shows the model's values", async () => {
		await comfy.pickCombo(id, "model", "Qwen-Image");
		await comfy.click(await comfy.titlePoint(id), "right");
		await comfy.clickMenu("Reset to automatic values");
		await comfy.closeMenus();
		expect(await values(comfy, id)).toEqual({ model: "Qwen-Image", ...automatic["Qwen-Image"], edited: "" });
	});
	expect(errors).toEqual([]);
});
