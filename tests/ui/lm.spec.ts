// LM nodes, as the catalog (GET /bcnodes/lm/catalog, the pack's built-in models.yaml) describes the models.
// Qwen LM: the precision list shows the selected model's precisions; a model the user picks keeps the precision when
// it has it, else takes its first; `thinking` turns off and is greyed out on a model without thinking.
// LM Loader: the same lists, for the family it names.
// LM Config linked to Qwen LM: the fields not changed show the defaults of Qwen LM's model and mode, following
// changes of both; a field the user changes is named in the hidden `edited` widget, which the prompt carries, and
// keeps its value; "Reset to model defaults" (node menu) clears `edited`; a saved workflow loads back as saved.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { pageErrors, settledRect } from "./group_b.ts";

type Model = { thinking: boolean; precisions: string[]; defaults: Record<string, Record<string, unknown>> };

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

// The models of the catalog's Qwen LM family, by name, in catalog order.
async function qwenModels(comfy: Comfy): Promise<Record<string, Model>> {
	const catalog: unknown = await (await comfy.page.request.get("/bcnodes/lm/catalog")).json();
	const families = isRecord(catalog) ? catalog.families : undefined;
	const family = isRecord(families)
		? Object.values(families).find((f) => isRecord(f) && f.node === "BC_QwenLM")
		: undefined;
	const models = isRecord(family) ? family.models : undefined;
	if (!isRecord(models)) throw new Error("the catalog has no Qwen LM models");
	const out: Record<string, Model> = {};
	for (const [name, m] of Object.entries(models)) {
		if (!isRecord(m) || typeof m.thinking !== "boolean" || !Array.isArray(m.precisions) || !isRecord(m.defaults))
			throw new Error(`catalog model ${name} is malformed`);
		const precisions = m.precisions.filter((p: unknown): p is string => typeof p === "string");
		const defaults: Record<string, Record<string, unknown>> = {};
		for (const [mode, d] of Object.entries(m.defaults)) if (isRecord(d)) defaults[mode] = d;
		out[name] = { thinking: m.thinking, precisions, defaults };
	}
	return out;
}

type Widget = { value: unknown; disabled: boolean; values: unknown };

const widgets = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const out: Record<string, Widget> = {};
		for (const w of node.widgets ?? [])
			out[w.name] = { value: w.value, disabled: Boolean(w.disabled), values: w.options?.values };
		return out;
	}, id);

const value = async (comfy: Comfy, id: NodeId, name: string) => (await widgets(comfy, id))[name]?.value;

// A poll that opens and closes a combo's list on each try waits longer than the default.
const OPENS = { timeout: 20_000 };

// The entries the combo lists when the user opens it.
async function comboList(comfy: Comfy, id: NodeId, name: string): Promise<string[]> {
	const rect = await comfy.widgetRect(id, name);
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
	let entries: string[];
	if (comfy.renderer === "classic") {
		await comfy.page.waitForSelector(".litecontextmenu .litemenu-entry");
		const [menu] = await comfy.menus();
		entries = menu?.filter((e) => !e.title).map((e) => e.text) ?? [];
	} else {
		const options = comfy.page.getByRole("option");
		await options.first().waitFor();
		entries = (await options.allInnerTexts()).map((t) => t.trim());
	}
	await comfy.closeMenus();
	return entries;
}

// A toggle switched as a user does: a click on it.
async function toggle(comfy: Comfy, id: NodeId, name: string) {
	if (comfy.renderer === "vue") {
		await comfy.page.locator(`[data-node-id="${id}"] [data-widget-name="${name}"] [role="switch"]`).click();
	} else {
		const rect = await comfy.widgetRect(id, name);
		await comfy.click({ x: rect.x + rect.w - 30, y: rect.y + rect.h / 2 });
	}
	await comfy.page.waitForTimeout(250);
}

test("Qwen LM: precisions and thinking follow the model", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const models = await qwenModels(comfy);
	const id = await comfy.addNode("BC_QwenLM", [300, 180]);
	const names = Object.keys(models);
	const first = await value(comfy, id, "model");
	if (typeof first !== "string") throw new Error("Qwen LM has no model");
	const many = names.find((n) => (models[n]?.precisions.length ?? 0) > (models[first]?.precisions.length ?? 0));
	const noThinking = names.find((n) => models[n]?.thinking === false);
	if (!many || !noThinking) throw new Error("the catalog has no model with more precisions or without thinking");

	await test.step("the precision list is the model's", async () => {
		await expect.poll(() => comboList(comfy, id, "precision"), OPENS).toEqual(models[first]?.precisions);
	});

	await test.step("a picked model lists its precisions; one the next model lacks becomes its first", async () => {
		await comfy.pickCombo(id, "model", many);
		await expect.poll(() => comboList(comfy, id, "precision"), OPENS).toEqual(models[many]?.precisions);
		const extra = models[many]?.precisions.find((p) => !models[first]?.precisions.includes(p));
		if (!extra) throw new Error(`${many} has no precision ${first} lacks`);
		await comfy.pickCombo(id, "precision", extra);
		await comfy.pickCombo(id, "model", first);
		await expect.poll(() => value(comfy, id, "precision")).toBe(models[first]?.precisions[0]);
	});

	await test.step("thinking turns off and is greyed out on a model without it", async () => {
		await toggle(comfy, id, "thinking");
		expect(await value(comfy, id, "thinking")).toBe(true);
		await comfy.pickCombo(id, "model", noThinking);
		await expect
			.poll(async () => {
				const w = (await widgets(comfy, id)).thinking;
				return [w?.value, w?.disabled];
			})
			.toEqual([false, true]);
		await comfy.pickCombo(id, "model", first);
		await expect.poll(async () => (await widgets(comfy, id)).thinking?.disabled).toBe(false);
	});
	expect(errors).toEqual([]);
});

test("LM Loader lists its family's models and the model's precisions", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const models = await qwenModels(comfy);
	const id = await comfy.addNode("BC_LMLoader", [300, 180]);
	await expect.poll(() => comboList(comfy, id, "model"), OPENS).toEqual(Object.keys(models));
	const first = await value(comfy, id, "model");
	if (typeof first !== "string") throw new Error("LM Loader has no model");
	await expect.poll(() => comboList(comfy, id, "precision"), OPENS).toEqual(models[first]?.precisions);
	const many = Object.keys(models).find(
		(n) => (models[n]?.precisions.length ?? 0) > (models[first]?.precisions.length ?? 0),
	);
	if (!many) throw new Error("the catalog has no model with more precisions");
	await comfy.pickCombo(id, "model", many);
	await expect.poll(() => comboList(comfy, id, "precision"), OPENS).toEqual(models[many]?.precisions);
	expect(errors).toEqual([]);
});

const CONFIG_FIELDS = [
	"do_sample",
	"temperature",
	"top_k",
	"top_p",
	"min_p",
	"repetition_penalty",
	"presence_penalty",
	"mtp",
];

const configValues = async (comfy: Comfy, id: NodeId) => {
	const all = await widgets(comfy, id);
	return Object.fromEntries([...CONFIG_FIELDS, "edited"].map((name) => [name, all[name]?.value]));
};

test("LM Config shows the linked model's defaults in the fields not changed", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const models = await qwenModels(comfy);
	const config = await comfy.addNode("BC_LMConfig", [60, 180]);
	const lm = await comfy.addNode("BC_QwenLM", [600, 180]);
	const thinker = Object.keys(models).find(
		(n) =>
			models[n]?.thinking &&
			JSON.stringify(models[n]?.defaults.thinking_on) !== JSON.stringify(models[n]?.defaults.thinking_off),
	);
	if (!thinker) throw new Error("the catalog has no thinking model with its own thinking defaults");
	const defaults = (mode: string) => models[thinker]?.defaults[mode];

	await test.step("linked, the fields show the model's defaults for its mode", async () => {
		await settledRect(comfy, lm, "model");
		await comfy.pickCombo(lm, "model", thinker);
		const slot = (await comfy.inputs(lm)).findIndex((i) => i.name === "config");
		await comfy.connect(config, 0, lm, slot);
		await expect.poll(() => configValues(comfy, config)).toEqual({ ...defaults("thinking_off"), edited: "" });
		await toggle(comfy, lm, "thinking");
		await expect.poll(() => configValues(comfy, config)).toEqual({ ...defaults("thinking_on"), edited: "" });
	});

	await test.step("a field the user changes is edited, sent in the prompt and kept on a mode change", async () => {
		await comfy.pickCombo(config, "mtp", "2");
		expect((await configValues(comfy, config)).edited).toBe("mtp");
		expect((await comfy.apiPrompt())[config]?.inputs).toMatchObject({ edited: "mtp", mtp: "2" });
		await toggle(comfy, lm, "thinking");
		await expect
			.poll(() => configValues(comfy, config))
			.toEqual({ ...defaults("thinking_off"), mtp: "2", edited: "mtp" });
	});

	await test.step("a saved workflow loads back as saved", async () => {
		const before = await configValues(comfy, config);
		await comfy.saveAndLoad();
		await page.waitForTimeout(500);
		expect(await configValues(comfy, config)).toEqual(before);
	});

	await test.step("Reset to model defaults clears `edited` and shows the defaults", async () => {
		await comfy.click(await comfy.titlePoint(config), "right");
		await comfy.clickMenu("Reset to model defaults");
		await comfy.closeMenus();
		await expect.poll(() => configValues(comfy, config)).toEqual({ ...defaults("thinking_off"), edited: "" });
	});
	expect(errors).toEqual([]);
});
