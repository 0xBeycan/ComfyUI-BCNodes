// Power Lora Loader, by clicks as a user makes them: "+ Add LoRA" adds a row; the dot toggles it; the arrows step the
// strength by 0.05; the number takes a typed strength; the name opens the list of LoRA files ComfyUI finds; a row's
// menu (a right click on it on the node canvas) and the node menu's "LoRA N" entries toggle, move and remove rows.
// The queued prompt carries the rows as lora_N in row order, and the workflow saves, loads back and undoes them.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";

type Row = { name: string; on: boolean; lora: string; strength: number };

// The node's rows: its BC_LORA_ROW widgets, whose value is the row.
const rows = (comfy: Comfy, id: NodeId): Promise<Row[]> =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return (node.widgets ?? [])
			.filter((w) => w.type === "BC_LORA_ROW")
			.map((w) => {
				const value: unknown = w.value;
				if (
					typeof value !== "object" ||
					value === null ||
					!("on" in value) ||
					!("lora" in value) ||
					!("strength" in value)
				) {
					throw new Error(`row ${w.name} holds no row`);
				}
				const { on, lora, strength } = value;
				if (typeof on !== "boolean" || typeof lora !== "string" || typeof strength !== "number")
					throw new Error(`row ${w.name} holds no row`);
				return { name: w.name, on, lora, strength };
			});
	}, id);

const values = async (comfy: Comfy, id: NodeId) =>
	(await rows(comfy, id)).map(({ on, lora, strength }) => ({ on, lora, strength }));

// The centre of a row's zone (toggle, dec, value, inc, name) where the node drew it: the row widget's `zones` hold
// each zone's [from, to] across the row.
async function clickZone(comfy: Comfy, id: NodeId, row: string, zone: string, button: "left" | "right" = "left") {
	const rect = await comfy.widgetRect(id, row);
	const [from, to] = await comfy.page.evaluate(
		([id, row, zone]) => {
			const widget = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === row);
			const zones: unknown = widget && "zones" in widget ? widget.zones : undefined;
			const span: unknown =
				typeof zones === "object" && zones !== null ? Object.getOwnPropertyDescriptor(zones, zone)?.value : undefined;
			if (!Array.isArray(span)) throw new Error(`row ${row} has no zone ${zone}`);
			const start: unknown = span[0];
			const end: unknown = span[1];
			if (typeof start !== "number" || typeof end !== "number") throw new Error(`row ${row} has no zone ${zone}`);
			return [start, end] as const;
		},
		[id, row, zone] as const,
	);
	await comfy.click({ x: rect.x + (from + to) / 2, y: rect.y + rect.h / 2 }, button);
	await comfy.page.waitForTimeout(100);
}

async function clickAddLora(comfy: Comfy, id: NodeId) {
	const rect = await comfy.widgetRect(id, "add_lora");
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
	await comfy.page.waitForTimeout(200);
}

test("Power Lora Loader", async ({ comfy, renderer }) => {
	const id = await comfy.addNode("BC_PowerLoraLoader", [300, 200]);

	await test.step("+ Add LoRA adds a row: on, no LoRA, strength 1", async () => {
		await clickAddLora(comfy, id);
		await clickAddLora(comfy, id);
		expect(await rows(comfy, id)).toEqual([
			{ name: "lora_1", on: true, lora: "None", strength: 1 },
			{ name: "lora_2", on: true, lora: "None", strength: 1 },
		]);
	});

	await test.step("the dot toggles the row", async () => {
		await clickZone(comfy, id, "lora_1", "toggle");
		expect((await rows(comfy, id))[0]?.on).toBe(false);
	});

	await test.step("the arrows step the strength by 0.05", async () => {
		await clickZone(comfy, id, "lora_1", "inc");
		await clickZone(comfy, id, "lora_1", "inc");
		expect((await rows(comfy, id))[0]?.strength).toBe(1.1);
		await clickZone(comfy, id, "lora_1", "dec");
		expect((await rows(comfy, id))[0]?.strength).toBe(1.05);
	});

	await test.step("the number takes a typed strength", async () => {
		await clickZone(comfy, id, "lora_1", "value");
		const input = comfy.page.locator(".graphdialog input");
		await input.waitFor();
		await input.selectText();
		await comfy.page.keyboard.type("0.5");
		await comfy.page.keyboard.press("Enter");
		await expect.poll(async () => (await rows(comfy, id))[0]?.strength).toBe(0.5);
	});

	await test.step("the name lists ComfyUI's LoRA files and takes the one picked", async () => {
		await clickZone(comfy, id, "lora_2", "name");
		await comfy.waitForMenuEntry("subject_b.safetensors");
		const [menu] = await comfy.menus();
		expect(menu?.filter((e) => !e.title).map((e) => e.text)).toEqual([
			"None",
			"subject_a.safetensors",
			"subject_b.safetensors",
		]);
		await comfy.clickMenu("subject_b.safetensors");
		expect((await rows(comfy, id))[1]?.lora).toBe("subject_b.safetensors");
	});

	await test.step("the queued prompt carries the rows as lora_N", async () => {
		const prompt = await comfy.apiPrompt();
		expect(prompt[id]?.inputs.lora_1).toEqual({ on: false, lora: "None", strength: 0.5 });
		expect(prompt[id]?.inputs.lora_2).toEqual({ on: true, lora: "subject_b.safetensors", strength: 1 });
	});

	if (renderer === "classic") {
		await test.step("a right click on a row opens its menu; Move Up moves it", async () => {
			await clickZone(comfy, id, "lora_2", "name", "right");
			await comfy.waitForMenuEntry("Move Up");
			const menus = await comfy.menus();
			expect(menus.at(-1)?.map((e) => e.text)).toEqual([
				"subject_b.safetensors",
				"⚫ Toggle Off",
				"⬆️ Move Up",
				"⬇️ Move Down",
				"🗑️ Remove",
			]);
			await comfy.clickMenu("Move Up");
			expect((await rows(comfy, id)).map((r) => r.name)).toEqual(["lora_2", "lora_1"]);
		});
	}

	await test.step("the node menu's LoRA entries move and remove rows", async () => {
		const before = (await rows(comfy, id)).map((r) => r.name);
		const title = await comfy.titlePoint(id);
		await comfy.click(title, "right");
		await comfy.clickMenu("LoRA 1:");
		await comfy.clickMenu("Move Down");
		expect((await rows(comfy, id)).map((r) => r.name)).toEqual([before[1], before[0]]);
		await comfy.closeMenus();
		await comfy.click(title, "right");
		await comfy.clickMenu("LoRA 2:");
		await comfy.clickMenu("Remove");
		expect((await rows(comfy, id)).map((r) => r.name)).toEqual([before[1]]);
		await comfy.closeMenus();
	});

	// A workflow saves the rows' values in order, not their widget names (lora_N are numbered again on load).
	await test.step("the rows save and load back, and reach the prompt in order", async () => {
		const before = await values(comfy, id);
		await comfy.saveAndLoad();
		expect(await values(comfy, id)).toEqual(before);
		const prompt = await comfy.apiPrompt();
		const sent = Object.entries(prompt[id]?.inputs ?? {})
			.filter(([key]) => /^lora_\d+$/.test(key))
			.map(([, value]) => value);
		expect(sent).toEqual(before);
	});

	await test.step("a toggle is one undo step", async () => {
		await comfy.clickEmptyCanvas();
		const before = await rows(comfy, id);
		const first = before[0];
		if (!first) throw new Error("no row to toggle");
		await clickZone(comfy, id, first.name, "toggle");
		expect((await rows(comfy, id))[0]?.on).toBe(!first.on);
		await comfy.clickEmptyCanvas();
		await comfy.undo();
		expect(await rows(comfy, id)).toEqual(before);
	});
});
