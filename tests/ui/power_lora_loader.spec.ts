// Power Lora Loader, by clicks as a user makes them: "+ Add LoRA" adds a row; the dot toggles it; the arrows step the
// strength by 0.05; the number takes a typed strength; the name opens the list of LoRA files ComfyUI finds, read again
// on a refresh (R), with a filter box once it is long; a row's menu (a right click on it on the node canvas) and the
// node menu's "LoRA N" entries toggle, move and remove rows. The queued prompt carries the rows as lora_N in row
// order, and the workflow saves, loads back and undoes them. Power Lora Loader (Unmerged) has the same rows.
import { rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { modelFolders, pageErrors } from "./group_b.ts";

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
}

// A click on "+ Add LoRA" once the button has settled where the last row pushed it, and the row it adds.
async function clickAddLora(comfy: Comfy, id: NodeId) {
	const before = (await rows(comfy, id)).length;
	const rect = await comfy.widgetRect(id, "add_lora");
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
	await expect.poll(async () => (await rows(comfy, id)).length).toBe(before + 1);
}

// The entries of the LoRA list the name opens, the filter box (when there is one) left out.
async function loraList(comfy: Comfy, id: NodeId, row: string): Promise<string[]> {
	await clickZone(comfy, id, row, "name");
	await comfy.waitForMenuEntry("subject_a.safetensors");
	const [menu] = await comfy.menus();
	return menu?.filter((e) => !e.title).map((e) => e.text) ?? [];
}

test("Power Lora Loader", async ({ comfy, renderer, page }) => {
	const errors = pageErrors(page);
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
		expect(await loraList(comfy, id, "lora_2")).toEqual(["None", "subject_a.safetensors", "subject_b.safetensors"]);
		await comfy.clickMenu("subject_b.safetensors");
		expect((await rows(comfy, id))[1]?.lora).toBe("subject_b.safetensors");
	});

	await test.step("the queued prompt carries the rows as lora_N", async () => {
		const prompt = await comfy.apiPrompt();
		expect(prompt[id]?.inputs.lora_1).toEqual({ on: false, lora: "None", strength: 0.5 });
		expect(prompt[id]?.inputs.lora_2).toEqual({ on: true, lora: "subject_b.safetensors", strength: 1 });
	});

	if (renderer === "classic") {
		await test.step("a right click on a row opens its menu, alone and with no error; Move Up and Toggle act on it", async () => {
			await clickZone(comfy, id, "lora_2", "name", "right");
			await comfy.waitForMenuEntry("Move Up");
			expect((await comfy.menus()).map((menu) => menu.map((e) => [e.text, e.disabled]))).toEqual([
				[
					["subject_b.safetensors", false],
					["⚫ Toggle Off", false],
					["⬆️ Move Up", false],
					["⬇️ Move Down", true],
					["🗑️ Remove", false],
				],
			]);
			expect(errors).toEqual([]);
			await comfy.clickMenu("Move Up");
			expect((await rows(comfy, id)).map((r) => r.name)).toEqual(["lora_2", "lora_1"]);

			await clickZone(comfy, id, "lora_1", "name", "right");
			await comfy.clickMenu("Toggle On");
			expect((await rows(comfy, id)).map((r) => [r.name, r.on])).toEqual([
				["lora_2", true],
				["lora_1", true],
			]);
			expect(errors).toEqual([]);
		});

		await test.step("a right click on a real slot keeps the canvas's own slot menu", async () => {
			await comfy.click(await comfy.slotPoint(id, 0, true), "right");
			await comfy.waitForMenuEntry("Rename Slot");
			// the canvas's own entries (frontend 1.62 adds some), none of a row's
			const [menu = [], ...others] = (await comfy.menus()).map((entries) => entries.map((e) => e.text));
			expect(others).toEqual([]);
			expect(menu).toEqual(expect.arrayContaining(["MODEL", "Rename Slot"]));
			expect(menu.filter((text) => /Toggle|Move|Remove/.test(text ?? ""))).toEqual([]);
			await comfy.closeMenus();
			expect(errors).toEqual([]);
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
		await expect.poll(() => rows(comfy, id)).toEqual(before);
	});
	expect(errors).toEqual([]);
});

test("a LoRA file added after the page loaded is listed after a refresh (R), with a filter box", async ({
	comfy,
	page,
}) => {
	const errors = pageErrors(page);
	const id = await comfy.addNode("BC_PowerLoraLoader", [300, 200]);
	await clickAddLora(comfy, id);
	expect(await loraList(comfy, id, "lora_1")).toEqual(["None", "subject_a.safetensors", "subject_b.safetensors"]);
	await comfy.closeMenus();

	const [folder] = await modelFolders(page, "loras");
	if (!folder) throw new Error("ComfyUI has no loras folder");
	const added = ["subject_c.safetensors", "subject_d.safetensors", "subject_e.safetensors"];
	try {
		for (const name of added) writeFileSync(join(folder, name), "");
		await comfy.clickEmptyCanvas();
		const refreshed = page.waitForResponse((r) => new URL(r.url()).pathname === "/api/object_info");
		await page.keyboard.press("r");
		await refreshed;

		await expect
			.poll(() => loraList(comfy, id, "lora_1"))
			.toEqual(["None", "subject_a.safetensors", "subject_b.safetensors", ...added]);
		const filter = page.locator(".litecontextmenu .comfy-context-menu-filter");
		await expect(filter).toBeFocused();
		await page.keyboard.type("_d");
		await expect(page.locator(".litecontextmenu .litemenu-entry:visible")).toHaveText(["subject_d.safetensors"]);
		await page.keyboard.press("Enter");
		await expect.poll(async () => (await rows(comfy, id))[0]?.lora).toBe("subject_d.safetensors");
	} finally {
		for (const name of added) rmSync(join(folder, name), { force: true });
	}
	expect(errors).toEqual([]);
});

test("Power Lora Loader (Unmerged) has the same rows", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const id = await comfy.addNode("BC_UnmergedPowerLoraLoader", [300, 200]);
	await clickAddLora(comfy, id);
	await clickAddLora(comfy, id);
	expect(await loraList(comfy, id, "lora_1")).toEqual(["None", "subject_a.safetensors", "subject_b.safetensors"]);
	await comfy.clickMenu("subject_a.safetensors");
	await clickZone(comfy, id, "lora_2", "toggle");
	await clickZone(comfy, id, "lora_2", "dec");
	const prompt = await comfy.apiPrompt();
	expect(prompt[id]?.inputs.lora_1).toEqual({ on: true, lora: "subject_a.safetensors", strength: 1 });
	expect(prompt[id]?.inputs.lora_2).toEqual({ on: false, lora: "None", strength: 0.95 });
	expect(errors).toEqual([]);
});
