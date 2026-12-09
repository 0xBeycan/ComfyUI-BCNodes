// Every node of the pack: created on the canvas and drawn with no error from the pack's web files, and a workflow
// holding all of them saves and loads back with every node's widget values as they were.
import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures.ts";
import { packName } from "./pack_name.ts";

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

// The pack's node types as ComfyUI's /object_info lists them (their python_module names the pack), and Auto Bypass,
// the one node of the pack the frontend registers itself, with no Python class behind it.
async function packTypes(page: Page): Promise<string[]> {
	const info: unknown = await (await page.request.get("/api/object_info")).json();
	if (!isRecord(info)) throw new Error("/object_info is not an object");
	const pack = new RegExp(packName, "i");
	const types = Object.entries(info)
		.filter(([, def]) => isRecord(def) && typeof def.python_module === "string" && pack.test(def.python_module))
		.map(([type]) => type);
	return [...types, "BC_AutoBypass"];
}

// Each node's widget values, by id and type, as the saved workflow holds them.
const savedValues = () => {
	const { app } = window;
	if (!app) throw new Error("the frontend is not loaded");
	const nodes = app.graph.serialize().nodes;
	return {
		count: app.graph.nodes.length,
		values: Object.fromEntries(nodes.map((n) => [`${n.id} ${n.type}`, JSON.stringify(n.widgets_values ?? null)])),
	};
};

test("every node: created, drawn, saved and loaded back", async ({ comfy, page }) => {
	const created = await page.evaluate(
		async (types) => {
			const { app, LiteGraph } = window;
			if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
			const failed: string[] = [];
			types.forEach((type, i) => {
				try {
					const node = LiteGraph.createNode(type);
					if (!node) throw new Error("not created");
					node.pos = [40 + (i % 10) * 420, 40 + Math.floor(i / 10) * 520];
					app.graph.add(node);
				} catch (error) {
					failed.push(`${type}: ${String(error)}`);
				}
			});
			app.canvas.setDirty(true, true);
			await new Promise((resolve) => setTimeout(resolve, 1500));
			return { types: types.length, failed };
		},
		await packTypes(page),
	);
	const before = await page.evaluate(savedValues);
	await comfy.saveAndLoad();
	const after = await page.evaluate(savedValues);

	expect(created.types).toBeGreaterThanOrEqual(90);
	expect(created.failed).toEqual([]);
	expect(before.count).toBe(created.types);
	expect(after.count).toBe(created.types);
	expect(after.values).toEqual(before.values);
	expect(comfy.errors).toEqual([]);
});
