// Every node of the pack: created on the canvas and drawn with no error from the pack's web files, and a workflow
// holding all of them saves and loads back with every node's widget values as they were.
import { expect, test } from "./fixtures.ts";

test("every node: created, drawn, saved and loaded back", async ({ comfy, page }) => {
	const result = await page.evaluate(async () => {
		// biome-ignore lint: the frontend's globals carry no types in a page script
		const { app, LiteGraph } = window as any;
		const types = Object.entries(LiteGraph.registered_node_types)
			// biome-ignore lint: as above
			.filter(([type, cls]: [string, any]) => /comfyui-bcnodes/i.test(cls.nodeData?.python_module ?? "") || type === "BC_AutoBypass")
			.map(([type]) => type);
		const failed: string[] = [];
		types.forEach((type, i) => {
			try {
				const node = LiteGraph.createNode(type);
				node.pos = [40 + (i % 10) * 420, 40 + Math.floor(i / 10) * 520];
				app.graph.add(node);
			} catch (error) {
				failed.push(`${type}: ${error}`);
			}
		});
		app.canvas.setDirty(true, true);
		await new Promise((resolve) => setTimeout(resolve, 1500));
		// biome-ignore lint: as above
		const values = (nodes: any[]) => Object.fromEntries(nodes.map((n) => [`${n.id} ${n.type}`, JSON.stringify(n.widgets_values ?? null)]));
		const saved = structuredClone(app.graph.serialize());
		const before = values(saved.nodes);
		app.graph.clear();
		await app.loadGraphData(structuredClone(saved));
		await new Promise((resolve) => setTimeout(resolve, 1000));
		return { count: types.length, failed, nodes: app.graph.nodes.length, before, after: values(app.graph.serialize().nodes) };
	});
	expect(result.count).toBeGreaterThanOrEqual(90);
	expect(result.failed).toEqual([]);
	expect(result.nodes).toBe(result.count);
	expect(result.after).toEqual(result.before);
	expect(comfy.errors).toEqual([]);
});
