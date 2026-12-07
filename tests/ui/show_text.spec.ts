// Show Text: the node's output ({"text": [...]}, one string per element of the incoming text, as nodes/show_text.py
// returns it) shows one read-only box per element; the node grows to fit them; the boxes are saved with the workflow
// and come back on load, and none of them reaches the prompt. A new output replaces the boxes.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { executed, pageErrors, savedNode } from "./group_b.ts";

// The boxes the node shows: their text, and whether they take typing.
const boxes = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const vue = document.querySelector(`[data-node-id="${id}"]`);
		const areas = vue
			? [...vue.querySelectorAll("textarea")]
			: (node.widgets ?? []).flatMap((w) => {
					const element: unknown = "element" in w ? w.element : undefined;
					return element instanceof HTMLTextAreaElement ? [element] : [];
				});
		return areas.map((area) => ({ text: area.value, readOnly: area.readOnly }));
	}, id);

const nodeSize = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return [node.size[0], node.size[1]];
	}, id);

test("Show Text", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	const id = await comfy.addNode("BC_ShowText", [300, 150]);
	const before = await nodeSize(comfy, id);
	expect(await boxes(comfy, id)).toEqual([]);

	const texts = ["subject_a stands in the rain", "line one\nline two\nline three\nline four\nline five"];
	await test.step("an output shows one read-only box per text, and the node grows to fit them", async () => {
		await executed(comfy, id, { text: texts });
		await expect.poll(() => boxes(comfy, id)).toEqual(texts.map((text) => ({ text, readOnly: true })));
		const after = await nodeSize(comfy, id);
		expect(after[0]).toBeGreaterThanOrEqual(before[0] ?? 0);
		expect(after[1]).toBeGreaterThan(before[1] ?? 0);
	});

	await test.step("typing into a box changes nothing", async () => {
		const area = page.locator(`[data-node-id="${id}"] textarea, textarea`).first();
		await area.click();
		await page.keyboard.type("typed");
		expect((await boxes(comfy, id)).map((b) => b.text)).toEqual(texts);
	});

	await test.step("the boxes are saved with the workflow, not sent in the prompt, and come back on load", async () => {
		const workflow = await page.evaluate(() => window.app?.graph.serialize());
		expect(savedNode(workflow, id)?.widgets_values).toEqual(texts);
		const prompt = await comfy.apiPrompt();
		expect(Object.keys(prompt[id]?.inputs ?? {})).toEqual([]);
		await comfy.saveAndLoad();
		await expect.poll(() => boxes(comfy, id)).toEqual(texts.map((text) => ({ text, readOnly: true })));
	});

	await test.step("a new output replaces the boxes", async () => {
		await executed(comfy, id, { text: ["subject_b"] });
		await expect.poll(() => boxes(comfy, id)).toEqual([{ text: "subject_b", readOnly: true }]);
	});
	expect(errors).toEqual([]);
});
