// Math Expression: the a / b / c sockets take INT, FLOAT, IMAGE and LATENT links and refuse others; a run shows its
// result on the node (the node canvas draws it in the node's corner, Vue nodes in a result row that reads "no result
// yet" before the first run); the result is neither saved with the workflow nor sent in the prompt.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { canvasText, nodeRect, pageErrors, queueAhead, queueRun, savedNode, watchCanvasText } from "./group_b.ts";

// The a / b / c sockets (the node's inputs also hold the expression widget's socket).
const linked = (comfy: Comfy, id: NodeId) =>
	comfy
		.inputs(id)
		.then((inputs) => inputs.filter((i) => ["a", "b", "c"].includes(i.name)).map((i) => [i.name, i.linked]));

async function setWidget(comfy: Comfy, id: NodeId, name: string, value: number) {
	await comfy.page.evaluate(
		([id, name, value]) => {
			const w = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!w) throw new Error(`node ${id} has no ${name}`);
			w.value = value;
		},
		[id, name, value] as const,
	);
}

test("Math Expression", async ({ comfy, page, renderer }) => {
	const errors = pageErrors(page);
	await watchCanvasText(page);
	const math = await comfy.addNode("BC_MathExpression", [700, 150]);
	const int = await comfy.addNode("PrimitiveInt", [100, 150]);
	const image = await comfy.addNode("EmptyImage", [100, 330]);
	const mask = await comfy.addNode("SolidMask", [100, 650]);

	await test.step("a, b and c take INT and IMAGE links and refuse a MASK", async () => {
		// by name: frontend 1.61 puts a widget's socket where its input is defined (expression first), 1.59 after the rest
		const names = (await comfy.inputs(math)).map((i) => i.name);
		expect(names.filter((n) => ["a", "b", "c"].includes(n))).toEqual(["a", "b", "c"]);
		const slot = (name: string) => {
			const index = names.indexOf(name);
			if (index < 0) throw new Error(`Math Expression has no input ${name}`);
			return index;
		};
		const [a, b, c] = [slot("a"), slot("b"), slot("c")];
		await comfy.connect(mask, 0, math, c);
		await comfy.closeMenus();
		expect(await linked(comfy, math)).toEqual([
			["a", false],
			["b", false],
			["c", false],
		]);
		await comfy.connect(int, 0, math, a);
		await comfy.connect(image, 0, math, b);
		expect(await linked(comfy, math)).toEqual([
			["a", true],
			["b", true],
			["c", false],
		]);
	});

	const rect = await nodeRect(comfy, math);
	await test.step("before a run the node shows no result", async () => {
		const shown = await canvasText(comfy, rect);
		expect(shown.filter((t) => /^-?\d/.test(t))).toEqual([]);
		if (renderer === "vue") expect(shown).toContain("no result yet");
	});

	await test.step("a run shows its result on the node", async () => {
		await setWidget(comfy, int, "value", 20);
		await setWidget(comfy, image, "width", 64);
		const expression = page.locator(`[data-node-id="${math}"] textarea, textarea.comfy-multiline-input`).first();
		await expression.click();
		await page.keyboard.type("a * 2 + b.width");
		await queueAhead(comfy);
		const run = await queueRun(comfy);
		expect(run.prompt[math]).toMatchObject({ inputs: { expression: "a * 2 + b.width" } });
		await expect.poll(async () => canvasText(comfy, await nodeRect(comfy, math))).toContain("104");
	});

	await test.step("the result is neither saved nor sent", async () => {
		const prompt = await comfy.apiPrompt();
		expect(Object.keys(prompt[math]?.inputs ?? {}).sort()).toEqual(["a", "b", "expression"]);
		const workflow = await page.evaluate(() => window.app?.graph.serialize());
		expect(savedNode(workflow, math)?.widgets_values).toEqual(["a * 2 + b.width"]);
	});
	expect(errors).toEqual([]);
});
