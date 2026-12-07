// Anything Everywhere: whatever is wired into it is handed to every unconnected input of the same type when the
// prompt is built (queueing and Export (API) see the link); each connected slot takes its link's type and a fresh
// empty slot is kept at the bottom; an input wired by hand keeps its own link; a source unwired is handed on no more.
import { expect, test } from "./fixtures.ts";

test("Anything Everywhere hands its source to every free input of the type", async ({ comfy }) => {
	const source = await comfy.addNode("EmptyImage", [60, 120]);
	const other = await comfy.addNode("EmptyImage", [60, 460]);
	const ae = await comfy.addNode("BC_AnythingEverywhere", [460, 160]);
	const free = await comfy.addNode("PreviewImage", [900, 120]);
	const wired = await comfy.addNode("PreviewImage", [900, 460]);
	await comfy.connect(other, 0, wired, 0);

	await comfy.connect(source, 0, ae, 0);
	const inputs = await comfy.inputs(ae);
	expect(inputs.map((i) => [i.type, i.linked])).toEqual([
		["IMAGE", true],
		["*", false],
	]);

	const prompt = await comfy.apiPrompt();
	expect(prompt[free]?.inputs.images).toEqual([String(source), 0]);
	expect(prompt[wired]?.inputs.images).toEqual([String(other), 0]);
	// The node stays in the prompt with its source; it has no outputs, so the executor never runs it (nodes/everywhere.py).
	expect(prompt[ae]?.class_type).toBe("BC_AnythingEverywhere");

	await comfy.disconnect(ae, 0);
	const after = await comfy.apiPrompt();
	expect(after[free]?.inputs.images).toBeUndefined();
});
