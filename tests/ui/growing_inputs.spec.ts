// The growing inputs, wired by dragging links: Any Switch keeps one empty slot after the last connected one, drops
// empty slots in the middle, never fewer than any_01 and any_02, numbers them any_01, any_02, ... and its sockets
// take the type of what is connected;
// Join Image Lists keeps one empty IMAGE slot after the last linked one (In3 once In1 and In2 are linked), its names
// contiguous when a slot in the middle is disconnected, never fewer than In1 and In2.
import { expect, test } from "./fixtures.ts";

test("Any Switch grows, shrinks and follows the connected type", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [60, 120]);
	const b = await comfy.addNode("EmptyImage", [60, 420]);
	const sw = await comfy.addNode("BC_AnySwitch", [600, 200]);
	expect((await comfy.inputs(sw)).map((i) => [i.name, i.linked])).toEqual([
		["any_01", false],
		["any_02", false],
	]);

	await comfy.connect(a, 0, sw, 0);
	expect(await comfy.inputs(sw)).toEqual([
		{ name: "any_01", type: "IMAGE", linked: true },
		{ name: "any_02", type: "IMAGE", linked: false },
	]);
	await comfy.connect(b, 0, sw, 1);
	expect((await comfy.inputs(sw)).map((i) => [i.name, i.linked])).toEqual([
		["any_01", true],
		["any_02", true],
		["any_03", false],
	]);

	await comfy.disconnect(sw, 0);
	expect((await comfy.inputs(sw)).map((i) => [i.name, i.linked])).toEqual([
		["any_01", true],
		["any_02", false],
	]);
	const prompt = await comfy.apiPrompt();
	expect(prompt[sw]?.inputs.any_01).toEqual([String(b), 0]);

	await comfy.disconnect(sw, 0);
	expect(await comfy.inputs(sw)).toEqual([
		{ name: "any_01", type: "*", linked: false },
		{ name: "any_02", type: "*", linked: false },
	]);
});

test("Join Image Lists keeps one empty IMAGE slot after the last linked one", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [60, 120]);
	const b = await comfy.addNode("EmptyImage", [60, 420]);
	const join = await comfy.addNode("BC_JoinImageLists", [600, 200]);
	expect((await comfy.inputs(join)).map((i) => i.name)).toEqual(["In1", "In2"]);

	await comfy.connect(a, 0, join, 0);
	expect((await comfy.inputs(join)).map((i) => i.name)).toEqual(["In1", "In2"]);
	await comfy.connect(b, 0, join, 1);
	expect((await comfy.inputs(join)).map((i) => [i.name, i.linked])).toEqual([
		["In1", true],
		["In2", true],
		["In3", false],
	]);

	await comfy.disconnect(join, 0);
	expect((await comfy.inputs(join)).map((i) => [i.name, i.linked])).toEqual([
		["In1", true],
		["In2", false],
	]);
	const prompt = await comfy.apiPrompt();
	expect(prompt[join]?.inputs.In1).toEqual([String(b), 0]);
});
