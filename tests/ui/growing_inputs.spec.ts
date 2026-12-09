// The growing inputs, wired by dragging links: Any Switch keeps one empty slot after the last connected one, drops
// empty slots in the middle, never fewer than any_01 and any_02, numbers them any_01, any_02, ... and its sockets
// take the type of what is connected, to its inputs or to its output; the slots save and load back;
// Join Image Lists keeps one empty IMAGE slot after the last linked one (In3 once In1 and In2 are linked), its names
// contiguous when a slot in the middle is disconnected, never fewer than In1 and In2; the slots save and load back.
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

test("Any Switch's sockets take the type of what its output feeds, and its slots save and load back", async ({
	comfy,
}) => {
	const a = await comfy.addNode("EmptyImage", [60, 120]);
	const sw = await comfy.addNode("BC_AnySwitch", [500, 200]);
	const preview = await comfy.addNode("PreviewImage", [900, 200]);
	await comfy.connect(sw, 0, preview, 0);
	await expect.poll(async () => (await comfy.inputs(sw)).map((i) => i.type)).toEqual(["IMAGE", "IMAGE"]);
	const output = () =>
		comfy.page.evaluate((id) => {
			const node = window.app?.graph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			return node.outputs.map((o) => String(o.type));
		}, sw);
	expect(await output()).toEqual(["IMAGE"]);

	await comfy.connect(a, 0, sw, 0);
	const before = await comfy.inputs(sw);
	await comfy.saveAndLoad();
	expect(await comfy.inputs(sw)).toEqual(before);
	expect((await comfy.apiPrompt())[preview]?.inputs.images).toEqual([String(sw), 0]);
});

test("Join Image Lists' slots save and load back", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [60, 120]);
	const b = await comfy.addNode("EmptyImage", [60, 420]);
	const join = await comfy.addNode("BC_JoinImageLists", [600, 200]);
	await comfy.connect(a, 0, join, 0);
	await comfy.connect(b, 0, join, 1);
	await comfy.saveAndLoad();
	expect((await comfy.inputs(join)).map((i) => [i.name, i.type, i.linked])).toEqual([
		["In1", "IMAGE", true],
		["In2", "IMAGE", true],
		["In3", "IMAGE", false],
	]);
	const prompt = await comfy.apiPrompt();
	expect([prompt[join]?.inputs.In1, prompt[join]?.inputs.In2]).toEqual([
		[String(a), 0],
		[String(b), 0],
	]);
});
