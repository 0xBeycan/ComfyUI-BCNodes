// Select Switch: named options, one wildcard input each, and `selected`, a combo of the option names, which picks the
// input that comes out. "+ Add option" asks for a name; each option is a row under the combo: a click on its name
// renames it (its link stays), a click on its ✕ removes it. Empty, duplicate and reserved names (`selected`, `self`)
// are refused with a warning. The option list is saved with the workflow, and the socket type follows what is
// connected, as in Any Switch.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";

const ROW = 20; // LiteGraph.NODE_WIDGET_HEIGHT: a row's height
const GAP = 4; // the gap between rows

type State = { inputs: { name: string; type: string; linked: boolean }[]; selected: unknown; values: unknown };

// The node's option inputs (its inputs that are not widget sockets), the `selected` combo's value and its list.
const state = (comfy: Comfy, id: NodeId): Promise<State> =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const combo = node.widgets?.find((w) => w.name === "selected");
		return {
			inputs: node.inputs
				.map((input, i) => ({ input, i }))
				.filter(({ input }) => !input.widget)
				.map(({ input, i }) => ({ name: input.name, type: String(input.type), linked: node.isInputConnected(i) })),
			selected: combo?.value,
			values: combo?.options.values,
		};
	}, id);

// The index of the input named `name` among all of the node's inputs (the `selected` socket included).
const slot = async (comfy: Comfy, id: NodeId, name: string) => {
	const i = (await comfy.inputs(id)).findIndex((input) => input.name === name);
	if (i < 0) throw new Error(`no input ${name}`);
	return i;
};

const names = async (comfy: Comfy, id: NodeId) => (await state(comfy, id)).inputs.map((i) => i.name);

// Answers the open name prompt: the canvas's own prompt or the frontend's prompt dialog, whichever opened.
const PROMPT = ".graphdialog input, [role=dialog] .prompt-dialog-content input";

async function answer(comfy: Comfy, value: string) {
	const input = comfy.page.locator(PROMPT);
	await expect(input).toHaveCount(1);
	await input.selectText();
	await comfy.page.keyboard.type(value);
	await comfy.page.keyboard.press("Enter");
	// Closed, its overlay gone, before the next click.
	await expect(input).toHaveCount(0);
	await comfy.page.waitForTimeout(300);
}

async function addOption(comfy: Comfy, id: NodeId, name: string) {
	const rect = await comfy.widgetRect(id, "add_option");
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
	await answer(comfy, name);
}

// The row of option k: a click on its name, or on its ✕ at the right end.
async function clickRow(comfy: Comfy, id: NodeId, k: number, part: "name" | "remove") {
	const rect = await comfy.widgetRect(id, "option_rows");
	const top = comfy.renderer === "vue" ? rect.y + 1 : rect.y;
	const y = top + k * (ROW + GAP) + ROW / 2;
	const x = part === "name" ? rect.x + 60 : rect.x + rect.w - 15 - 14;
	await comfy.click({ x, y });
}

// The warning toast the frontend shows.
const warning = (comfy: Comfy, text: string) => comfy.page.getByText(text, { exact: false }).first().waitFor();

test("Select Switch", async ({ comfy }) => {
	const id = await comfy.addNode("BC_SelectSwitch", [400, 200]);
	expect(await state(comfy, id)).toEqual({ inputs: [], selected: "", values: [] });

	await test.step("+ Add option asks for a name and adds the option", async () => {
		await addOption(comfy, id, "option_a");
		await addOption(comfy, id, "option_b");
		expect(await state(comfy, id)).toEqual({
			inputs: [
				{ name: "option_a", type: "*", linked: false },
				{ name: "option_b", type: "*", linked: false },
			],
			selected: "option_a",
			values: ["option_a", "option_b"],
		});
	});

	await test.step("empty, duplicate and reserved names are refused", async () => {
		await addOption(comfy, id, "selected");
		await warning(comfy, '"selected" is reserved');
		await addOption(comfy, id, "self");
		await warning(comfy, '"self" is reserved');
		await addOption(comfy, id, "option_b");
		await warning(comfy, 'An option named "option_b" already exists');
		await addOption(comfy, id, "   ");
		await warning(comfy, "An option name cannot be empty");
		expect(await names(comfy, id)).toEqual(["option_a", "option_b"]);
	});

	const a = await comfy.addNode("EmptyImage", [40, 100]);
	const b = await comfy.addNode("EmptyImage", [40, 460]);
	await test.step("the sockets take the type of what is connected", async () => {
		await comfy.connect(a, 0, id, await slot(comfy, id, "option_a"));
		await comfy.connect(b, 0, id, await slot(comfy, id, "option_b"));
		expect((await state(comfy, id)).inputs).toEqual([
			{ name: "option_a", type: "IMAGE", linked: true },
			{ name: "option_b", type: "IMAGE", linked: true },
		]);
	});

	await test.step("`selected` picks the input that comes out", async () => {
		await comfy.pickCombo(id, "selected", "option_b");
		const prompt = await comfy.apiPrompt();
		expect(prompt[id]?.inputs).toEqual({ selected: "option_b", option_a: [String(a), 0], option_b: [String(b), 0] });
	});

	await test.step("a click on a name renames the option; its link and the selection follow", async () => {
		await clickRow(comfy, id, 1, "name");
		await answer(comfy, "option_c");
		const s = await state(comfy, id);
		expect(s.inputs.map((i) => [i.name, i.linked])).toEqual([
			["option_a", true],
			["option_c", true],
		]);
		expect([s.selected, s.values]).toEqual(["option_c", ["option_a", "option_c"]]);
		expect((await comfy.apiPrompt())[id]?.inputs).toEqual({
			selected: "option_c",
			option_a: [String(a), 0],
			option_c: [String(b), 0],
		});
	});

	await test.step("the option list saves and loads back", async () => {
		const before = await state(comfy, id);
		await comfy.saveAndLoad();
		expect(await state(comfy, id)).toEqual(before);
	});

	await test.step("a click on ✕ removes the option; the selection falls back to the first", async () => {
		await clickRow(comfy, id, 1, "remove");
		expect(await state(comfy, id)).toEqual({
			inputs: [{ name: "option_a", type: "IMAGE", linked: true }],
			selected: "option_a",
			values: ["option_a"],
		});
		expect((await comfy.apiPrompt())[id]?.inputs).toEqual({ selected: "option_a", option_a: [String(a), 0] });
	});
});
