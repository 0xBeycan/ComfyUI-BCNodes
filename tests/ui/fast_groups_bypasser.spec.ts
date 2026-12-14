// Fast Groups Bypasser: one toggle per group, the groups of the graph the node sits in and those inside every
// subgraph; on = the group's nodes active, off = bypassed (a subgraph node in a group is switched with its contents).
// The list follows the graph on a half-second tick: groups added, renamed and removed, and modes changed by other
// means. The node menu has Bypass all, Enable all and Toggle all. Properties: sort (position, alphanumeric, custom
// alphabet), customSortAlphabet, matchColors, matchTitle (only matching groups are listed), showAllGraphs,
// toggleRestriction (default; max one: switching a group on switches the others off; always one: the same, and the
// last active group cannot be switched off).
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { groupTitlePoint, select, setProperty } from "./group_a.ts";

const BYPASS = 4;
const ACTIVE = 0;

type Row = { name: string; on: unknown };

// The node's rows: its BC_GROUP_ROW widgets, named after their group, whose value is the toggle.
const rows = (comfy: Comfy, id: NodeId): Promise<Row[]> =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return (node.widgets ?? []).filter((w) => w.type === "BC_GROUP_ROW").map((w) => ({ name: w.name, on: w.value }));
	}, id);

const widgetNames = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => (window.app?.graph.getNodeById(id)?.widgets ?? []).map((w) => w.name), id);

const mode = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return node.mode;
	}, id);

const modes = (comfy: Comfy, ids: NodeId[]) => Promise.all(ids.map((id) => mode(comfy, id)));

// The frontend's title editor (src/components/graph/TitleEditor.vue), once open: the title typed over the old one,
// Enter, and the editor closed.
async function typeTitle(comfy: Comfy, title: string) {
	const input = comfy.page.getByTestId("node-title-input");
	await expect(input).toBeVisible();
	await input.press("Control+a");
	await input.pressSequentially(title);
	await input.press("Enter");
	await expect(input).toHaveCount(0);
}

// A group around a node, made and titled as a user does: select the node, Ctrl+G, type the title in the editor that
// opens.
async function groupAround(comfy: Comfy, id: NodeId, title: string) {
	await select(comfy, id);
	await comfy.page.keyboard.press("Control+g");
	await typeTitle(comfy, title);
	await expect.poll(() => groupTitles(comfy)).toContain(title);
}

async function clickRow(comfy: Comfy, id: NodeId, name: string) {
	const rect = await comfy.widgetRect(id, name);
	await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
}

async function menu(comfy: Comfy, id: NodeId, entry: string) {
	await comfy.click(await comfy.titlePoint(id), "right");
	await comfy.clickMenu(entry);
	await comfy.closeMenus();
	await comfy.settle();
}

const groupTitles = (comfy: Comfy) => comfy.page.evaluate(() => (window.app?.graph.groups ?? []).map((g) => g.title));

test("Fast Groups Bypasser", async ({ comfy }) => {
	const fgb = await comfy.addNode("BC_FastGroupsBypasser", [950, 220]);
	await test.step("with no groups the node says so", async () => {
		await expect.poll(() => widgetNames(comfy, fgb)).toEqual(["no groups in this graph"]);
	});

	const a = await comfy.addNode("EmptyImage", [100, 220]);
	const b = await comfy.addNode("EmptyLatentImage", [100, 600]);
	await groupAround(comfy, b, "Beta");
	await groupAround(comfy, a, "Alpha");
	expect(await groupTitles(comfy)).toEqual(["Beta", "Alpha"]);

	await test.step("one row per group, in position order, on while its nodes are active", async () => {
		await expect
			.poll(() => rows(comfy, fgb))
			.toEqual([
				{ name: "Alpha", on: true },
				{ name: "Beta", on: true },
			]);
	});

	await test.step("a click on a row bypasses the group's nodes, another enables them", async () => {
		await clickRow(comfy, fgb, "Alpha");
		expect(await modes(comfy, [a, b])).toEqual([BYPASS, ACTIVE]);
		expect((await rows(comfy, fgb))[0]).toEqual({ name: "Alpha", on: false });
		await clickRow(comfy, fgb, "Alpha");
		expect(await modes(comfy, [a, b])).toEqual([ACTIVE, ACTIVE]);
	});

	await test.step("the rows follow modes changed by other means", async () => {
		await select(comfy, b);
		await comfy.page.keyboard.press("Control+b");
		await expect
			.poll(() => rows(comfy, fgb))
			.toEqual([
				{ name: "Alpha", on: true },
				{ name: "Beta", on: false },
			]);
		await comfy.page.keyboard.press("Control+b");
		await expect.poll(async () => (await rows(comfy, fgb))[1]?.on).toBe(true);
		await comfy.clickEmptyCanvas();
	});

	await test.step("the node menu bypasses, enables and toggles all", async () => {
		await menu(comfy, fgb, "Bypass all");
		expect(await modes(comfy, [a, b])).toEqual([BYPASS, BYPASS]);
		await menu(comfy, fgb, "Enable all");
		expect(await modes(comfy, [a, b])).toEqual([ACTIVE, ACTIVE]);
		await clickRow(comfy, fgb, "Beta");
		await menu(comfy, fgb, "Toggle all");
		expect(await modes(comfy, [a, b])).toEqual([BYPASS, ACTIVE]);
		await menu(comfy, fgb, "Enable all");
	});

	await test.step("sort and matchTitle order and filter the rows", async () => {
		await setProperty(comfy, fgb, "sort", "alphanumeric");
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Alpha", "Beta"]);
		await setProperty(comfy, fgb, "sort", "custom alphabet");
		await setProperty(comfy, fgb, "customSortAlphabet", "b,a");
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Beta", "Alpha"]);
		await setProperty(comfy, fgb, "sort", "position");
		await setProperty(comfy, fgb, "matchTitle", "^be");
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Beta"]);
		await setProperty(comfy, fgb, "matchTitle", "");
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Alpha", "Beta"]);
	});

	await test.step("max one: switching a group on switches the others off", async () => {
		await setProperty(comfy, fgb, "toggleRestriction", "max one");
		await clickRow(comfy, fgb, "Alpha");
		await clickRow(comfy, fgb, "Alpha");
		expect(await modes(comfy, [a, b])).toEqual([ACTIVE, BYPASS]);
		await clickRow(comfy, fgb, "Beta");
		expect(await modes(comfy, [a, b])).toEqual([BYPASS, ACTIVE]);
		await clickRow(comfy, fgb, "Beta");
		expect(await modes(comfy, [a, b])).toEqual([BYPASS, BYPASS]);
	});

	await test.step("always one: the last active group cannot be switched off", async () => {
		await setProperty(comfy, fgb, "toggleRestriction", "always one");
		await clickRow(comfy, fgb, "Alpha");
		expect(await modes(comfy, [a, b])).toEqual([ACTIVE, BYPASS]);
		await clickRow(comfy, fgb, "Alpha");
		expect(await modes(comfy, [a, b])).toEqual([ACTIVE, BYPASS]);
		await setProperty(comfy, fgb, "toggleRestriction", "default");
		await menu(comfy, fgb, "Enable all");
	});

	await test.step("a renamed group renames its row, a removed one drops it", async () => {
		// Renamed in the title editor a double click on the group's title opens.
		// Under load the two clicks can arrive too far apart for the canvas to count them as one double click: the
		// double click is made again until the editor opens.
		const title = await groupTitlePoint(comfy, "Beta");
		await expect(async () => {
			await comfy.page.mouse.dblclick(title.x - 40, title.y);
			await expect(comfy.page.getByTestId("node-title-input")).toBeVisible({ timeout: 1000 });
		}).toPass();
		await typeTitle(comfy, "Gamma");
		await expect.poll(() => groupTitles(comfy)).toEqual(["Gamma", "Alpha"]);
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Alpha", "Gamma"]);
		// Removed: selected by its title bar, then Delete.
		await comfy.clickEmptyCanvas();
		await comfy.click(await groupTitlePoint(comfy, "Gamma"));
		await comfy.page.keyboard.press("Delete");
		await expect.poll(() => groupTitles(comfy)).toEqual(["Alpha"]);
		await expect.poll(async () => (await rows(comfy, fgb)).map((r) => r.name)).toEqual(["Alpha"]);
	});

	await test.step("the rows are not saved; they come back from the groups when the workflow loads", async () => {
		await comfy.saveAndLoad();
		await expect.poll(() => rows(comfy, fgb)).toEqual([{ name: "Alpha", on: true }]);
		const saved = await comfy.page.evaluate((id) => {
			const node = window.app?.graph.serialize().nodes.find((n) => n.id === id);
			return node?.widgets_values ?? [];
		}, fgb);
		expect(saved).toEqual([]);
	});
});

test("Fast Groups Bypasser lists the groups inside a subgraph and switches its nodes", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [300, 400]);
	await groupAround(comfy, a, "Inner");
	// The group and its node become a subgraph: select both (Ctrl+A), Convert to Subgraph.
	await comfy.clickEmptyCanvas();
	await comfy.page.keyboard.press("Control+a");
	// by its label: frontend 1.61 dropped the button's test id; 1.59 has the same label
	await comfy.page.getByRole("button", { name: "Convert Selection to Subgraph", exact: true }).click();
	await expect
		.poll(() => comfy.page.evaluate(() => (window.app?.graph.nodes ?? []).some((n) => n.isSubgraphNode())))
		.toBe(true);
	const inner = await comfy.page.evaluate(() => {
		const node = window.app?.graph.nodes.find((n) => n.isSubgraphNode());
		if (!node?.isSubgraphNode()) throw new Error("no subgraph node");
		return {
			groups: node.subgraph.groups.map((g) => g.title),
			nodes: node.subgraph.nodes.map((n) => n.id),
		};
	});
	expect(inner.groups).toEqual(["Inner"]);

	const fgb = await comfy.addNode("BC_FastGroupsBypasser", [950, 220]);
	await expect.poll(() => rows(comfy, fgb)).toEqual([{ name: "Inner", on: true }]);
	await clickRow(comfy, fgb, "Inner");
	const innerModes = () =>
		comfy.page.evaluate(() => {
			const node = window.app?.graph.nodes.find((n) => n.isSubgraphNode());
			if (!node?.isSubgraphNode()) throw new Error("no subgraph node");
			return node.subgraph.nodes.map((n) => n.mode);
		});
	expect(await innerModes()).toEqual([BYPASS]);
	await setProperty(comfy, fgb, "showAllGraphs", false);
	await expect.poll(() => rows(comfy, fgb)).toEqual([]);
	await setProperty(comfy, fgb, "showAllGraphs", true);
	await expect.poll(() => rows(comfy, fgb)).toEqual([{ name: "Inner", on: false }]);
});
