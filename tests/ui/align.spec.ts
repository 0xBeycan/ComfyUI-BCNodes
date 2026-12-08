// Align: with two or more items selected the selection toolbox gains align left / horizontal centers / right / top /
// vertical centers / bottom, and from three items distribute horizontally / vertically. A group moves with its
// contents. Each action is one undo step.
//
// The nodes stand from y 320 down: the selection toolbox is drawn above the selection, and the top bar, the Process
// Monitor's readouts in it, covers the canvas's top strip and whatever toolbox button lies under it.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { groupTitlePoint } from "./group_a.ts";

type Box = { x: number; y: number; w: number; h: number };

// A node's box in graph coordinates, its title bar included (what the eye aligns).
const box = (comfy: Comfy, id: NodeId): Promise<Box> =>
	comfy.page.evaluate((id) => {
		const { app, LiteGraph } = window;
		const node = app?.graph.getNodeById(id);
		if (!node || !LiteGraph) throw new Error(`no node ${id}`);
		const title = LiteGraph.NODE_TITLE_HEIGHT;
		return { x: node.pos[0], y: node.pos[1] - title, w: node.size[0], h: node.size[1] + title };
	}, id);

const boxes = (comfy: Comfy, ids: NodeId[]) => Promise.all(ids.map((id) => box(comfy, id)));

// Selects the nodes as a user does: a click on the first title, Shift+click on the others.
async function selectNodes(comfy: Comfy, ids: NodeId[]) {
	await comfy.clickEmptyCanvas();
	// The pause keeps the click before from making a double click with the next: it spaces two inputs.
	await comfy.page.waitForTimeout(600);
	for (const [i, id] of ids.entries()) {
		const p = await comfy.titlePoint(id);
		if (i > 0) await comfy.page.keyboard.down("Shift");
		await comfy.click(p);
		if (i > 0) await comfy.page.keyboard.up("Shift");
	}
}

const toolboxButton = (comfy: Comfy, label: string) =>
	comfy.page.getByTestId("selection-toolbox").getByRole("button", { name: label, exact: true });

async function press(comfy: Comfy, label: string) {
	await toolboxButton(comfy, label).click();
	await comfy.settle();
}

const near = (a: number, b: number) => Math.abs(a - b) < 0.5;

test("Align", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [100, 320]);
	const b = await comfy.addNode("PreviewImage", [380, 500]);
	const c = await comfy.addNode("EmptyLatentImage", [820, 380]);

	await test.step("one node selected: no align buttons", async () => {
		await selectNodes(comfy, [a]);
		await expect(toolboxButton(comfy, "Align left")).toHaveCount(0);
	});

	await test.step("two nodes: the six align buttons, no distribute", async () => {
		await selectNodes(comfy, [a, b]);
		for (const label of [
			"Align left",
			"Align horizontal centers",
			"Align right",
			"Align top",
			"Align vertical centers",
			"Align bottom",
		])
			await expect(toolboxButton(comfy, label)).toBeVisible();
		await expect(toolboxButton(comfy, "Distribute horizontally")).toHaveCount(0);
	});

	await test.step("align left, right, top, bottom and centres", async () => {
		const before = await boxes(comfy, [a, b]);
		const [ba, bb] = before;
		if (!ba || !bb) throw new Error("no boxes");
		await press(comfy, "Align left");
		let [na, nb] = await boxes(comfy, [a, b]);
		expect([na?.x, nb?.x]).toEqual([Math.min(ba.x, bb.x), Math.min(ba.x, bb.x)]);
		expect([na?.y, nb?.y]).toEqual([ba.y, bb.y]);

		await press(comfy, "Align right");
		[na, nb] = await boxes(comfy, [a, b]);
		if (!na || !nb) throw new Error("no boxes");
		expect(near(na.x + na.w, nb.x + nb.w)).toBe(true);

		await press(comfy, "Align top");
		[na, nb] = await boxes(comfy, [a, b]);
		expect([na?.y, nb?.y]).toEqual([Math.min(ba.y, bb.y), Math.min(ba.y, bb.y)]);

		await press(comfy, "Align bottom");
		[na, nb] = await boxes(comfy, [a, b]);
		if (!na || !nb) throw new Error("no boxes");
		expect(near(na.y + na.h, nb.y + nb.h)).toBe(true);

		await press(comfy, "Align horizontal centers");
		[na, nb] = await boxes(comfy, [a, b]);
		if (!na || !nb) throw new Error("no boxes");
		expect(near(na.x + na.w / 2, nb.x + nb.w / 2)).toBe(true);

		await press(comfy, "Align vertical centers");
		[na, nb] = await boxes(comfy, [a, b]);
		if (!na || !nb) throw new Error("no boxes");
		expect(near(na.y + na.h / 2, nb.y + nb.h / 2)).toBe(true);
	});

	await test.step("each action is one undo step", async () => {
		const before = await boxes(comfy, [a, b]);
		await press(comfy, "Align left");
		expect(await boxes(comfy, [a, b])).not.toEqual(before);
		await comfy.clickEmptyCanvas();
		await comfy.undo();
		await expect.poll(() => boxes(comfy, [a, b])).toEqual(before);
	});

	await test.step("three nodes: distribute spaces them evenly between the outer two", async () => {
		await comfy.page.evaluate(
			([a, b, c]) => {
				const graph = window.app?.graph;
				const set = (id: NodeId, x: number, y: number) => {
					const node = graph?.getNodeById(id);
					if (!node) throw new Error(`no node ${id}`);
					node.pos = [x, y];
				};
				set(a, 100, 320);
				set(b, 300, 620);
				set(c, 900, 380);
				window.app?.canvas.setDirty(true, true);
			},
			[a, b, c] as const,
		);
		await comfy.settle();
		await selectNodes(comfy, [a, b, c]);
		await expect(toolboxButton(comfy, "Distribute horizontally")).toBeVisible();
		const before = await boxes(comfy, [a, b, c]);
		await press(comfy, "Distribute horizontally");
		const after = await boxes(comfy, [a, b, c]);
		const [l, m, r] = after;
		if (!l || !m || !r) throw new Error("no boxes");
		expect([l.x, r.x]).toEqual([before[0]?.x, before[2]?.x]);
		expect(near(m.x - (l.x + l.w), r.x - (m.x + m.w))).toBe(true);
		expect(after.map((x) => x.y)).toEqual(before.map((x) => x.y));

		await press(comfy, "Distribute vertically");
		const v = await boxes(comfy, [a, b, c]);
		const sorted = [...v].sort((p, q) => p.y - q.y);
		const [t, mid, bottom] = sorted;
		if (!t || !mid || !bottom) throw new Error("no boxes");
		expect(near(mid.y - (t.y + t.h), bottom.y - (mid.y + mid.h))).toBe(true);
	});
});

test("Align moves a group with its contents", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [100, 360]);
	const b = await comfy.addNode("PreviewImage", [700, 600]);
	// The group around a, made as a user does: select it, then Ctrl+G.
	await selectNodes(comfy, [a]);
	await comfy.page.keyboard.press("Control+g");
	const editor = comfy.page.getByTestId("node-title-input");
	await expect(editor).toBeVisible();
	await comfy.page.keyboard.press("Escape");
	await expect(editor).toHaveCount(0);
	const group = await comfy.page.evaluate(() => {
		const g = window.app?.graph.groups[0];
		if (!g) throw new Error("no group");
		return { x: g.pos[0], y: g.pos[1] };
	});
	const inside = await box(comfy, a);

	// The group by its title bar, Shift+click on b.
	await comfy.clickEmptyCanvas();
	await comfy.click(await groupTitlePoint(comfy, "Group"));
	await comfy.page.keyboard.down("Shift");
	await comfy.click(await comfy.titlePoint(b));
	await comfy.page.keyboard.up("Shift");
	const target = await box(comfy, b);
	await press(comfy, "Align bottom");

	const moved = await comfy.page.evaluate(() => {
		const g = window.app?.graph.groups[0];
		if (!g) throw new Error("no group");
		return { x: g.pos[0], y: g.pos[1], h: g.size[1] };
	});
	expect(near(moved.y + moved.h, target.y + target.h)).toBe(true);
	const dy = moved.y - group.y;
	expect(dy).not.toBe(0);
	expect(await box(comfy, a)).toEqual({ ...inside, y: inside.y + dy });
	expect(await box(comfy, b)).toEqual(target);
});
