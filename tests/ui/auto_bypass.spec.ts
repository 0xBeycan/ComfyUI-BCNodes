// Auto Bypass: the nodes wired into its target slots are bypassed while the source wired into `watch` is empty (not
// connected, muted or bypassed, or its file widget empty, as a Load Image with no image) and active otherwise;
// `force`, when its source carries a boolean widget, decides instead of the watch; `mode` force_enable and
// force_bypass override both. `status` says the result and why, as `BYPASS (image empty) -> 2 targets`. Reroutes are
// followed to the real source; a target that is a subgraph node has its inner nodes set too; an Auto Bypass that is
// itself muted or bypassed leaves its targets alone and says so. A new target slot appears once the last is wired,
// and an empty slot in the middle goes. The node is titled Auto Bypass, also from the search box and when a workflow
// saved with the title BC_AutoBypass loads. It never reaches the prompt.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { select } from "./group_a.ts";

const BYPASS = 4;
const ACTIVE = 0;

const mode = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return node.mode;
	}, id);

const widgetValue = (comfy: Comfy, id: NodeId, name: string) =>
	comfy.page.evaluate(
		([id, name]) => {
			const node = window.app?.graph.getNodeById(id);
			if (!node) throw new Error(`no node ${id}`);
			const value: unknown = node.widgets?.find((w) => w.name === name)?.value;
			return value;
		},
		[id, name] as const,
	);

const status = (comfy: Comfy, id: NodeId) => widgetValue(comfy, id, "status");

const title = (comfy: Comfy, id: NodeId) => comfy.page.evaluate((id) => window.app?.graph.getNodeById(id)?.title, id);

const key = async (comfy: Comfy, keys: string) => {
	await comfy.page.keyboard.press(keys);
	await comfy.settle();
};

const slot = async (comfy: Comfy, id: NodeId, name: string) => {
	const i = (await comfy.inputs(id)).findIndex((input) => input.name === name);
	if (i < 0) throw new Error(`no input ${name}`);
	return i;
};

test("Auto Bypass bypasses its targets while the watched source is empty", async ({ comfy }) => {
	const watched = await comfy.addNode("LoadImage", [60, 120]);
	const target = await comfy.addNode("EmptyImage", [60, 560]);
	const bypass = await comfy.addNode("BC_AutoBypass", [560, 200]);
	expect(await title(comfy, bypass)).toBe("Auto Bypass");

	await comfy.connect(watched, 0, bypass, await slot(comfy, bypass, "watch"));
	await comfy.connect(target, 0, bypass, await slot(comfy, bypass, "target_1"));
	expect((await comfy.inputs(bypass)).map((i) => i.name)).toContain("target_2");

	await expect.poll(() => mode(comfy, target), { message: "a target of an empty watch is bypassed" }).toBe(BYPASS);
	await expect.poll(() => status(comfy, bypass)).toBe("BYPASS (image empty) -> 1 target");

	await comfy.pickCombo(bypass, "mode", "force_enable");
	await expect.poll(() => mode(comfy, target)).toBe(ACTIVE);
	await expect.poll(() => status(comfy, bypass)).toBe("ACTIVE (mode force_enable) -> 1 target");
	await comfy.pickCombo(bypass, "mode", "force_bypass");
	await expect.poll(() => mode(comfy, target)).toBe(BYPASS);
	await comfy.pickCombo(bypass, "mode", "auto");
	await expect.poll(() => mode(comfy, target)).toBe(BYPASS);

	const prompt = await comfy.apiPrompt();
	expect(prompt[bypass]).toBeUndefined();
});

test("Auto Bypass follows the watched source's mode, a reroute and the force input", async ({ comfy }) => {
	const watched = await comfy.addNode("EmptyImage", [60, 160]);
	const reroute = await comfy.addNode("Reroute", [380, 200]);
	const target = await comfy.addNode("EmptyLatentImage", [60, 700]);
	const other = await comfy.addNode("EmptyImage", [60, 430]);
	const bypass = await comfy.addNode("BC_AutoBypass", [620, 240]);
	await comfy.connect(watched, 0, reroute, 0);
	await comfy.connect(reroute, 0, bypass, await slot(comfy, bypass, "watch"));
	await comfy.connect(target, 0, bypass, await slot(comfy, bypass, "target_1"));
	await comfy.connect(other, 0, bypass, await slot(comfy, bypass, "target_2"));

	await test.step("a source behind a reroute that is active keeps the targets active", async () => {
		await expect.poll(() => status(comfy, bypass)).toBe("ACTIVE (Empty Image active) -> 2 targets");
		expect([await mode(comfy, target), await mode(comfy, other)]).toEqual([ACTIVE, ACTIVE]);
	});

	await test.step("the source bypassed or muted bypasses the targets", async () => {
		await select(comfy, watched);
		await key(comfy, "Control+b");
		await expect.poll(() => status(comfy, bypass)).toBe("BYPASS (Empty Image bypassed) -> 2 targets");
		expect([await mode(comfy, target), await mode(comfy, other)]).toEqual([BYPASS, BYPASS]);
		await key(comfy, "Control+b");
		await key(comfy, "Control+m");
		await expect.poll(() => status(comfy, bypass)).toBe("BYPASS (Empty Image muted) -> 2 targets");
		await key(comfy, "Control+m");
		await expect.poll(() => mode(comfy, target)).toBe(ACTIVE);
	});

	await test.step("an empty slot in the middle goes and the rest are numbered again", async () => {
		await comfy.disconnect(bypass, await slot(comfy, bypass, "target_1"));
		await expect
			.poll(async () => (await comfy.inputs(bypass)).filter((i) => i.name.startsWith("target_")))
			.toEqual([
				{ name: "target_1", type: "*", linked: true },
				{ name: "target_2", type: "*", linked: false },
			]);
		await comfy.connect(target, 0, bypass, await slot(comfy, bypass, "target_2"));
	});

	await test.step("force decides when its source carries a boolean widget", async () => {
		const force = await comfy.addNode("PrimitiveBoolean", [380, 520]);
		await comfy.connect(force, 0, bypass, await slot(comfy, bypass, "force"));
		const value = await widgetValue(comfy, force, "value");
		if (typeof value !== "boolean") throw new Error("the Boolean node holds no boolean");
		await expect.poll(() => status(comfy, bypass)).toBe(`${value ? "ACTIVE" : "BYPASS"} (force ${value}) -> 2 targets`);
		// The toggle clicked as a user does.
		const rect = await comfy.widgetRect(force, "value");
		await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
		const flipped = !value;
		expect(await widgetValue(comfy, force, "value")).toBe(flipped);
		await expect
			.poll(() => status(comfy, bypass))
			.toBe(`${flipped ? "ACTIVE" : "BYPASS"} (force ${flipped}) -> 2 targets`);
		await expect.poll(() => mode(comfy, target)).toBe(flipped ? ACTIVE : BYPASS);
		await comfy.disconnect(bypass, await slot(comfy, bypass, "force"));
		await expect.poll(() => status(comfy, bypass)).toBe("ACTIVE (Empty Image active) -> 2 targets");
	});

	await test.step("an Auto Bypass that is bypassed or muted leaves its targets alone", async () => {
		await comfy.pickCombo(bypass, "mode", "force_bypass");
		await expect.poll(() => mode(comfy, target)).toBe(BYPASS);
		await select(comfy, bypass);
		await key(comfy, "Control+b");
		await expect.poll(() => status(comfy, bypass)).toBe("OFF (node bypassed) -> 2 targets");
		await comfy.pickCombo(bypass, "mode", "force_enable");
		// An absence: the target does not change, so there is no state to wait for; the window covers the
		// extension's debounced evaluation.
		await comfy.page.waitForTimeout(800);
		expect(await mode(comfy, target)).toBe(BYPASS);
		await select(comfy, bypass);
		await key(comfy, "Control+b");
		await expect.poll(() => mode(comfy, target)).toBe(ACTIVE);
	});
});

test("Auto Bypass sets the nodes inside a subgraph target", async ({ comfy }) => {
	const target = await comfy.addNode("EmptyImage", [60, 400]);
	const bypass = await comfy.addNode("BC_AutoBypass", [620, 200]);
	await comfy.connect(target, 0, bypass, await slot(comfy, bypass, "target_1"));
	await select(comfy, target);
	// by its label: frontend 1.61 dropped the button's test id; 1.59 has the same label
	await comfy.page.getByRole("button", { name: "Convert Selection to Subgraph", exact: true }).click();
	await expect
		.poll(() => comfy.page.evaluate(() => (window.app?.graph.nodes ?? []).some((n) => n.isSubgraphNode())))
		.toBe(true);
	const subgraphNode = await comfy.page.evaluate(() => {
		const node = window.app?.graph.nodes.find((n) => n.isSubgraphNode());
		if (!node) throw new Error("no subgraph node");
		return node.id;
	});
	const inner = () =>
		comfy.page.evaluate((id) => {
			const node = window.app?.graph.getNodeById(id);
			if (!node?.isSubgraphNode()) throw new Error("no subgraph node");
			return node.subgraph.nodes.map((n) => n.mode);
		}, subgraphNode);

	// watch is not connected: the target is bypassed, the subgraph node and what it holds.
	await expect.poll(() => mode(comfy, subgraphNode)).toBe(BYPASS);
	await expect.poll(inner).toEqual([BYPASS]);
	await comfy.pickCombo(bypass, "mode", "force_enable");
	await expect.poll(() => mode(comfy, subgraphNode)).toBe(ACTIVE);
	await expect.poll(inner).toEqual([ACTIVE]);
});

test("Auto Bypass is titled Auto Bypass from the search box and when an old workflow loads", async ({ comfy }) => {
	// A double click on the empty canvas opens the node search; the first result is taken with Enter.
	const search = comfy.page.getByPlaceholder("Add a node...");
	await expect(async () => {
		await comfy.page.mouse.dblclick(700, 500);
		await search.waitFor({ timeout: 3000 });
	}).toPass({ timeout: 30_000 });
	await search.fill("Auto Bypass");
	await comfy.page.getByText("Bypasses its targets automatically when a watched source is empty").first().waitFor();
	await comfy.page.keyboard.press("Enter");
	const titles = () =>
		comfy.page.evaluate(() =>
			(window.app?.graph.nodes ?? []).filter((n) => n.type === "BC_AutoBypass").map((n) => n.title),
		);
	await expect.poll(titles).toEqual(["Auto Bypass"]);

	// A workflow saved before the node had its display name carries the key as the title.
	await comfy.page.evaluate(async () => {
		const { app } = window;
		if (!app) throw new Error("the frontend is not loaded");
		const graph = app.graph.serialize();
		for (const node of graph.nodes) if (node.type === "BC_AutoBypass") node.title = "BC_AutoBypass";
		app.graph.clear();
		await app.handleFile(new File([JSON.stringify(graph)], "workflow.json", { type: "application/json" }));
	});
	await expect.poll(titles).toEqual(["Auto Bypass"]);
});
