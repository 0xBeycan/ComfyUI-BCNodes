// Process Monitor (docs/guide/process-monitor.md): the top bar shows RAM, VRAM, the CPU load (and on a GPU with NVML its
// load and power) while the monitor is on, each meter hidden by its Show setting; the
// Full clear and Restart buttons and PM, which opens the modal (Live, Emulate, Last run, Crash, Settings). The setting
// turns the monitor on and off live; Full clear reports in a toast; Restart asks in the frontend's confirm dialog,
// restarts this test's own server in place and the page reconnects (in Desktop the app's restart call; disabled in
// Desktop 2); Emulate estimates the workflow on the canvas and a row click
// selects its node; Measure next run arms one run; Settings saves to the server. Node times: a run shows each node's
// time at the right end of its title bar, `cached` for a node the cache served and a failed node's time in red, a
// subgraph node the sum of its nodes' and each node inside the subgraph its own; the next run drops them, turning the
// monitor off removes them, and none goes into the workflow or the prompt.
import { type Comfy, expect, type NodeId, type Rect, test } from "./fixtures.ts";
import { select } from "./group_a.ts";
import { canvasDrawn, queueRun, watchCanvasText } from "./group_b.ts";
import { isRecord, recordCalls } from "./group_c.ts";

const SETTING = "BCNodes.ProcessMonitor.Enabled";

async function monitorStatus(comfy: Comfy): Promise<Record<string, unknown>> {
	const status: unknown = await (await comfy.page.request.get("/api/bcnodes/monitor/status")).json();
	if (!isRecord(status)) throw new Error("the status route gave no object");
	return status;
}

// A Process Monitor setting switched in ComfyUI's settings dialog, as a user does.
async function switchSetting(comfy: Comfy, on: boolean, id = SETTING) {
	const { page } = comfy;
	await page.keyboard.press("Control+Comma");
	const dialog = page.getByRole("dialog");
	await dialog.getByPlaceholder(/Search/i).fill("Process Monitor");
	// The frontend's setting row gives its control the setting's id (FormItem.vue).
	const toggle = dialog.locator(`[id="${id}"]`);
	await expect(toggle).toBeVisible();
	if ((await toggle.isChecked()) !== on) await toggle.click();
	await page.keyboard.press("Escape");
	await expect(dialog).toHaveCount(0);
}

test("Process Monitor: the top bar, the modal's tabs and the setting", async ({ comfy }) => {
	const { page } = comfy;
	const calls = recordCalls(page, "/bcnodes/monitor/");
	const bar = page.locator(".bcpm-bar").first();
	const pm = bar.getByRole("button", { name: "PM" });
	const modal = page.locator(".bcpm-overlay");
	const body = modal.locator(".bcpm-body");
	const original = await monitorStatus(comfy);

	await test.step("the bar shows RAM, VRAM, Full clear and PM while the monitor is on", async () => {
		await expect(bar.locator(".bcpm-meter").first()).toBeVisible();
		await expect(bar.locator(".bcpm-meter").first()).toHaveText(/^RAM \d+\.\d+ GiB$/);
		await expect(bar.locator(".bcpm-meter").nth(1)).toHaveText(/^VRAM /);
		await expect(bar.getByRole("button", { name: "Full clear" })).toBeEnabled();
		// the CPU meter: an average over a second, there once the first second has passed
		await expect(bar.locator(".bcpm-meter").filter({ hasText: /^CPU \d+%$/ })).toBeVisible();
	});

	await test.step("Show RAM off hides the RAM meter, on shows it again; the monitor stays on", async () => {
		const ramMeter = bar.locator(".bcpm-meter").filter({ hasText: /^RAM / });
		await switchSetting(comfy, false, "BCNodes.ProcessMonitor.ShowRAM");
		await expect(ramMeter).toBeHidden();
		await expect(bar.locator(".bcpm-meter").filter({ hasText: /^VRAM / })).toBeVisible();
		expect((await monitorStatus(comfy)).enabled).toBe(true);
		await switchSetting(comfy, true, "BCNodes.ProcessMonitor.ShowRAM");
		await expect(ramMeter).toBeVisible();
	});

	await test.step("PM opens the modal on Live, with the server's sources", async () => {
		await pm.click();
		await expect(modal.locator(".bcpm-tabs button")).toHaveText([
			"Live",
			"Emulate",
			"Last run",
			"Crash",
			"Settings",
			"Close",
		]);
		const status = await monitorStatus(comfy);
		const sources = isRecord(status.sources) ? status.sources : {};
		const row = (label: string) =>
			body.locator("tr").filter({ has: page.locator("td", { hasText: new RegExp(`^${label}$`) }) });
		await expect(row("RAM source")).toContainText(String(sources.ram));
		await expect(row("VRAM source")).toContainText(String(sources.vram));
		// A click on the backdrop, outside the panel, closes the modal.
		await page.mouse.click(5, 500);
		await expect(modal).toHaveCount(0);
	});

	await test.step("Emulate estimates the workflow on the canvas; a row click selects its node", async () => {
		const image = await comfy.addNode("EmptyImage", [60, 120]);
		const preview = await comfy.addNode("PreviewImage", [460, 120]);
		await comfy.connect(image, 0, preview, 0);
		await pm.click();
		await modal.getByRole("button", { name: "Emulate" }).click();
		await body.getByRole("button", { name: "Estimate this workflow" }).click();
		await expect(body).toContainText("rough estimate");
		const emulate = calls.find((c) => c.path === "/bcnodes/monitor/emulate");
		const sent = isRecord(emulate?.body) && isRecord(emulate.body.prompt) ? emulate.body.prompt : {};
		expect(Object.keys(sent).sort()).toEqual([String(image), String(preview)].sort());
		const first = page.locator("td", { hasText: new RegExp(`^${image} `) });
		await body.locator("tr.bcpm-click").filter({ has: first }).click();
		await expect(modal).toHaveCount(0);
		const selected = await page.evaluate(() => Object.keys(window.app?.canvas.selected_nodes ?? {}));
		expect(selected).toEqual([String(image)]);
	});

	await test.step("Last run: Measure next run arms one run, pressed again it disarms", async () => {
		await pm.click();
		await modal.getByRole("button", { name: "Last run" }).click();
		await body.getByRole("button", { name: "Measure next run" }).click();
		await expect(body.getByRole("button", { name: "Armed: the next run is measured" })).toBeVisible();
		expect((await monitorStatus(comfy)).armed).toBe(true);
		await body.getByRole("button", { name: "Armed: the next run is measured" }).click();
		await expect(body.getByRole("button", { name: "Measure next run" })).toBeVisible();
		expect((await monitorStatus(comfy)).armed).toBe(false);
	});

	await test.step("Crash: no killed run", async () => {
		await modal.getByRole("button", { name: "Crash" }).click();
		await expect(body).toContainText("The last run ended normally");
	});

	await test.step("Settings saves to the server", async () => {
		await modal.getByRole("button", { name: "Settings" }).click();
		const keep = body.locator("label", { hasText: "Run logs kept" }).locator("input");
		await keep.fill("7");
		await body.getByRole("button", { name: "Save" }).click();
		await expect(body).toContainText("Saved.");
		const saved = calls.findLast((c) => c.path === "/bcnodes/monitor/settings");
		expect(isRecord(saved?.body) && saved.body.keep_runs).toBe(7);
		const settings = (await monitorStatus(comfy)).settings;
		expect(isRecord(settings) && settings.keep_runs).toBe(7);
	});

	await test.step("Close closes the modal", async () => {
		await modal.getByRole("button", { name: "Close" }).click();
		await expect(modal).toHaveCount(0);
	});

	await test.step("Full clear reports in a toast", async () => {
		await bar.getByRole("button", { name: "Full clear" }).click();
		await expect(page.getByText(/^Cleared: RAM /)).toBeVisible({ timeout: 30_000 });
		expect(calls.some((c) => c.path === "/bcnodes/monitor/clear")).toBe(true);
		await expect(bar.getByRole("button", { name: "Full clear" })).toHaveAttribute("title", /Last: full clear at/);
	});

	await test.step("the setting turns the monitor off and on, live", async () => {
		await switchSetting(comfy, false);
		await expect(bar.locator(".bcpm-meter").first()).toBeHidden();
		expect((await monitorStatus(comfy)).enabled).toBe(false);
		await expect(bar.getByRole("button", { name: "Full clear" })).toBeVisible();
		await switchSetting(comfy, true);
		// the setting's switch posts to the server without the dialog waiting for it
		await expect.poll(async () => (await monitorStatus(comfy)).enabled).toBe(true);
		await expect(bar.locator(".bcpm-meter").first()).toBeVisible();
	});

	await page.request.post("/api/bcnodes/monitor/settings", { data: original.settings });
});

// The full clear's baseline: the reading the server took right after it started, its time a new one after a restart.
async function startedAt(comfy: Comfy): Promise<unknown> {
	const baseline = (await monitorStatus(comfy)).baseline;
	return isRecord(baseline) ? baseline.t : undefined;
}

// The page loaded again with `init` run before the frontend (a Desktop's bridge on window), the pack's bar back.
async function reloadWith(comfy: Comfy, init: () => void) {
	const { page } = comfy;
	await page.addInitScript(init);
	await page.reload();
	await page.waitForFunction(() => Boolean(window.app?.extensions?.some((e) => e.name === "BCNodes.ProcessMonitor")));
	await expect(page.locator(".bcpm-bar").first().getByRole("button", { name: "PM" })).toBeVisible();
}

test("Process Monitor: Restart asks first, restarts the server in place and the page reconnects", async ({ comfy }) => {
	const { page } = comfy;
	const calls = recordCalls(page, "/bcnodes/monitor/");
	const restart = page.locator(".bcpm-bar").first().getByRole("button", { name: "Restart" });
	const dialog = page.getByRole("dialog").filter({ hasText: "Restart the ComfyUI server now?" });
	const toasts = page.getByTestId("toast");
	const before = await startedAt(comfy);
	expect(before, "the server's startup reading").toEqual(expect.any(Number));

	await test.step("Cancel in the frontend's confirm dialog asks nothing of the server", async () => {
		await expect(restart).toBeEnabled();
		await restart.click();
		await dialog.getByRole("button", { name: "Cancel" }).click();
		await expect(dialog).toHaveCount(0);
		expect(calls.filter((c) => c.path === "/bcnodes/monitor/restart")).toEqual([]);
	});

	await test.step("Confirm restarts the server; the page reconnects and the toast says ComfyUI is back", async () => {
		await restart.click();
		await dialog.getByRole("button", { name: "Confirm" }).click();
		await expect(toasts.getByText("Restarting: the page reconnects when ComfyUI is back.")).toBeVisible();
		await expect(toasts.getByText("ComfyUI is back.", { exact: true })).toBeVisible({ timeout: 90_000 });
		expect(calls.filter((c) => c.path === "/bcnodes/monitor/restart")).toHaveLength(1);
		await expect.poll(() => startedAt(comfy)).toBeGreaterThan(Number(before));
		await expect(restart).toBeEnabled();
	});
});

test("Process Monitor: in ComfyUI Desktop Restart uses the app's own restart call", async ({ comfy }) => {
	const { page } = comfy;
	const calls = recordCalls(page, "/bcnodes/monitor/");
	await reloadWith(comfy, () => {
		const restarts: string[] = [];
		Reflect.set(window, "bcRestarts", restarts);
		window.electronAPI = { restartCore: async () => void restarts.push("restartCore") };
	});
	const restart = page.locator(".bcpm-bar").first().getByRole("button", { name: "Restart" });
	await restart.click();
	await page.getByRole("dialog").getByRole("button", { name: "Confirm" }).click();
	await expect.poll(() => page.evaluate((): unknown => Reflect.get(window, "bcRestarts"))).toEqual(["restartCore"]);
	expect(calls.filter((c) => c.path === "/bcnodes/monitor/restart")).toEqual([]);
});

test("Process Monitor: in Desktop 2, which has no restart call, Restart is disabled and says why", async ({
	comfy,
}) => {
	await reloadWith(comfy, () => Reflect.set(window, "__comfyDesktop2", {}));
	const restart = comfy.page.locator(".bcpm-bar").first().getByRole("button", { name: "Restart" });
	await expect(restart).toBeDisabled();
	await expect(restart).toHaveAttribute("title", /not available in this ComfyUI Desktop/);
});

// A node time's chip as the title bar shows it (node_times.js): a time ("<0.01 s", "0.42 s", "12.3 s", "2 m 05 s",
// "1 h 02 m 05 s") or "cached", and the colours of its text.
const TIME = /^(<0\.01 s|\d+\.\d\d? s|\d+ m \d\d s|\d+ h \d\d m \d\d s)$/;
const CHIP = /^(<0\.01 s|\d+\.\d\d? s|\d+ m \d\d s|\d+ h \d\d m \d\d s|cached)$/;
const EXECUTED = "#e5e7eb";
const FAILED = "#f87171";

// The title bar of a node of the graph the canvas shows (the root graph or an open subgraph), on the page: the top of
// its element in Vue nodes, the band above its body on the node canvas.
function titleBar(comfy: Comfy, id: NodeId): Promise<Rect> {
	return comfy.page.evaluate((id) => {
		const { app, LiteGraph } = window;
		if (!app || !LiteGraph) throw new Error("the frontend is not loaded");
		const canvas = app.canvas;
		const scale = canvas.ds.scale;
		const title = LiteGraph.NODE_TITLE_HEIGHT * scale;
		const element = document.querySelector(`[data-node-id="${id}"]`);
		if (element) {
			const r = element.getBoundingClientRect();
			return { x: r.left, y: r.top, w: r.width, h: title };
		}
		const node = canvas.graph?.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const origin = canvas.canvas.getBoundingClientRect();
		return {
			x: (node.pos[0] + canvas.ds.offset[0]) * scale + origin.left,
			y: (node.pos[1] + canvas.ds.offset[1]) * scale + origin.top - title,
			w: node.size[0] * scale,
			h: title,
		};
	}, id);
}

type Shown = { text: string; color: string; right: boolean };

// The time a node's title bar shows: the chip's text and colour, and whether it sits in the bar's right half; null when
// it shows none.
async function shownTime(comfy: Comfy, id: NodeId): Promise<Shown | null> {
	const bar = await titleBar(comfy, id);
	const chips = (await canvasDrawn(comfy, bar)).filter((d) => CHIP.test(d.text));
	if (chips.length > 1)
		throw new Error(`node ${id} shows ${chips.length} times: ${chips.map((c) => c.text).join(", ")}`);
	const [chip] = chips;
	return chip ? { text: chip.text, color: chip.color, right: chip.x > bar.x + bar.w / 2 } : null;
}

// The workflow as saved: its JSON, and what a node time could be written into, node by node (its title, properties,
// flags and mode). A run changes a preview node's size and widgets itself (the frontend shows the image there).
function savedGraph(comfy: Comfy): Promise<{ json: string; nodes: unknown[] }> {
	return comfy.page.evaluate(() => {
		const graph = window.app?.graph.serialize();
		if (!graph) throw new Error("the frontend is not loaded");
		const nodes = graph.nodes.map(({ id, title, properties, flags, mode }) => ({ id, title, properties, flags, mode }));
		return { json: JSON.stringify(graph), nodes };
	});
}

test("Process Monitor: each node's time of the last run in its title bar", async ({ comfy }) => {
	const { page } = comfy;
	await watchCanvasText(page);
	const image = await comfy.addNode("EmptyImage", [60, 120]);
	const preview = await comfy.addNode("PreviewImage", [460, 120]);
	await comfy.connect(image, 0, preview, 0);
	const time = (id: NodeId) => shownTime(comfy, id);

	await test.step("before a run no node shows a time", async () => {
		expect(await time(image)).toBeNull();
		expect(await time(preview)).toBeNull();
	});

	await test.step("a run shows each node's time at the right end of its title bar; nothing is saved or sent", async () => {
		const saved = await savedGraph(comfy);
		const prompt = await comfy.apiPrompt();
		const run = await queueRun(comfy);
		for (const id of [image, preview])
			await expect.poll(() => time(id)).toEqual({ text: expect.stringMatching(TIME), color: EXECUTED, right: true });
		expect(run.prompt).toEqual(prompt);
		expect(await comfy.apiPrompt()).toEqual(prompt);
		const after = await savedGraph(comfy);
		expect(after.nodes).toEqual(saved.nodes);
		for (const id of [image, preview]) {
			const shown = await time(id);
			if (!shown) throw new Error(`node ${id} shows no time`);
			expect(after.json).not.toContain(shown.text);
		}
	});

	await test.step("the next run drops the last run's times: served from the cache, each node reads cached", async () => {
		await queueRun(comfy);
		for (const id of [image, preview]) await expect.poll(() => time(id)).toMatchObject({ text: "cached" });
	});

	await test.step("turned off, the monitor's times disappear; on again, none until the next run", async () => {
		await switchSetting(comfy, false);
		for (const id of [image, preview]) await expect.poll(() => time(id)).toBeNull();
		await switchSetting(comfy, true);
		await expect.poll(async () => (await monitorStatus(comfy)).enabled).toBe(true);
		expect(await time(image)).toBeNull();
		expect(await time(preview)).toBeNull();
	});

	// A new width: inside the subgraph the image is made again instead of coming from the cache.
	await page.evaluate((id) => {
		const width = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === "width");
		if (!width) throw new Error(`node ${id} has no width`);
		width.value = 72;
	}, image);
	await select(comfy, image);
	// by its label: frontend 1.61 dropped the button's test id; 1.59 has the same label
	await page.getByRole("button", { name: "Convert Selection to Subgraph", exact: true }).click();
	await expect
		.poll(() => page.evaluate(() => (window.app?.graph.nodes ?? []).some((n) => n.isSubgraphNode())))
		.toBe(true);
	const { outer, inner, workflow } = await page.evaluate(() => {
		const { app } = window;
		const node = app?.graph.nodes.find((n) => n.isSubgraphNode());
		const first = node?.isSubgraphNode() ? node.subgraph.nodes[0] : undefined;
		if (!app || !node || !first) throw new Error("no subgraph node with a node inside");
		return { outer: node.id, inner: first.id, workflow: String(app.rootGraph.id) };
	});

	await test.step("a subgraph node shows the sum of its nodes' times; a failed node its time in red", async () => {
		// The times as the server tells them (Monitor._tell_times), sent to the page as the server sends them: the
		// node inside the subgraph in two calls (a node it expanded into shows on it), the preview failed after 125 s.
		await page.evaluate(
			({ outer, inner, workflow, preview }) => {
				const node = `${outer}:${inner}`;
				const nodes = [
					{ id: node, node, state: "executed", seconds: 1.25 },
					{ id: `${node}.0.0.1`, node, state: "executed", seconds: 2.5 },
					{ id: preview, node: preview, state: "failed", seconds: 125 },
				];
				const detail = { prompt_id: "a-prompt", workflow, nodes };
				// The pack's event is not one of the frontend's typed events: it goes through the EventTarget the api is.
				const api: EventTarget | undefined = window.app?.api;
				api?.dispatchEvent(new CustomEvent("bcnodes.monitor.times", { detail }));
			},
			{ outer: String(outer), inner: String(inner), workflow, preview: String(preview) },
		);
		await expect.poll(() => time(outer)).toEqual({ text: "3.75 s", color: EXECUTED, right: true });
		await expect.poll(() => time(preview)).toEqual({ text: "2 m 05 s", color: FAILED, right: true });
	});

	await test.step("a run of the subgraph: inside it, its node shows its own time", async () => {
		await queueRun(comfy);
		await expect.poll(() => time(outer)).toMatchObject({ text: expect.stringMatching(TIME), color: EXECUTED });
		const sum = await time(outer);
		await page.evaluate((id) => {
			const { app } = window;
			const node = app?.graph.getNodeById(id);
			if (!app || !node?.isSubgraphNode()) throw new Error(`node ${id} is no subgraph node`);
			app.canvas.openSubgraph(node.subgraph, node);
		}, outer);
		await comfy.settle();
		await expect.poll(() => time(inner)).toEqual({ ...sum, right: true });
	});
});
