// Process Monitor (docs/guide/process-monitor.md): the top bar shows RAM, VRAM, the CPU load (and on a GPU with NVML its
// load and power) while the monitor is on, each meter hidden by its Show setting; the
// Full clear button and PM, which opens the modal (Live, Emulate, Last run, Crash, Settings). The setting turns the
// monitor on and off live; Full clear reports in a toast; Emulate estimates the workflow on the canvas and a row click
// selects its node; Measure next run arms one run; Settings saves to the server.
import { type Comfy, expect, test } from "./fixtures.ts";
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
