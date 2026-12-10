// What the UI tests of the downloader, the Process Monitor, Claude Chat, PreFlight and the Save Image nodes do on top of
// the `comfy` fixture: type into a node's text widget and click its button or toggle as a user does in either
// renderer, read a widget as the screen shows it, record what the pack's routes receive, open a workflow file, and
// queue the workflow with the Run button and wait for its end.
import type { Page } from "@playwright/test";
import { type Comfy, expect, type NodeId } from "./fixtures.ts";

export const isRecord = (value: unknown): value is Record<string, unknown> =>
	typeof value === "object" && value !== null;

// The text typed into a node's text widget: on the node canvas a click opens the canvas's value dialog, which takes
// the text and Enter; in Vue nodes the widget is an input. `paste` puts the text in at once, as a paste does.
export async function typeInto(comfy: Comfy, id: NodeId, name: string, text: string, paste = false) {
	const { page } = comfy;
	let input = page.locator(`[data-node-id="${id}"] [data-widget-name="${name}"] input`);
	if (comfy.renderer === "vue") {
		await input.click();
		await input.press("ControlOrMeta+a");
	} else {
		const rect = await comfy.widgetRect(id, name);
		await comfy.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
		input = page.locator(".graphdialog input");
		await input.waitFor();
		await input.selectText();
	}
	if (paste) await page.keyboard.insertText(text);
	else await page.keyboard.type(text);
	await input.press("Enter");
	await comfy.settle();
}

// A click on a node's button, or a toggle widget switched: on the node canvas a click on its row; in Vue nodes a
// click on its button, or on the toggle's option not pressed (a toggle there is a pair of buttons, off and on).
export async function press(comfy: Comfy, id: NodeId, name: string) {
	if (comfy.renderer === "vue") {
		const widget = comfy.page.locator(`[data-node-id="${id}"] [data-widget-name="${name}"]`);
		const unpressed = widget.locator('button[aria-pressed="false"]');
		await ((await unpressed.count()) ? unpressed : widget.locator("button")).first().click();
	} else {
		const rect = await comfy.widgetRect(id, name);
		await comfy.click({ x: rect.x + rect.w - 30, y: rect.y + rect.h / 2 });
	}
	await comfy.settle();
}

export type Shown = { label: string; text: string; disabled: boolean };

// A widget as the screen shows it: in Vue nodes its element (the label, the input's value or the button's text, and
// whether it is disabled); on the node canvas what the node draws for it (its label, its value or a button's label,
// and its disabled look).
export function shown(comfy: Comfy, id: NodeId, name: string): Promise<Shown> {
	return comfy.page.evaluate(
		([id, name, vue]) => {
			if (vue) {
				const element = document.querySelector(`[data-node-id="${id}"] [data-widget-name="${name}"]`);
				if (!element) throw new Error(`widget ${name} of node ${id} is not on the screen`);
				const label = element.querySelector("[data-testid=widget-layout-field-label]")?.textContent?.trim() ?? "";
				const input = element.querySelector("input");
				const button = element.querySelector("button");
				if (input) return { label, text: input.value, disabled: input.disabled };
				if (button) return { label, text: button.textContent?.trim() ?? "", disabled: button.disabled };
				return { label, text: element.textContent?.trim() ?? "", disabled: false };
			}
			const widget = window.app?.graph.getNodeById(id)?.widgets?.find((w) => w.name === name);
			if (!widget) throw new Error(`no widget ${name} on node ${id}`);
			const value: unknown = widget.value ?? "";
			const shownValue = typeof value === "string" ? value : JSON.stringify(value);
			const text = widget.type === "button" ? (widget.label ?? widget.name) : shownValue;
			return { label: widget.label ?? widget.name, text, disabled: Boolean(widget.disabled) };
		},
		[id, name, comfy.renderer === "vue"] as const,
	);
}

// A token's field in ComfyUI's settings (src/token_field.ts), opened by its setting's name.
export async function tokenSetting(comfy: Comfy, name: string) {
	await comfy.page.keyboard.press("Control+,");
	const dialog = comfy.page.getByRole("dialog");
	await dialog.getByPlaceholder(/search/i).fill(name);
	const field = dialog.locator('input[type="password"]');
	await expect(field).toHaveCount(1);
	const box = field.locator("xpath=..");
	return {
		field,
		status: box.locator("span"),
		save: box.getByRole("button", { name: "Save", exact: true }),
		clear: box.getByRole("button", { name: "Clear", exact: true }),
	};
}

// The node's widgets by name, in order.
export function widgetNames(comfy: Comfy, id: NodeId): Promise<string[]> {
	return comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		return (node.widgets ?? []).map((w) => w.name);
	}, id);
}

// A node's widget values as the saved workflow holds them.
export function savedValues(comfy: Comfy, id: NodeId): Promise<unknown[]> {
	return comfy.page.evaluate((id) => {
		const { app } = window;
		if (!app) throw new Error("the frontend is not loaded");
		// The saved id and the live one compared as text: one may be a number, the other a string.
		const node = app.graph.serialize().nodes.find((n) => String(n.id) === String(id));
		if (!node) throw new Error(`no node ${id} in the saved workflow`);
		return node.widgets_values ?? [];
	}, id);
}

export type Call = { method: string; path: string; body: unknown };

// Every request to a route under `prefix`, with its JSON body (undefined without one), in the order they were sent.
export function recordCalls(page: Page, prefix: string): Call[] {
	const calls: Call[] = [];
	page.on("request", (request) => {
		const path = new URL(request.url()).pathname.replace(/^\/api(?=\/)/, "");
		if (!path.startsWith(prefix)) return;
		const data = request.postData();
		calls.push({ method: request.method(), path, body: data === null ? undefined : JSON.parse(data) });
	});
	return calls;
}

// A workflow file opened as a user opens one: handed to the frontend's own file handler.
export async function openWorkflow(comfy: Comfy, workflow: unknown) {
	await comfy.page.evaluate(async (json) => {
		const { app } = window;
		if (!app) throw new Error("the frontend is not loaded");
		await app.handleFile(new File([json], "workflow.json", { type: "application/json" }));
	}, JSON.stringify(workflow));
}

// The workflow on the canvas as a saved file holds it.
export function workflow(comfy: Comfy): Promise<unknown> {
	return comfy.page.evaluate(() => {
		const { app } = window;
		if (!app) throw new Error("the frontend is not loaded");
		return structuredClone(app.graph.serialize());
	});
}

export type Run = { prompt: Record<string, unknown>; status: string; outputs: Record<string, unknown> };

// A node's inputs in the prompt a run sent.
export function sentInputs(result: Run, id: NodeId): Record<string, unknown> {
	const node = result.prompt[String(id)];
	if (!isRecord(node) || !isRecord(node.inputs)) throw new Error(`node ${id} is not in the prompt`);
	return node.inputs;
}

// A node's output in a run's history, as the frontend gets it (its ui).
export function outputOf(result: Run, id: NodeId): Record<string, unknown> {
	const output = result.outputs[String(id)];
	return isRecord(output) ? output : {};
}

// Run, the button a user presses to queue the workflow: the prompt the frontend sent, and once the server has run it,
// its status and the outputs the nodes reported (ComfyUI's history).
export async function run(comfy: Comfy): Promise<Run> {
	const { page } = comfy;
	const sent = page.waitForResponse(
		(r) => new URL(r.url()).pathname === "/api/prompt" && r.request().method() === "POST",
	);
	await page.locator("[data-testid=queue-button]").click();
	const response = await sent;
	const request: unknown = response.request().postDataJSON();
	const answer: unknown = await response.json();
	if (!isRecord(request) || !isRecord(request.prompt)) throw new Error("the frontend sent no prompt");
	if (!isRecord(answer) || typeof answer.prompt_id !== "string")
		throw new Error(`the server took no prompt: ${JSON.stringify(answer)}`);
	const id = answer.prompt_id;
	let entry: Record<string, unknown> | undefined;
	await expect
		.poll(
			async () => {
				const history: unknown = await (await page.request.get(`/api/history/${id}`)).json();
				const found = isRecord(history) ? history[id] : undefined;
				entry = isRecord(found) && isRecord(found.status) && found.status.completed !== undefined ? found : undefined;
				return entry !== undefined;
			},
			{ message: "the run ends", timeout: 60_000 },
		)
		.toBe(true);
	const status = isRecord(entry?.status) ? String(entry.status.status_str) : "";
	return { prompt: request.prompt, status, outputs: isRecord(entry?.outputs) ? entry.outputs : {} };
}
