// The `comfy` fixture: ComfyUI's page in the project's renderer, the graph empty, the view at scale 1 with no offset
// (graph coordinates are page pixels on the node canvas), and what a test does there in either renderer: add a node,
// find a widget, a node's title or a menu entry on the screen, act on it with real input, and save, load or undo the
// workflow as the frontend does. Errors thrown or logged from the pack's web files fail the test.
import { expect, test as base, type Page } from "@playwright/test";

export type Renderer = "classic" | "vue";
export type Options = { renderer: Renderer };
export type Rect = { x: number; y: number; w: number; h: number };
export type Point = { x: number; y: number };
type MenuEntry = { text: string; title: boolean; disabled: boolean; x: number; y: number };

// The page's own globals, untyped here.
// biome-ignore lint: the frontend's globals carry no types in a page script
type Any = any;
const PACK_FILES = /\/extensions\/comfyui-bcnodes\//i;

export class Comfy {
	readonly errors: string[] = [];

	constructor(
		readonly page: Page,
		readonly renderer: Renderer,
	) {
		page.on("pageerror", (error) => {
			if (PACK_FILES.test(error.stack ?? "")) this.errors.push(error.stack ?? error.message);
		});
		page.on("console", (message) => {
			if (message.type() === "error" && PACK_FILES.test(message.location().url)) this.errors.push(message.text());
		});
	}

	async open() {
		const settings = { "Comfy.VueNodes.Enabled": this.renderer === "vue", "Comfy.TutorialCompleted": true, "Comfy.Minimap.Visible": false };
		for (const [id, value] of Object.entries(settings)) {
			const response = await this.page.request.post(`/api/settings/${encodeURIComponent(id)}`, { data: value });
			expect(response.ok(), `setting ${id}`).toBe(true);
		}
		await this.page.goto("/");
		await this.page.waitForFunction(
			() => {
				const w = window as Any;
				return w.app?.graph && w.app.canvas && w.app.extensionManager?.setting && w.app.extensions?.some((e: Any) => e.name.startsWith("BCNodes"));
			},
			undefined,
			{ timeout: 60_000 },
		);
		const vue = await this.page.evaluate(() => (window as Any).app.extensionManager.setting.get("Comfy.VueNodes.Enabled"));
		expect(vue, "the renderer the project asks for").toBe(this.renderer === "vue");
		await this.page.evaluate(() => {
			const app = (window as Any).app;
			app.graph.clear();
			app.canvas.ds.scale = 1;
			app.canvas.ds.offset = [0, 0];
			app.canvas.setDirty(true, true);
		});
	}

	async addNode(type: string, pos: [number, number] = [300, 200]): Promise<number> {
		const id = await this.page.evaluate(
			([type, pos]) => {
				const { app, LiteGraph } = window as Any;
				const node = LiteGraph.createNode(type);
				node.pos = pos;
				app.graph.add(node);
				app.canvas.setDirty(true, true);
				return node.id as number;
			},
			[type, pos] as const,
		);
		await this.page.waitForTimeout(400);
		return id;
	}

	// The screen rectangle of a widget: in the node canvas the row the node draws it in; in Vue nodes its element
	// (the canvas inside it, for a widget the node draws itself, or its button).
	async widgetRect(id: number, name: string): Promise<Rect> {
		const rect = await this.page.evaluate(
			([id, name]) => {
				const { app, LiteGraph } = window as Any;
				const node = app.graph.getNodeById(id);
				const widget = node?.widgets?.find((w: Any) => w.name === name);
				if (!widget) return null;
				const element = document.querySelector(`[data-node-id="${id}"] [data-widget-name="${name}"]`);
				if (element) {
					const target = element.querySelector("canvas") ?? element.querySelector("button") ?? element;
					const r = target.getBoundingClientRect();
					return { x: r.left, y: r.top, w: r.width, h: r.height };
				}
				if (widget.last_y == null) return null;
				const canvas = app.canvas;
				const origin = canvas.canvas.getBoundingClientRect();
				const scale = canvas.ds.scale;
				const height = widget.computeSize?.(node.size[0])?.[1] ?? LiteGraph.NODE_WIDGET_HEIGHT;
				return {
					x: (node.pos[0] + canvas.ds.offset[0]) * scale + origin.left,
					y: (node.pos[1] + widget.last_y + canvas.ds.offset[1]) * scale + origin.top,
					w: node.size[0] * scale,
					h: height * scale,
				};
			},
			[id, name] as const,
		);
		if (!rect) throw new Error(`widget ${name} of node ${id} is not on the screen`);
		return rect;
	}

	// A point on a node's title bar, away from its buttons.
	titlePoint(id: number): Promise<Point> {
		return this.page.evaluate((id) => {
			const element = document.querySelector(`[data-node-id="${id}"] [data-testid="node-title"]`);
			if (element) {
				const r = element.getBoundingClientRect();
				return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
			}
			const { app, LiteGraph } = window as Any;
			const node = app.graph.getNodeById(id);
			const canvas = app.canvas;
			const origin = canvas.canvas.getBoundingClientRect();
			const scale = canvas.ds.scale;
			return {
				x: (node.pos[0] + node.size[0] / 2 + canvas.ds.offset[0]) * scale + origin.left,
				y: (node.pos[1] - LiteGraph.NODE_TITLE_HEIGHT / 2 + canvas.ds.offset[1]) * scale + origin.top,
			};
		}, id);
	}

	async click(point: Point, button: "left" | "right" = "left") {
		await this.page.mouse.click(point.x, point.y, { button });
		await this.page.waitForTimeout(150);
	}

	// The open menus in the order they opened: litegraph's context menus (the node canvas, and the menus extensions
	// open) and the frontend's own node menu (role=menu, the Vue renderer's).
	menus(): Promise<MenuEntry[][]> {
		return this.page.evaluate(() =>
			[...document.querySelectorAll(".litecontextmenu, [role=menu]")].map((menu) => {
				const litegraph = menu.classList.contains("litecontextmenu");
				const entries = litegraph
					? [...menu.querySelectorAll(".litemenu-entry, .litemenu-title")]
					: [...menu.querySelectorAll("[role=menuitem]")].filter((entry) => entry.closest("[role=menu]") === menu);
				return entries.map((entry) => {
					const r = entry.getBoundingClientRect();
					return {
						text: entry.textContent?.trim() ?? "",
						title: entry.classList.contains("litemenu-title"),
						disabled: litegraph ? entry.classList.contains("disabled") : entry.getAttribute("aria-disabled") === "true",
						x: r.left + Math.min(r.width / 2, 40),
						y: r.top + r.height / 2,
					};
				});
			}),
		);
	}

	async waitForMenuEntry(text: string) {
		await this.page.waitForFunction(
			(text) => [...document.querySelectorAll(".litemenu-entry, [role=menuitem]")].some((entry) => entry.textContent?.includes(text)),
			text,
		);
	}

	// Clicks the entry whose text contains `text`, in the last opened menu that has one.
	async clickMenu(text: string) {
		await this.waitForMenuEntry(text);
		const menus = await this.menus();
		const entry = [...menus].reverse().flat().find((e) => !e.title && e.text.includes(text));
		if (!entry) throw new Error(`no menu entry "${text}" in ${JSON.stringify(menus.map((m) => m.map((e) => e.text)))}`);
		await this.page.mouse.move(entry.x, entry.y);
		await this.page.waitForTimeout(150);
		await this.page.mouse.click(entry.x, entry.y);
		await this.page.waitForTimeout(250);
	}

	async closeMenus() {
		await this.page.keyboard.press("Escape");
		await this.page.evaluate(() => {
			for (const menu of document.querySelectorAll(".litecontextmenu")) (menu as Any).close?.() ?? menu.remove();
		});
	}

	// Picks a combo value as a user does: the node canvas opens litegraph's value menu, Vue nodes a dropdown.
	async pickCombo(id: number, name: string, value: string) {
		const rect = await this.widgetRect(id, name);
		await this.click({ x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 });
		if (this.renderer === "classic") {
			await this.clickMenu(value);
			return;
		}
		await this.page.getByRole("option", { name: value, exact: true }).click();
		await this.page.waitForTimeout(250);
	}

	// The workflow saved and loaded back as a file is: serialize, clear, loadGraphData.
	async saveAndLoad() {
		await this.page.evaluate(async () => {
			const { app } = window as Any;
			const saved = structuredClone(app.graph.serialize());
			app.graph.clear();
			await app.loadGraphData(saved);
		});
		await this.page.waitForTimeout(500);
	}

	// The prompt the frontend queues: the API graph by node id.
	apiPrompt(): Promise<Record<string, { class_type: string; inputs: Record<string, unknown> }>> {
		return this.page.evaluate(async () => structuredClone((await (window as Any).app.graphToPrompt()).output));
	}

	async clickEmptyCanvas() {
		await this.click({ x: 1200, y: 800 });
	}

	async undo() {
		await this.page.keyboard.press("Control+z");
		await this.page.waitForTimeout(400);
	}
}

export const test = base.extend<Options & { comfy: Comfy }>({
	renderer: ["classic", { option: true }],
	comfy: async ({ page, renderer }, use) => {
		const comfy = new Comfy(page, renderer);
		await comfy.open();
		await use(comfy);
		expect(comfy.errors, "errors from the pack's web files").toEqual([]);
	},
});

export { expect };
