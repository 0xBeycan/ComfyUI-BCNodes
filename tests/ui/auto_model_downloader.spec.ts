// Auto Model Downloader (docs/guide/loaders.md), by clicks and typing as a user makes them. One line per model: its URL, its
// folder under models/ and two switches; `Add line` and `Remove last line`; the button and the status row follow the
// files on disk as the server's check finds them; only the hidden `entries` reaches the prompt and the saved workflow.
// Tokens are pasted into their boxes, or into ComfyUI's settings (BCNodes -> Downloads), and kept on the server, one
// for every workflow, never in the workflow: a box whose token is saved shows dots. A workflow opened with models
// missing asks once, in one dialog, for the workflow on the canvas; Not now is remembered on the server. The models the
// workflow's own metadata links, as ComfyUI's templates do, are asked for the same way, with or without the node, and
// Extensions -> BCNodes -> Download Missing Models asks again.
//
// No download runs: the files a line finds are the test ComfyUI's LoRAs (tests/ui/pack.ts), a missing file is one no
// line downloads, and the Download a dialog starts is refused by the server for its missing token.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import {
	isRecord,
	openWorkflow,
	press,
	recordCalls,
	savedValues,
	shown,
	tokenSetting,
	typeInto,
	widgetNames,
} from "./group_c.ts";

const REPO = "https://huggingface.co/o/r/resolve/main";
const LINE = ["model", "dir", "hf", "civitai"];
const DOTS = "••••••••";
const status = async (comfy: Comfy, id: NodeId) => (await shown(comfy, id, "status")).text;
const button = (comfy: Comfy, id: NodeId) => shown(comfy, id, "download");
const dialogs = (comfy: Comfy) => comfy.page.locator(".bcnodes-backdrop");

// The node's lines, as their widgets hold them.
const lines = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const value = (name: string) => node.widgets?.find((w) => w.name === name)?.value;
		const out: unknown[] = [];
		for (let n = 1; node.widgets?.some((w) => w.name === `model_${n}`); n++)
			out.push({
				url: value(`model_${n}`),
				dir: value(`dir_${n}`),
				hf: value(`hf_${n}`),
				civitai: value(`civitai_${n}`),
			});
		return out;
	}, id);

// A workflow file holding one Auto Model Downloader whose entries are `entries`.
function downloaderWorkflow(entries: unknown[]) {
	return {
		last_node_id: 1,
		last_link_id: 0,
		nodes: [
			{
				id: 1,
				type: "BC_AutoModelDownloader",
				pos: [300, 200],
				size: [300, 300],
				flags: {},
				order: 0,
				mode: 0,
				inputs: [],
				outputs: [],
				properties: {},
				widgets_values: [JSON.stringify(entries)],
			},
		],
		links: [],
		groups: [],
		config: {},
		extra: {},
		version: 0.4,
	};
}

test("Auto Model Downloader: the lines, the status and the button follow the files on disk", async ({
	comfy,
	renderer,
}) => {
	const checks = recordCalls(comfy.page, "/bcnodes/downloader/check");
	const missing = `m_${renderer}.safetensors`;
	const id = await comfy.addNode("BC_AutoModelDownloader", [300, 100]);

	await test.step("a node just added reads as the same node loaded back", async () => {
		await expect.poll(() => status(comfy, id)).not.toBe("");
		const added = [await status(comfy, id), await button(comfy, id)];
		await comfy.saveAndLoad();
		await expect.poll(async () => [await status(comfy, id), await button(comfy, id)]).toEqual(added);
	});

	await test.step("a line whose file is in models/: the button reads All models downloaded", async () => {
		await typeInto(comfy, id, "model_1", `${REPO}/subject_a.safetensors`);
		await typeInto(comfy, id, "dir_1", "loras");
		await expect.poll(() => button(comfy, id)).toMatchObject({ text: "All models downloaded", disabled: true });
		expect(await status(comfy, id)).not.toContain("subject_a");
		expect(checks.at(-1)?.body).toEqual({
			entries: [{ url: `${REPO}/subject_a.safetensors`, dir: "loras", hf: false, civitai: false }],
		});
	});

	await test.step("Add line adds a line; a missing file is named and the button offers it", async () => {
		await press(comfy, id, "add_line");
		expect(await widgetNames(comfy, id)).toEqual([
			"entries",
			"hf_token",
			"civitai_token",
			...LINE.map((w) => `${w}_1`),
			...LINE.map((w) => `${w}_2`),
			"add_line",
			"remove_line",
			"download",
			"status",
		]);
		await typeInto(comfy, id, "model_2", `${REPO}/${missing}`);
		await typeInto(comfy, id, "dir_2", "checkpoints");
		await expect.poll(() => button(comfy, id)).toMatchObject({ text: "Download missing models (1)", disabled: false });
		expect(await status(comfy, id)).toContain(missing);
	});

	await test.step("a line marked as needing a token the server lacks: the status names it, the button is off", async () => {
		await press(comfy, id, "hf_2");
		await expect.poll(() => status(comfy, id)).toBe(`needs Hugging Face token: ${missing}`);
		expect((await button(comfy, id)).disabled).toBe(true);
	});

	const entries = [
		{ url: `${REPO}/subject_a.safetensors`, dir: "loras", hf: false, civitai: false },
		{ url: `${REPO}/${missing}`, dir: "checkpoints", hf: true, civitai: false },
	];

	await test.step("the prompt and the saved workflow carry the lines as entries, nothing else", async () => {
		const prompt = await comfy.apiPrompt();
		expect(prompt[id]?.inputs).toEqual({ entries: JSON.stringify(entries) });
		expect(await savedValues(comfy, id)).toEqual([JSON.stringify(entries)]);
	});

	await test.step("the workflow saves and loads back with its lines", async () => {
		const before = await status(comfy, id);
		await comfy.saveAndLoad();
		await comfy.page.locator(".bcnodes-backdrop button", { hasText: "Not now" }).click();
		expect(await lines(comfy, id)).toEqual(entries);
		await expect.poll(() => status(comfy, id)).toBe(before);
	});

	await test.step("Remove last line drops the last line", async () => {
		await press(comfy, id, "remove_line");
		expect(await lines(comfy, id)).toEqual(entries.slice(0, 1));
		expect((await comfy.apiPrompt())[id]?.inputs).toEqual({ entries: JSON.stringify(entries.slice(0, 1)) });
		await expect.poll(() => button(comfy, id)).toMatchObject({ text: "All models downloaded", disabled: true });
	});
});

test("Auto Model Downloader: a URL whose file is not a model file is told so", async ({ comfy }) => {
	const id = await comfy.addNode("BC_AutoModelDownloader", [300, 100]);
	await typeInto(comfy, id, "model_1", `${REPO}/README.md`);
	await typeInto(comfy, id, "dir_1", "text_encoders");
	await expect.poll(() => status(comfy, id)).toContain("is not a model file");
	const text = await status(comfy, id);
	expect(text).toContain("README.md");
	// The URL names its file: advice to write a name after the directory would save README.md as a model.
	expect(text).not.toContain("write");
});

test("Auto Model Downloader: one token for the node, the settings and the dialog, never in the workflow", async ({
	comfy,
	renderer,
}) => {
	const calls = recordCalls(comfy.page, "/bcnodes/downloader/tokens");
	const token = `hf_${renderer}_token_value`;
	const missing = `t_${renderer}.safetensors`;
	const id = await comfy.addNode("BC_AutoModelDownloader", [300, 100]);
	await typeInto(comfy, id, "model_1", `${REPO}/${missing}`);
	await typeInto(comfy, id, "dir_1", "checkpoints");
	await press(comfy, id, "hf_1");
	await expect.poll(() => status(comfy, id)).toBe(`needs Hugging Face token: ${missing}`);

	try {
		await test.step("paste and Enter: the server keeps it, the box shows dots and reads (saved)", async () => {
			await typeInto(comfy, id, "hf_token", token, true);
			await expect.poll(() => shown(comfy, id, "hf_token")).toMatchObject({ label: "HF token (saved)", text: DOTS });
			expect(calls.filter((c) => c.method === "POST").map((c) => c.body)).toEqual([{ huggingface: token }]);
			await expect.poll(() => button(comfy, id)).toMatchObject({ text: "Download all models", disabled: false });
			expect(await status(comfy, id)).toContain(missing);
		});

		await test.step("neither the token nor its dots are in the prompt or the saved workflow", async () => {
			const saved = await comfy.page.evaluate(() => JSON.stringify(window.app?.graph.serialize()));
			for (const text of [JSON.stringify(await comfy.apiPrompt()), saved]) {
				expect(text).not.toContain(token);
				expect(text).not.toContain("•");
			}
		});

		await test.step("Enter on the dots saves nothing", async () => {
			await typeInto(comfy, id, "hf_token", "•••", true);
			await expect.poll(() => shown(comfy, id, "hf_token")).toMatchObject({ label: "HF token (saved)", text: DOTS });
			expect(calls.filter((c) => c.method === "POST")).toHaveLength(1);
		});

		await test.step("the settings show it saved; cleared and saved there, the node's box follows", async () => {
			const { field, status, save, clear } = await tokenSetting(comfy, "Hugging Face token");
			await expect(status).toHaveText("saved");
			await expect(field).toHaveAttribute("placeholder", DOTS);
			await clear.click();
			await expect(status).toHaveText("not set");
			await expect.poll(() => shown(comfy, id, "hf_token")).toMatchObject({ label: "HF token", text: "" });
			await field.fill(token);
			await save.click();
			await expect(status).toHaveText("saved");
			await expect.poll(() => shown(comfy, id, "hf_token")).toMatchObject({ label: "HF token (saved)", text: DOTS });
			const settings = await comfy.page.request.get("/api/settings");
			expect(await settings.text()).not.toContain(token);
			await comfy.page.keyboard.press("Escape");
		});

		await test.step("the dialog of another workflow shows it saved", async () => {
			const other = { url: `${REPO}/u_${renderer}.safetensors`, dir: "checkpoints", hf: true, civitai: false };
			await openWorkflow(comfy, downloaderWorkflow([other]));
			await expect(dialogs(comfy).locator("input").first()).toHaveAttribute("placeholder", DOTS);
			await dialogs(comfy).getByRole("button", { name: "Not now" }).click();
		});
	} finally {
		await comfy.page.request.post("/api/bcnodes/downloader/tokens", { data: { huggingface: "" } });
	}
});

test("Auto Model Downloader: the status row shows every file downloading", async ({ comfy }) => {
	const id = await comfy.addNode("BC_AutoModelDownloader", [300, 100]);
	await expect.poll(() => status(comfy, id)).toBe("no models listed");
	// As the server sends them (nodes/downloader.py), through the EventTarget the api is.
	const send = (event: string, filename: string, downloaded: number) =>
		comfy.page.evaluate(
			(detail) => {
				const api: EventTarget | undefined = window.app?.api;
				api?.dispatchEvent(new CustomEvent("bcnodes.downloader", { detail }));
			},
			{ event, job: "a-job", index: 0, count: 2, filename, downloaded, total: 100e6 },
		);
	await send("progress", "a.safetensors", 57e6);
	await send("progress", "b.safetensors", 10e6);
	await expect
		.poll(() => status(comfy, id))
		.toBe("downloading: a.safetensors 57% (57 MB / 100 MB), b.safetensors 10% (10 MB / 100 MB)");
	await send("file_done", "a.safetensors", 100e6);
	await send("progress", "b.safetensors", 20e6);
	await expect.poll(() => status(comfy, id)).toBe("downloading: b.safetensors 20% (20 MB / 100 MB)");
});

test("Auto Model Downloader: the dialog says aria2 is faster only where it is not installed", async ({
	comfy,
	renderer,
}) => {
	const hint = dialogs(comfy).getByText("faster with aria2");
	const line = (name: string) => ({ url: `${REPO}/${name}_${renderer}.safetensors`, dir: "checkpoints", hf: false });
	for (const installed of [true, false]) {
		await comfy.page.route("**/bcnodes/downloader/check", async (route) => {
			const response = await route.fetch();
			const answer: unknown = await response.json();
			await route.fulfill({ response, json: { ...(isRecord(answer) ? answer : {}), aria2: installed } });
		});
		await openWorkflow(comfy, downloaderWorkflow([line(`aria2_${installed}`)]));
		await expect(dialogs(comfy)).toContainText(`aria2_${installed}`);
		await expect(hint).toHaveCount(installed ? 0 : 1);
		await dialogs(comfy).getByRole("button", { name: "Not now" }).click();
		await comfy.page.unroute("**/bcnodes/downloader/check");
	}
});

test("Auto Model Downloader: a workflow opened with models missing asks once, for the workflow on the canvas", async ({
	comfy,
	renderer,
}) => {
	const calls = recordCalls(comfy.page, "/bcnodes/downloader/");
	const first = `a_${renderer}.safetensors`;
	const second = `b_${renderer}.safetensors`;
	const a = downloaderWorkflow([{ url: `${REPO}/${first}`, dir: "checkpoints", hf: false, civitai: false }]);
	const b = downloaderWorkflow([{ url: `${REPO}/${second}`, dir: "checkpoints", hf: true, civitai: false }]);

	await test.step("two workflows opened one right after the other: one dialog, for the second", async () => {
		await openWorkflow(comfy, a);
		await openWorkflow(comfy, b);
		await expect(dialogs(comfy)).toHaveCount(1);
		// An absence: no second dialog comes, so there is no state to wait for; the window covers the first-open ask.
		await comfy.page.waitForTimeout(1000);
		await expect(dialogs(comfy)).toHaveCount(1);
		await expect(dialogs(comfy)).toContainText(second);
		await expect(dialogs(comfy)).not.toContainText(first);
	});

	await test.step("Download with a required token missing: the server's refusal shows in the dialog", async () => {
		await dialogs(comfy).getByRole("button", { name: "Download" }).click();
		await expect(dialogs(comfy)).toContainText(`Hugging Face token required for ${second}`);
		const start = calls.find((c) => c.path === "/bcnodes/downloader/start");
		expect(start?.body).toEqual({
			entries: [{ url: `${REPO}/${second}`, dir: "checkpoints", hf: true, civitai: false }],
		});
	});

	await test.step("a workflow opened while the dialog is open: its own dialog takes the place", async () => {
		await openWorkflow(comfy, a);
		await expect(dialogs(comfy)).toHaveCount(1);
		await expect(dialogs(comfy)).toContainText(first);
	});

	await test.step("Not now closes it and is remembered: the same workflow opened again asks nothing", async () => {
		await dialogs(comfy).getByRole("button", { name: "Not now" }).click();
		await expect(dialogs(comfy)).toHaveCount(0);
		const dismiss = calls.find((c) => c.path === "/bcnodes/downloader/dismiss");
		expect(isRecord(dismiss?.body) && typeof dismiss.body.key === "string").toBe(true);
		await openWorkflow(comfy, a);
		// An absence: no dialog comes, so there is no state to wait for; the window covers the first-open ask.
		await comfy.page.waitForTimeout(1500);
		await expect(dialogs(comfy)).toHaveCount(0);
	});
});

test("Auto Model Downloader: a running download hides into a bar at the bottom centre and opens again from it", async ({
	comfy,
	renderer,
}) => {
	const file = `hide_${renderer}.safetensors`;
	const pill = comfy.page.locator(".bcnodes-pill");
	// The server's answer to Download, as a started job: no file is fetched.
	await comfy.page.route("**/bcnodes/downloader/start", (route) =>
		route.fulfill({ json: { started: true, job: { id: "hide-job", running: true, count: 1, files: [file] } } }),
	);
	const send = (detail: Record<string, unknown>) =>
		comfy.page.evaluate((detail) => {
			const api: EventTarget | undefined = window.app?.api;
			api?.dispatchEvent(new CustomEvent("bcnodes.downloader", { detail }));
		}, detail);
	await openWorkflow(comfy, downloaderWorkflow([{ url: `${REPO}/${file}`, dir: "checkpoints", hf: false }]));
	await dialogs(comfy).getByRole("button", { name: "Download" }).click();

	await test.step("Hide frees the page; the bar shows the progress", async () => {
		await dialogs(comfy).getByRole("button", { name: "Hide" }).click();
		await expect(dialogs(comfy)).toBeHidden();
		await send({
			event: "progress",
			job: "hide-job",
			index: 0,
			count: 1,
			filename: file,
			downloaded: 50e6,
			total: 100e6,
		});
		await expect(pill).toHaveText("Downloading models · 0/1 done · 50%");
		const box = await pill.boundingBox();
		const width = comfy.page.viewportSize()?.width ?? 0;
		expect(box && Math.abs(box.x + box.width / 2 - width / 2)).toBeLessThanOrEqual(1);
	});

	await test.step("a click on the bar opens the dialog again, and the bar goes", async () => {
		await pill.click();
		await expect(dialogs(comfy)).toBeVisible();
		await expect(dialogs(comfy)).toContainText("50%");
		await expect(pill).toHaveCount(0);
	});

	await test.step("finished while hidden: the bar says so, and Done clears everything", async () => {
		await dialogs(comfy).getByRole("button", { name: "Hide" }).click();
		await send({ event: "done", job: "hide-job", count: 1, errors: [] });
		await expect(pill).toHaveText("Models downloaded (1/1)");
		await pill.click();
		await dialogs(comfy).getByRole("button", { name: "Done" }).click();
		await expect(dialogs(comfy)).toHaveCount(0);
		await expect(pill).toHaveCount(0);
	});
});

// A workflow whose loaders link their models in the node's own metadata, as ComfyUI's templates do.
function linkedWorkflow(loaders: { type: string; directory: string; name: string; url?: string }[]) {
	const base = downloaderWorkflow([]);
	return {
		...base,
		last_node_id: loaders.length,
		nodes: loaders.map(({ type, directory, name, url }, i) => ({
			...base.nodes[0],
			id: i + 1,
			type,
			pos: [300, 150 + 200 * i],
			properties: { "Node name for S&R": type, models: url ? [{ name, url, directory }] : [] },
			widgets_values: [name],
		})),
	};
}

test("Auto Model Downloader: a template's missing models are asked for and downloaded on the server", async ({
	comfy,
	renderer,
}) => {
	const calls = recordCalls(comfy.page, "/bcnodes/downloader/");
	const file = `linked_${renderer}.safetensors`;
	const vae = `linked_vae_${renderer}.safetensors`;
	const template = linkedWorkflow([
		{ type: "CheckpointLoaderSimple", directory: "checkpoints", name: file, url: `${REPO}/split/${file}` },
		{ type: "VAELoader", directory: "vae", name: vae, url: `${REPO}/split/${vae}` },
	]);
	const entry = (dir: string, name: string) => ({
		url: `${REPO}/split/${name}`,
		dir: `${dir}/${name}`,
		hf: false,
		civitai: false,
	});
	const asAsked = async () => {
		await expect(dialogs(comfy)).toHaveCount(1);
		await expect(dialogs(comfy)).toContainText(`${file}→ models/checkpoints`);
		await expect(dialogs(comfy)).toContainText(`${vae}→ models/vae`);
	};

	await test.step("no Auto Model Downloader in it: the dialog lists what is missing; Not now is remembered", async () => {
		await openWorkflow(comfy, template);
		await asAsked();
		await dialogs(comfy).getByRole("button", { name: "Not now" }).click();
		await openWorkflow(comfy, template);
		// An absence: no dialog comes, so there is no state to wait for; the window covers the first-open ask.
		await comfy.page.waitForTimeout(1500);
		await expect(dialogs(comfy)).toHaveCount(0);
	});

	await test.step("Extensions -> BCNodes -> Download Missing Models asks again", async () => {
		await comfy.page.evaluate(() => window.app?.extensionManager.command.execute("BCNodes.DownloadMissingModels"));
		await asAsked();
	});

	await test.step("Download sends the links to the server; the loaders' lists are read again at the end", async () => {
		await comfy.page.route("**/bcnodes/downloader/start", (route) =>
			route.fulfill({
				json: { started: true, job: { id: "linked-job", running: true, count: 2, files: [file, vae] } },
			}),
		);
		await dialogs(comfy).getByRole("button", { name: "Download" }).click();
		await expect(dialogs(comfy).getByRole("button", { name: "Hide" })).toBeVisible();
		expect(calls.find((c) => c.path === "/bcnodes/downloader/start")?.body).toEqual({
			entries: [entry("checkpoints", file), entry("vae", vae)],
		});
		const reread = comfy.page.waitForRequest((r) => new URL(r.url()).pathname === "/api/object_info");
		await comfy.page.evaluate(() => {
			const api: EventTarget | undefined = window.app?.api;
			const detail = { event: "done", job: "linked-job", count: 2, errors: [] };
			api?.dispatchEvent(new CustomEvent("bcnodes.downloader", { detail }));
		});
		await reread;
		await dialogs(comfy).getByRole("button", { name: "Done" }).click();
		await expect(dialogs(comfy)).toHaveCount(0);
	});
});

test("Auto Model Downloader: a linked model that is there, or one with no link, is not asked for", async ({
	comfy,
}) => {
	await openWorkflow(
		comfy,
		linkedWorkflow([
			{
				type: "LoraLoaderModelOnly",
				directory: "loras",
				name: "subject_a.safetensors",
				url: `${REPO}/subject_a.safetensors`,
			},
			{ type: "VAELoader", directory: "vae", name: "no_link.safetensors" },
		]),
	);
	// An absence: no dialog comes, so there is no state to wait for; the window covers the first-open ask.
	await comfy.page.waitForTimeout(1500);
	await expect(dialogs(comfy)).toHaveCount(0);
	await comfy.page.evaluate(() => window.app?.extensionManager.command.execute("BCNodes.DownloadMissingModels"));
	await expect(dialogs(comfy)).toContainText("No model with a download link is missing");
	await dialogs(comfy).getByRole("button", { name: "Close" }).click();
});

test("Auto Model Downloader: ComfyUI's own startup workflow is not asked for", async ({ comfy }) => {
	const { page } = comfy;
	await page.evaluate(() => {
		localStorage.clear();
		sessionStorage.clear();
	});
	await page.reload();
	await page.waitForFunction(() => {
		const workflow = window.app?.extensionManager?.workflow;
		return workflow && Reflect.get(workflow, "tabsRestored") === true;
	});
	// An absence: no dialog comes, so there is no state to wait for; the window covers the first-open ask.
	await page.waitForTimeout(1500);
	await expect(dialogs(comfy)).toHaveCount(0);
	// It does link models: asked by hand, they are listed.
	await page.evaluate(() => window.app?.extensionManager.command.execute("BCNodes.DownloadMissingModels"));
	await expect(dialogs(comfy)).toContainText("→ models/");
	await dialogs(comfy).getByRole("button", { name: "Not now" }).click();
});
