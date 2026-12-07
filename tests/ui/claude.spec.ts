// Claude: the image inputs grow (image_1, image_2, ...: connecting the last adds the next, disconnecting one in the
// middle closes the gap), and the Anthropic API key is set in Settings -> BCNodes -> Claude: Save stores it on the
// ComfyUI server (the downloader's token route, which only answers whether a key is stored), Clear removes it, the
// field only says whether one is saved, and the key never reaches ComfyUI's settings.
import { expect, test } from "./fixtures.ts";

const KEY = "sk-ant-placeholder-key";

test("Claude's image inputs grow and shrink", async ({ comfy }) => {
	const a = await comfy.addNode("EmptyImage", [60, 120]);
	const b = await comfy.addNode("EmptyImage", [60, 460]);
	const claude = await comfy.addNode("BC_Claude", [600, 120]);
	const images = async () => (await comfy.inputs(claude)).filter((i) => /^image_\d+$/.test(i.name));
	const index = async (name: string) => (await comfy.inputs(claude)).findIndex((i) => i.name === name);
	expect((await images()).map((i) => [i.name, i.linked])).toEqual([["image_1", false]]);

	await comfy.connect(a, 0, claude, await index("image_1"));
	await comfy.connect(b, 0, claude, await index("image_2"));
	expect((await images()).map((i) => [i.name, i.type, i.linked])).toEqual([
		["image_1", "IMAGE", true],
		["image_2", "IMAGE", true],
		["image_3", "IMAGE", false],
	]);

	await comfy.disconnect(claude, await index("image_1"));
	expect((await images()).map((i) => [i.name, i.linked])).toEqual([
		["image_1", true],
		["image_2", false],
	]);
	expect((await comfy.apiPrompt())[claude]?.inputs.image_1).toEqual([String(b), 0]);

	await comfy.saveAndLoad();
	expect((await images()).map((i) => [i.name, i.linked])).toEqual([
		["image_1", true],
		["image_2", false],
	]);
});

test("Claude's API key is saved on the server from Settings", async ({ comfy }) => {
	const stored = async () => {
		const response = await comfy.page.request.get("/bcnodes/downloader/tokens");
		const body: unknown = await response.json();
		return body;
	};
	// No key stored before the test (the test server is shared by both renderers' runs).
	await comfy.page.request.post("/bcnodes/downloader/tokens", { data: { anthropic: "" } });
	expect(await stored()).toEqual({ tokens: expect.objectContaining({ anthropic: false }) });

	await comfy.page.keyboard.press("Control+,");
	const dialog = comfy.page.getByRole("dialog");
	await dialog.getByPlaceholder(/search/i).fill("Anthropic API key");
	const field = dialog.getByPlaceholder("sk-ant-...");
	await field.waitFor();
	const box = field.locator("xpath=..");
	const status = box.locator("span");
	await expect(status).toHaveText("not set");

	await field.fill(KEY);
	await box.getByRole("button", { name: "Save", exact: true }).click();
	await expect(status).toHaveText("saved");
	await expect(field).toHaveValue("");
	expect(await stored()).toEqual({ tokens: expect.objectContaining({ anthropic: true }) });
	const settings = await comfy.page.request.get("/api/settings");
	expect(await settings.text()).not.toContain(KEY);

	await box.getByRole("button", { name: "Clear", exact: true }).click();
	await expect(status).toHaveText("not set");
	expect(await stored()).toEqual({ tokens: expect.objectContaining({ anthropic: false }) });
});
