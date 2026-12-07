// Claude Chat (docs/guide/lm.md, Claude Chat): the Claude tab of the left sidebar. `— new chat —` starts a session with the
// first message, with the settings picked before it; Enter sends, Shift+Enter starts a new line; an image is picked
// with Image. A turn that ends without an answer is not saved: its text and images come back to the input and the
// error shows in the panel. Here the server has no API key, so the turn ends with that error before any request
// leaves (nothing reaches Anthropic). A session's setting changes on the server; Delete, pressed twice, removes it.
import { expect, test } from "./fixtures.ts";
import { isRecord, recordCalls } from "./group_c.ts";

// A 1 x 1 PNG, as a picked file.
const PNG = Buffer.from(
	"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
	"base64",
);

test("Claude Chat: a first message starts a session; a turn that fails is not saved", async ({ comfy, renderer }) => {
	// The server's first turn imports the Anthropic SDK before it finds no key: on a busy machine that alone takes
	// minutes.
	test.setTimeout(360_000);
	const { page } = comfy;
	const calls = recordCalls(page, "/bcnodes/claude/chats");
	await page.locator("[data-testid=bcnodes-claude-chat-tab-button]").click();
	const panel = page.locator(".bc-chat");
	const pick = panel.locator(".row select").first();
	const input = panel.locator("textarea.input");
	const remove = panel.getByRole("button", { name: /^(Delete|Sure\?)$/ });
	const settings = panel.locator("details.settings");

	await test.step("— new chat — starts from the server's defaults", async () => {
		const options: unknown = await (await page.request.get("/api/bcnodes/claude/chats")).json();
		if (!isRecord(options) || !Array.isArray(options.models)) throw new Error("the chat route gave no options");
		// The panel opens on the session changed last, if there is one.
		await expect(pick).toBeVisible();
		await pick.selectOption({ label: "— new chat —" });
		await expect(pick.locator("option:checked")).toHaveText("— new chat —");
		await expect(remove).toBeDisabled();
		await expect(settings.locator("summary")).toHaveText(`Settings — ${String(options.models[0])}, effort high`);
		await expect(panel.locator(".messages")).toContainText("Ask Claude anything");
	});

	await test.step("a setting picked before the first message changes nothing on the server", async () => {
		await settings.locator("summary").click();
		await settings.locator("select").nth(1).selectOption("low");
		await expect(settings.locator("summary")).toContainText("effort low");
		expect(calls.filter((c) => c.method === "POST")).toEqual([]);
	});

	const text = `Hello from ${renderer}`;

	await test.step("Image picks an image; Shift+Enter starts a new line", async () => {
		const chooser = page.waitForEvent("filechooser");
		await panel.getByRole("button", { name: "Image" }).click();
		await (await chooser).setFiles({ name: "dot.png", mimeType: "image/png", buffer: PNG });
		await expect(panel.locator(".thumbs img")).toHaveCount(1);
		await input.click();
		await page.keyboard.type("first line");
		await page.keyboard.press("Shift+Enter");
		await page.keyboard.type("second line");
		await expect(input).toHaveValue("first line\nsecond line");
		expect(calls.filter((c) => c.path.endsWith("/send"))).toEqual([]);
		await input.fill(text);
	});

	await test.step("Enter sends: the session is made with the settings, the turn fails, its text and image come back", async () => {
		await input.press("Enter");
		await expect(panel.locator(".msg.error")).toContainText("no Anthropic API key", { timeout: 300_000 });
		await expect(input).toHaveValue(text);
		await expect(panel.locator(".thumbs img")).toHaveCount(1);
		const create = calls.find((c) => c.method === "POST" && c.path === "/bcnodes/claude/chats");
		expect(create?.body).toEqual({ model: "Opus 5.5", effort: "low", max_tokens: 64000, system: "" });
		const send = calls.find((c) => c.path.endsWith("/send"));
		expect(send?.body).toEqual({ text, images: [{ media_type: "image/png", data: PNG.toString("base64") }] });
	});

	const id = /\/bcnodes\/claude\/chats\/([0-9a-f]+)\/send$/.exec(
		calls.find((c) => c.path.endsWith("/send"))?.path ?? "",
	)?.[1];
	if (!id) throw new Error("no session was made");

	await test.step("nothing of the turn was saved; the session is picked in the list", async () => {
		const session: unknown = await (await page.request.get(`/api/bcnodes/claude/chats/${id}`)).json();
		expect(isRecord(session) && session.messages).toEqual([]);
		await expect(pick).toHaveValue(id);
		await expect(pick.locator("option:checked")).toContainText("New chat (");
		await expect(remove).toBeEnabled();
	});

	await test.step("a setting of the session changes on the server", async () => {
		await settings.locator("select").nth(1).selectOption("max");
		await expect(settings.locator("summary")).toContainText("effort max", { timeout: 15_000 });
		expect(calls.at(-2)).toEqual({ method: "POST", path: `/bcnodes/claude/chats/${id}`, body: { effort: "max" } });
	});

	await test.step("Delete, pressed twice, removes the session", async () => {
		await remove.click();
		await expect(remove).toHaveText("Sure?");
		await remove.click();
		await expect(pick.locator("option:checked")).toHaveText("— new chat —");
		await expect(pick.locator(`option[value="${id}"]`)).toHaveCount(0);
		const gone = await page.request.get(`/api/bcnodes/claude/chats/${id}`);
		expect(gone.status()).toBe(400);
	});
});
