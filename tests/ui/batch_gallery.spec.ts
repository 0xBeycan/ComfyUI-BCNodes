// Batch Gallery, fed its output as a run feeds it ({gallery, batch}, nodes/image_comparer.py). A click picks an image
// or drops it, in the order clicked; `selected` holds the picks and their batch and reaches the prompt and the saved
// workflow, the gallery itself neither. The large view steps, picks and closes by key. Another batch drops the picks.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { executed, pageErrors } from "./group_b.ts";

const output = (batch: string, count: number) => ({
	gallery: Array.from({ length: count }, (_, i) => ({
		filename: `gallery_${i}.png`,
		subfolder: "",
		type: "temp" as const,
	})),
	batch: [batch],
});

const selected = async (comfy: Comfy, id: NodeId) => (await comfy.apiPrompt())[id]?.inputs;

test("Batch Gallery", async ({ comfy, page }) => {
	const errors = pageErrors(page);
	await page.route(/\/view\?.*gallery_/, (route) =>
		route.fulfill({
			contentType: "image/svg+xml",
			body: '<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" fill="green"/></svg>',
		}),
	);
	const id = await comfy.addNode("BC_BatchGallery", [300, 150]);
	const items = page.locator(".bcn-gallery-item");
	const area = page.locator(".bcn-gallery-area");
	const look = (e: Element) => [getComputedStyle(e).backgroundColor, getComputedStyle(e, "::before").content];
	// the comparers' empty state: a dark area with the message in it
	expect(await area.evaluate(look)).toEqual(["rgb(17, 17, 17)", '"run the workflow to see the images"']);
	await expect(page.getByTitle("Clear the picks")).toBeHidden();
	if (process.env.GALLERY_SHOT) await page.screenshot({ path: `${process.env.GALLERY_SHOT}-empty.png` });

	await test.step("a click picks in order, a second click drops", async () => {
		await executed(comfy, id, output("aa11", 5));
		await expect(items).toHaveCount(5);
		for (const i of [2, 0, 1]) await items.nth(i).click();
		await items.nth(0).click();
		await expect(page.getByText("2 of 5 picked")).toBeVisible();
		await expect(items.nth(1).locator(".badge")).toHaveText("2");
		expect(await selected(comfy, id)).toEqual({ selected: "3, 2 @aa11" });
		if (process.env.GALLERY_SHOT) await page.screenshot({ path: `${process.env.GALLERY_SHOT}-picked.png` });
	});

	await test.step("the large view steps, picks and closes by key", async () => {
		await items.nth(3).hover();
		await items.nth(3).getByRole("button").click();
		const viewer = page.locator(".bcn-gallery-viewer");
		await expect(viewer).toContainText("4 / 5");
		await expect(viewer).toBeFocused();
		await page.keyboard.press("ArrowRight");
		await page.keyboard.press("Space");
		await expect(viewer).toContainText("Picked (3)");
		await expect(viewer).toContainText("5 / 5");
		await page.keyboard.press("Escape");
		await expect(viewer).toHaveCount(0);
		expect(await selected(comfy, id)).toEqual({ selected: "3, 2, 5 @aa11" });
	});

	await test.step("the large view's buttons do the same", async () => {
		await items.nth(3).hover();
		await items.nth(3).getByRole("button").click();
		const viewer = page.locator(".bcn-gallery-viewer");
		await viewer.getByTitle("Next image").click();
		await expect(viewer).toContainText("Picked (3)");
		await viewer.getByTitle("Previous image").click();
		await expect(viewer).toContainText("4 / 5");
		await viewer.getByTitle("Pick (Space)").click();
		await expect(viewer).toContainText("Picked (4)");
		await viewer.getByTitle("Pick (Space)").click();
		await expect(viewer).not.toContainText("Picked");
		await viewer.getByTitle("Close (Esc)").click();
		await expect(viewer).toHaveCount(0);
	});

	await test.step("the picks are saved with the workflow", async () => {
		await comfy.saveAndLoad();
		expect(await selected(comfy, id)).toEqual({ selected: "3, 2, 5 @aa11" });
	});

	await test.step("the same batch keeps the picks, another drops them, Clear empties", async () => {
		await executed(comfy, id, output("aa11", 5));
		await expect(page.getByText("3 of 5 picked")).toBeVisible();
		await executed(comfy, id, output("bb22", 4));
		await expect(page.getByText("0 of 4 picked")).toBeVisible();
		expect(await selected(comfy, id)).toEqual({ selected: "" });
		await items.nth(0).click();
		await page.getByTitle("Clear the picks").click();
		expect(await selected(comfy, id)).toEqual({ selected: "" });
	});

	await test.step("the preselected images show as picked until others are", async () => {
		await executed(comfy, id, { ...output("cc33", 5), preselected: ["2, 4"] });
		await expect(page.getByText("2 of 5 picked")).toBeVisible();
		await expect(items.nth(3).locator(".badge")).toHaveText("2");
		expect(await selected(comfy, id)).toEqual({ selected: "" });
		await items.nth(1).click();
		expect(await selected(comfy, id)).toEqual({ selected: "4 @cc33" });
	});
	expect(errors).toEqual([]);
	expect(comfy.errors).toEqual([]);
});
