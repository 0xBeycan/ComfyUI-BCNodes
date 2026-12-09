// Save Image (docs/guide/image.md): the images a run saves are listed in the queue / history gallery (the node's ui.images)
// but never drawn under the node, so the node keeps the size it was given, in both renderers.
import { type Comfy, expect, type NodeId, test } from "./fixtures.ts";
import { outputOf, run } from "./group_c.ts";

// The node's size, and whether an image is drawn under it: on the node canvas the frontend's image preview widget,
// in Vue nodes an image element in the node.
const looks = (comfy: Comfy, id: NodeId) =>
	comfy.page.evaluate((id) => {
		const node = window.app?.graph.getNodeById(id);
		if (!node) throw new Error(`no node ${id}`);
		const element = document.querySelector(`[data-node-id="${id}"]`);
		const box = element?.getBoundingClientRect();
		return {
			size: [node.size[0], node.size[1]],
			element: box ? [Math.round(box.width), Math.round(box.height)] : null,
			preview: (node.widgets ?? []).some((w) => w.name === "$$canvas-image-preview"),
			images: element ? element.querySelectorAll("img").length : 0,
		};
	}, id);

test("Save Image lists its images in the gallery and draws none under the node", async ({ comfy }) => {
	const source = await comfy.addNode("EmptyImage", [60, 120]);
	const save = await comfy.addNode("BC_SaveImage", [460, 120]);
	await comfy.connect(source, 0, save, 0);
	const before = await looks(comfy, save);

	const result = await run(comfy);
	expect(result.status).toBe("success");
	const { images } = outputOf(result, save);
	expect(Array.isArray(images) && images.length, "the saved image is listed for the gallery").toBe(1);

	// An absence: the node draws nothing, so there is no state to wait for; the window covers the frontend's
	// handling of the run's output.
	await comfy.page.waitForTimeout(1000);
	expect(await looks(comfy, save)).toEqual({ ...before, preview: false, images: 0 });
});
