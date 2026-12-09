// Save Image With Caption (docs/guide/image.md): `filename_prefix` gets the frontend's text replacements when the workflow is
// queued (%date:...%, %Node.widget%), as ComfyUI's own Save Image's does, and the server fills in the rest (%year%,
// ...); the saved workflow keeps the prefix as typed.
import { expect, test } from "./fixtures.ts";
import { run, savedValues, sentInputs, typeInto } from "./group_c.ts";

test("Save Image With Caption fills in its filename_prefix as ComfyUI's Save Image does", async ({
	comfy,
	renderer,
}) => {
	const typed = `%date:yyyy-MM-dd%/${renderer}_%EmptyImage.width%_%year%`;
	const source = await comfy.addNode("EmptyImage", [60, 120]);
	const caption = await comfy.addNode("BC_SaveImageWithCaption", [460, 120]);
	const core = await comfy.addNode("SaveImage", [460, 520]);
	await comfy.connect(source, 0, caption, 0);
	await comfy.connect(source, 0, core, 0);
	await typeInto(comfy, caption, "filename_prefix", typed);
	await typeInto(comfy, core, "filename_prefix", typed);

	const result = await run(comfy);
	expect(result.status).toBe("success");
	const corePrefix = sentInputs(result, core).filename_prefix;
	expect(typeof corePrefix).toBe("string");
	expect(sentInputs(result, caption).filename_prefix).toBe(corePrefix);

	// The server filled in %year%: the image is in the output folder under the name the frontend's replacements made.
	const [folder, name] = String(corePrefix).split("/");
	const year = String(new Date().getFullYear());
	const file = `${name?.replace("%year%", year)}_00001_.png`;
	const view = await comfy.page.request.get(
		`/api/view?type=output&subfolder=${encodeURIComponent(folder ?? "")}&filename=${encodeURIComponent(file)}`,
	);
	expect(view.ok(), `${folder}/${file} saved`).toBe(true);

	expect((await savedValues(comfy, caption))[0]).toBe(typed);
});
