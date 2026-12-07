import type { ComfyApp, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { after, widget } from "./edited_fields.js";
import { prop, text } from "./narrow.js";

// Save Image With Caption — `filename_prefix` gets the frontend's text replacements when the prompt
// is queued (%date:yyyy-MM-dd%, %Empty Latent Image.width%), as ComfyUI's own Save Image does; the
// frontend applies them by itself only to its core save nodes. The server fills in the rest
// (%year% ... %second%, %width%, %height%, %batch_num%): those are left to it, never handed to the
// frontend's replacement, which logs a warning for each pattern it does not know.

const NODE_TYPE = "BC_SaveImageWithCaption";
// the patterns the server fills in (folder_paths.get_save_image_path, pipelines/save_image.BATCH_NUM)
const SERVER = new Set(["year", "month", "day", "hour", "minute", "second", "width", "height", "batch_num"]);
// the frontend's own pattern: every %...% pair, in order
const PATTERN = /%([^%]+)%/g;

type Replace = (app: ComfyApp, value: string) => unknown;

// Any function can be called with any arguments; what it returns is not known.
function isReplace(value: unknown): value is Replace {
	return typeof value === "function";
}

// The frontend's applyTextReplacements(app, value), which only its module shim (window.comfyAPI.utils) holds, at
// run time.
function textReplacements(): Replace | undefined {
	const shim: unknown = "comfyAPI" in window ? window.comfyAPI : undefined;
	const fn = prop(prop(shim, "utils"), "applyTextReplacements");
	return isReplace(fn) ? fn : undefined;
}

app.registerExtension({
	name: "BCNodes.SaveImageWithCaption",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;

		after(nodeType.prototype, "onNodeCreated", function (this: LGraphNode) {
			const prefix = widget(this, "filename_prefix");
			const applyTextReplacements = textReplacements();
			if (prefix && applyTextReplacements)
				prefix.serializeValue = () =>
					text(prefix.value).replace(PATTERN, (match, name: string) =>
						SERVER.has(name) ? match : text(applyTextReplacements(app, match)),
					);
			else
				console.warn(
					"[BCNodes] Save Image With Caption: this frontend has no applyTextReplacements; %date:...% and %Node.widget% are saved as typed",
				);
		});
	},
});
