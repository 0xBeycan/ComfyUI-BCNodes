import { app } from "../../../scripts/app.js";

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

app.registerExtension({
	name: "BCNodes.SaveImageWithCaption",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function (...args) {
			const r = onNodeCreated?.apply(this, args);
			const widget = this.widgets?.find((w) => w.name === "filename_prefix");
			const applyTextReplacements = window.comfyAPI?.utils?.applyTextReplacements;
			if (widget && applyTextReplacements)
				widget.serializeValue = () =>
					String(widget.value).replace(PATTERN, (match, name) => (SERVER.has(name) ? match : applyTextReplacements(app, match)));
			else console.warn("[BCNodes] Save Image With Caption: this frontend has no applyTextReplacements; %date:...% and %Node.widget% are saved as typed");
			return r;
		};
	},
});
