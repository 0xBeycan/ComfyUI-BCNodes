import { app } from "../../../scripts/app.js";

// Save Image With Caption — `filename_prefix` gets the frontend's text replacements when the prompt
// is queued (%date:yyyy-MM-dd%, %Empty Latent Image.width%), as ComfyUI's own Save Image does; the
// frontend applies them by itself only to its core save nodes. The server fills in the rest
// (%year% ... %second%, %width%, %height%, %batch_num%). Frontend 1.59.15 has no public text replacement:
// its core save nodes use the internal utils/searchAndReplace, and window.comfyAPI.utils keeps this one for
// extensions (scripts/utils.ts, marked deprecated there, with no notice at run time).

const NODE_TYPE = "BC_SaveImageWithCaption";

app.registerExtension({
	name: "BCNodes.SaveImageWithCaption",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== NODE_TYPE) return;

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function (...args) {
			const r = onNodeCreated?.apply(this, args);
			const widget = this.widgets?.find((w) => w.name === "filename_prefix");
			const { applyTextReplacements } = window.comfyAPI.utils;
			if (widget) widget.serializeValue = () => applyTextReplacements(app, widget.value);
			return r;
		};
	},
});
