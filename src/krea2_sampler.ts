import type { ISerialisedNode, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { after, afterChange, see, widget } from "./edited_fields.js";

// Krea 2 Sampler — the frontend half of nodes/krea2_sampler.py. A user change of `preset` fills steps and cfg with
// that preset's values; the backend always samples with steps and cfg, whatever the preset says. Never on load: a
// saved workflow's steps and cfg come back as saved.

type Preset = { steps: number; cfg: number };

export const PRESETS: Readonly<Record<string, Preset>> = {
	turbo: { steps: 8, cfg: 1.0 }, // Krea 2 Turbo
	raw: { steps: 52, cfg: 4.5 }, // Krea 2 Raw: the official guidance 3.5 as ComfyUI's cfg (1 + guidance)
};

// Writes the selected preset's steps and cfg into their widgets.
export function fillPreset(node: LGraphNode): void {
	const preset = widget(node, "preset")?.value;
	const values = typeof preset === "string" ? PRESETS[preset] : undefined;
	if (!values) return;
	for (const [name, value] of Object.entries(values)) {
		const w = widget(node, name);
		if (w) w.value = value;
	}
	node.setDirtyCanvas?.(true, false);
}

app.registerExtension({
	name: "BCNodes.Krea2Sampler",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== "BC_Krea2Sampler") return;
		const proto = nodeType.prototype;
		after(proto, "onNodeCreated", function (this: LGraphNode) {
			afterChange(widget(this, "preset"), () => fillPreset(this));
		});
		// a loaded preset is the one last seen, so loading fills nothing
		after(proto, "onConfigure", function (this: LGraphNode, _info: ISerialisedNode) {
			see(widget(this, "preset"));
		});
	},
});
