import { app } from "../../../scripts/app.js";
import { after, afterChange, see, widget } from "./edited_fields.js";
export const PRESETS = {
    turbo: { steps: 8, cfg: 1.0 }, // Krea 2 Turbo
    raw: { steps: 52, cfg: 4.5 }, // Krea 2 Raw: the official guidance 3.5 as ComfyUI's cfg (1 + guidance)
};
// Writes the selected preset's steps and cfg into their widgets.
export function fillPreset(node) {
    const preset = widget(node, "preset")?.value;
    const values = typeof preset === "string" ? PRESETS[preset] : undefined;
    if (!values)
        return;
    for (const [name, value] of Object.entries(values)) {
        const w = widget(node, name);
        if (w)
            w.value = value;
    }
    node.setDirtyCanvas?.(true, false);
}
app.registerExtension({
    name: "BCNodes.Krea2Sampler",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "BC_Krea2Sampler")
            return;
        const proto = nodeType.prototype;
        after(proto, "onNodeCreated", function () {
            afterChange(widget(this, "preset"), () => fillPreset(this));
        });
        // a loaded preset is the one last seen, so loading fills nothing
        after(proto, "onConfigure", function (_info) {
            see(widget(this, "preset"));
        });
    },
});
