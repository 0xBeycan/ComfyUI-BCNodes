import { app } from "../../../scripts/app.js";
import { growInputs } from "./grow_inputs.js";
import { tokenField } from "./token_field.js";
// Claude (nodes/claude.py): the growing image slots (image_1, image_2, ..., grow_inputs.js) and the Anthropic API
// key in ComfyUI's settings (BCNodes -> Claude), kept in the pack's token store (token_field.js).
app.registerExtension({
    name: "BCNodes.Claude",
    settings: [
        {
            id: "BCNodes.Claude.APIKey",
            category: ["BCNodes", "Claude", "API key"],
            name: "Anthropic API key (Claude node)",
            tooltip: "A Claude Console API key for the Claude node. Kept on the ComfyUI server (user/BCNodes), never in a workflow or the settings file, and never shown again: the field only says whether one is saved. Clear removes it.",
            type: () => tokenField("anthropic", "sk-ant-..."),
            defaultValue: "",
        },
    ],
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "BC_Claude")
            return;
        growInputs(nodeType, { prefix: "image_", type: "IMAGE", min: 1 });
    },
});
