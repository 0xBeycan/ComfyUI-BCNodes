import { callJson } from "./bcnodes_api.js";
import { errorText, prop } from "./narrow.js";
// A token's field in ComfyUI's settings (Claude's API key, the downloader's Hugging Face and Civitai tokens). The
// token goes to the pack's token store (libs/download.py, user/BCNodes/downloader_tokens.json) through the
// downloader's token route, which answers only whether a token is stored, never the token. The setting renders this
// field and never calls the settings setter, so the token is not written into ComfyUI's settings file either.
// Not an extension: it only exports.
const TOKENS = "/bcnodes/downloader/tokens";
// What an empty token box shows while its token is stored.
export const SAVED = "••••••••";
function button(text, onClick) {
    const b = document.createElement("button");
    b.textContent = text;
    b.style.cssText =
        "padding:4px 10px;border-radius:4px;border:1px solid #555;background:#333;color:#ddd;cursor:pointer";
    b.onclick = onClick;
    return b;
}
// `service`: its key in the token store. `save` stores {service: token} ("" removes it) and gives the route's answer.
export function tokenField(service, placeholder, save = (update) => callJson(TOKENS, update)) {
    const box = document.createElement("div");
    box.style.cssText = "display:flex;gap:6px;align-items:center;flex-wrap:wrap";
    const input = document.createElement("input");
    input.type = "password";
    input.autocomplete = "off";
    input.placeholder = placeholder;
    input.style.cssText =
        "flex:1;min-width:180px;padding:4px 6px;border-radius:4px;border:1px solid #555;background:#1a1a1a;color:#ddd";
    const status = document.createElement("span");
    status.style.cssText = "font-size:12px;opacity:0.8";
    const show = (answer) => {
        const stored = !!prop(prop(answer, "tokens"), service);
        status.textContent = stored ? "saved" : "not set";
        input.placeholder = stored ? SAVED : placeholder;
    };
    const send = async (value) => {
        try {
            show(await save({ [service]: value }));
            input.value = "";
        }
        catch (e) {
            status.textContent = `not saved: ${errorText(e)}`;
        }
    };
    box.append(input, button("Save", () => {
        const value = input.value.trim();
        if (value)
            void send(value);
    }), button("Clear", () => void send("")), status);
    callJson(TOKENS)
        .then(show)
        .catch((e) => (status.textContent = `unknown: ${errorText(e)}`));
    return box;
}
