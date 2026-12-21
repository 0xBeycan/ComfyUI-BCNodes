import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { callJson } from "./bcnodes_api.js";
import { after, widget } from "./edited_fields.js";
import { errorText, isRecord, isString, list, num, prop, str, text } from "./narrow.js";
import { SAVED, tokenField } from "./token_field.js";
// Auto Model Downloader — the frontend half of nodes/downloader.py.
//
// On the node: two token boxes (Hugging Face, Civitai), one line per model
// (URL + directory under models/ + "token required"), an "Add line" /
// "Remove last line" pair, a download button whose label follows the state of
// the files on disk, and a status row. The lines are UI only; their content
// lives in the hidden `entries` widget as JSON, which is what gets saved with
// the workflow and sent to the backend. Tokens are saved on the server, one of
// each for every workflow, from the node, the dialog or ComfyUI's settings
// (BCNodes -> Downloads), and never written back into the UI or the workflow: a
// box whose token is saved shows dots.
//
// On first open of a workflow whose models are missing, one modal asks to
// download them (progress bars inside; Hide puts it away into a bar at the bottom
// centre that opens it again): the models of the workflow's downloader nodes and
// the ones its own metadata links, as ComfyUI's templates do. The answer is
// remembered server side; the command (Extensions -> BCNodes) asks again.
// Downloads started from the node button report to the console and to the
// node's status row instead, and end with a small "done" modal. A queued run
// of the node that fetched files refreshes every node ("downloaded").
const NODE_TYPE = "BC_AutoModelDownloader";
const ENTRIES = "entries";
const EVENT = "bcnodes.downloader";
const COMMAND = "BCNodes.DownloadMissingModels";
const LINE_RE = /^(model|dir|hf|civitai)_(\d+)$/;
const LINE_KEYS = ["model", "dir", "hf", "civitai"];
const SERVICES = [
    { id: "huggingface", name: "Hugging Face", widget: "hf_token", label: "HF token" },
    { id: "civitai", name: "Civitai", widget: "civitai_token", label: "Civitai token" },
];
function tokensOf(value) {
    if (!isRecord(value))
        return null;
    const tokens = {};
    for (const [service, present] of Object.entries(value))
        tokens[service] = !!present;
    return tokens;
}
function infoOf(data) {
    const missingTokens = {};
    const needs = prop(data, "missing_tokens");
    if (isRecord(needs))
        for (const [service, files] of Object.entries(needs))
            missingTokens[service] = Array.isArray(files) ? files.filter(isString) : [];
    return {
        items: list(data, "items").map((i) => ({
            url: str(i, "url") ?? "",
            dir: str(i, "dir") ?? "",
            filename: str(i, "filename") ?? "",
            exists: !!prop(i, "exists"),
            hf: !!prop(i, "hf"),
            civitai: !!prop(i, "civitai"),
            error: str(i, "error") ?? "",
        })),
        key: str(data, "key") ?? "",
        seen: !!prop(data, "seen"),
        missing: num(data, "missing") ?? 0,
        tokens: tokensOf(prop(data, "tokens")),
        missingTokens,
        aria2: !!prop(data, "aria2"),
        running: !!prop(prop(data, "job"), "running"),
    };
}
function startOf(data) {
    const job = prop(data, "job");
    return {
        started: !!prop(data, "started"),
        running: !!prop(job, "running"),
        id: str(job, "id") ?? "",
        count: num(job, "count") ?? 0,
        files: list(job, "files").filter(isString),
    };
}
// ---------------------------------------------------------------------------
// Backend
// ---------------------------------------------------------------------------
function call(route, body) {
    return callJson(`/bcnodes/downloader/${route}`, body);
}
// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------
function allGraphs() {
    const root = app.rootGraph ?? app.graph?.rootGraph ?? app.graph;
    if (!root)
        return [];
    const graphs = [root];
    if (root.subgraphs?.values)
        for (const sg of root.subgraphs.values())
            graphs.push(sg);
    return graphs;
}
function downloaderNodes() {
    const nodes = [];
    for (const g of allGraphs()) {
        for (const n of g.nodes ?? g._nodes ?? [])
            if (n.type === NODE_TYPE)
                nodes.push(n);
    }
    return nodes;
}
// The node's lines as `entries` holds them, sent to the routes as they are (an older line's `token` flag included).
function nodeEntries(node) {
    const w = widget(node, ENTRIES);
    try {
        const data = JSON.parse(text(w?.value || "[]"));
        return Array.isArray(data)
            ? data.filter(isRecord).filter((e) => str(e, "url")?.trim() || str(e, "dir")?.trim())
            : [];
    }
    catch {
        return [];
    }
}
function mergeEntries(nodes) {
    const seen = new Set();
    const out = [];
    for (const n of nodes) {
        for (const e of nodeEntries(n)) {
            const url = str(e, "url")?.trim();
            const dir = str(e, "dir")?.trim();
            const key = `${url}\n${dir}`;
            if (seen.has(key))
                continue;
            seen.add(key);
            out.push({ url: url ?? "", dir: dir ?? "", hf: !!e.hf, civitai: !!e.civitai });
        }
    }
    return out;
}
// The models the workflow's own metadata links (a template's) and the frontend finds missing, as entries.
async function workflowModels() {
    try {
        const { missingModels } = await app.refreshMissingModels({ silent: true, reloadDefs: false });
        return missingModels.map((m) => ({ url: m.url, dir: `${m.directory}/${m.name}`, hf: false, civitai: false }));
    }
    catch (e) {
        console.warn("[BCNodes] the workflow's own model list could not be read:", e);
        return [];
    }
}
// The file an entry lands in: `dir` when it names the file, else the URL's name in it (resolve_entry, in Python).
function fileOf(e) {
    return /\.\w+$/.test(e.dir) ? e.dir : `${e.dir}/${e.url.split(/[?#]/)[0]?.split("/").pop() ?? ""}`;
}
// Every model the workflow on the canvas needs: its downloader nodes' lines, then (`withLinked`) the ones its metadata
// links that no line downloads.
async function neededModels(withLinked) {
    const lines = mergeEntries(downloaderNodes());
    if (!withLinked)
        return lines;
    const files = new Set(lines.map(fileOf));
    const linked = (await workflowModels()).filter((e) => !files.has(fileOf(e)) && files.add(fileOf(e)));
    return [...lines, ...linked];
}
const bcs = new WeakMap();
function uiOnly(widget) {
    widget.serialize = false; // not in widgets_values
    widget.options = widget.options ?? {};
    widget.options.serialize = false; // not in the prompt
    return widget;
}
// A display-only text row. `disabled` would hide the value in current
// frontends, so the click is swallowed instead (onClick: the frontend's widget classes, not their interface).
function readOnly(widget) {
    Object.assign(widget, { onClick: () => { } });
    widget.mouse = () => true;
    return widget;
}
function hideWidget(widget) {
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
}
function lineWidgets(node) {
    const lines = new Map();
    for (const w of node.widgets ?? []) {
        const m = LINE_RE.exec(w.name ?? "");
        const key = LINE_KEYS.find((k) => k === m?.[1]);
        const n = m?.[2];
        if (!key || n === undefined)
            continue;
        const line = lines.get(n) ?? {};
        line[key] = w;
        lines.set(n, line);
    }
    return [...lines.entries()].sort((a, b) => Number(a[0]) - Number(b[0])).map(([, l]) => l);
}
function syncEntries(node) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    const entries = lineWidgets(node)
        .map((l) => ({
        url: text(l.model?.value ?? "").trim(),
        dir: text(l.dir?.value ?? "").trim(),
        hf: !!l.hf?.value,
        civitai: !!l.civitai?.value,
    }))
        .filter((e) => e.url || e.dir);
    bc.entries.value = JSON.stringify(entries);
    scheduleRefresh(node);
}
function addLine(node, model = "", dir = "", hf = false, civitai = false) {
    const n = lineWidgets(node).length + 1;
    const modelW = uiOnly(node.addWidget("text", `model_${n}`, model, () => syncEntries(node), {}));
    const dirW = uiOnly(node.addWidget("text", `dir_${n}`, dir, () => syncEntries(node), {}));
    const hfW = uiOnly(node.addWidget("toggle", `hf_${n}`, !!hf, () => syncEntries(node), { on: "yes", off: "no" }));
    const civW = uiOnly(node.addWidget("toggle", `civitai_${n}`, !!civitai, () => syncEntries(node), { on: "yes", off: "no" }));
    modelW.options.placeholder = "https://huggingface.co/owner/repo/resolve/main/model.safetensors";
    dirW.options.placeholder = "diffusion_models";
    hfW.label = "HF token needed?";
    civW.label = "Civitai token needed?";
    reorder(node);
}
function removeLastLine(node) {
    const lines = lineWidgets(node);
    if (lines.length <= 1)
        return;
    const last = lines[lines.length - 1];
    for (const w of [last?.model, last?.dir, last?.hf, last?.civitai])
        if (w)
            node.removeWidget(w);
    reorder(node);
    syncEntries(node);
}
// Through the frontend's removeWidget: it also drops the widget's value from the frontend's widget store, where a
// line added later under the same name would otherwise find the removed line's value.
function clearLines(node) {
    for (const w of (node.widgets ?? []).filter((w) => LINE_RE.test(w.name ?? "")))
        node.removeWidget(w);
}
// In place: the frontend may hold a reference to the widgets array.
function replaceWidgets(node, widgets) {
    node.widgets?.splice(0, node.widgets.length, ...widgets);
}
// entries (hidden), lines..., then the controls — and the size follows.
function reorder(node) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    const { entries, tokens, controls } = bc;
    const lines = lineWidgets(node).flatMap((l) => [l.model, l.dir, l.hf, l.civitai].filter((w) => w !== undefined));
    replaceWidgets(node, [entries, ...tokens, ...lines, ...controls]);
    const width = node.size[0];
    const computed = node.computeSize();
    node.setSize([Math.max(width, computed[0]), computed[1]]);
    node.setDirtyCanvas?.(true, true);
}
function setStatus(node, text) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    bc.status.value = text;
    node.setDirtyCanvas?.(true, false);
}
function setButton(node, label, disabled) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    bc.button.label = label;
    bc.button.disabled = disabled;
    node.setDirtyCanvas?.(true, false);
}
// ---------------------------------------------------------------------------
// Tokens — typed on the node, in the dialog or in the settings, stored on the
// server; the box shows dots after saving so the secret never sits in the canvas.
// ---------------------------------------------------------------------------
let tokensPresent = { huggingface: false, civitai: false };
function applyTokenLabels(node) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    for (const [i, s] of SERVICES.entries()) {
        const w = bc.tokens[i];
        if (!w)
            continue;
        w.label = tokensPresent[s.id] ? `${s.label} (saved)` : s.label;
        w.value = tokensPresent[s.id] ? SAVED : "";
    }
    node.setDirtyCanvas?.(true, false);
}
async function saveTokens(update) {
    const res = await call("tokens", update);
    tokensPresent = tokensOf(prop(res, "tokens")) ?? tokensPresent;
    for (const n of downloaderNodes()) {
        applyTokenLabels(n);
        scheduleRefresh(n);
    }
    return res;
}
function addTokenWidget(node, service) {
    const w = uiOnly(node.addWidget("text", service.widget, "", (value) => {
        // Pasted after the dots, or the dots edited: only what is not a dot is a token.
        const token = text(value ?? "")
            .replaceAll("•", "")
            .trim();
        setTimeout(() => applyTokenLabels(node), 0);
        if (!token)
            return;
        saveTokens({ [service.id]: token }).catch((e) => setStatus(node, `token not saved: ${errorText(e)}`));
    }, {}));
    w.options.placeholder = "paste and press enter — kept on the server";
    w.label = service.label;
    return w;
}
// ---------------------------------------------------------------------------
// State from the backend
// ---------------------------------------------------------------------------
function scheduleRefresh(node) {
    const bc = bcs.get(node);
    if (!bc)
        return;
    clearTimeout(bc.refreshTimer);
    bc.refreshTimer = setTimeout(() => refreshStatus(node), 500);
}
async function refreshStatus(node) {
    const bc = bcs.get(node);
    if (!bc)
        return null;
    const entries = nodeEntries(node);
    if (!entries.length) {
        setButton(node, "Download all models", true);
        setStatus(node, "no models listed");
        return null;
    }
    let info;
    try {
        info = infoOf(await call("check", { entries }));
    }
    catch (e) {
        setButton(node, "Download all models", false);
        setStatus(node, `check failed: ${errorText(e)}`);
        return null;
    }
    bc.info = info;
    if (info.tokens) {
        tokensPresent = info.tokens;
        applyTokenLabels(node);
    }
    const bad = info.items.filter((i) => i.error);
    const missing = info.items.filter((i) => !i.error && !i.exists);
    const needsToken = tokenNeeds(info);
    if (bad[0]) {
        setStatus(node, bad[0].error);
    }
    else if (needsToken) {
        setStatus(node, needsToken);
    }
    else if (missing.length) {
        setStatus(node, `missing: ${missing.map((i) => i.filename).join(", ")}`);
    }
    else {
        setStatus(node, `${info.items.length} model(s) present`);
    }
    if (info.running) {
        setButton(node, "Downloading...", true);
    }
    else if (!missing.length && !bad.length) {
        setButton(node, "All models downloaded", true);
    }
    else if (missing.length === info.items.length - bad.length) {
        setButton(node, "Download all models", !!needsToken);
    }
    else {
        setButton(node, `Download missing models (${missing.length})`, !!needsToken);
    }
    return info;
}
function refreshAll() {
    for (const n of downloaderNodes())
        void refreshStatus(n);
}
// "needs Hugging Face token: a, b; needs Civitai token: c" or "".
function tokenNeeds(info) {
    const needs = info.missingTokens;
    return SERVICES.filter((s) => needs[s.id]?.length)
        .map((s) => `needs ${s.name} token: ${(needs[s.id] ?? []).join(", ")}`)
        .join("; ");
}
async function downloadFromNode(node) {
    const entries = nodeEntries(node);
    if (!entries.length)
        return;
    let res;
    try {
        res = startOf(await call("start", { entries }));
    }
    catch (e) {
        setStatus(node, `start failed: ${errorText(e)}`);
        return;
    }
    if (!res.started) {
        if (res.running) {
            setStatus(node, "a download is already running");
            setButton(node, "Downloading...", true);
        }
        else {
            void refreshStatus(node);
        }
        return;
    }
    consoleJobs.add(res.id);
    console.log(`[BCNodes] downloading ${res.count} file(s): ${res.files.join(", ")}`);
    for (const n of downloaderNodes())
        setButton(n, "Downloading...", true);
}
function progressOf(detail) {
    return {
        event: str(detail, "event") ?? "",
        job: str(detail, "job"),
        index: num(detail, "index") ?? 0,
        count: num(detail, "count") ?? 0,
        filename: str(detail, "filename") ?? "",
        downloaded: num(detail, "downloaded") ?? 0,
        total: num(detail, "total") ?? 0,
        error: str(detail, "error") ?? "",
        errors: list(detail, "errors").map((e) => ({ filename: str(e, "filename") ?? "", error: str(e, "error") ?? "" })),
    };
}
const consoleJobs = new Set(); // jobs started from a node button: log, no modal
const lastLogged = new Map(); // filename -> last logged 5% step
const downloading = new Map(); // filename -> its progress, for the files downloading now
let activeModal = null;
function fmtMB(bytes) {
    return `${(bytes / 1e6).toFixed(0)} MB`;
}
function onEvent(ev) {
    const d = progressOf(ev instanceof CustomEvent ? ev.detail : undefined);
    if (activeModal && activeModal.job === d.job)
        activeModal.update(d); // "downloaded" has no job
    if (d.event === "progress") {
        const pct = d.total ? Math.floor((100 * d.downloaded) / d.total) : 0;
        const text = d.total
            ? `${d.filename} ${pct}% (${fmtMB(d.downloaded)} / ${fmtMB(d.total)})`
            : `${d.filename} ${fmtMB(d.downloaded)}`;
        downloading.set(d.filename, text);
        for (const n of downloaderNodes())
            setStatus(n, `downloading: ${[...downloading.values()].join(", ")}`);
        const step = Math.floor(pct / 5);
        if (d.job !== undefined && consoleJobs.has(d.job) && lastLogged.get(d.filename) !== step) {
            lastLogged.set(d.filename, step);
            console.log(`[BCNodes] ${d.index + 1}/${d.count} ${text}`);
        }
    }
    else if (d.event === "file_done") {
        downloading.delete(d.filename);
        if (d.job !== undefined && consoleJobs.has(d.job))
            console.log(`[BCNodes] done: ${d.filename}`);
    }
    else if (d.event === "file_error") {
        downloading.delete(d.filename);
        console.error(`[BCNodes] failed: ${d.filename}: ${d.error}`);
    }
    else if (d.event === "done") {
        lastLogged.clear();
        if (d.job !== undefined && consoleJobs.has(d.job)) {
            consoleJobs.delete(d.job);
            const errors = d.errors;
            console.log(`[BCNodes] finished: ${d.count - errors.length}/${d.count} downloaded`);
            showDoneModal(d.count, errors);
        }
        refreshAll();
        if (d.count > d.errors.length)
            void refreshLists();
    }
    else if (d.event === "downloaded") {
        refreshAll(); // a queued run of the node fetched files (nodes/downloader.py)
    }
}
// The loaders' lists read again, so a file just downloaded can be picked and its node is no longer marked missing.
async function refreshLists() {
    try {
        await app.refreshMissingModels({ silent: true });
    }
    catch (e) {
        console.warn("[BCNodes] the model lists were not refreshed; press R:", e);
    }
}
// ---------------------------------------------------------------------------
// Modals — plain DOM so they work in every frontend version.
// ---------------------------------------------------------------------------
const STYLE = `
.bcnodes-backdrop{position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:10000;display:flex;align-items:center;justify-content:center;font-family:system-ui,sans-serif}
.bcnodes-modal{background:#1e1e1e;color:#e6e6e6;border:1px solid #3a3a3a;border-radius:10px;min-width:460px;max-width:720px;max-height:80vh;overflow:auto;padding:18px 20px;box-shadow:0 12px 40px rgba(0,0,0,.6)}
.bcnodes-modal h3{margin:0 0 6px;font-size:16px}
.bcnodes-modal p{margin:0 0 12px;color:#bdbdbd;font-size:13px}
.bcnodes-row{padding:8px 0;border-top:1px solid #2c2c2c;font-size:13px}
.bcnodes-row .name{font-weight:600}
.bcnodes-row .dir{color:#9a9a9a;margin-left:6px}
.bcnodes-row .pct{float:right;margin-left:12px;color:#9a9a9a}
.bcnodes-bar{height:6px;background:#2c2c2c;border-radius:3px;margin-top:6px;overflow:hidden}
.bcnodes-bar>div{height:100%;width:0;background:#4a90e2;transition:width .2s}
.bcnodes-row.done .bcnodes-bar>div{background:#3cb371;width:100%}
.bcnodes-row.error .bcnodes-bar>div{background:#d9534f;width:100%}
.bcnodes-row .err{color:#e08585;font-size:12px;margin-top:4px;white-space:pre-wrap}
.bcnodes-actions{display:flex;gap:8px;justify-content:flex-end;margin-top:14px}
.bcnodes-actions button{padding:7px 14px;border-radius:6px;border:1px solid #3a3a3a;background:#2a2a2a;color:#e6e6e6;cursor:pointer;font-size:13px}
.bcnodes-actions button.primary{background:#4a90e2;border-color:#4a90e2;color:#fff}
.bcnodes-actions button:disabled{opacity:.5;cursor:default}
.bcnodes-tokens{margin:0 0 12px;padding:10px 12px;background:#242424;border:1px solid #333;border-radius:8px}
.bcnodes-tokens label{display:block;font-size:12px;color:#bdbdbd;margin:6px 0 3px}
.bcnodes-tokens label b{color:#e6e6e6}
.bcnodes-tokens .need{color:#e0b060}
.bcnodes-tokens input{width:100%;box-sizing:border-box;padding:6px 8px;border-radius:5px;border:1px solid #3a3a3a;background:#1a1a1a;color:#e6e6e6;font-size:13px}
.bcnodes-modal .bcnodes-hint{margin:10px 0 0;font-size:12px}
.bcnodes-row .tag{margin-left:6px;font-size:11px;color:#e0b060}
.bcnodes-pill{position:fixed;left:50%;transform:translateX(-50%);bottom:16px;z-index:10000;background:#1e1e1e;color:#e6e6e6;border:1px solid #4a90e2;border-radius:8px;padding:8px 14px;font:13px system-ui,sans-serif;cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,.5)}
`;
function ensureStyle() {
    if (document.getElementById("bcnodes-downloader-style"))
        return;
    const style = document.createElement("style");
    style.id = "bcnodes-downloader-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
}
function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls)
        e.className = cls;
    if (text !== undefined)
        e.textContent = text;
    return e;
}
function openModal(title, text) {
    ensureStyle();
    const backdrop = el("div", "bcnodes-backdrop");
    const modal = el("div", "bcnodes-modal");
    modal.appendChild(el("h3", null, title));
    if (text)
        modal.appendChild(el("p", null, text));
    const list = el("div");
    const actions = el("div", "bcnodes-actions");
    modal.appendChild(list);
    modal.appendChild(actions);
    backdrop.appendChild(modal);
    document.body.appendChild(backdrop);
    return { backdrop, list, actions, close: () => backdrop.remove() };
}
function addButton(actions, label, primary, onClick) {
    const b = el("button", primary ? "primary" : null, label);
    b.onclick = onClick;
    actions.appendChild(b);
    return b;
}
function showDoneModal(count, errors) {
    const ok = count - errors.length;
    const m = openModal(errors.length ? "Download finished with errors" : "All models downloaded", `${ok}/${count} file(s) downloaded.`);
    for (const e of errors) {
        const row = el("div", "bcnodes-row error");
        row.appendChild(el("span", "name", e.filename));
        row.appendChild(el("div", "err", e.error));
        m.list.appendChild(row);
    }
    addButton(m.actions, "Close", true, m.close);
}
function showNotice(text) {
    const m = openModal("Auto Model Downloader", text);
    addButton(m.actions, "Close", true, m.close);
}
let asking = null;
let askTimer;
let askRun = 0;
// The first-open prompt: lists what is missing, downloads with progress bars.
function showAskModal(entries, info) {
    const missing = info.items.filter((i) => !i.error && !i.exists);
    const m = openModal("Auto Model Downloader", "This workflow needs models that are not installed yet:");
    const dialog = {
        pressed: false,
        close() {
            m.close();
            if (asking === dialog)
                asking = null;
        },
    };
    // Token boxes, shown when any missing file is marked as needing one.
    const inputs = {};
    if (missing.some((i) => i.hf || i.civitai)) {
        const box = el("div", "bcnodes-tokens");
        for (const s of SERVICES) {
            const flag = s.id === "huggingface" ? "hf" : "civitai";
            const files = missing.filter((i) => i[flag]).map((i) => i.filename);
            const label = el("label");
            label.appendChild(el("b", null, `${s.name} token`));
            if (files.length)
                label.appendChild(el("span", "need", ` — required for ${files.join(", ")}`));
            if (info.tokens?.[s.id])
                label.appendChild(el("span", null, " (saved; leave empty to keep)"));
            box.appendChild(label);
            const input = el("input");
            input.type = "password";
            input.placeholder = info.tokens?.[s.id] ? SAVED : `paste your ${s.name} token`;
            box.appendChild(input);
            inputs[s.id] = input;
        }
        m.list.appendChild(box);
    }
    // Each missing file's row, with its bar and its percentage.
    const rows = new Map();
    for (const item of missing) {
        const row = el("div", "bcnodes-row");
        row.appendChild(el("span", "name", item.filename));
        row.appendChild(el("span", "dir", `→ models/${item.dir}`));
        const needs = [item.hf ? "Hugging Face" : null, item.civitai ? "Civitai" : null].filter(Boolean);
        if (needs.length)
            row.appendChild(el("span", "tag", `${needs.join(" + ")} token required`));
        const pct = el("span", "pct", "");
        row.appendChild(pct);
        const bar = el("div", "bcnodes-bar");
        const fill = el("div");
        bar.appendChild(fill);
        row.appendChild(bar);
        m.list.appendChild(row);
        rows.set(item.filename, { row, fill, pct });
    }
    if (!info.aria2) {
        const hint = "Downloads are faster with aria2 installed on the server (apt install aria2, brew install aria2).";
        m.list.appendChild(el("p", "bcnodes-hint", hint));
    }
    const bad = info.items.filter((i) => i.error);
    for (const item of bad) {
        const row = el("div", "bcnodes-row error");
        row.appendChild(el("span", "name", item.url || "(empty)"));
        row.appendChild(el("div", "err", item.error));
        m.list.appendChild(row);
    }
    const later = addButton(m.actions, "Not now", false, async () => {
        dialog.close();
        try {
            await call("dismiss", { key: info.key });
        }
        catch (e) {
            console.warn("[BCNodes] could not remember the answer:", e);
        }
    });
    let errorRow = null;
    const showError = (text) => {
        errorRow?.remove();
        errorRow = el("div", "bcnodes-row error", text);
        m.list.appendChild(errorRow);
    };
    const go = addButton(m.actions, "Download", true, async () => {
        go.disabled = true;
        later.disabled = true;
        dialog.pressed = true;
        const unpress = (text) => {
            go.disabled = false;
            later.disabled = false;
            dialog.pressed = false;
            showError(text);
        };
        const typed = {};
        for (const [id, input] of Object.entries(inputs))
            if (input.value.trim())
                typed[id] = input.value.trim();
        try {
            if (Object.keys(typed).length)
                await saveTokens(typed);
        }
        catch (e) {
            unpress(`token not saved: ${errorText(e)}`);
            return;
        }
        for (const input of Object.values(inputs))
            input.value = "";
        let res;
        try {
            res = startOf(await call("start", { entries }));
        }
        catch (e) {
            unpress(errorText(e));
            return;
        }
        errorRow?.remove();
        if (!res.started && !res.running) {
            dialog.close();
            refreshAll();
            return;
        }
        if (asking === dialog)
            asking = null; // answered: the download runs in it
        for (const n of downloaderNodes())
            setButton(n, "Downloading...", true);
        // Hide puts the dialog away while the download runs: a bar at the bottom centre, clear of ComfyUI's own
        // buttons, shows the progress; a click on it brings the dialog back.
        const pcts = new Map();
        let fetched = 0;
        let finished = null;
        let pill = null;
        const pillText = () => {
            if (finished)
                return finished;
            const total = [...pcts.values()].reduce((a, b) => a + b, 0);
            return `Downloading models · ${fetched}/${missing.length} done · ${Math.floor(total / missing.length)}%`;
        };
        const show = () => {
            pill?.remove();
            pill = null;
            m.backdrop.style.display = "";
        };
        const hide = () => {
            m.backdrop.style.display = "none";
            pill = el("div", "bcnodes-pill", pillText());
            pill.onclick = show;
            document.body.appendChild(pill);
        };
        later.remove();
        go.remove();
        const hideButton = addButton(m.actions, "Hide", false, hide);
        activeModal = {
            job: res.id,
            show,
            update(d) {
                const r = rows.get(d.filename);
                if (r && d.event === "progress") {
                    const pct = d.total ? Math.floor((100 * d.downloaded) / d.total) : 0;
                    pcts.set(d.filename, pct);
                    r.fill.style.width = `${pct}%`;
                    r.pct.textContent = d.total ? `${pct}%  ${fmtMB(d.downloaded)} / ${fmtMB(d.total)}` : fmtMB(d.downloaded);
                }
                else if (r && d.event === "file_done") {
                    r.row.classList.add("done");
                    r.pct.textContent = "done";
                    pcts.set(d.filename, 100);
                    fetched++;
                }
                else if (r && d.event === "file_error") {
                    r.row.classList.add("error");
                    r.pct.textContent = "failed";
                    pcts.set(d.filename, 100);
                    r.row.appendChild(el("div", "err", d.error));
                }
                else if (d.event === "done") {
                    activeModal = null;
                    const ok = d.count - d.errors.length;
                    finished = d.errors.length
                        ? `Model download finished with errors (${ok}/${d.count})`
                        : `Models downloaded (${ok}/${d.count})`;
                    hideButton.remove();
                    addButton(m.actions, d.errors.length ? "Close" : "Done", true, () => {
                        pill?.remove();
                        m.close();
                    });
                }
                if (pill)
                    pill.textContent = pillText();
            },
        };
    });
    return dialog;
}
// `again`: the command's, which asks whatever was answered before and says so when there is nothing to ask.
async function ask(again, withLinked = true) {
    const run = ++askRun;
    if (asking?.pressed)
        return; // its Download is starting: it stays, and no other dialog opens
    asking?.close();
    if (again && activeModal) {
        activeModal.show();
        return;
    }
    const entries = await neededModels(withLinked);
    if (run !== askRun)
        return; // a graph loaded meanwhile asks for itself
    if (!entries.length) {
        if (again)
            showNotice("No model with a download link is missing in this workflow.");
        return;
    }
    let info;
    try {
        info = infoOf(await call("check", { entries }));
    }
    catch (e) {
        console.warn("[BCNodes] downloader check failed:", e);
        return;
    }
    if (run !== askRun)
        return; // a graph loaded meanwhile asks for itself
    if (again) {
        if (info.running)
            showNotice("A download is already running on the server.");
        else if (info.missing)
            asking = showAskModal(entries, info);
        else
            showNotice(info.items.find((i) => i.error)?.error ?? "Every model this workflow links is there.");
        return;
    }
    if (!info.missing || info.seen || info.running || activeModal)
        return;
    asking = showAskModal(entries, info);
}
// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------
// Added when this module loads, not in setup(): ComfyUI opens its socket before it runs setup(), and an
// event that comes before its listener (a page opened while a download runs) is lost and logged as
// "Unknown message type". The pack's event is not one of the frontend's typed events: it is added through the
// EventTarget the api is.
const events = api;
events.addEventListener(EVENT, onEvent);
app.registerExtension({
    name: "BCNodes.AutoModelDownloader",
    settings: SERVICES.map((s) => ({
        id: `BCNodes.Downloads.${s.id}`,
        category: ["BCNodes", "Downloads", `${s.name} token`],
        name: `${s.name} token`,
        tooltip: "One token for every workflow, the one the Auto Model Downloader's boxes save too. Kept on the ComfyUI server (user/BCNodes), never in a workflow or the settings file, and never shown again: dots say one is saved. Clear removes it.",
        type: () => tokenField(s.id, `paste your ${s.name} token`, saveTokens),
        defaultValue: "",
    })),
    commands: [
        {
            id: COMMAND,
            label: "Download Missing Models",
            icon: "pi pi-download",
            function: () => ask(true),
        },
    ],
    menuCommands: [{ path: ["Extensions", "BCNodes"], commands: [COMMAND] }],
    setup() {
        call("tokens")
            .then((res) => {
            tokensPresent = tokensOf(prop(res, "tokens")) ?? tokensPresent;
            for (const n of downloaderNodes())
                applyTokenLabels(n);
        })
            .catch(() => { });
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_TYPE)
            return;
        after(nodeType.prototype, "onNodeCreated", function () {
            const entries = widget(this, ENTRIES);
            if (!entries)
                throw new Error(`${NODE_TYPE} has no ${ENTRIES} widget`);
            hideWidget(entries);
            // The only socket is the hidden entries widget's, so no slot row is
            // drawn; without this computeSize would still reserve one and leave
            // a blank strip under the last widget.
            this.widgets_start_y = 6;
            const tokens = SERVICES.map((s) => addTokenWidget(this, s));
            const add = uiOnly(this.addWidget("button", "add_line", undefined, () => addLine(this)));
            add.label = "Add line";
            const remove = uiOnly(this.addWidget("button", "remove_line", undefined, () => removeLastLine(this)));
            remove.label = "Remove last line";
            const button = uiOnly(this.addWidget("button", "download", undefined, () => downloadFromNode(this)));
            button.label = "Download all models";
            const status = readOnly(uiOnly(this.addWidget("text", "status", "", () => { }, {})));
            bcs.set(this, {
                entries,
                tokens,
                controls: [add, remove, button, status],
                button,
                status,
                info: null,
                refreshTimer: undefined,
            });
            addLine(this);
            applyTokenLabels(this);
            scheduleRefresh(this); // a node just added shows its state as the same node loaded does
        });
        // The saved workflow only carries `entries`; rebuild the lines from it.
        after(nodeType.prototype, "onConfigure", function (_data) {
            if (!bcs.has(this))
                return;
            clearLines(this);
            const entries = nodeEntries(this);
            if (entries.length)
                for (const e of entries)
                    addLine(this, str(e, "url"), str(e, "dir"), !!e.hf, !!e.civitai);
            else
                addLine(this);
            scheduleRefresh(this);
        });
    },
    // Graphs loaded in quick succession (the startup restore, then a workflow opened at once) are asked once; the dialog
    // of the graph before goes at once, so its Download is never pressed for this one. What the page loads by itself as it
    // opens (ComfyUI's default workflow links models too) is asked only for its downloader nodes. tabsRestored is not in
    // the published types: false until that load has ended, missing on an older frontend, which asks for both.
    afterConfigureGraph() {
        clearTimeout(askTimer);
        if (!asking?.pressed)
            asking?.close();
        const opened = prop(app.extensionManager.workflow, "tabsRestored") !== false;
        askTimer = setTimeout(() => ask(false, opened), 300);
    },
});
