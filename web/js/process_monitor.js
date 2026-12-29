import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { callJson } from "./bcnodes_api.js";
import { errorText, isRecord, list, num, prop, str, text } from "./narrow.js";
import { clearNodeTimes, nodeTimesGraphLoaded, startNodeTimes } from "./node_times.js";
// Process Monitor — the frontend half of nodes/process_monitor.py.
//
// One ComfyUI setting turns it on and off, live. The top bar shows RAM against its limit, VRAM, the CPU load,
// the GPU load and the GPU's power draw against the limit in force while it is on, each hidden by a setting of its
// own (Show RAM, Show VRAM, Show CPU, Show GPU: load and power together); the power meter marks a limit the host set
// below the card's default, or a card default below NVIDIA's figure, and its tooltip and the GPU's give what the card
// reports (name, clocks, cores, bandwidth, power limits) and NVIDIA's AI TOPS for the model. Next to them the Full clear button (RAM and VRAM back to the
// reading taken when ComfyUI started, no restart; its outcome in a ComfyUI toast, the details in
// the button's tooltip), Restart (ComfyUI restarted in place after the frontend's confirm dialog; the page reconnects
// when the server is back; in ComfyUI Desktop the app's own restart call), and a button that opens the modal. The
// buttons are always there: the full clear, the restart, Emulate and the crash report work with the monitor off; the
// full clear and the restart are disabled while a prompt runs or waits in the queue (ComfyUI's status event). The modal button turns red when the last
// run was killed, amber when the GPU runs below its power (powerFlags). Modal tabs: Live, Emulate, Last run (a row click selects and centres the node),
// Crash, Settings. While it is on, each node's time in the last run is drawn in its title bar (node_times.js); turned
// off, the times disappear.
//
// The routes' answers (the status, a sample, the reports) are read field by field, each checked where it is
// read (narrow.js): a missing field reads as "–", as an unknown reading does.
const SETTING = "BCNodes.ProcessMonitor.Enabled";
// Which meters the top bar shows; the monitor measures them either way.
const SHOW = {
    ram: "BCNodes.ProcessMonitor.ShowRAM",
    vram: "BCNodes.ProcessMonitor.ShowVRAM",
    cpu: "BCNodes.ProcessMonitor.ShowCPU",
    gpu: "BCNodes.ProcessMonitor.ShowGPU",
};
const EVENT = "bcnodes.monitor";
// a lowered power limit: information, never the red of a killed run
const AMBER = "#f59e0b";
const TABS = ["Live", "Emulate", "Last run", "Crash", "Settings"];
// the tensor census's "backing" of cpu memory (none on a GPU)
const BACKING = { ram: "RAM", file: "file (page cache)", unknown: "unknown" };
const CLEAR_TITLE = "Full clear: RAM and VRAM back to where they were right after ComfyUI started, without a restart " +
    "(every model unloaded, every cached node output dropped, the freed memory given back to the system). " +
    "Refused while a prompt runs or waits. The next run loads its models again, so it starts slower.";
const CLEAR_BUSY_TITLE = "Full clear: a prompt is running or queued; the full clear is available when the queue is empty.";
const RESTART_TITLE = "Restart ComfyUI: the server process started again with the same command line, after a confirmation; " +
    "the page reconnects when it is back. Refused while a prompt runs or waits, or while a full clear runs.";
const RESTART_BUSY_TITLE = "Restart ComfyUI: a prompt is running or queued, or a full clear runs; the restart is available when they end.";
const RESTART_DESKTOP2_TITLE = "Restart ComfyUI: not available in this ComfyUI Desktop. Desktop runs the ComfyUI server and offers no restart " +
    "call to the page, and a restart from inside could leave it thinking its server died: restart from Desktop itself.";
// queueBusy: ComfyUI's queue_remaining (running and pending prompts) > 0; clearing: a clear is under way;
// clearLast: the last clear's details for the tooltip; restarting: a restart asked for, until the page reconnects
const state = {
    status: null,
    sample: null,
    tab: "Live",
    modal: null,
    bar: null,
    queueBusy: false,
    clearing: false,
    clearLast: null,
    restarting: false,
};
const call = (route, body) => callJson(`/bcnodes/monitor/${route}`, body);
// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------
function gb(bytes) {
    return bytes == null ? "–" : `${(bytes / 2 ** 30).toFixed(bytes >= 10 * 2 ** 30 ? 1 : 2)} GiB`;
}
// A census's totals per device: "cpu 12.3 GiB (4.10 GiB of it file-backed: page cache), cuda:0 18.2 GiB".
// A run logged before the census counted per device has one total over every device.
function censusTotals(c) {
    // file_bytes: the cpu part mapped from files; absent in a run logged before the census told it apart
    const fileBytes = prop(c, "file_bytes");
    const file = fileBytes === undefined
        ? ""
        : fileBytes === null
            ? " (file-backed part unknown: no /proc/self/maps on this system)"
            : ` (${gb(num(c, "file_bytes"))} of it file-backed: page cache)`;
    const byDevice = prop(c, "by_device");
    if (!byDevice)
        return `${gb(num(c, "total_bytes"))} on all devices together${file}`;
    return (Object.entries(isRecord(byDevice) ? byDevice : {})
        .map(([device, bytes]) => `${device} ${gb(typeof bytes === "number" ? bytes : undefined)}${device === "cpu" ? file : ""}`)
        .join(", ") || "none");
}
function secs(s) {
    if (s == null)
        return "–";
    return s >= 120 ? `${(s / 60).toFixed(1)} min` : `${s.toFixed(s < 1 ? 3 : 1)} s`;
}
function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === "style")
            e.style.cssText = text(v);
        else
            e.setAttribute(k, text(v));
    }
    for (const c of children.flat())
        if (c != null)
            e.append(c instanceof Node ? c : text(c));
    return e;
}
function table(head, rows, onRow) {
    return el("table", { class: "bcpm-table" }, el("thead", {}, el("tr", {}, head.map((h) => el("th", {}, h)))), el("tbody", {}, rows.map((r) => {
        const tr = el("tr", {}, r.cells.map((c) => el("td", {}, c)));
        if (onRow && r.key != null) {
            tr.classList.add("bcpm-click");
            tr.onclick = () => onRow(r.key);
        }
        return tr;
    })));
}
function ensureStyle() {
    if (document.getElementById("bcpm-style"))
        return;
    const style = el("style", { id: "bcpm-style" });
    style.textContent = `
.bcpm-bar{display:flex;align-items:center;gap:6px;font:11px sans-serif;color:var(--fg-color,#ddd)}
.bcpm-meter{position:relative;min-width:70px;padding:0 6px;height:16px;border-radius:4px;background:var(--comfy-input-bg,#333);overflow:hidden}
.bcpm-meter>div{position:absolute;inset:0 auto 0 0;background:#3b82f6}
.bcpm-meter>span{position:relative;display:block;text-align:center;line-height:16px;white-space:nowrap}
.bcpm-meter.bcpm-lowered{background:#fde68a}
.bcpm-meter.bcpm-lowered>span{color:#111827;font-weight:bold}
.bcpm-btn{cursor:pointer;border:1px solid var(--border-color,#555);border-radius:4px;padding:1px 6px;background:var(--comfy-input-bg,#333);color:inherit}
.bcpm-btn.bcpm-red{background:#b91c1c;border-color:#ef4444;color:#fff}
.bcpm-btn.bcpm-amber{background:${AMBER};border-color:${AMBER};color:#111827}
.bcpm-btn:disabled{opacity:.6;cursor:default}
.bcpm-overlay{position:fixed;inset:0;z-index:10000;background:rgba(0,0,0,.5);display:flex;align-items:center;justify-content:center}
.bcpm-panel{width:min(1100px,94vw);height:min(760px,90vh);display:flex;flex-direction:column;background:var(--comfy-menu-bg,#222);color:var(--fg-color,#ddd);border:1px solid var(--border-color,#555);border-radius:8px;font:12px sans-serif}
.bcpm-tabs{display:flex;gap:4px;padding:8px;border-bottom:1px solid var(--border-color,#555)}
.bcpm-tabs button.bcpm-on{background:#3b82f6;color:#fff}
.bcpm-body{flex:1;overflow:auto;padding:10px}
.bcpm-table{border-collapse:collapse;width:100%;margin:6px 0}
.bcpm-table th,.bcpm-table td{border-bottom:1px solid var(--border-color,#444);padding:3px 6px;text-align:left;vertical-align:top}
.bcpm-click{cursor:pointer}.bcpm-click:hover{background:rgba(59,130,246,.2)}
.bcpm-note{opacity:.75;margin:4px 0}.bcpm-warn{color:${AMBER}}.bcpm-bad{color:#ef4444}.bcpm-ok{color:#22c55e}
.bcpm-body pre{white-space:pre-wrap;font-size:11px}`;
    document.head.append(style);
}
// ---------------------------------------------------------------------------
// Top bar
// ---------------------------------------------------------------------------
function meter(label) {
    const fill = el("div");
    const text = el("span", {}, label);
    return { root: el("div", { class: "bcpm-meter", title: label }, fill, text), fill, text };
}
function buildBar() {
    ensureStyle();
    const ram = meter("RAM");
    const vram = meter("VRAM");
    const cpu = meter("CPU");
    const gpu = meter("GPU");
    const power = meter("W");
    const meters = el("div", { class: "bcpm-bar" }, ram.root, vram.root, cpu.root, gpu.root, power.root);
    const clear = el("button", { class: "bcpm-btn", title: CLEAR_TITLE }, "Full clear");
    clear.onclick = fullClear;
    const restart = el("button", { class: "bcpm-btn", title: RESTART_TITLE }, "Restart");
    restart.onclick = restartComfyUI;
    const button = el("button", { class: "bcpm-btn", title: "Process Monitor" }, "PM");
    button.onclick = openModal;
    const root = el("div", { class: "bcpm-bar" }, meters, clear, restart, button);
    state.bar = { root, meters, button, clear, restart, ram, vram, cpu, gpu, power };
    renderClear();
    // The frontend rebuilds the top menu, action bar included, whenever its layout changes (the
    // right side panel opened or closed, focus mode, the app builder), so an element put into the
    // action bar is dropped with it. The legacy top-menu element (app.menu.element) is the place the
    // frontend keeps for custom scripts: each new top menu takes it into its action bar again. The
    // newer actionBarButtons extension field draws icon buttons only, no meters.
    if (app.menu?.element)
        app.menu.element.prepend(root);
    else
        console.warn("[BCNodes] Process Monitor: this ComfyUI frontend has no top menu (app.menu); the bar is not shown. Update the frontend.");
}
// red past `warn` of the total; null: never (a GPU at its power limit under load is normal)
function setMeter(m, value, total, text, warn = 0.85) {
    m.fill.style.width = total ? `${Math.min(100, (100 * (value ?? NaN)) / total)}%` : "0";
    m.fill.style.background = warn != null && total && (value ?? NaN) / total > warn ? "#ef4444" : "#3b82f6";
    m.text.textContent = text;
}
// A Show setting through the extension API (getSettingValue takes only the frontend's own ids in its types); on
// when it cannot be read
function shown(key) {
    try {
        return app.extensionManager.setting.get(SHOW[key]) !== false;
    }
    catch {
        return true;
    }
}
const watts = (w) => (w == null ? "–" : `${Math.round(w)} W`);
// The GPU's figures from the status (they do not change while the server runs): NVML's and NVIDIA's (spec)
function gpuInfo() {
    return prop(state.status, "gpu");
}
// What holds the GPU below its power, each a sentence: the host's limit below the card's own default, the card's own
// default below NVIDIA's figure for the model (a lowered VBIOS); without NVML's default, the limit against NVIDIA's
// figure. Any of them turns PM amber (a killed run's red wins), whatever the Show settings, so a limited GPU is seen without looking for it.
function powerFlags(s) {
    const info = gpuInfo();
    const limit = num(s, "power_limit_w");
    const def = num(info, "power_default_w");
    const nvidia = num(prop(info, "spec"), "power_w");
    const flags = [];
    if (def != null) {
        if (limit != null && limit < def - 0.5)
            flags.push(`the host limits the GPU to ${watts(limit)}; the card's default is ${watts(def)} (${Math.round(def - limit)} W less)`);
        if (nvidia != null && def < nvidia - 0.5)
            flags.push(`the card's own default is ${watts(def)}, below NVIDIA's ${watts(nvidia)} for this model`);
    }
    else if (limit != null && nvidia != null && limit < nvidia - 0.5)
        flags.push(`the host limits the GPU to ${watts(limit)}; NVIDIA's figure for this model is ${watts(nvidia)}`);
    return flags;
}
function hostLimit(s) {
    const flags = powerFlags(s);
    return flags.length ? flags.join("; ") : null;
}
// Lines on the power: the draw against the limit in force, the card's default and range, NVIDIA's figure, the flags
function powerLines(s) {
    const info = gpuInfo();
    const min = num(info, "power_min_w");
    const max = num(info, "power_max_w");
    const def = num(info, "power_default_w");
    const nvidia = num(prop(info, "spec"), "power_w");
    const lines = [`Power ${watts(num(s, "power_w"))} of a ${watts(num(s, "power_limit_w"))} limit in force`];
    if (def != null)
        lines.push(`Card default ${watts(def)}${min != null && max != null ? ` (settable ${min}–${max} W)` : ""}`);
    if (nvidia != null)
        lines.push(`NVIDIA's figure for this model: ${watts(nvidia)}`);
    for (const flag of powerFlags(s))
        lines.push(flag.charAt(0).toUpperCase() + flag.slice(1));
    return lines;
}
// Lines on the GPU, all read from the card but AI TOPS: its name and load, its clock and the FP32 TFLOPS it gives
// (CUDA cores x 2 x clock) now and at the top clock, its memory bandwidth, NVIDIA's AI TOPS for the model
function gpuLines(s) {
    const info = gpuInfo();
    const lines = [`${str(info, "name") ?? "GPU"}: load ${num(s, "gpu_util") ?? "–"}%`];
    const clock = num(s, "clock_mhz");
    const top = num(info, "clock_max_mhz");
    const cores = num(info, "cores");
    if (clock != null) {
        const tflops = (mhz) => ((cores ?? 0) * 2 * mhz) / 1e6;
        const fp32 = cores != null
            ? `; ${cores} CUDA cores: FP32 ${tflops(clock).toFixed(0)} TFLOPS now${top != null ? `, ${tflops(top).toFixed(0)} at the top clock` : ""}`
            : "";
        lines.push(`Clock ${clock}${top != null ? ` of ${top}` : ""} MHz${fp32}`);
    }
    const bandwidth = num(info, "bandwidth_gbs");
    if (bandwidth != null)
        lines.push(`Memory bandwidth ${bandwidth} GB/s`);
    const spec = prop(info, "spec");
    const tops = num(spec, "ai_tops");
    if (tops != null)
        lines.push(`AI ${tops} TOPS (${text(prop(spec, "ai_tops_at"))}; NVIDIA's figure for this model)`);
    return lines;
}
function renderBar() {
    const bar = state.bar;
    if (!bar)
        return;
    const s = state.sample;
    const on = !!prop(state.status, "enabled");
    bar.meters.style.display = on && s ? "" : "none";
    const crash = !!prop(state.status, "crash");
    const limited = on && s ? hostLimit(s) : null;
    // red is a killed run; a host's lowered power limit is information, amber
    bar.button.classList.toggle("bcpm-red", crash);
    bar.button.classList.toggle("bcpm-amber", !crash && limited != null);
    const reasons = [crash ? "the last run was killed (open the Crash tab)" : null, limited].filter(Boolean);
    bar.button.title = reasons.length ? `Process Monitor: ${reasons.join("; ")}` : "Process Monitor";
    if (!on || !s)
        return;
    bar.ram.root.style.display = shown("ram") ? "" : "none";
    setMeter(bar.ram, num(s, "ram"), num(s, "ram_limit"), `RAM ${gb(num(s, "ram"))}`);
    bar.ram.root.title = `RAM ${gb(num(s, "ram"))} of ${gb(num(s, "ram_limit"))}`;
    bar.vram.root.style.display = shown("vram") ? "" : "none";
    const vramTotal = num(s, "vram_total") ?? null;
    const vram = num(s, "vram_device") ?? num(s, "vram");
    setMeter(bar.vram, vram, vramTotal, `VRAM ${gb(vram)}`);
    bar.vram.root.title = `VRAM ${gb(vram)} of ${gb(vramTotal)}`;
    const cpu = num(s, "cpu");
    bar.cpu.root.style.display = shown("cpu") && cpu != null ? "" : "none";
    if (cpu != null) {
        setMeter(bar.cpu, cpu, 100, `CPU ${Math.round(cpu)}%`);
        bar.cpu.root.title = `CPU ${cpu}% of ${num(s, "cpu_cores") ?? "–"} CPUs\n${str(prop(state.status, "sources"), "cpu") ?? ""}`;
    }
    const gpuUtil = num(s, "gpu_util");
    bar.gpu.root.style.display = shown("gpu") && gpuUtil != null ? "" : "none";
    if (gpuUtil != null) {
        setMeter(bar.gpu, gpuUtil, 100, `GPU ${gpuUtil}%`);
        bar.gpu.root.title = gpuLines(s).join("\n");
    }
    const draw = num(s, "power_w");
    const limit = num(s, "power_limit_w");
    bar.power.root.style.display = shown("gpu") && draw != null ? "" : "none";
    if (draw != null) {
        const flagged = powerFlags(s).length > 0;
        setMeter(bar.power, draw, limit, `${Math.round(draw)}${limit != null ? ` / ${Math.round(limit)}` : ""} W${flagged ? " ↓" : ""}`, null);
        bar.power.root.classList.toggle("bcpm-lowered", flagged);
        if (flagged)
            bar.power.fill.style.background = AMBER;
        bar.power.root.title = powerLines(s).join("\n");
    }
}
// The Full clear button: disabled while a clear runs or a prompt runs or waits; the tooltip says why
function renderClear() {
    const b = state.bar?.clear;
    if (!b)
        return;
    b.disabled = state.clearing || state.queueBusy;
    b.textContent = state.clearing ? "Clearing…" : "Full clear";
    b.title =
        !state.clearing && state.queueBusy
            ? CLEAR_BUSY_TITLE
            : state.clearLast
                ? `${CLEAR_TITLE}\n\nLast: ${state.clearLast}`
                : CLEAR_TITLE;
    renderRestart();
}
// "RAM 12.4 GiB → 3.10 GiB", with " (baseline …)" when asked and known; null when the readings lack the counter
function clearChange(r, label, key, withBaseline = false) {
    const before = num(prop(r, "before"), key);
    const after = num(prop(r, "after"), key);
    if (before == null || after == null)
        return null;
    const baseline = num(prop(r, "baseline"), key);
    const base = withBaseline && baseline != null ? ` (baseline ${gb(baseline)})` : "";
    return `${label} ${gb(before)} → ${gb(after)}${base}`;
}
// An outcome as a ComfyUI toast; a frontend without the toast API gets a console line instead
function notify(severity, detail, summary = "Full clear") {
    const toast = app.extensionManager?.toast;
    if (toast?.add)
        toast.add({ severity, summary, detail, life: severity === "warn" || severity === "error" ? 15000 : 5000 });
    else if (severity === "success" || severity === "info")
        console.info(`[BCNodes] ${summary}: ${detail}`);
    else
        console.warn(`[BCNodes] ${summary}: ${detail}`);
}
async function fullClear() {
    state.clearing = true;
    renderClear();
    try {
        const r = await call("clear", {});
        const steps = list(r, "steps");
        const packModels = steps.find((s) => prop(s, "name") === "pack_models");
        const failed = list(packModels, "detail").filter((h) => prop(h, "error"));
        // the device-wide VRAM (weights under dynamic VRAM are outside torch's reserved); torch's reserved where there
        // is no device-wide reading (MPS)
        const [vramLabel, vramKey] = prop(prop(r, "before"), "vram_device") != null
            ? ["VRAM (device)", "vram_device"]
            : ["VRAM reserved", "vram_reserved"];
        // in a container RAM is the cgroup's: every process in it and the kernel's memory for them; ComfyUI's own share is
        // its process's, so another process that grew or shrank meanwhile is not read as ComfyUI's
        const own = prop(prop(r, "before"), "cgroup") != null ? "ComfyUI's own" : null;
        const short = [
            clearChange(r, "RAM", "ram"),
            own && clearChange(r, own, "ram_own"),
            clearChange(r, vramLabel, vramKey),
        ]
            .filter(Boolean)
            .join(", ");
        state.clearLast = [
            `full clear at ${new Date().toLocaleTimeString()}`,
            clearChange(r, own ? "RAM (the container)" : "RAM", "ram", true),
            own && clearChange(r, own, "ram_own", true),
            clearChange(r, vramLabel, vramKey, true),
            prop(r, "baseline") ? null : "No baseline: the server's startup was not seen.",
            ...steps.map((s) => `${text(prop(s, "name"))}: ${text(prop(s, "found"))}`),
            `Tensors still referenced after the clear: ${censusTotals(prop(r, "remaining"))}`,
        ]
            .filter(Boolean)
            .join("\n");
        notify(failed.length ? "warn" : "success", `Cleared: ${short}${failed.length ? ` · ${failed.length} hook(s) failed` : ""}`);
    }
    catch (e) {
        const message = errorText(e);
        // 409: refused (a prompt runs or waits, another clear runs), a warning with the server's reason
        if (prop(e, "status") === 409)
            notify("warn", message, "Full clear refused");
        else
            notify("error", `Not cleared: ${message}`);
        state.clearLast = message;
    }
    finally {
        state.clearing = false;
        renderClear();
    }
    void refreshStatus();
}
function restartWay() {
    const { restartCore, restartApp } = window.electronAPI ?? {};
    if (restartCore)
        return { kind: "desktop", restart: () => restartCore() };
    if (restartApp)
        return { kind: "desktop", restart: () => restartApp() };
    return "__comfyDesktop2" in window ? { kind: "none" } : { kind: "server" };
}
// The Restart button: disabled while a restart is under way, a prompt runs or waits, a clear runs, or where there is
// no way to restart (Desktop 2); the tooltip says why
function renderRestart() {
    const b = state.bar?.restart;
    if (!b)
        return;
    const none = restartWay().kind === "none";
    b.disabled = none || state.restarting || state.clearing || state.queueBusy;
    b.textContent = state.restarting ? "Restarting…" : "Restart";
    b.title = none
        ? RESTART_DESKTOP2_TITLE
        : !state.restarting && (state.clearing || state.queueBusy)
            ? RESTART_BUSY_TITLE
            : RESTART_TITLE;
}
async function restartComfyUI() {
    const way = restartWay();
    if (way.kind === "none")
        return;
    const dialog = app.extensionManager?.dialog;
    if (!dialog?.confirm) {
        console.warn("[BCNodes] Restart ComfyUI: this ComfyUI frontend has no confirm dialog; update the frontend.");
        return;
    }
    const confirmed = await dialog.confirm({
        title: "Restart ComfyUI",
        message: "Restart the ComfyUI server now? Every loaded model and cached output is dropped; the page reconnects when " +
            "the server is back, and the workflows open in it stay.",
        type: "default",
        key: "bcnodes-restart",
    });
    if (!confirmed)
        return;
    state.restarting = true;
    renderRestart();
    try {
        if (way.kind === "desktop")
            await way.restart();
        else
            await call("restart", {});
        notify("info", "Restarting: the page reconnects when ComfyUI is back.", "Restart ComfyUI");
    }
    catch (e) {
        state.restarting = false;
        renderRestart();
        // 409: refused (a prompt runs or waits, a full clear runs), a warning with the server's reason
        if (prop(e, "status") === 409)
            notify("warn", errorText(e), "Restart refused");
        else
            notify("error", `Not restarted: ${errorText(e)}`, "Restart ComfyUI");
    }
}
// ---------------------------------------------------------------------------
// Modal
// ---------------------------------------------------------------------------
function openModal() {
    ensureStyle();
    closeModal();
    const tabs = el("div", { class: "bcpm-tabs" });
    const body = el("div", { class: "bcpm-body" });
    const close = el("button", { class: "bcpm-btn", style: "margin-left:auto" }, "Close");
    const overlay = el("div", { class: "bcpm-overlay" }, el("div", { class: "bcpm-panel" }, tabs, body));
    // A block body: an onclick that returns false cancels the click, which undoes a checkbox toggle
    // anywhere in the modal.
    overlay.onclick = (e) => {
        if (e.target === overlay)
            closeModal();
    };
    close.onclick = closeModal;
    for (const t of TABS) {
        const b = el("button", { class: "bcpm-btn" }, t);
        b.onclick = () => showTab(t);
        tabs.append(b);
    }
    tabs.append(close);
    document.body.append(overlay);
    state.modal = { overlay, tabs, body };
    void showTab(state.tab);
}
function closeModal() {
    state.modal?.overlay.remove();
    state.modal = null;
}
async function showTab(name) {
    const m = state.modal;
    if (!m)
        return;
    state.tab = name;
    for (const b of m.tabs.querySelectorAll("button"))
        b.classList.toggle("bcpm-on", b.textContent === name);
    m.body.replaceChildren(el("div", { class: "bcpm-note" }, "Loading…"));
    try {
        const content = await RENDER[name]();
        if (state.modal === m && state.tab === name)
            m.body.replaceChildren(content);
    }
    catch (e) {
        m.body.replaceChildren(el("div", { class: "bcpm-bad" }, errorText(e)));
    }
}
function focusNode(id) {
    // Display ids: "12" in the root graph, "12:5" inside subgraph node 12 (its outer node is centred).
    const outer = text(id).split(":")[0];
    const graph = app.rootGraph ?? app.graph;
    // The node whose id reads as `outer`: frontend 1.59 types an id as a branded string, numbers before it.
    const node = graph?.nodes.find((n) => text(n.id) === outer);
    if (!node)
        return;
    closeModal();
    app.canvas.selectNode(node, false);
    app.canvas.centerOnNode?.(node);
    app.canvas.setDirty(true, true);
}
// One table cell of several lines
function lines(items) {
    return el("div", { style: "white-space:pre-line" }, items.join("\n"));
}
function liveTab() {
    const s = state.sample;
    const st = state.status ?? {};
    const hook = prop(st, "hook");
    const rows = [
        ["RAM source", str(prop(st, "sources"), "ram") ?? "–"],
        ["VRAM source", str(prop(st, "sources"), "vram") ?? "–"],
        ["CPU source", str(prop(st, "sources"), "cpu") ?? "–"],
        ["Per-node measurement", prop(hook, "available") ? "available" : (str(hook, "message") ?? "–")],
    ];
    const error = prop(st, "error");
    if (error)
        rows.push(["Monitor error", text(error)]);
    if (s && prop(st, "enabled")) {
        const ramRaw = num(s, "ram_raw");
        rows.push([
            "RAM",
            `${gb(num(s, "ram"))} of ${gb(num(s, "ram_limit"))}${ramRaw != null ? ` (with file cache ${gb(ramRaw)})` : ""}`,
        ]);
        const swap = num(s, "swap");
        if (swap != null)
            rows.push(["Host swap in use", gb(swap)]);
        rows.push(["VRAM (torch)", `${gb(num(s, "vram"))} allocated, ${gb(num(s, "vram_reserved"))} reserved`]);
        const vramDevice = num(s, "vram_device");
        if (vramDevice != null)
            rows.push(["VRAM (device, every process)", `${gb(vramDevice)} of ${gb(num(s, "vram_total"))}`]);
        const cpu = num(s, "cpu");
        if (cpu != null)
            rows.push(["CPU", `${cpu}% of ${num(s, "cpu_cores") ?? "–"} CPUs`]);
        if (num(s, "gpu_util") != null)
            rows.push(["GPU", lines(gpuLines(s))]);
        if (num(s, "power_w") != null)
            rows.push(["GPU power", lines(powerLines(s))]);
        const run = prop(s, "run");
        if (run)
            rows.push([
                "Running",
                `prompt ${text(prop(run, "prompt_id"))}, node ${text(prop(run, "node") ?? "–")} ${text(prop(run, "class_type") ?? "")}, ${secs(num(run, "elapsed"))}`,
            ]);
        const line = prop(s, "line");
        if (line)
            rows.push(["Line", text(line)]);
    }
    const limited = s && prop(st, "enabled") ? hostLimit(s) : null;
    return el("div", {}, prop(st, "enabled")
        ? null
        : el("div", { class: "bcpm-warn" }, `The monitor is off. Turn it on in Settings > BCNodes > Process Monitor.`), limited ? el("div", { class: "bcpm-warn" }, `GPU power: ${limited}.`) : null, table(["", ""], rows.map((r) => ({ cells: r }))), el("div", { class: "bcpm-note" }, `Idle sampler time this session: ${secs(num(st, "idle_sampler_s"))}`));
}
async function emulateTab() {
    const box = el("div", {});
    const go = el("button", { class: "bcpm-btn" }, "Estimate this workflow");
    const out = el("div", {});
    go.onclick = async () => {
        out.replaceChildren(el("div", { class: "bcpm-note" }, "Estimating…"));
        try {
            const p = await app.graphToPrompt();
            out.replaceChildren(renderEstimate(await call("emulate", { prompt: p.output, workflow: p.workflow })));
        }
        catch (e) {
            out.replaceChildren(el("div", { class: "bcpm-bad" }, errorText(e)));
        }
    };
    box.append(go, out);
    return box;
}
function fitText(f) {
    const v = prop(f, "vram_fits")
        ? el("span", { class: "bcpm-ok" }, "VRAM fits")
        : el("span", { class: "bcpm-bad" }, "VRAM does not fit");
    const ramLimit = num(f, "ram_limit");
    const r = ramLimit == null
        ? "no RAM limit known"
        : prop(f, "ram_fits")
            ? el("span", { class: "bcpm-ok" }, `RAM ${gb(num(f, "ram_need"))} of ${gb(ramLimit)}`)
            : el("span", { class: "bcpm-bad" }, `RAM ${gb(num(f, "ram_need"))} over ${gb(ramLimit)}`);
    return el("span", {}, v, ", ", r);
}
// How the fit check adds up RAM: with ComfyUI pinning (CUDA) every loaded model's weights stay in RAM, so the models
// loaded now are taken out of the RAM in use and this workflow's weights added once; without, the VRAM spill
function ramNeedNote(r) {
    const pinned = prop(r, "weights_in_ram");
    const now = gb(num(r, "ram_now"));
    if (!pinned)
        return `RAM need: the RAM in use now ${now} (ComfyUI, loaded models, the last prompt's cached outputs: an upper bound), the tensor peak and the weights that do not fit in VRAM.`;
    return (`RAM need: the RAM in use now ${now} without the ${gb(num(pinned, "pinned_now"))} ComfyUI holds for the models loaded now ` +
        `(it drops them when RAM runs short), this workflow's weights ${gb(num(prop(r, "current"), "weights_ram"))} ` +
        `(ComfyUI keeps a loaded model's weights in RAM, up to ${gb(num(pinned, "pin_limit"))}; LoRAs merge into their model) and the tensor peak.`);
}
function renderEstimate(r) {
    const c = prop(r, "current");
    const nodes = num(r, "nodes");
    const measureCost = num(r, "measure_cost_s");
    const parts = [
        el("div", { class: "bcpm-warn" }, str(r, "label")),
        el("div", {}, `Tensor RAM peak ${gb(num(c, "ram_peak"))} at node ${text(prop(c, "ram_peak_node") ?? "–")}; output cache ${gb(num(c, "cache_total"))}; `, `VRAM need ${gb(num(c, "vram_peak"))} at node ${text(prop(c, "vram_peak_node") ?? "–")}; weights ${gb(num(c, "weights_total"))}`),
        el("div", { class: "bcpm-note" }, ramNeedNote(r)),
        prop(r, "calibrated")
            ? el("div", { class: "bcpm-note" }, "Measured nodes of this workflow's armed run replace their formulas.")
            : null,
        el("div", { class: "bcpm-note" }, measureCost == null
            ? "Measurement cost: unknown until one armed run in this session."
            : `Measurement adds about ${secs(measureCost)} to a run (${nodes} nodes × this session's measured cost per node).`),
        table(["Target", "Fit"], list(r, "fit").map((f) => ({ cells: [str(f, "gpu"), fitText(f)] }))),
    ];
    const grid = prop(r, "table");
    if (grid) {
        parts.push(el("h4", {}, "Resolution × frames (RAM peak / VRAM need)"));
        parts.push(table(["", ...list(grid, "frames").map(String)], list(grid, "rows").map((row) => ({
            cells: [
                `${text(prop(row, "label"))} ${text(prop(row, "w"))}×${text(prop(row, "h"))}`,
                ...list(row, "cells").map((x) => `${gb(num(x, "ram_peak"))} / ${gb(num(x, "vram_peak"))}`),
            ],
        }))));
    }
    const notCounted = list(c, "not_counted");
    if (notCounted.length)
        parts.push(el("div", { class: "bcpm-warn" }, `Not counted: ${notCounted.length} node(s), listed below.`));
    parts.push(table(["Node", "Status", "Outputs", "Transient", "RAM at node", "VRAM need", "Note"], list(c, "rows").map((n) => ({
        key: prop(n, "id"),
        cells: [
            `${text(prop(n, "id"))} ${text(prop(n, "title"))}`,
            str(n, "status"),
            gb(num(n, "output_bytes")),
            prop(n, "transient") == null ? "not counted" : gb(num(n, "transient")),
            gb(num(n, "ram_at_node")),
            gb(num(n, "vram_need")),
            str(n, "note") ?? "",
        ],
    })), focusNode));
    const skipped = list(r, "skipped");
    if (skipped.length) {
        parts.push(el("h4", {}, "Bypassed / muted (not in the totals)"));
        parts.push(table(["Node", "Status"], skipped.map((s) => ({ cells: [`${text(prop(s, "id"))} ${text(prop(s, "title"))}`, str(s, "status")] }))));
    }
    return el("div", {}, parts);
}
async function lastRunTab() {
    const st = state.status ?? {};
    const armed = prop(st, "armed");
    const enabled = prop(st, "enabled");
    const arm = el("button", { class: "bcpm-btn" }, armed ? "Armed: the next run is measured" : enabled ? "Measure next run" : "Measure next run (the monitor is off)");
    if (!enabled && !armed) {
        arm.disabled = true;
        arm.title = "Turn the monitor on in Settings > BCNodes > Process Monitor to measure a run.";
    }
    arm.onclick = async () => {
        try {
            state.status = await call("arm", { armed: !prop(state.status, "armed") });
            void showTab("Last run");
        }
        catch (e) {
            arm.after(el("div", { class: "bcpm-bad" }, errorText(e)));
        }
    };
    const r = prop(await call("last_run"), "report");
    const hook = prop(st, "hook");
    const parts = [
        arm,
        prop(hook, "available") ? null : el("div", { class: "bcpm-warn" }, str(hook, "message") ?? ""),
    ];
    if (!r)
        return el("div", {}, parts, el("div", { class: "bcpm-note" }, "No finished run logged yet (the black box or an armed run writes one)."));
    const m = prop(r, "monitor") ?? {};
    const overhead = num(r, "overhead_pct");
    const vramDevicePeak = num(r, "vram_device_peak");
    const swap = prop(r, "swap");
    parts.push(el("div", {}, `Prompt ${text(prop(r, "prompt_id"))}: ${text(prop(r, "status"))}. Run ${secs(num(r, "seconds"))}, monitor ${secs(num(m, "total_s"))}`, overhead == null
        ? ""
        : ` (${overhead.toFixed(2)}%: hook ${secs(num(m, "hook_s"))}, sampler ${secs(num(m, "sampler_s"))}, snapshot ${secs(num(m, "snapshot_s"))})`), el("div", { class: "bcpm-note" }, str(r, "profile")), el("div", {}, `RAM peak ${gb(num(r, "ram_peak"))} of ${gb(num(r, "ram_limit"))} (${text(prop(r, "ram_source"))}, sampled every 100 ms); VRAM device peak ${vramDevicePeak == null ? "–" : gb(vramDevicePeak)} · torch allocated peak ${gb(num(r, "vram_peak"))}`), swap ? el("div", { class: "bcpm-warn" }, str(swap, "text")) : null);
    if (prop(r, "armed")) {
        parts.push(table(["Node", "State", "Time", "RAM start → peak", "torch VRAM peak", "Outputs", "Cache", "Models"], list(r, "nodes").map((n) => {
            const cached = prop(n, "state") === "cached";
            const ramPeakRaw = num(n, "ram_peak_raw");
            return {
                key: prop(n, "display") ?? prop(n, "node"),
                cells: [
                    `${text(prop(n, "display") ?? prop(n, "node"))} ${text(prop(n, "class_type"))}`,
                    cached ? "from cache, not measured" : text(prop(n, "state")),
                    cached ? "–" : secs(num(n, "seconds")),
                    cached
                        ? "–"
                        : `${gb(num(n, "ram_start"))} → ${gb(num(n, "ram_peak"))} (${text(prop(n, "peak_source"))})` +
                            (ramPeakRaw != null ? `; incl. page cache ${gb(ramPeakRaw)}` : ""),
                    gb(num(n, "vram_peak")),
                    `${gb(num(n, "output_bytes"))} ${list(n, "outputs")
                        .slice(0, 2)
                        .map((o) => `[${text(prop(o, "shape"))}] ${text(prop(o, "dtype"))}`)
                        .join(" ")}`,
                    gb(num(n, "cache")),
                    [
                        ...list(n, "models_loaded").map((x) => `+${text(prop(x, "name"))}`),
                        ...list(n, "models_unloaded").map((x) => `−${text(prop(x, "name"))}`),
                    ].join(" "),
                ],
            };
        }), focusNode));
    }
    else {
        parts.push(el("div", { class: "bcpm-note" }, 'Not measured per node: press "Measure next run". Node starts the black box logged (Time = until the next node starts):'));
        parts.push(table(["At", "Time", "Node", "RAM", "Cache"], list(r, "timeline").map((t) => {
            const seconds = num(t, "seconds");
            return {
                key: prop(t, "display") ?? prop(t, "node"),
                cells: [
                    secs(num(t, "at")),
                    seconds == null ? "–" : secs(seconds),
                    `${text(prop(t, "display") ?? prop(t, "node"))} ${text(prop(t, "class_type"))}`,
                    gb(num(t, "ram")),
                    gb(num(t, "cache")),
                ],
            };
        }), focusNode));
    }
    return el("div", {}, parts);
}
function censusTable(c) {
    return table(["Count", "Shape", "dtype", "Device", "Memory", "Each", "Distinct bytes"], list(c, "groups").map((g) => ({
        cells: [
            `${text(prop(g, "count"))} ×`,
            `(${list(g, "shape").join(", ")})`,
            str(g, "dtype"),
            str(g, "device"),
            BACKING[text(prop(g, "backing"))] ?? "–",
            gb(num(g, "bytes_each")),
            gb(num(g, "bytes")),
        ],
    })));
}
function curveSvg(curve, limit) {
    if (!curve?.length)
        return null;
    const point = (p, i) => {
        const v = Array.isArray(p) ? p[i] : undefined;
        return typeof v === "number" ? v : 0;
    };
    const w = 600, h = 120;
    const tMax = point(curve[curve.length - 1], 0) || 1;
    const yMax = Math.max(limit ?? 0, ...curve.map((p) => point(p, 1))) || 1;
    const pts = curve
        .map((p) => `${((point(p, 0) / tMax) * w).toFixed(1)},${(h - (point(p, 1) / yMax) * h).toFixed(1)}`)
        .join(" ");
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("style", "width:100%;max-width:600px;height:120px;background:var(--comfy-input-bg,#333)");
    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("points", pts);
    line.setAttribute("style", "fill:none;stroke:#3b82f6;stroke-width:2");
    svg.append(line);
    if (limit) {
        const y = (h - (limit / yMax) * h).toFixed(1);
        const lim = document.createElementNS(ns, "line");
        for (const [k, v] of Object.entries({ x1: 0, x2: w, y1: y, y2: y, style: "stroke:#ef4444;stroke-dasharray:4" }))
            lim.setAttribute(k, text(v));
        svg.append(lim);
    }
    return svg;
}
async function crashTab() {
    const r = prop(await call("crash"), "report");
    if (!r)
        return el("div", { class: "bcpm-note" }, "The last run ended normally (or no run was logged).");
    const n = prop(r, "node_start");
    const cause = prop(r, "cause");
    const growth = num(r, "growth_per_s");
    const swap = prop(r, "swap");
    const parts = [
        el("div", { class: prop(cause, "kind") === "oom_kill" ? "bcpm-bad" : "bcpm-warn" }, str(cause, "text")),
        el("div", {}, `Prompt ${text(prop(r, "prompt_id"))}, died ${secs(num(r, "ran_s"))} after its start.`),
        el("div", {}, `Node ${text(prop(r, "node") ?? "–")} (${text(prop(r, "class_type") ?? "?")}), line: ${text(prop(r, "line") ?? "–")}`),
        prop(r, "top") ? el("div", { class: "bcpm-note" }, `innermost frame: ${text(prop(r, "top"))}`) : null,
        el("div", {}, `RAM ${gb(num(r, "ram_last"))} of ${gb(num(r, "ram_limit"))} at the last sample; at the node's start ${gb(num(n, "ram"))}; `, `output cache ${gb(num(r, "cache"))}; growth ${growth == null ? "–" : `${gb(growth)}/s`} over the last 3 s`),
        curveSvg(list(r, "curve"), num(r, "ram_limit")),
        swap ? el("div", { class: "bcpm-warn" }, str(swap, "text")) : null,
    ];
    const inputs = list(n, "inputs");
    if (inputs.length) {
        parts.push(el("h4", {}, "Node inputs"));
        parts.push(table(["Input", "Bytes", "Tensors"], inputs.map((i) => ({
            cells: [
                str(i, "name"),
                gb(num(i, "bytes")),
                list(i, "tensors")
                    .map((t) => `[${text(prop(t, "shape"))}] ${text(prop(t, "dtype"))} ${text(prop(t, "device"))}`)
                    .join(", "),
            ],
        }))));
    }
    const snap = prop(r, "snapshot");
    if (snap) {
        const c = prop(snap, "census");
        parts.push(el("h4", {}, `Threshold snapshot (${gb(num(snap, "ram"))}, node ${text(prop(snap, "node"))} ${text(prop(snap, "class_type") ?? "")}; tensors: ${text(prop(snap, "scope") ?? "whole process")})`));
        // no census: the execution thread takes it when the running node ends; the run died first
        if (!c)
            parts.push(el("div", { class: "bcpm-note" }, "No tensor census: the run ended before the node that crossed the threshold did (the census is taken when it ends, on the execution thread). The stack below was written at the threshold."));
        if (c)
            parts.push(el("div", { class: "bcpm-note" }, `Each byte once: ${censusTotals(c)}`));
        if (c)
            parts.push(censusTable(c));
        parts.push(el("details", {}, el("summary", {}, "Stack of the execution thread"), el("pre", {}, list(snap, "stack").join(""))));
    }
    else {
        parts.push(el("div", { class: "bcpm-note" }, "No snapshot: RAM never crossed the threshold before the end."));
    }
    return el("div", {}, parts);
}
function settingsTab() {
    const s = prop(state.status, "settings") ?? {};
    const blackBox = el("input", { type: "checkbox" });
    blackBox.checked = !!prop(s, "black_box");
    const threshold = el("input", {
        type: "number",
        min: "0.5",
        max: "0.99",
        step: "0.01",
        value: num(s, "threshold") ?? 0.85,
    });
    const stop = el("input", { type: "checkbox" });
    stop.checked = !!prop(s, "stop_at_threshold");
    const keep = el("input", { type: "number", min: "1", max: "500", step: "1", value: num(s, "keep_runs") ?? 20 });
    const dropStale = el("input", { type: "checkbox" });
    dropStale.checked = !!prop(s, "drop_stale_outputs");
    const msg = el("div", {});
    const save = el("button", { class: "bcpm-btn" }, "Save");
    save.onclick = async () => {
        try {
            state.status = await call("settings", {
                black_box: blackBox.checked,
                threshold: Number(threshold.value),
                stop_at_threshold: stop.checked,
                keep_runs: Number(keep.value),
                drop_stale_outputs: dropStale.checked,
            });
            msg.replaceChildren(el("span", { class: "bcpm-ok" }, "Saved."));
        }
        catch (e) {
            msg.replaceChildren(el("span", { class: "bcpm-bad" }, errorText(e)));
        }
    };
    const row = (label, input, note) => el("div", { style: "margin:8px 0" }, el("label", {}, input, " ", label), note ? el("div", { class: "bcpm-note" }, note) : null);
    return el("div", {}, row("Black box: a log line every 100 ms during a run", blackBox, "Needed for the crash report. Run logs live in user/BCNodes/process_monitor/runs."), row("Threshold (fraction of the RAM limit) for the tensor snapshot", threshold), row("Experimental: stop the prompt at the threshold", stop, "Works only inside nodes that check ComfyUI's interrupt (e.g. between sampler steps); a running torch.stack or np.fromiter cannot be stopped."), row("Run logs kept", keep), row("Drop stale outputs: each new prompt frees the cached outputs it does not use", dropStale, "Works with the monitor off. Like --cache-classic: going back to an earlier input recomputes it. Models stay loaded."), save, msg);
}
const RENDER = {
    Live: liveTab,
    Emulate: emulateTab,
    "Last run": lastRunTab,
    Crash: crashTab,
    Settings: settingsTab,
};
// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------
// A refresh fails while the server is away (a restart, a reconnect): the console says so once per page, not at every
// reconnect.
let statusFailureTold = false;
async function refreshStatus() {
    try {
        state.status = await call("status");
        const live = await call("live");
        state.sample = prop(state.status, "enabled") ? prop(live, "sample") : null; // off: no stale numbers
        if (!prop(state.status, "enabled"))
            clearNodeTimes();
    }
    catch (e) {
        if (!statusFailureTold)
            console.warn("[BCNodes] Process Monitor status failed (later failures are not logged):", e);
        statusFailureTold = true;
    }
    renderBar();
}
async function setEnabled(enabled) {
    try {
        state.status = await call("enable", { enabled: !!enabled });
    }
    catch (e) {
        console.warn("[BCNodes] Process Monitor could not be switched:", e);
    }
    if (!enabled) {
        state.sample = null;
        clearNodeTimes();
    }
    renderBar();
}
// These two are added when this module loads, not in setup(): ComfyUI imports every extension, opens its
// socket, and runs setup() only after the node definitions have loaded. The server sends the queue state on
// connect and the live sample every second; a message that comes before its listener is lost, and a custom
// type without one is logged as "Unknown message type". Until setup() builds the bar they only store state.
// ComfyUI's queue state: queue_remaining counts the running prompt and the pending ones; null while the
// server is unreachable (the clear's own request then fails anyway)
api.addEventListener("status", (e) => {
    state.queueBusy = (e.detail?.exec_info?.queue_remaining ?? 0) > 0;
    renderClear();
});
// The pack's event is not one of the frontend's typed events: it is added through the EventTarget the api is.
const events = api;
events.addEventListener(EVENT, (e) => {
    const detail = e instanceof CustomEvent ? e.detail : undefined;
    state.sample = detail;
    renderBar();
    if (state.modal && state.tab === "Live")
        state.modal.body.replaceChildren(liveTab());
});
app.registerExtension({
    name: "BCNodes.ProcessMonitor",
    settings: [
        {
            id: SETTING,
            category: ["BCNodes", "Process Monitor", "Enabled"],
            name: "Process Monitor (RAM / VRAM bars, black box, per-node measurement)",
            tooltip: "Off: no thread, no hook, no file writes. On: live bars, a run log for the crash report, and per-node measurement when armed from the monitor's modal.",
            type: "boolean",
            defaultValue: true,
            onChange: (value) => setEnabled(value),
        },
        ...[
            ["ram", "RAM", "RAM against its limit"],
            ["vram", "VRAM", "the card's VRAM"],
            ["cpu", "CPU", "the CPU load of the container (or the machine)"],
            ["gpu", "GPU", "the GPU load and its power draw against the limit in force"],
        ].map(([key, label, what]) => ({
            id: SHOW[key],
            category: ["BCNodes", "Process Monitor", `Show ${label}`],
            name: `Show ${label} in the top bar`,
            tooltip: `The top bar's ${label} meter: ${what}. Off hides it; the monitor still measures it.`,
            type: "boolean",
            defaultValue: true,
            onChange: () => renderBar(),
        })),
    ],
    setup() {
        buildBar();
        startNodeTimes();
        // A finished run clears the crash flag; the monitor notices the end within 100 ms. A reconnect
        // can be a server that was restarted after a killed run: its crash turns the button red.
        const later = () => setTimeout(refreshStatus, 500);
        // ComfyUI's frontend reconnects its socket by itself; a restart this page asked for ends there
        api.addEventListener("reconnected", () => {
            if (!state.restarting)
                return;
            state.restarting = false;
            renderRestart();
            notify("success", "ComfyUI is back.", "Restart ComfyUI");
        });
        for (const ev of ["execution_success", "execution_error", "execution_interrupted", "reconnected"])
            api.addEventListener(ev, later);
        void refreshStatus();
    },
    afterConfigureGraph() {
        nodeTimesGraphLoaded();
    },
});
