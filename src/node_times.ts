import type { LGraph, LGraphCanvas, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import { liteGraph } from "./litegraph.js";
import { list, num, str } from "./narrow.js";
import { drawOnNodes } from "./node_draw.js";

// Node times: the Process Monitor's time for each node of the last run, drawn in the node's title bar at its right
// end, in both renderers (node_draw.js), left of the title bar's buttons (a subgraph node's). The server's monitor
// tells each node's time as the node ends (`bcnodes.monitor.times`, Monitor._tell_times in
// pipelines/process_monitor/monitor.py), for every node of every run while the monitor is on, core's and any pack's
// alike: the seconds it ran (a node that runs again later, as one with lazy inputs does, adds its calls up), `cached`
// for a node ComfyUI's cache served, the time in red for a node that failed (an error, or the run interrupted while it
// ran). A new prompt drops the last run's times and they fill in as its nodes end. A subgraph node shows the sum of
// the nodes inside it, and inside the subgraph each node shows its own (the frontend keeps one node object per node of
// a subgraph, so a subgraph that several subgraph nodes use shows, inside, each node's times summed over them).
//
// Purely live: nothing is written into the workflow or the prompt. The times live in this page's memory, keyed by the
// node objects of the workflow that ran (its id from the run), so another workflow shows none and the run's own shows
// them again when it is opened again. Not an extension: the Process Monitor's (process_monitor.js) starts it in its
// setup, hands it each workflow loaded, and clears it when the monitor is turned off.
//
// The frontend offers no way to shorten the title it draws without changing the node's title, which the workflow
// saves: the time is drawn on a chip of its own over the title bar's end, and a long title runs under it.

const EVENT = "bcnodes.monitor.times";
const STATES = ["cached", "executed", "failed"] as const; // the order of precedence when two times add up
type State = (typeof STATES)[number];
type Time = { state: State; seconds: number };

const FONT = "11px sans-serif";
const CHIP_HEIGHT = 16;
const CHIP_PADDING = 5;
const GAP = 4; // between the chip and the title bar's end, or a button there
// Vue nodes: the header's pin icon at its right end (size-4, after a gap-1), on a pinned node
const VUE_PIN = 20;
const CHIP_COLOR = "#1e1e1e";
const TEXT_COLOR: Record<State, string> = { executed: "#e5e7eb", cached: "#9ca3af", failed: "#f87171" };

// The run whose times are shown: its prompt and workflow ids, and each node's time by its id in the prompt, with the
// node's id as the frontend knows it.
const run: { prompt: string | null; workflow: string | null; nodes: Map<string, Time & { node: string }> } = {
	prompt: null,
	workflow: null,
	nodes: new Map(),
};
// The time each node object shows, resolved from the run (resolve)
let shown = new WeakMap<LGraphNode, Time>();
let started = false;

const isState = (value: unknown): value is State => STATES.some((s) => s === value);

// Two times of one node added up: the seconds summed, the state the later in STATES (a failure shows over a time).
function add(a: Time | undefined, b: Time): Time {
	if (!a) return { state: b.state, seconds: b.seconds };
	return {
		state: STATES.indexOf(b.state) > STATES.indexOf(a.state) ? b.state : a.state,
		seconds: a.seconds + b.seconds,
	};
}

// Seconds as the chip shows them: "<0.01 s", "0.42 s", "12.3 s", "2 m 05 s", "1 h 02 m 05 s".
function duration(seconds: number): string {
	if (seconds < 0.005) return "<0.01 s";
	if (seconds < 9.995) return `${seconds.toFixed(2)} s`;
	if (seconds < 59.95) return `${seconds.toFixed(1)} s`;
	const total = Math.round(seconds);
	const s = String(total % 60).padStart(2, "0");
	const minutes = Math.floor(total / 60);
	if (minutes < 60) return `${minutes} m ${s} s`;
	return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} m ${s} s`;
}

// Each node's time on its node object: a node's id as the frontend knows it is the path of subgraph node ids from the
// root graph to it ("12", "5:12" inside subgraph node 5), each subgraph node on the way adds it to its sum. Only on the
// workflow that ran.
function resolve(): void {
	const next = new WeakMap<LGraphNode, Time>();
	const root = app.rootGraphOrUndefined;
	if (root && run.workflow !== null && String(root.id) === run.workflow) {
		const ids = new Map<LGraph, Map<string, LGraphNode>>();
		const byId = (graph: LGraph): Map<string, LGraphNode> => {
			let nodes = ids.get(graph);
			if (!nodes) {
				nodes = new Map(graph.nodes.map((n) => [String(n.id), n]));
				ids.set(graph, nodes);
			}
			return nodes;
		};
		for (const time of run.nodes.values()) {
			let graph: LGraph | undefined = root;
			for (const id of time.node.split(":")) {
				const node: LGraphNode | undefined = graph && byId(graph).get(id);
				if (!node) break;
				next.set(node, add(next.get(node), time));
				graph = node.isSubgraphNode() ? node.subgraph : undefined;
			}
		}
	}
	shown = next;
	if (started) app.canvas.setDirty(true, true);
}

function take(detail: unknown): void {
	const prompt = str(detail, "prompt_id");
	if (prompt === undefined) return;
	if (prompt !== run.prompt) {
		run.prompt = prompt;
		run.workflow = str(detail, "workflow") ?? null;
		run.nodes.clear();
	}
	for (const entry of list(detail, "nodes")) {
		const id = str(entry, "id");
		const node = str(entry, "node");
		const state = str(entry, "state");
		if (id === undefined || node === undefined || !isState(state)) continue;
		run.nodes.set(id, { node, ...add(run.nodes.get(id), { state, seconds: num(entry, "seconds") ?? 0 }) });
	}
	if (started) resolve();
}

// The chip's right end: left of the title bar's visible buttons on the node canvas (a subgraph node's "enter
// subgraph"; LGraphCanvas.drawNode draws them from the right end, each moved by its xOffset), left of the pin icon on
// a pinned Vue node. A collapsed node shows no button.
function chipRight(node: LGraphNode, ctx: CanvasRenderingContext2D): number {
	const width = node.renderingSize[0];
	if (liteGraph().vueNodesMode) return width - GAP - (node.pinned ? VUE_PIN : 0);
	let right = width - GAP;
	if (node.collapsed) return right;
	let x = width;
	for (const button of node.title_buttons) {
		if (!button.visible) continue;
		x -= button.getWidth(ctx);
		right = Math.min(right, x + button.xOffset - GAP);
		x -= 2;
	}
	return right;
}

function drawTime(node: LGraphNode, ctx: CanvasRenderingContext2D, canvas: LGraphCanvas): void {
	const time = shown.get(node);
	if (!time || canvas.low_quality) return;
	const label = time.state === "cached" ? "cached" : duration(time.seconds);
	ctx.font = FONT;
	const width = ctx.measureText(label).width + 2 * CHIP_PADDING;
	const x = chipRight(node, ctx) - width;
	const y = -(liteGraph().NODE_TITLE_HEIGHT + CHIP_HEIGHT) / 2;
	ctx.globalAlpha = 1;
	ctx.shadowColor = "transparent";
	ctx.fillStyle = CHIP_COLOR;
	ctx.beginPath();
	ctx.roundRect(x, y, width, CHIP_HEIGHT, CHIP_HEIGHT / 2);
	ctx.fill();
	ctx.fillStyle = TEXT_COLOR[time.state];
	ctx.textAlign = "center";
	ctx.textBaseline = "middle";
	ctx.fillText(label, x + width / 2, y + CHIP_HEIGHT / 2);
}

// From the Process Monitor's setup, when the canvas exists.
export function startNodeTimes(): void {
	drawOnNodes("Process Monitor node times", drawTime);
	started = true;
	resolve();
}

// A workflow was loaded (the Process Monitor's afterConfigureGraph): the run's times, when it is the run's workflow.
export function nodeTimesGraphLoaded(): void {
	if (started) resolve();
}

// The monitor was turned off: the times disappear.
export function clearNodeTimes(): void {
	run.prompt = null;
	run.workflow = null;
	run.nodes.clear();
	if (started) resolve();
}

// Added when this module loads, as the Process Monitor's live event is (process_monitor.js): a message that comes
// before its listener is lost. The pack's event is not one of the frontend's typed events: it is added through the
// EventTarget the api is.
const events: EventTarget = api;
events.addEventListener(EVENT, (e) => {
	const detail: unknown = e instanceof CustomEvent ? e.detail : undefined;
	take(detail);
});
