import type {
	ComfyNodeDef,
	IBaseWidget,
	IContextMenuValue,
	INodeInputSlot,
	INodeOutputSlot,
	ISerialisedNode,
	ISlotType,
	LGraphCanvas,
	LGraphNode,
	LLink,
	TWidgetValue,
} from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";
import { callJson } from "./bcnodes_api.js";
import { after, afterChange, installEditedFields, see, setEdited, showValues, widget } from "./edited_fields.js";
import { liteGraph } from "./litegraph.js";

// LM nodes (Qwen LM, and any later family node), LM Loader and LM Config — the frontend half of nodes/lm.py.
// The data comes from GET /bcnodes/lm/catalog, read once (again after a node-definition refresh).
//
// LM node: the precision combo lists only the selected model's precisions, and `thinking` is disabled
// for a model without thinking while it is off. Applied on creation, on load, on a node-definition
// refresh and on a model or thinking change. Only a user model change also fits the values: the
// precision is kept when the new model has it, else the model's first, and thinking turns off on a
// model without it; not while the family's catalog has an error (it then holds the built-in models
// only, so a precision a user models.yaml adds would look invalid). Otherwise a value the model does
// not take is kept and the run's error names the valid ones: a saved workflow's values come back as
// saved. A model the catalog does not know changes nothing.
//
// LM Loader (the catalog's loader_node): its family is the catalog family whose `name` its `family` widget
// holds (the family's display name; the catalog's keys are internal), and its model, precision and lora combos
// list only that family's models, the selected model's precisions and that family's LoRAs (None first), by the
// same rules: a user family change also fits the values (each kept when the new list has it, else the list's
// first: the family's first model, its first precision, None), a user model change fits the precision; not
// while that family's catalog has an error. A family the catalog does not know changes nothing.
//
// The frontend also calls a widget's callback with its value unchanged (Rename Widget, a subgraph
// promote): only a callback with a value other than the one last seen is a change.
//
// LM Config: the backend applies the fields named in the hidden `edited` widget and every field fed by
// a link (it reads the links from the prompt; nothing here marks them); edited_fields.js keeps `edited`
// and draws the un-edited fields greyed. The other fields show the sampling defaults of the first LM
// node the config output is linked to (its model, thinking on / off), refreshed when that link
// changes, when that node's model or thinking changes, on "Reset to model defaults" (node menu; clears
// `edited`) and on a node-definition refresh. Never on load: a saved workflow's values come back as saved.
//
// The catalog is the route's JSON (pipelines/lm.CatalogPayload), read as `unknown` and narrowed where it is read.

const ROUTE = "/bcnodes/lm/catalog";
const CONFIG_TYPE = "BC_LM_CONFIG";
const LM_TYPE = "BC_LM"; // LM Loader's output
// BC_LMConfig's fields in widget order; `edited` lists them in this order.
const FIELDS = ["do_sample", "temperature", "top_k", "top_p", "min_p", "repetition_penalty", "presence_penalty", "mtp"];

type Scalar = string | number | boolean;

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;
const isStrings = (value: unknown): value is string[] =>
	Array.isArray(value) && value.every((item: unknown) => typeof item === "string");
const isScalar = (value: unknown): value is Scalar =>
	typeof value === "string" || typeof value === "number" || typeof value === "boolean";

// A key of a JSON object; undefined on anything else.
const field = (value: unknown, key: string): unknown => (isRecord(value) ? value[key] : undefined);

// The values of a JSON object; none for anything else.
const entries = (value: unknown): unknown[] => (isRecord(value) ? Object.values(value) : []);

// The entries of a JSON object that a widget can show.
function scalars(value: unknown): Record<string, Scalar> {
	if (!isRecord(value)) return {};
	return Object.fromEntries(Object.entries(value).filter((entry): entry is [string, Scalar] => isScalar(entry[1])));
}

// ---------------------------------------------------------------------------
// Catalog
// ---------------------------------------------------------------------------

let catalog: Promise<unknown> | null = null; // the fetch, pending or settled: the catalog JSON, or null when it could not be read
let catalogDefs: unknown = null; // the node definitions of the last refresh, so one refresh reads the catalog once

function getCatalog(): Promise<unknown> {
	if (!catalog) {
		catalog = callJson(ROUTE)
			.then((data) => {
				for (const family of entries(field(data, "families"))) {
					const error = field(family, "error");
					const name = field(family, "name");
					if (error)
						console.warn(
							`[BCNodes] LM catalog, family ${typeof name === "string" ? name : JSON.stringify(name)}: ${typeof error === "string" ? error : JSON.stringify(error)}`,
						);
				}
				return data;
			})
			.catch((e: unknown) => {
				console.warn(
					"[BCNodes] LM: could not read the model catalog; precisions and config defaults are left as they are",
					e,
				);
				return null;
			});
	}
	return catalog;
}

// fn(catalog) once the catalog is known (never before the caller returns); nothing when it could not be read.
function withCatalog(fn: (cat: unknown) => void): void {
	getCatalog()
		.then((cat) => cat && fn(cat))
		.catch((e: unknown) => console.error("[BCNodes]", e));
}

// A node-definition refresh calls refreshComboInNode(defs) on every node, then the extensions'
// refreshComboInNodes(defs), with the same defs; it may follow an edit of a user models.yaml, so the
// catalog is read again, once.
function catalogRefreshed(defs: unknown): void {
	if (defs === catalogDefs) return;
	catalogDefs = defs;
	catalog = null;
}

// The catalog family of an LM node, or on LM Loader the one named by its family widget; undefined for a node
// type or a family the catalog does not know.
function catalogFamily(cat: unknown, node: LGraphNode): unknown {
	const families = entries(field(cat, "families"));
	if (node.type === field(cat, "loader_node")) {
		const name = widget(node, "family")?.value;
		return families.find((f) => field(f, "name") === name);
	}
	return families.find((f) => field(f, "node") === node.type);
}

// The catalog entry of the model an LM node has selected; undefined for a node type or a model the
// catalog does not know.
function catalogModel(cat: unknown, node: LGraphNode): unknown {
	const models = field(catalogFamily(cat, node), "models");
	const name = widget(node, "model")?.value;
	return isRecord(models) && typeof name === "string" && Object.hasOwn(models, name) ? models[name] : undefined;
}

// ---------------------------------------------------------------------------
// LM node
// ---------------------------------------------------------------------------

// The list each narrowed combo owns, never the node definition's (every node of the type shares that one). A combo
// gets its own copy on creation and has it changed in place from then on: the Vue renderer keeps the list a combo
// had when it drew the node and reads its entries again each time the dropdown opens, so a new list set later (the
// catalog arriving, a model change) would never reach it.
const ownLists = new WeakMap<IBaseWidget, unknown[]>();

function ownList(w: IBaseWidget | undefined): unknown[] {
	const values: unknown = w?.options.values;
	const items: unknown[] = Array.isArray(values) ? values : [];
	const list = [...items];
	if (!w) return list;
	ownLists.set(w, list);
	w.options.values = list;
	return list;
}

// The combo w lists `values`; with `fit`, a value the list does not hold becomes its first.
function narrow(w: IBaseWidget | undefined, values: unknown, fit: boolean): void {
	if (!w || !isStrings(values) || !values.length) return;
	const own = ownLists.get(w);
	const list = own && own === w.options.values ? own : ownList(w);
	list.splice(0, list.length, ...values);
	if (fit && !values.some((v) => v === w.value)) {
		w.value = values[0];
		see(w);
	}
}

// modelChanged: a user model (or LM Loader family) change, which also fits the values.
function applyModel(node: LGraphNode, cat: unknown, modelChanged = false): void {
	const model = catalogModel(cat, node);
	if (!model) return;
	const fit = modelChanged && !field(catalogFamily(cat, node), "error");
	narrow(widget(node, "precision"), field(model, "precisions"), fit);
	const thinking = widget(node, "thinking");
	if (thinking) {
		const modelThinks = Boolean(field(model, "thinking"));
		if (fit && !modelThinks && thinking.value) thinking.value = false;
		// A thinking left on stays enabled, so it can be turned off.
		thinking.disabled = !modelThinks && !thinking.value;
	}
	node.setDirtyCanvas?.(true, false);
}

// LM Loader: the model and lora combos list the selected family's, then the precision follows the model.
// familyChanged: a user family change, which also fits the values. On an LM node (no family widget): applyModel.
function applyFamily(node: LGraphNode, cat: unknown, familyChanged = false): void {
	if (widget(node, "family")) {
		const family = catalogFamily(cat, node);
		const models = field(family, "models");
		if (!isRecord(models)) return;
		const fit = familyChanged && !field(family, "error");
		narrow(widget(node, "model"), Object.keys(models), fit);
		narrow(widget(node, "lora"), field(family, "loras"), fit);
	}
	applyModel(node, cat, familyChanged);
}

// The config node plugged into this LM node shows its defaults when this is its first LM node.
function refreshLinkedConfig(node: LGraphNode, cat: unknown): void {
	const slot = node.findInputSlot("config");
	const config = slot >= 0 && node.graph ? node.getInputNode(slot) : null;
	if (config && config.type === field(cat, "config_node")) refreshDefaults(config, cat);
}

// An LM node or LM Loader (a family widget, no thinking, no config input: the calls on the missing ones do
// nothing).
function installLMNode(nodeType: typeof LGraphNode): void {
	const proto = nodeType.prototype;
	after(proto, "onNodeCreated", function (this: LGraphNode) {
		// The combos narrow() lists, each on a list of its own before the Vue renderer draws the node.
		for (const name of widget(this, "family") ? ["model", "precision", "lora"] : ["precision"])
			ownList(widget(this, name));
		afterChange(widget(this, "family"), () => withCatalog((cat) => applyFamily(this, cat, true)));
		afterChange(widget(this, "model"), () =>
			withCatalog((cat) => {
				applyModel(this, cat, true);
				refreshLinkedConfig(this, cat);
			}),
		);
		after(widget(this, "thinking"), "callback", (_value: TWidgetValue) =>
			withCatalog((cat) => {
				applyModel(this, cat);
				refreshLinkedConfig(this, cat);
			}),
		);
		withCatalog((cat) => applyFamily(this, cat));
	});
	after(proto, "onConfigure", function (this: LGraphNode, _info: ISerialisedNode) {
		see(widget(this, "family"));
		see(widget(this, "model"));
		withCatalog((cat) => applyFamily(this, cat));
	});
	after(proto, "refreshComboInNode", function (this: LGraphNode, defs?: Record<string, ComfyNodeDef>) {
		// Runs before the refresh puts the full lists back, hence after the catalog read.
		catalogRefreshed(defs);
		withCatalog((cat) => applyFamily(this, cat));
	});
}

// ---------------------------------------------------------------------------
// LM Config node
// ---------------------------------------------------------------------------

// The first LM node the config output is linked to, among the catalog's family nodes.
function firstLinkedLM(node: LGraphNode, cat: unknown): LGraphNode | null {
	const types = new Set(entries(field(cat, "families")).map((f) => field(f, "node")));
	const slot = node.outputs?.findIndex((o) => o.type === CONFIG_TYPE) ?? -1;
	if (slot < 0 || !node.graph) return null;
	return node.getOutputNodes(slot)?.find((n) => types.has(n.type)) ?? null;
}

// Un-edited fields take the linked LM node's defaults for its model and mode. Values are set from
// code, so the field callbacks (which mark a field edited) are not called. Unlinked, or a model the
// catalog does not know: the values stay.
function refreshDefaults(node: LGraphNode, cat: unknown): void {
	const lm = firstLinkedLM(node, cat);
	const model = lm && catalogModel(cat, lm);
	if (!lm || !model) return;
	const mode = field(model, "thinking") && widget(lm, "thinking")?.value ? "thinking_on" : "thinking_off";
	const defaults = field(field(model, "defaults"), mode);
	// A number outside the widget's range (a user models.yaml may give temperature 0) is shown at the nearest end.
	if (defaults) showValues(node, FIELDS, scalars(defaults));
}

function resetToDefaults(node: LGraphNode): void {
	setEdited(node, [], FIELDS);
	withCatalog((cat) => refreshDefaults(node, cat));
}

function installConfigNode(nodeType: typeof LGraphNode): void {
	const proto = nodeType.prototype;
	after(proto, "onNodeCreated", function (this: LGraphNode) {
		installEditedFields(this, FIELDS);
	});

	after(proto, "onConfigure", function (this: LGraphNode, _info: ISerialisedNode) {
		for (const name of FIELDS) see(widget(this, name));
	});

	// The defaults follow the output's links. A link into a field needs nothing here: the backend applies it.
	after(
		proto,
		"onConnectionsChange",
		function (
			this: LGraphNode,
			side: ISlotType,
			_index: number,
			_isConnected: boolean,
			_link: LLink | null | undefined,
			_slot: INodeInputSlot | INodeOutputSlot,
		) {
			if (app.configuringGraph) return;
			if (side === liteGraph().OUTPUT) withCatalog((cat) => refreshDefaults(this, cat));
		},
	);

	// The node menu: the legacy canvas and the Vue renderer's menu both read getExtraMenuOptions.
	after(
		proto,
		"getExtraMenuOptions",
		function (this: LGraphNode, _canvas: LGraphCanvas, options: (IContextMenuValue | null)[]) {
			options.push({ content: "Reset to model defaults", callback: () => resetToDefaults(this) });
		},
	);

	after(proto, "refreshComboInNode", function (this: LGraphNode, defs?: Record<string, ComfyNodeDef>) {
		catalogRefreshed(defs);
		withCatalog((cat) => refreshDefaults(this, cat));
	});
}

// ---------------------------------------------------------------------------
// Extension
// ---------------------------------------------------------------------------

// The config node makes a BC_LM_CONFIG.
function isConfigDef(nodeData: ComfyNodeDef): boolean {
	return (nodeData?.output ?? []).includes(CONFIG_TYPE);
}

// An LM node takes a BC_LM_CONFIG on its `config` input; LM Loader makes a BC_LM.
function isLMDef(nodeData: ComfyNodeDef): boolean {
	const input = nodeData?.input ?? {};
	return (
		[input.required?.config, input.optional?.config].some((spec) => spec?.[0] === CONFIG_TYPE) ||
		(nodeData?.output ?? []).includes(LM_TYPE)
	);
}

app.registerExtension({
	name: "BCNodes.LM",

	beforeRegisterNodeDef(nodeType, nodeData) {
		if (isConfigDef(nodeData)) installConfigNode(nodeType);
		else if (isLMDef(nodeData)) installLMNode(nodeType);
	},

	// Called once per node-definition refresh with the defs the nodes got, so a refresh with no LM
	// node in the graph still drops the cached catalog.
	refreshComboInNodes(defs: unknown) {
		catalogRefreshed(defs);
	},
});
