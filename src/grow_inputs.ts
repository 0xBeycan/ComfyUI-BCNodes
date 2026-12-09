import type { ISlotType, LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { app } from "../../../scripts/app.js";

// Growing inputs: slots <prefix>1, <prefix>2, ... of one type, with exactly one empty slot after the last
// connected one (the next appears once the last is linked) and contiguous names when a slot in the middle is
// disconnected, never fewer than `min`. ComfyUI passes every linked input to the node whether declared or not
// (its optional mapping answers for any name: nodes/common.FlexibleOptionalInputType), so the extra slots need
// nothing on the Python side. Used by Join Image Lists (In1, In2, ...) and Claude (image_1, image_2, ...).
//
// A gap closes by moving each later link up one slot, never by removing the empty slot: every slot keeps its place.
// The slots the backend declares (In1, In2; image_1) sit where the node's definition puts them, between other
// declared inputs (Claude's widgets follow image_1), and a saved workflow's links name their slot by index. When a
// workflow loads, the frontend lays the declared inputs out in the definition's order, so a declared name moved
// elsewhere (by removing its slot and renaming a later one) would take its link to another input.

function listSlots(node: LGraphNode, slotRe: RegExp): number[] {
	const slots: number[] = [];
	for (let i = 0; i < node.inputs.length; i++) {
		if (slotRe.test(String(node.inputs[i]?.name ?? ""))) slots.push(i);
	}
	return slots;
}

// The link on input `from` moved to input `to`, through the frontend's own connect (from the link's origin: a node's
// output or the subgraph's input) and disconnect.
function moveLink(node: LGraphNode, from: number, to: number): void {
	const graph = node.graph;
	const link = node.getInputLink(from);
	const input = node.inputs[to];
	if (!graph || !link || !input) return;
	const origin = graph.getNodeById(link.origin_id);
	if (origin) origin.connect(link.origin_slot, node, to);
	else if ("inputNode" in graph) graph.inputs[link.origin_slot]?.connect(input, node);
	node.disconnectInput(from);
}

// The nodes being settled: moving a link fires the node's connection hook, which settles again.
const settling = new WeakSet<LGraphNode>();

function stabilize(node: LGraphNode, prefix: string, type: ISlotType, min: number, slotRe: RegExp): boolean {
	if (settling.has(node)) return false;
	settling.add(node);
	try {
		return settleSlots(node, prefix, type, min, slotRe);
	} finally {
		settling.delete(node);
	}
}

function settleSlots(node: LGraphNode, prefix: string, type: ISlotType, min: number, slotRe: RegExp): boolean {
	let changed = false;
	const width = node.size[0];

	// Close the gaps: the linked slots move up, in order, into the first slots.
	let slots = listSlots(node, slotRe);
	let linked = 0;
	for (const slot of slots) {
		if (!node.isInputConnected(slot)) continue;
		const to = slots[linked];
		if (to !== undefined && to !== slot) {
			moveLink(node, slot, to);
			changed = true;
		}
		linked++;
	}

	// One free slot after the linked ones: the empty slots past it go, last first, but never below the `min` the
	// backend declares.
	slots = listSlots(node, slotRe);
	for (let k = slots.length - 1; k > linked && slots.length > min; k--) {
		const slot = slots[k];
		if (slot === undefined || node.isInputConnected(slot)) continue;
		node.removeInput(slot);
		slots = listSlots(node, slotRe);
		changed = true;
	}

	while (listSlots(node, slotRe).length < min) {
		node.addInput(`${prefix}${listSlots(node, slotRe).length + 1}`, type);
		changed = true;
	}

	// One free slot at the end, always.
	slots = listSlots(node, slotRe);
	const last = slots[slots.length - 1];
	if (last !== undefined && node.isInputConnected(last)) {
		node.addInput(`${prefix}${slots.length + 1}`, type);
		changed = true;
	}

	listSlots(node, slotRe).forEach((slot, k) => {
		const name = `${prefix}${k + 1}`;
		const input = node.inputs[slot];
		if (input && input.name !== name) {
			input.name = name;
			input.label = undefined;
			input.localized_name = undefined;
			changed = true;
		}
	});

	if (changed) {
		const computed = node.computeSize();
		node.setSize([Math.max(width, computed[0]), Math.max(node.size[1], computed[1])]);
		node.setDirtyCanvas?.(true, true);
	}
	return changed;
}

type GrowOptions = { prefix: string; type: ISlotType; min: number };
// The node hooks chained here, typed as function properties rather than methods: each original is read apart from
// the prototype and called on the node with apply, which the lint (unbound-method) cannot see for a method.
type Hooks = { [K in "onNodeCreated" | "onConfigure" | "onConnectionsChange"]?: LGraphNode[K] };

// Called from an extension's beforeRegisterNodeDef with the node's type.
export function growInputs(nodeType: typeof LGraphNode, { prefix, type, min }: GrowOptions): void {
	const slotRe = new RegExp(`^${prefix}\\d+$`);
	const settle = (node: LGraphNode) => stabilize(node, prefix, type, min, slotRe);

	const proto: Hooks = nodeType.prototype;
	const onNodeCreated = proto.onNodeCreated;
	proto.onNodeCreated = function (...args) {
		const r = onNodeCreated?.apply(this, args);
		try {
			settle(this);
		} catch (e) {
			console.error("[BCNodes]", e);
		}
		return r;
	};

	// Saved workflows carry their own slot list; settle it after configure
	// rather than on every connection event fired while loading.
	const onConfigure = proto.onConfigure;
	proto.onConfigure = function (...args) {
		const r = onConfigure?.apply(this, args);
		try {
			settle(this);
		} catch (e) {
			console.error("[BCNodes]", e);
		}
		return r;
	};

	const onConnectionsChange = proto.onConnectionsChange;
	proto.onConnectionsChange = function (...args) {
		const r = onConnectionsChange?.apply(this, args);
		if (!app.configuringGraph) settle(this);
		return r;
	};
}
