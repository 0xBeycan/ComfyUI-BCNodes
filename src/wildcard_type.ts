import type { ISlotType, LGraph, LGraphNode, LinkId, LLink } from "@comfyorg/comfyui-frontend-types";

// Wildcard sockets whose type follows what is connected, shared by Any Switch
// and Select Switch. The type is taken from the first given input that has a
// typed link, else from the first typed target of output 0, else "*". Setting
// it on the inputs and the output lets the canvas reject mismatched links and
// show the real type on the output. No extension is registered here: ComfyUI
// loads every .js under web/ as an extension, and this module only exports.

function linkById(graph: LGraph | null, id: LinkId): LLink | undefined {
	return graph?.links?.get?.(id) ?? graph?.links?.[id];
}

export function followedType(node: LGraphNode, slots: readonly number[]): ISlotType {
	const graph = node.graph;
	for (const i of slots) {
		const link = graph ? node.getInputLink(i) : null; // a node not yet in a graph has no links
		if (link?.type && link.type !== "*") return link.type;
	}
	const links = node.outputs?.[0]?.links ?? []; // deprecated-kept: frontend 1.59.15's replacement (getOutputNodes) gives the nodes, not the target slots whose type this reads
	for (const id of links) {
		const link = linkById(graph, id);
		if (!link) continue;
		const type = graph?.getNodeById?.(link.target_id)?.inputs?.[link.target_slot]?.type;
		if (type && type !== "*") return type;
	}
	return "*";
}

// Sets `type` on the given inputs and on output 0 (type and label). Returns
// whether anything changed.
export function applyType(node: LGraphNode, slots: readonly number[], type: ISlotType): boolean {
	let changed = false;
	for (const i of slots) {
		const input = node.inputs[i];
		if (input && input.type !== type) {
			input.type = type;
			changed = true;
		}
	}
	const output = node.outputs?.[0];
	if (output && output.type !== type) {
		output.type = type;
		output.label = String(type);
		changed = true;
	}
	return changed;
}
