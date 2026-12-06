// Wildcard sockets whose type follows what is connected, shared by Any Switch
// and Select Switch. The type is taken from the first given input that has a
// typed link, else from the first typed target of output 0, else "*". Setting
// it on the inputs and the output lets the canvas reject mismatched links and
// show the real type on the output. No extension is registered here: ComfyUI
// loads every .js under web/ as an extension, and this module only exports.
// Links are read through the public connection API (inputLink: LGraphNode's
// getInputLink, which a target that is a subgraph node overrides; getOutputNodes);
// a node without a graph (onNodeCreated) has none.
import { inputLink } from "./input_link.js";

export function followedType(node, slots) {
	if (!node.graph) return "*";
	for (const i of slots) {
		const link = inputLink(node, i);
		if (link?.type && link.type !== "*") return link.type;
	}
	// The inputs fed from output 0, in link order.
	const fed = [];
	for (const target of new Set(node.getOutputNodes(0) ?? [])) {
		target.inputs.forEach((input, slot) => {
			const link = inputLink(target, slot);
			if (link && String(link.origin_id) === String(node.id) && link.origin_slot === 0) fed.push({ id: link.id, type: input.type });
		});
	}
	fed.sort((a, b) => a.id - b.id);
	for (const { type } of fed) if (type && type !== "*") return type;
	return "*";
}

// Sets `type` on the given inputs and on output 0 (type and label). Returns
// whether anything changed.
export function applyType(node, slots, type) {
	let changed = false;
	for (const i of slots) {
		const input = node.inputs[i];
		if (input.type !== type) {
			input.type = type;
			changed = true;
		}
	}
	const output = node.outputs?.[0];
	if (output && output.type !== type) {
		output.type = type;
		output.label = type;
		changed = true;
	}
	return changed;
}
