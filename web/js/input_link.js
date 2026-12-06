// The link into a node's input, for any node. A subgraph node overrides getInputLink with another meaning (frontend
// 1.59.15, SubgraphNode.ts): the link inside its body into the subgraph's output of that index, which throws when the
// index is at or past the subgraph's output count. LGraphNode's own getInputLink reads the link store for the node's
// input, subgraph nodes included. No extension is registered here: ComfyUI loads every .js under web/ as an
// extension, and this module only exports.

// The link into `node`'s input `slot`, or null; throws like getInputLink on a node without a graph.
export function inputLink(node, slot) {
	return LiteGraph.LGraphNode.prototype.getInputLink.call(node, slot);
}
