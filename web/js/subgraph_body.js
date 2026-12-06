// A subgraph node's body as BCNodes 2.1.1 saved it. Its Fast Groups Bypasser set the mode of every node in a subgraph
// node's body, the bodies of the subgraph nodes in it included, with the subgraph node's own; it now sets the subgraph
// node's own mode only. A workflow 2.1.1 saved with a subgraph node switched off keeps its whole body
// bypassed, which switching the node on alone would leave out of the prompt. No extension is registered here: ComfyUI
// loads every .js under web/ as an extension, and this module only exports.

const MODE_ALWAYS = 0;
const MODE_MUTE = 2;
const MODE_BYPASS = 4;

// Every node in `node`'s body, the bodies of the subgraph nodes in it included.
function bodyNodes(node, nodes = new Set()) {
	for (const n of node.subgraph.nodes) {
		if (nodes.has(n)) continue;
		nodes.add(n);
		if (n.isSubgraphNode()) bodyNodes(n, nodes);
	}
	return nodes;
}

// Called by Fast Groups Bypasser right after it switched `node` on. When `node` is a subgraph node whose body, the
// bodies of the subgraph nodes in it included, has every node bypassed (the state 2.1.1 saved), the body is switched
// on with it, with a console line; it then has nodes on, so this happens once. A body where only some nodes are
// bypassed or muted was set by the user and stays: a console line says how many of them stay bypassed and muted.
export function switchOnSavedBody(node) {
	if (!node.isSubgraphNode()) return;
	const nodes = [...bodyNodes(node)];
	const line = `[BCNodes] Fast Groups Bypasser: subgraph node #${node.id} "${node.title}" switched on`;
	if (nodes.length && nodes.every((n) => n.mode === MODE_BYPASS)) {
		for (const n of nodes) n.mode = MODE_ALWAYS;
		console.info(`${line} with every node in its body bypassed, as BCNodes 2.1.1 saved it; its body is switched on too`);
		return;
	}
	const bypassed = nodes.filter((n) => n.mode === MODE_BYPASS).length;
	const muted = nodes.filter((n) => n.mode === MODE_MUTE).length;
	if (bypassed || muted) {
		console.info(`${line}; nodes in its body left as they are: ${bypassed} bypassed, ${muted} muted`);
	}
}
