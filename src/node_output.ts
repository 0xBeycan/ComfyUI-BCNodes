import type { LGraphNode } from "@comfyorg/comfyui-frontend-types";
import { api } from "../../../scripts/api.js";
import { app } from "../../../scripts/app.js";
import { isRecord } from "./narrow.js";

// A node's last output and its images' addresses. Shared by Image Comparer and Batch Gallery; not an extension.

// The address of an image a node wrote; with `preview` ("webp;80") ComfyUI sends it re-encoded, smaller.
export function viewUrl(info: unknown, preview?: string): string {
	// The node writes each as a string; one that is not is left out, as a missing one is.
	const get = (key: string, otherwise: string): string => {
		const value = isRecord(info) ? info[key] : undefined;
		return typeof value === "string" ? value : otherwise;
	};
	const q = new URLSearchParams({
		filename: get("filename", ""),
		subfolder: get("subfolder", ""),
		type: get("type", "temp"),
	});
	if (preview) q.set("preview", preview);
	return api.apiURL(`/view?${q}`);
}

// The node's last output, keyed the way the frontend stores it: the node id
// at the root, "<subgraph id>:<node id>" inside a subgraph.
export function storedOutput(node: LGraphNode): unknown {
	const g = node.graph;
	const key = !g || g === (g.rootGraph ?? g) ? String(node.id) : `${g.id}:${node.id}`;
	return app.nodeOutputs?.[key];
}
