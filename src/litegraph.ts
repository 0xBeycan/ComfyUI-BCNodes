import type { LiteGraphGlobal } from "@comfyorg/comfyui-frontend-types";

// The frontend's LiteGraph: the frontend puts it on window before it loads any extension (useGlobalLitegraph), and
// its types give it there as optional. Not an extension: the modules that use it register their own.
export function liteGraph(): LiteGraphGlobal {
	const { LiteGraph } = window;
	if (!LiteGraph) throw new Error("[BCNodes] the frontend's LiteGraph is not loaded");
	return LiteGraph;
}
