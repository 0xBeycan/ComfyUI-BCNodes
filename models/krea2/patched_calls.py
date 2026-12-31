"""Core's Krea 2 told, before its forward, that a model call will carry patches.

From ComfyUI 0.49.0 core's SingleStreamDiT.forward runs a call inside its memory compiler's allocation graph
(comfy.model_prefetch.malloc_graph_scope) unless the call's transformer_options hold patches: a tensor a patch keeps
alive can be freed where the graph does not allow it, which aborts the process (cuMemFreeAsync:
CUDA_ERROR_INVALID_VALUE). Core decides before it runs the DIFFUSION_MODEL wrappers, so it cannot see a patch one of
them adds. A wrapper that adds patches is a PatchingWrapper, put on the model with put_on: an APPLY_MODEL wrapper,
which runs before core's forward, enters an empty patch list (MARK, a name core never reads) into the options of
exactly the calls the wrapper will patch, and core leaves the graph off for them. An older core, without the graph,
runs those calls as before.
"""

MARK = "bcnodes_krea2_patched_call"


class PatchingWrapper:
    """A DIFFUSION_MODEL wrapper that adds patches to its call's own options."""

    def adds_patches(self, ref_latents, transformer_options):
        """Whether a call with these reference latents and options gets patches from this wrapper."""
        raise NotImplementedError

    def apply_model(self, executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={},
                    **kwargs):
        """The APPLY_MODEL wrapper, as BaseModel.apply_model."""
        if self.adds_patches(kwargs.get("ref_latents"), transformer_options):
            transformer_options = {**transformer_options,
                                   "patches": {**transformer_options.get("patches", {}), MARK: []}}
        return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)


def remove(patcher, key):
    """The PatchingWrapper under `key` taken off `patcher`, a clone the caller made."""
    from comfy.patcher_extension import WrappersMP

    for kind in (WrappersMP.DIFFUSION_MODEL, WrappersMP.APPLY_MODEL):
        patcher.remove_wrappers_with_key(kind, key)


def put_on(patcher, key, wrapper):
    """`wrapper`, a PatchingWrapper, on `patcher`, a clone the caller made, in place of an earlier one under `key`."""
    from comfy.patcher_extension import WrappersMP

    remove(patcher, key)
    patcher.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, key, wrapper)
    patcher.add_wrapper_with_key(WrappersMP.APPLY_MODEL, key, wrapper.apply_model)
