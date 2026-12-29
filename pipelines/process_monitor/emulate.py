"""Emulate: a rough estimate of a workflow's RAM and VRAM before it runs.

Built per component, never from one pixel ratio:
  - weights: fixed, from the safetensors header of every model file a node names (no model load);
  - tensors: exact from sizes (profiles.image_bytes, mask_bytes, wan_latent_bytes), propagated
    through the graph by a per-node-type profile (profiles.py);
  - output cache: every output stays in RAM until the prompt ends, summed in execution order;
  - node-internal transients (clone, stack, concat): from the profile, where its code was read. A
    node without a profile is listed as "not counted", never guessed.
Bypassed and muted nodes are listed, not added (they are not in the prompt the frontend sends;
the workflow says why). Subgraphs arrive expanded (`outer:inner` ids).

A video workflow (a video loader in the prompt) also gets a table of resolution x frame count.
Once a workflow has run armed, its measured nodes replace the formulas, scaled by the pixel count
of the scenario over the measured one; the workflow as it is by what its video loader loads now
over the measured one. The measurement stands only for the workflow it ran (workflow_changes): any
other change (a node added, removed or of another class, an input of another value) leaves every
row estimated and the label says why. A model file that cannot be read is named on its row, its
weights not counted. A widget a link feeds (a model name, a loader's size) takes the value the link
brings through core's primitive nodes and the pack's Seed (libs/prompt_links.widget_value, as Save
Image follows a linked key); one whose value exists only at run time is read as unknown.

Where the weights sit in RAM follows ComfyUI: one that pins (CUDA) keeps every loaded model's weights in RAM, pinned,
whether or not they fit in VRAM, up to its pin limit, and drops them when RAM runs short (fit). A LoRA is merged
into the model it patches: its file is read, not kept, so it adds no RAM of its own.

`env` is the node layer's adapter: return_types(class_type), input_types(class_type),
model_path(name), weights(path), is_lora(path), video_meta(name) -> {"width", "height", "frames", "fps"} or None,
image_size(name) -> (width, height) or None, pinned() -> (bytes ComfyUI holds pinned for its loaded models now, its
pin limit), (None, None) on a ComfyUI without those counters.
"""

from ...libs.prompt_links import widget_value
from .profiles import PROFILES, Ctx, NotCounted, is_link

LABEL = "rough estimate; a real measurement exists only after the workflow has run once"
GIB = 1 << 30
GPUS = (("RTX 4090", 24 * GIB), ("RTX 5090", 32 * GIB))
RESOLUTIONS = (("480p", 480, 832), ("720p", 720, 1280), ("1080p", 1080, 1920))  # label, width, height (portrait)
FRAME_COUNTS = (81, 161, 321, 641)
VIDEO_LOADERS = ("VHS_LoadVideo", "VHS_LoadVideoPath", "BCVLoadVideo")
SCALARS = {"INT", "FLOAT", "STRING", "BOOLEAN", "NUMBER", "*"}
DATA = {"IMAGE", "MASK", "LATENT", "CONDITIONING", "AUDIO", "CLIP_VISION_OUTPUT"}
HANDLES = {"MODEL", "CLIP", "VAE", "CLIP_VISION", "CONTROL_NET", "UPSCALE_MODEL", "STYLE_MODEL", "GLIGEN"}
MODEL_FILES = (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin", ".gguf")
MODES = {2: "muted", 4: "bypassed"}
# the inputs the packs' on_prompt handlers write into the prompt the server runs (this pack's nodes/common.STAMP,
# ComfyUI-BCVideoNodes' own): no part of the workflow the frontend sends
STAMPS = ("bc_linked_heavy", "bcv_linked_heavy")


# -- the graph -----------------------------------------------------------------------------------

def execution_order(prompt):
    """Node ids in a dependency order (Kahn), ties broken by prompt order."""
    deps = {nid: {v[0] for v in node.get("inputs", {}).values() if is_link(v) and v[0] in prompt} for nid, node in prompt.items()}
    order, done = [], set()
    while len(order) < len(prompt):
        ready = [nid for nid in prompt if nid not in done and deps[nid] <= done]
        if not ready:
            raise ValueError("the prompt has a dependency cycle")
        order.extend(ready)
        done.update(ready)
    return order


def skipped_nodes(workflow):
    """[{"id", "class_type", "title", "status"}] of muted and bypassed nodes, subgraph members included."""
    out = []
    graphs = [("", (workflow or {}).get("nodes", []))]
    graphs += [(f"{sg.get('name', sg.get('id'))}: ", sg.get("nodes", [])) for sg in ((workflow or {}).get("definitions") or {}).get("subgraphs", [])]
    for prefix, nodes in graphs:
        for n in nodes:
            if n.get("mode") in MODES:
                out.append({"id": str(n.get("id")), "class_type": n.get("type"), "title": prefix + (n.get("title") or n.get("type") or ""),
                            "status": MODES[n["mode"]]})
    return out


def _weights(node, env, cache, prompt):
    """(the weights of the model files the node names, each found and read once per cache; "<name> cannot be read
    (...)" for each one found that cannot be read: its weights are not counted, the estimate goes on). A name a link
    feeds is followed through core's primitive nodes (libs/prompt_links.widget_value, as Save Image follows a
    linked key)."""
    files, unreadable = [], []
    for value in node.get("inputs", {}).values():
        value, _ = widget_value(value, prompt)
        if isinstance(value, str) and value.lower().endswith(MODEL_FILES):
            if value not in cache:
                path = env.model_path(value)
                try:
                    cache[value] = None if path is None else {"name": value, **env.weights(path), "lora": env.is_lora(path)}
                except (OSError, ValueError) as e:
                    cache[value] = {"name": value, "error": f"{value} cannot be read ({type(e).__name__}: {e})"}
            info = cache[value]
            if info is not None and "error" in info:
                unreadable.append(info["error"])
            elif info is not None:
                files.append(info)
    return files, unreadable


def estimate(prompt, env, scenario=None, measured=None, weight_cache=None):
    """Per-node rows and totals for one scenario ({"frames", "w", "h"} for the video loaders, None =
    the workflow as it is)."""
    weight_cache = {} if weight_cache is None else weight_cache
    measured_nodes = (measured or {}).get("nodes", {})
    upstream, models, types_of, rows, unread = {}, {}, {}, [], set()
    consumed = {}  # node id -> its output slots some node links
    for node in prompt.values():
        for value in node.get("inputs", {}).values():
            if is_link(value):
                consumed.setdefault(value[0], set()).add(value[1])
    ratio, measured_note = _ratio(prompt, measured_nodes, scenario, env, consumed)
    cache = 0
    ram_peak = vram_peak = (0, None)
    for nid in execution_order(prompt):
        node = prompt[nid]
        row = {"id": nid, "class_type": node["class_type"], "title": (node.get("_meta") or {}).get("title") or node["class_type"]}
        files, unreadable = _weights(node, env, weight_cache, prompt)
        types = types_of[nid] = env.return_types(node["class_type"])
        used = set()  # model files reaching this node through model-handle links (MODEL, VAE, ...)
        for value in node.get("inputs", {}).values():
            if is_link(value) and value[0] in models and _carries_models(types_of[value[0]], value[1]):
                used |= models[value[0]]
        models[nid] = used | {f["name"] for f in files}
        vram = sum(weight_cache[name]["bytes"] for name in used if weight_cache.get(name))
        row.update(weights=files, vram_need=vram)
        try:
            outputs, transient, note = _profile(node, types, Ctx(node, upstream, scenario, env, consumed.get(nid, set()), prompt))
            row["status"], row["note"] = "counted", note
        except NotCounted as e:
            outputs, transient = {}, None
            row["status"], row["note"] = "not counted", str(e)
        upstream[nid] = outputs
        out_bytes = sum(t["bytes"] for t in outputs.values() if not t.get("shared"))
        row["outputs"] = [{"slot": s, **{k: t[k] for k in ("type", "shape", "bytes")}, "shared": bool(t.get("shared"))}
                          for s, t in sorted(outputs.items())]
        m = measured_nodes.get(nid)
        if m and m.get("state") == "executed" and ratio is not None:
            # the measured node replaces the formula; downstream profiles keep the formula shapes
            added = m.get("new_bytes", m["output_bytes"])
            out_bytes = int(added * ratio)
            # ram_peak and ram_start are the RAM reading (page cache out: memory.peak is ram_peak_raw); a model the node
            # loaded grew ComfyUI's pinned weights in it, counted from the model's file, not as the node's tensors
            loaded = max(0, (m.get("pinned_end") or 0) - (m.get("pinned_start") or 0))
            transient = int(max(0, m["ram_peak"] - m["ram_start"] - added - loaded) * ratio)
            row["status"], row["note"] = "measured", measured_note
        if unreadable:  # its tensors are counted, the weights not: the node is listed with the not counted ones
            row["note"] = f"{row['note']}; weights not counted: {'; '.join(unreadable)}"
            unread.add(nid)
        row.update(output_bytes=out_bytes, transient=transient)
        at_node = cache + out_bytes + (transient or 0)
        cache += out_bytes
        row.update(ram_at_node=at_node, cache_after=cache)
        ram_peak = max(ram_peak, (at_node, nid), key=lambda x: x[0])
        vram_peak = max(vram_peak, (vram, nid), key=lambda x: x[0])
        rows.append(row)
    readable = [w for w in weight_cache.values() if w and "error" not in w]
    weights_total = sum(w["bytes"] for w in readable)
    return {"rows": rows, "ram_peak": ram_peak[0], "ram_peak_node": ram_peak[1], "vram_peak": vram_peak[0],
            "vram_peak_node": vram_peak[1], "cache_total": cache, "weights_total": weights_total,
            "weights_ram": sum(w["bytes"] for w in readable if not w.get("lora")),
            "not_counted": [r["id"] for r in rows if r["status"] == "not counted" or r["id"] in unread]}


def _carries_models(types, slot):
    """An output that is neither a number nor tensor data hands a model on (MODEL, VAE, CLIP, a pack's
    own model type)."""
    kind = types[slot] if slot < len(types) else None
    return kind is not None and kind not in SCALARS and kind not in DATA


def _profile(node, types, ctx):
    profile = PROFILES.get(node["class_type"])
    if profile is not None:
        try:
            return profile(ctx)
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as e:  # a widget value the profile cannot size
            raise NotCounted(f"cannot size {node['class_type']} from its inputs ({e!r})") from None
    data = [t for t in types if t not in SCALARS and t not in HANDLES]
    if data:
        raise NotCounted(f"no cost profile for {node['class_type']} (outputs {', '.join(data)})")
    return {}, 0, "outputs are numbers or model handles (weights are counted at the loaders)"


def _ratio(prompt, measured_nodes, scenario, env, consumed):
    """(the factor a measured node's bytes are scaled by, the note of its row), or (None, None): the measurement is
    not used. The factor is the video loader's pixels over the measured run's: the scenario's, or, for the workflow
    as it is, what the loader loads now (another frame cap, size or video since the measured run). A scenario
    without a loader measured with frames (an unlinked images output is measured with 0 frames) has nothing to
    scale by: None. The workflow as it is without one, or with a loader whose size now cannot be told: 1.0, and
    the second says so."""
    if not measured_nodes:
        return None, None
    for nid, node in prompt.items():
        m = measured_nodes.get(nid)
        if node["class_type"] in VIDEO_LOADERS and m and m.get("outputs"):
            n, h, w = m["outputs"][0]["shape"][:3]
            if n * h * w:
                if scenario is not None:
                    pixels = scenario["frames"] * scenario["h"] * scenario["w"]
                else:
                    pixels, why = _loaded_pixels(node, env, consumed.get(nid, set()), prompt)
                    if pixels is None:
                        return 1.0, f"measured run, not scaled: the video loader's size now is not known ({why})"
                ratio = pixels / (n * h * w)
                return ratio, f"measured run, scaled x{ratio:.2f}"
    return (1.0, "measured run, scaled x1.00") if scenario is None else (None, None)


def _loaded_pixels(node, env, consumed, prompt):
    """(frames x height x width the video loader `node` loads as the workflow is now, None) from its profile, or
    (None, why) when the profile cannot size it, or reads a widget a link feeds from a node whose value exists only at
    run time (its value is not in the prompt: the profile would size the loader by the widget's default)."""
    ctx = Ctx(node, {}, None, env, consumed, prompt)
    try:
        outputs, _, _ = _profile(node, env.return_types(node["class_type"]), ctx)
        why = "its profile gives no frame size"
    except NotCounted as e:
        outputs, why = {}, str(e)
    if ctx.linked_reads:
        return None, "linked " + ", ".join(dict.fromkeys(ctx.linked_reads))
    for t in outputs.values():
        if t.get("n") is not None:
            return t["n"] * t["h"] * t["w"], None
    return None, why


def pinning(pinned):
    """(bytes ComfyUI holds pinned now, its pin limit) when it keeps loaded models' weights pinned in RAM: pinned()
    gave both counters and a positive limit (no CUDA, --disable-pinned-memory: a limit of 0 or below); else None."""
    now, limit = pinned
    if now is None or limit is None or limit <= 0:
        return None
    return int(now), int(limit)


def targets(device):
    """The GPUs the fit check sets the estimate against: the one ComfyUI runs on (`device`: (name, total VRAM), None
    on no CUDA device) first, then GPUS."""
    return GPUS if device is None else ((f"this GPU: {device[0]}", device[1]), *GPUS)


def fit(result, ram_limit, ram_now, pinned=(None, None), gpus=GPUS):
    """Per target GPU (`gpus`: (name, VRAM) pairs): VRAM need against it, and RAM need against the RAM limit.

    With pinning (`pinning`), RAM need is the same for every GPU: the RAM in use now without the weights ComfyUI holds
    pinned now (the models loaded now: this workflow's, loaded again, or another's, which ComfyUI drops when RAM runs
    short), + this workflow's weights in RAM (LoRAs left out, up to the pin limit) + the tensor peak. Without it, the
    RAM in use now (ComfyUI, loaded models, the last prompt's cached outputs: an upper bound) + the tensor peak + the
    weights that do not fit in VRAM."""
    held = pinning(pinned)
    out = []
    for name, vram in gpus:
        if held is not None:
            now, limit = held
            ram_need = max(0, (ram_now or 0) - now) + min(result["weights_ram"], limit) + result["ram_peak"]
        else:
            ram_need = (ram_now or 0) + result["ram_peak"] + max(0, result["weights_total"] - vram)
        out.append({"gpu": name, "vram": vram, "vram_fits": result["vram_peak"] <= vram, "ram_need": ram_need,
                    "ram_limit": ram_limit, "ram_fits": ram_limit is None or ram_need <= ram_limit})
    return out


def workflow_changes(prompt, measured, env):
    """Why `measured` (an armed run's measurement, the prompt it ran under "prompt") does not stand for `prompt`, or
    "" when it does. A change is a node added, removed or of another class, or an input of another value; not a
    change: a video loader's inputs (the measurement is scaled by what the loader loads), a seed the frontend
    draws anew after each run (reseeded) and the link stamps the server adds (STAMPS)."""
    then = measured.get("prompt")
    if not isinstance(then, dict):
        return "the measurement was saved without the workflow it ran (an older file)"
    changes, options = [], {}
    for nid, node in prompt.items():
        old = then.get(nid)
        class_type = node["class_type"]
        if not isinstance(old, dict):
            changes.append(f"node {nid} added")
        elif old.get("class_type") != class_type:
            changes.append(f"node {nid} is {class_type}, was {old.get('class_type')}")
        elif class_type not in VIDEO_LOADERS:
            inputs, before = node.get("inputs", {}), old.get("inputs", {})
            names = [name for name in dict.fromkeys([*inputs, *before]) if inputs.get(name) != before.get(name)
                     and name not in STAMPS and not reseeded(class_type, name, inputs.get(name), env, options)]
            if names:
                changes.append(f"node {nid} {class_type}: {', '.join(names)}")
    changes += [f"node {nid} removed" for nid in then if nid not in prompt]
    if not changes:
        return ""
    more = f" and {len(changes) - 3} more" if len(changes) > 3 else ""
    return f"the workflow changed since its measured run ({'; '.join(changes[:3])}{more})"


def reseeded(class_type, name, value, env, cache):
    """True for an input the frontend sets anew after each run, as its widgets read the node's input spec: an INT
    with control_after_generate on, or an INT seed / noise_seed without that option (core's legacy rule); BC_Seed at
    -1 (a new seed each run, drawn when the prompt is sent). `cache`: class type -> {input: (type, options)}."""
    if class_type == "BC_Seed" and name == "seed" and value == -1:
        return True
    if class_type not in cache:
        try:
            types = env.input_types(class_type)
        except KeyError:  # a class ComfyUI does not have: nothing is known of its inputs
            types = {}
        specs = {}
        for section in ("required", "optional"):
            for key, spec in dict(types.get(section) or {}).items():
                if isinstance(spec, (tuple, list)) and spec:
                    specs[key] = (spec[0], spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {})
        cache[class_type] = specs
    kind, options = cache[class_type].get(name, (None, {}))
    control = options.get("control_after_generate")
    return kind == "INT" and (bool(control) if control is not None else name in ("seed", "noise_seed"))


def emulate(prompt, workflow, env, ram_limit, ram_now, measured=None, node_cost_s=None, device=None):
    """The Emulate tab: the workflow as it is, the scenario table for a video workflow, the fit
    check (against `targets(device)`) and what per-node measurement would add to the run. A measurement of another workflow (workflow_changes)
    is not used: every row is estimated and the label says why."""
    headline = LABEL
    changes = workflow_changes(prompt, measured, env) if measured else ""
    if changes:
        headline, measured = f"rough estimate: {changes}; arm a run again to measure it", None
    weight_cache = {}
    pinned = env.pinned()
    gpus = targets(device)
    current = estimate(prompt, env, None, measured, weight_cache)
    table = None
    if any(node["class_type"] in VIDEO_LOADERS for node in prompt.values()):
        # a loader's frames, when it outputs them (an unlinked heavy output is dropped)
        own = [r["outputs"][0]["shape"][0] for r in current["rows"]
               if r["class_type"] in VIDEO_LOADERS and r["outputs"] and r["outputs"][0]["type"] == "IMAGE"]
        frames = sorted(set(FRAME_COUNTS) | set(own))
        table = {"frames": frames, "rows": []}
        for label, w, h in RESOLUTIONS:
            cells = []
            for n in frames:
                r = estimate(prompt, env, {"frames": n, "w": w, "h": h}, measured, weight_cache)
                cells.append({"ram_peak": r["ram_peak"], "vram_peak": r["vram_peak"], "fit": fit(r, ram_limit, ram_now, pinned, gpus)})
            table["rows"].append({"label": label, "w": w, "h": h, "cells": cells})
    nodes = len(prompt)
    return {
        "label": headline, "current": current, "ram_now": ram_now, "fit": fit(current, ram_limit, ram_now, pinned, gpus),
        # how the fit counts weights in RAM: pinned (ComfyUI keeps them all) with its counters, else the VRAM spill
        "weights_in_ram": None if (held := pinning(pinned)) is None else {"pinned_now": held[0], "pin_limit": held[1]},
        "table": table,
        "skipped": skipped_nodes(workflow), "calibrated": bool(measured),
        "measure_cost_s": None if node_cost_s is None else node_cost_s * nodes, "nodes": nodes,
    }
