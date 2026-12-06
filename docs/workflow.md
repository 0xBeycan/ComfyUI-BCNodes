# Workflow

## `BC_ImageComparer` — Image Comparer

Two optional inputs → shown on the node. On the classic canvas the comparison is drawn on the node canvas itself, so it moves with the node. The first input, labelled `image_b`, is B and fills the node; while the pointer is over it, the second input, labelled `image_a`, is A and is painted from the left edge up to the pointer with a divider line and the A tag on the left, B on the right; leave the node and B shows alone. The input keys stay `image_a` (first) and `image_b` (second) so saved workflows keep their links; only the labels follow the sides. A row above the image holds, when a side has more than one image, the `A1 A2 B1 …` labels that pick the pair, and at its right two buttons (shown once an image has loaded). On the classic canvas the node keeps the size you give it and the image is letterboxed inside, each side fitted into the same box. In the Vue node renderer (the frontend's Nodes 2.0) the widget draws on a canvas of its own instead: its height is that row plus the image at the widget's width (4:3 until an image has loaded), it is painted again when an image loads, the node's result arrives or the pointer moves over it, and the divider follows the pointer over that canvas. The images are written to ComfyUI's temp folder like Preview Image does; the comparison lives with the run (it survives a tab switch, not a restart) and nothing is saved into the workflow file. Output node, no outputs.

The node shows a large image scaled down; the two buttons show its real pixels, in both renderers.

- The magnifier turns the loupe on and off. While it is on and the pointer is over the image, a square beside the pointer shows the pixels around it at 1:1, one image pixel per physical screen pixel, unsmoothed (a smaller image beside it is scaled with it, smoothed), split like the node: A left of the pointer's pixel, B from it on, with the tags at its top and a notch at the split. The graph's zoom does not change it.
- The ⛶ button opens the pair over the whole browser window. It opens at fit; the wheel zooms around the pointer from fit through 1:1 up to 8x of 1:1 or fit, whichever is larger (an image smaller than the window zooms from 1:1; one smaller than an eighth of the window opens at fit, above 8x, and zooms no further in), a drag pans, a double-click switches between fit and 1:1. The split follows the pointer at every zoom. Keys: `1` 1:1, `0` fit, `M` the loupe, Left / Right the previous / next pair when a side has more than one image (as the labels pick it: both sides step together, a side with fewer images stays on its last), Esc close (as does the button at the bottom right). Smoothing, per side: the image shown at true 1:1 (below) is drawn without smoothing at 1:1 and above, so at 1:1 every one of its pixels is one screen pixel exactly, and smoothed below 1:1; the other image, when it has the same size, is drawn the same way, and when it has another size (it is scaled with the first) it is always drawn smoothed, as a plain upscale shows it, never as blocks of its pixels. The bar at the bottom names the images shown with their sizes, the pair's place among several with its arrows, the zoom (100% is 1:1) and the loupe. No key reaches the graph while it is open, nor does a paste (which would paste nodes into it), a copy or a cut; Tab and ComfyUI's own Ctrl / Cmd and Alt shortcuts (Ctrl / Cmd + S and the like) do nothing, while the browser's zoom keeps working. Closing it leaves the node on the pair you left it on.
- Images of different sizes: the one with more pixels (B when both have as many) is the one shown at true 1:1, in the loupe and at 100% in the viewer. The other keeps the node's alignment, both fitted into one box (in the viewer the larger image's own frame), so it is scaled with it: a 512 px A beside a 1024 px B shows A enlarged 2x at 1:1, smoothed (as a bicubic upscale of it would look), so the comparison is with a plain upscale of A.

Neither the loupe's state nor the viewer is saved into the workflow.

## `BC_AnythingEverywhere` — Anything Everywhere

One node, any number of sources. Each source wired into the node is handed to **every unconnected input of the same type** in the workflow when the prompt is built — root graph and subgraph nodes alike. A connected slot takes the type and colour of its link (`VAE`, `CLIP`, …) and an empty `anything` slot is always kept at the bottom for the next one. The node properties `title_regex` and `input_regex` (right click → *Properties Panel*) narrow the targets by node title and input name; a node with a regex takes precedence over one without. A bypassed or muted Anything Everywhere does nothing.

On the canvas the node shows what it reaches: inputs it feeds get a glowing ring in the link's colour, every other free input a small dot (it could be fed), the node itself a green badge in its title bar (yellow when a regex restricts it, dim when it feeds nothing). The translucent phantom links from the node to the inputs it feeds are drawn when the node or the target is selected or under the pointer. Settings → *BCNodes › Anything Everywhere*: *Show links* (all off / selected nodes / mouseover node / selected and mouseover nodes / all on) and *Highlight connected and connectable inputs*.

Implementation: the API prompt that `graphToPrompt` returns is patched with the extra links, so queueing and *Export (API)* both contain them; no real links are drawn. Limits: the Anything Everywhere node and its source must sit in the root graph; a source that is a subgraph node's output is not resolved (a console warning says so, once per link).

**API / serverless mode:** the links only exist because the frontend wrote them into the prompt. A prompt exported from the frontend (*Export (API)*) carries them and runs anywhere. A prompt assembled without the frontend has no such links, so any input that depended on Anything Everywhere is simply missing and validation fails with `Required input is missing`. The Python side of the node is a no-op that is never executed.

## `BC_FastGroupsBypasser` — Fast Groups Bypasser

One toggle per group — the groups of the graph the node sits in and the groups inside every subgraph (placed inside a subgraph, it does not list the root graph's groups): on = the group's nodes are active, off = bypassed. A subgraph node inside a group gets its own mode set, as the frontend's own Bypass does; the nodes in its body keep theirs, since they belong to the subgraph, which every instance of it shares: another instance elsewhere stays as it is, and a node you muted inside stays muted. The frontend leaves the body of a bypassed subgraph node in the root graph out of the prompt. BCNodes 2.1.1 set every node in the body with the subgraph node, nested bodies included, so a workflow it saved with a group off has those bodies bypassed: when such a subgraph node is switched on and every node in its body is bypassed, the body is switched on with it, once, and the browser console names the node. A body where only some nodes are bypassed or muted is left as it is, and the console says how many of them stay bypassed and muted. The list follows the graph on a half-second tick — new, renamed and removed groups, and modes changed by other means. Right-click menu: *Bypass all*, *Enable all*, *Toggle all*.

**Known limitation of frontend 1.59.15:** a subgraph node nested in another subgraph keeps its body in the prompt when it is bypassed (`SubgraphNode.getInnerNodes` adds a nested body whatever the node's mode), output nodes (a Save, a Preview) included. The frontend's own Bypass gives the same; BCNodes 2.1.1 bypassed the body with the node.

Properties: `sort` (`position`, `alphanumeric` or `custom alphabet`), `customSortAlphabet` (letters, or comma-separated prefixes, that order the `custom alphabet` sort), `matchColors` (comma-separated group colours — names such as `red` or hex values — only matching groups are listed), `matchTitle` (regex; same), `showAllGraphs` (off = only the groups of the graph on screen), `toggleRestriction` (`default`, `max one` — switching a group on switches the others off — or `always one` — same, and the last active group cannot be switched off).

**API / serverless mode:** bypass is a frontend concept. When the frontend builds the prompt, bypassed nodes are already left out and their links routed around them, so an exported prompt reflects the toggles at export time and runs anywhere. A prompt assembled without the frontend cannot be switched by this node; it contains whatever nodes it was given. The Python side of the node is a no-op that is never executed.

## `BC_CondPipePack` / `BC_CondPipeUnpack` — Cond Pipe

Four conditionings on one link, of type `BC_COND_PIPE`: `positive` and `negative`, and `cn_positive` and `cn_negative`, the pair with a ControlNet applied. Made for a two-pass workflow whose sampling sits in a subgraph: the first pass sets the composition with the ControlNet pair, the second samples with the plain pair, and the subgraph takes one pipe input instead of four conditioning inputs. Cond Pipe Pack goes where the conditionings are made, Cond Pipe Unpack inside the subgraph; Unpack's outputs come in Pack's input order. The four slots are fixed. The pipe holds the conditionings themselves: nothing is copied.

```
prompts ───────────> positive, negative ──────┐
Apply ControlNet ──> cn_positive, cn_negative ┴─> Cond Pipe Pack ── pipe ──> subgraph
  inside: Cond Pipe Unpack ── cn_positive, cn_negative ──> KSampler (pass 1)
                           └─ positive, negative ────────> KSampler (pass 2)
```

Every input of Cond Pipe Pack is optional; one left unlinked is an empty slot. Unpack's output for an empty slot does nothing while it is unlinked. Once linked, the node it feeds stops with

```
Execution Blocked: Cond Pipe Unpack: the pipe holds no cn_positive. Link cn_positive on Cond Pipe Pack, or unlink Cond Pipe Unpack's cn_positive output.
```

and neither that node nor anything after it runs; it is never handed `None`, an optional conditioning input included. This is ComfyUI's own execution blocker: the error is shown, and the parts of the workflow that do not depend on the stopped node still run.

## Align

With two or more items selected (nodes, groups, reroutes, subgraph nodes), the selection toolbox gains eight buttons: align left / horizontal centers / right / top / vertical centers / bottom, and — from three items — distribute horizontally / vertically. A group moves with its contents. Each action is one undo step.

For keeping things tidy while dragging, ComfyUI's own **Settings → LiteGraph → Canvas → Always snap to grid** does the job; the toolbox's **Arrange** menu re-stacks a selection vertically, horizontally or as a grid.

## `BC_AutoBypass` — Auto Bypass

A frontend-only node that watches a source (LoadImage, VHS_LoadVideo, ...) and flips its targets between **ACTIVE** and **BYPASS** automatically: empty source → targets bypassed, source loaded → targets active.

No Python execution. The node is virtual — it never appears in the prompt sent to the backend; it only rewrites `mode` on the nodes wired into it. It lives entirely in [`web/js/auto_bypass.js`](../web/js/auto_bypass.js).

With no Python side, the frontend would title the node with its key; the node's definition carries its display name, so it is titled Auto Bypass from the search box and the node library alike, and a workflow saved with the title `BC_AutoBypass` gets `Auto Bypass` when it loads.

### The problem it solves

Nodes such as `ImageResizeKJv2` have a **required** `image` input. When the upstream loader is bypassed, the link is gone and prompt validation fails with `Required input is missing: image`. In a workflow with an optional branch (a reference image that is sometimes there, sometimes not) you end up opening the subgraph and bypassing the resize node by hand every run. `Auto Bypass` does that for you.

### Inputs

| Slot | Type | Meaning |
| --- | --- | --- |
| `watch` | `*` | Output of the source to observe (e.g. `LoadImage.IMAGE`). |
| `force` | `BOOLEAN`, optional | Overrides the watch check: `true` → ACTIVE, `false` → BYPASS. See the note below. |
| `mode` | `COMBO`, optional | Socket of the `mode` widget. Wire it, or promote the widget out of a subgraph so it is set from the parent graph. See the note below. |
| `target_1..N` | `*` | Output of each node to control. Dynamic: connecting the last slot opens a new empty one, empty slots in the middle are removed. |

### Widgets

| Widget | Values | Meaning |
| --- | --- | --- |
| `mode` | `auto` / `force_enable` / `force_bypass` | `auto` follows the decision below. The two `force_*` values pin the targets regardless of inputs. |
| `status` | read-only | Current result and why, e.g. `BYPASS (image empty) -> 2 targets`. |

### Decision order

1. `mode` is `force_enable` / `force_bypass` → that. A linked `mode` socket that gives none of the three values leaves the node's own widget, and `status` starts with `mode unresolved`.
2. `force` input is connected and resolves to a boolean → that.
3. Otherwise the `watch` source is **empty** when any of these holds:
   - `watch` is not connected;
   - the source node's mode, or that of a subgraph node it is read through (see Behavior), is MUTE (2) or BYPASS (4);
   - the source's file widget (`image`, `video`, `audio`, `file`, `filename`, `model_file`, `path`, `url`) is an empty string / `None`.

Empty → every target is set to BYPASS. Not empty → every target is set to ACTIVE. A file widget whose socket is linked from a node that makes the file at run time cannot be read (see Behavior): `status` says so, e.g. `image unresolved`, and the source is not empty.

### Behavior

- Reroutes and virtual pass-through nodes (KJNodes Set/Get and the like) are followed to the real source, with cycle protection.
- Links that enter a subgraph through its input panel are followed out to the parent graph, so the node can live inside a subgraph while the loader sits outside. In a subgraph with several instances the node is one node, shared by all of them, and it reads the first instance only (the first found in the root graph, then in the subgraphs): what is wired into that instance and the widgets promoted to it, `mode` included.
- A subgraph node wired into `watch`, `force` or `mode` is read through its body, as the frontend reads it when it builds the prompt: the source is the node linked inside to that output, through nested subgraph nodes too, so an empty LoadImage inside reads as empty, and a toggle on the subgraph node that does not feed that output is not read as `force`. An output the body passes straight through from an input leads to what is wired into that input of the same instance; with nothing wired there, `force` and `mode` read the widget promoted to that input, as the frontend sends it. A widget promoted to the subgraph node (a file widget, a toggle, a mode) is read there, per instance. For `watch`, the subgraph nodes on the way count with their mode like the source, so a chain reads the same in a subgraph as in the root graph. BCNodes 2.1.1 read `watch` through a subgraph node's first input instead, from the node wired into it. An output not linked inside gives no value: `watch source missing`, `force unresolved`, and for `mode` the node's own widget applies. Chained instances of one subgraph whose body forwards its input through a node (a Reroute, a nested subgraph node) are read through each instance, but frontend 1.59.15 builds no prompt from such a graph: its own walk reports a circular reference.
- A widget whose socket is linked is read through the link, since the frontend sends what the link gives in place of the widget's value: a Primitive node linked straight into the socket (or into the input of the subgraph node the link leads out to) gives its value, a widget promoted to a subgraph node gives that, and one of core's primitive nodes (Text, Text (Multiline), Int, Float, Boolean) gives its `value` widget, itself read the same way. Any other node gives none, as it makes the value at run time, and neither does a muted or bypassed primitive node: `force unresolved`, `image unresolved` (or the name of the file widget), and for `mode` the node's own widget applies. A link that ends at nothing (a Reroute fed by nothing, an output not linked inside) leaves the widget's own value, as the frontend sends it; so does a Primitive node behind a Reroute or in a subgraph's body, since the frontend copies its value only into the inputs its own links go into.
- Every instance in the root graph and in every subgraph is evaluated together, on a 500 ms tick, on connection changes, and once more right before the prompt is built — so what gets queued always reflects the current state.
- A target that is itself a subgraph node gets its own mode set, as the frontend's own Bypass and Mute do; the nodes in its body keep theirs. They belong to the subgraph, which every instance of it shares, and the frontend leaves the body of a bypassed or muted subgraph node in the root graph out of the prompt. BCNodes 2.1.1 set the node wired into the subgraph node's first input instead, and left the subgraph node as it was.
- **Known limitation of frontend 1.59.15:** a target that is a subgraph node nested in another subgraph keeps its body in the prompt when it is bypassed (`SubgraphNode.getInnerNodes` adds a nested body whatever the node's mode), output nodes (a Save, a Preview) included. The frontend's own Bypass and Mute give the same. When what feeds such an output is empty or bypassed (the loader upstream, the case this node is for), the backend skips that output with a validation error, and refuses the prompt when it has no other output.
- If `Auto Bypass` itself is muted or bypassed it stops touching its targets and says so in `status`.
- A source that is also listed as a target is not treated as "empty" because of its own mode — otherwise it would lock itself in BYPASS. The same holds for a subgraph node the source is read through; the nodes in its body count with their modes.

### Note on `mode`

`mode` is a widget with a socket. Inside a subgraph you can promote it (or drag its socket to the subgraph's input panel); the value then lives on the subgraph node in the parent graph and wins over the inner widget. The same works through nested subgraphs. When the socket is linked to a node instead, the value is read from that node's widget if it carries one of the three mode strings (for a subgraph node, the node in its body that makes the output; a widget whose own socket is linked, through that link; see Behavior); otherwise the inner widget value applies and `status` says `mode unresolved`.

### Note on `force`

The frontend cannot see values computed during execution. `force` only resolves when the connected node carries the boolean as a widget — a Primitive node, a BOOL constant node, and similar (for a subgraph node, the node in its body that makes the output; see Behavior). If it comes from a node that computes the value at run time (e.g. `Is Mask Empty`) it cannot be read, nor can a BOOL constant whose own `value` socket is linked from such a node; `status` reports `force unresolved` and the watch check applies instead.
