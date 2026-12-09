# Logic

## `BC_LogicBoolean` — Logic Boolean

`boolean` (`FLOAT`, `0..1`, step `0.01`, default `1`) is rounded to the nearest integer with Python's `round`, which rounds a half to even: `0.5` gives `False` / `0`, `0.51` gives `True` / `1`.

| Output | Value for widget `0.7` |
| --- | --- |
| `BOOLEAN` | `True` |
| `NUMBER` | `1` |
| `INT` | `1` |
| `FLOAT` | `0.7` (unrounded) |

## `BC_MathExpression` — Math Expression

`expression` (multiline) plus optional `a`, `b`, `c` (`INT`, `FLOAT`, `IMAGE` or `LATENT`) → `INT`, `FLOAT` (the same value, truncated and as a float). The result is also drawn on the node.

The node is cached like any other: it runs again when `expression` or a connected input changes. An expression that calls `randomint` / `randomchoice` or reads another node's widget (`NodeTitle.widget`, which is not part of the cache key) can give another result with the same inputs, so the node runs on every queue, and the nodes below it with it.

The expression is parsed with `ast` and walked with a whitelist — there is no `eval()`. Allowed: numbers; `+ - * / // % **`, `& | ^ << >>`; unary `- + ~ not`; `and` / `or`; comparisons (`== != < <= > >=`, chained) which yield `1` / `0`; the names `a`, `b`, `c`; `a.width` / `a.height` for an `IMAGE` or `LATENT` input (a latent's last two axes, 4-D or 5-D, times its `downscale_ratio_spacial` when it carries one, as core's empty latents do, else times 8; a latent of another rank, such as an audio latent, is an error naming its shape); `NodeTitle.widget` to read another node's widget by node title or type; and the functions `min max abs round int float pow sqrt floor ceil randomint randomchoice iif`. Anything else — subscripts, strings, lambdas, other attributes or functions — is a `ValueError` naming the offending piece. An empty expression gives no result: a node a connected output feeds stops with a message saying to write one; a referenced input that is not connected is an error.

`iif` evaluates its condition and then only the branch it picks, and `and` / `or` stop at the value that decides, as in Python, so `iif(a == 0, 0, 10 / a)` and `a != 0 and 10 / a > 1` are safe with `a = 0`. An integer `**` / `pow`, `<<` or `round(x, -n)` that would build a number of more than 4096 bits stops before it runs (`9**9**9` would hold ComfyUI for minutes, and Cancel cannot stop it). A division by zero, an overflow, or a result that is not a finite number or is too large for a `FLOAT` stops with a `ValueError` naming the expression.

## `BC_AnySwitch` — Any Switch

Wildcard inputs `any_01`, `any_02`, … → the first one that is connected and not `None`. With none of them holding a value (nothing connected, or every node connected gave `None`, as a switch whose sources are muted) the output is `None`, with one console line naming the node: `[BCNodes] Any Switch (node 12): no input holds a value (nothing is connected, or every node connected gave none): it gives none, and a following Any Switch takes its next input`. In a chain of switches the next one then falls through to its next input; a node that needs the value stops with its own error (`the image input got no IMAGE: it is not connected, or the node feeding it gave none`). Slots grow as they are connected (one empty slot always waits at the end; empty slots in the middle are removed and the rest renumbered), and the socket type follows whatever is connected so the canvas shows and checks the real type. Useful with an optional branch: wire the optional source first and a fallback second.

## `BC_SelectSwitch` — Select Switch

Named options, one wildcard input each, plus `selected` (a combo of the option names) → the input of the selected option. Like ComfyUI's boolean Switch, but chosen by name and with any number of options. `+ Add option` asks for a name; each option is a row under the combo: click its name to rename it (the link stays), `✕` to remove it. Empty, duplicate and reserved names (`selected`, `self`) are refused. The option list is saved with the workflow. The socket type follows whatever is connected, as in Any Switch.

The option inputs are lazy: only the selected option's branch is executed, so an image can feed two expensive preprocessors and only the selected one runs. The selected option having no input connected is an error naming the option. `selected` can be promoted out of a subgraph or driven by a `STRING` / `COMBO` output.

## `BC_Seed` — Seed

`seed` (`INT`, `-1 … 0xffffffffffffffff`, default `0`) → `SEED`. Three buttons under the widget:

| Button | Effect |
| --- | --- |
| `🎲 Randomize Each Time` | Sets the widget to `-1`: every queued run gets a fresh random seed. |
| `🎲 New Fixed Random` | Writes a concrete random seed into the widget; it then stays fixed. |
| `♻️ (Use Last Queued Seed)` | Puts the seed of the last queued run back into the widget. Greyed out and in parentheses until a run has used a seed that differs from the widget; after a random run it reads `♻️ <seed>`. |

`-1` never travels: right before a prompt is sent, the frontend replaces it with a drawn seed in the API prompt and in the workflow copy that ends up in image metadata, so dropping a saved image onto the canvas brings the real seed back. A prompt queued through the API with `-1` gets the same treatment on the server. Random seeds are drawn below 2⁵³ so they survive the round trip through JavaScript exactly.

A concrete seed is cached like any widget value: the same seed reuses the cached result, so it does not make the nodes below it run again. Only a `-1` that reaches the server (a prompt queued through the API) makes the node run on every queue, with a new seed each time.
