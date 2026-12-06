# Context

> Current working state and tribal knowledge for the next agent.

- **Stage:** v2.1.1 is released from `main`. `alpha` carries the move to ComfyUI 0.47.0 and Python
  3.14, the gate, the fixes found since and the docs tree; it is not released yet.
- **Active constraints:**
  - The repository is public: no personal data and none of the maintainer's environment in any
    file, the memory bank included.
  - The contracts shared with ComfyUI-BCVideoNodes (`AGENTS.md` §3, The node surface).
- **Open questions:**
  - ComfyUI-Manager shows the pack as "Conflicting", and the registry has its versions Flagged.
    The registry API gives the reasons with `include_status_reason=true`, set by ComfyUI-Manager's
    maintainer: 2.1.1 `policy-v0.10: reflag-pending-review`, 2.1.0 `policy-v0.10: path-traversal`,
    2.0.0 `policy-v0.10: path-traversal, ssrf, credential-exfiltration`; none names `install.py`.
    The re-review ping on Comfy-Org/ComfyUI-Manager#3277 after the release asks for a re-review;
    whether `install.py` is acceptable stays a question for it (roadmap, Phase 1).
  - Assumed, to revisit: GitHub's private vulnerability reporting, which `SECURITY.md` names, is
    turned on for the repository.
- **Hint for the next agent:** the pack used to keep everything in one long `CLAUDE.md`. Every
  fact now has one home: look in the module's docstring first, then the node's topic page
  (`README.md` §Documentation), then `docs/README.md`.
