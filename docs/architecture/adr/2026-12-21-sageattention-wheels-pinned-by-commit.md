# SageAttention wheels are installed from a list committed in the pack

## Status

Accepted

## Context

`install.py` read the list of prebuilt SageAttention wheels from the main branch of the wheel repository on Hugging
Face, their hashes included, so what it installed could change with no commit to the pack. SageAttention's own project
publishes no 2.x wheel. ComfyUI-Manager's review asked for a URL and a sha256 written in this repository.

## Decision

The list is `libs/sage_wheels.json`: each wheel's URL names a commit of the wheel repository, its sha256 is beside it,
and a wheel that does not match is not installed.

Rejected:

- The wheel files themselves in this repository: large binaries that every clone and every registry download of the
  pack would carry, for the one that fits.
- No automatic install: building SageAttention needs the CUDA toolkit and compiler that match the installed torch.

## Consequences

- A new wheel reaches users with a release of the pack, not before.
