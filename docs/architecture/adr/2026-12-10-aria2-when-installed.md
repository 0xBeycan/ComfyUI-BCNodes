# Model downloads use aria2 when it is installed

## Status

Accepted

## Context

A model downloads over one connection, and the Auto Model Downloader fetched its files one after another. aria2
splits a file over several connections. It is a system program: PyPI's one package of it (`aria2`) is a 2023 beta
without a macOS build. ComfyUI-Docker's images carry it from 1.4.0.

## Decision

`libs/download.py` looks for `aria2c` at each download and lets it transfer the file when it is there; without it
the plain download runs as before. The pack does not install it. aria2 only moves bytes: the pack still asks the
host with the token and renames the finished file, and aria2 gets the link the host answered with, over stdin. Its
unfinished file has a name of its own, with the file's validator in it.

Rejected:

- aria2 as a dependency of the pack: pip cannot install it on every platform the pack runs on.
- The pack's own download in pieces: the same work aria2 does, as code to keep, for the installs without it.
- aria2's unfinished file as the `.part`: it has holes, and ComfyUI-BCVideoNodes, which downloads some of the same
  files, goes on from a `.part`'s size, so it would leave the holes in the model, without an error.

## Consequences

- Two ways to transfer a file, neither going on with what the other left.
- The tests run the real `aria2c`, so CI's image is 1.4.0 or later.
