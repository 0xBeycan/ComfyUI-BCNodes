"""File helpers: the next image counter, continued from the files already in a folder; a folder walk
that follows links and ends on link loops; whether a path lies inside a folder as the file system
resolves both (and the error of a node's file outside ComfyUI's output directory)."""

import os
import re

COUNTER_POSITIONS = ["last", "first"]


def latest_counter(folder, filename, counter_digits, counter_position, output_ext, delimiter):
    """1 + the highest counter among the files in `folder` named as Save Image names them:
    <filename><delimiter><counter><output_ext> ("last"), <counter><delimiter><filename><output_ext>
    ("first") or <counter><output_ext> (no filename); 1 when there are none. The counter is
    `counter_digits` digits or more, read whole once it has grown past its width. Gaps are ignored."""
    if not os.path.isdir(folder):
        return 1
    if counter_position not in COUNTER_POSITIONS:
        counter_position = COUNTER_POSITIONS[0]
    digits = f"([0-9]{{{max(1, counter_digits)},}})"
    if not filename:
        pattern = digits
    elif counter_position == "last":
        pattern = re.escape(filename + delimiter) + digits
    else:
        pattern = digits + re.escape(delimiter + filename)
    name = re.compile(pattern + re.escape(output_ext))
    counters = [int(found.group(1)) for found in map(name.fullmatch, os.listdir(folder)) if found]
    return max(counters) + 1 if counters else 1


def walk_once(root):
    """os.walk(root) top-down with links followed, each real folder walked once (a link back up the tree,
    or a second link to a folder, is skipped), subfolders in sorted order. Yields os.walk's (dirpath,
    dirnames, filenames); the caller may prune dirnames. Nothing when `root` does not exist."""
    seen = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames.sort()
        yield dirpath, dirnames, filenames


def inside(path, base):
    """True when `path` is the folder `base` or lies under it, both read as the file system resolves them
    (os.path.realpath: links followed, ".." steps resolved), so a path through a link that leads out of
    `base`, or a link to a file outside it, is outside. A part that does not exist yet is read as written."""
    base = os.path.realpath(base)
    try:
        return os.path.commonpath((base, os.path.realpath(path))) == base
    except ValueError:  # another drive (Windows)
        return False


def check_in_output(path, output_dir, node):
    """`path`, a file or folder the node named `node` writes, when it lies inside ComfyUI's output directory
    `output_dir` as the file system resolves it (inside); else a ValueError naming it: a `..` step, an absolute path
    or a link that leads out."""
    if not inside(path, output_dir):
        raise ValueError(f"{node}: {os.path.realpath(path)} is outside ComfyUI's output directory ({output_dir}); a "
                         "node writes only inside it. Change the name, or remove the link that leads out.")
    return path
