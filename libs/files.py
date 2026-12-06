"""File helpers: the next image counter, continued from the files already in a folder; a folder walk
that follows links and ends on link loops."""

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
