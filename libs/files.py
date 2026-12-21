"""File helpers: the next image counter, continued from the files already in a folder; a folder walk
that follows links and ends on link loops; whether a path lies inside a folder as the file system
resolves both (and the error of a path outside the folders a node may use: ComfyUI's output directory,
the folder of a file that is a link leading out of it, any set of roots); ComfyUI's own folders, the
ones a path a workflow names may be read from, and its data folders alone (input, output, temp), for a
node that hands a file's content back out; where a relative path starts: ComfyUI's base directory."""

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
    `base`, or a link to a file outside it, is outside. A part that does not exist yet is read as written.
    A UNC path on another share than `base` (Windows: \\\\host\\share, \\\\?\\UNC\\..., \\\\.\\pipe) is outside
    before it is resolved: Windows' realpath opens the path, and opening a share connects to its host and signs in."""
    base = os.path.realpath(base)
    drive = os.path.splitdrive(os.path.abspath(path))[0]  # lexical: nothing is opened
    if drive[:1] in ("\\", "/") and os.path.normcase(drive) != os.path.normcase(os.path.splitdrive(base)[0]):
        return False
    try:
        return os.path.commonpath((base, os.path.realpath(path))) == base
    except ValueError:  # another drive (Windows)
        return False


def check_in_roots(path, roots, refusal):
    """`path`, a file or folder the pack reads or writes by a name a workflow or a request chose, when it lies inside
    one of `roots` as the file system resolves both (inside); else a ValueError with the caller's `refusal`. The
    refusal names the path as it was given, never what it resolves to: that would tell where a link outside the roots
    leads (/proc/self/cwd, a link a host placed)."""
    if not any(inside(path, root) for root in roots):
        raise ValueError(refusal)
    return path


def check_in_output(path, output_dir, node):
    """`path`, a file or folder the node named `node` writes, when it lies inside ComfyUI's output directory
    `output_dir` as the file system resolves it (check_in_roots); else a ValueError naming it: a `..` step, an absolute
    path or a link that leads out."""
    return check_in_roots(path, (output_dir,), f"{node}: {path} is outside ComfyUI's output directory ({output_dir}); "
                                               "a node writes only inside it. Change the name, or remove the link that "
                                               "leads out.")


def check_in_folder(paths, folder, what):
    """Each of `paths`, files of `folder` the pack reads or writes by a name a workflow or a request chose, checked
    to lie inside `folder` as the file system resolves both (check_in_roots), before any is touched; the first that is
    a link leading out is a ValueError naming it, `what` saying which file it is ("Save Image: the job file")."""
    for path in paths:
        check_in_roots(path, (folder,), f"{what} {path} is a link that leads out of its folder {folder}. Remove the "
                                        "link.")


def comfy_base():
    """ComfyUI's base directory: its root, or the folder --base-directory names (folder_paths.base_path). Outside
    ComfyUI (a bare import): the working directory."""
    try:
        import folder_paths
    except ImportError:
        return os.getcwd()
    return getattr(folder_paths, "base_path", None) or os.path.dirname(folder_paths.models_dir)


def comfy_path(path):
    """`path`, a file or folder a workflow names, as the pack reads it: an absolute path as it is, a relative one under
    ComfyUI's base directory (comfy_base), "" that directory itself. Never under the process's working directory: a
    server started with --base-directory elsewhere (a container's, beside the folder it is installed in) would read the
    path from another folder than its own."""
    base = comfy_base()
    return os.path.join(base, path) if path else base


def data_roots():
    """ComfyUI's input/, output/ and temp/, resolved and de-duplicated: the only ones of its folders a node that hands a
    file's content back out may read a named path from (the rest of the install is not the workflow's to read). Outside
    ComfyUI (a bare import): none."""
    try:
        import folder_paths
    except ImportError:
        return []
    return list(dict.fromkeys(os.path.realpath(root) for root in (
        folder_paths.get_input_directory(), folder_paths.get_output_directory(), folder_paths.get_temp_directory())))


def comfy_roots():
    """ComfyUI's own folders, the ones a path a workflow names may be read from (each caller checks it with
    check_in_roots): its root (comfy_base), input/, output/, temp/ and user/ (a command-line flag can move each of the
    last four out of the root), resolved and de-duplicated. Outside ComfyUI (a bare import): the working directory."""
    roots = [comfy_base()]
    try:
        import folder_paths
    except ImportError:
        return [os.path.realpath(roots[0])]
    for getter in ("get_input_directory", "get_output_directory", "get_temp_directory", "get_user_directory"):
        fn = getattr(folder_paths, getter, None)
        if fn is not None:
            roots.append(fn())
    return list(dict.fromkeys(os.path.realpath(root) for root in roots))
