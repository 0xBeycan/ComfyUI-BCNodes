"""No ComfyUI module is stood in for (skills/comfyui-pack, Tests): no test puts a module of its own into sys.modules
under a name ComfyUI's checkout holds, or builds a module object with such a name. A condition is set by replacing one
function or attribute of the real module (monkeypatch.setattr), never a module. A third-party module (a GPU library, an
optional codec) may be stood in for.

Every .py file under tests/ is parsed with ast, never imported. ComfyUI's module names are read from its
checkout: the top-level modules and packages beside comfy/. sys.modules is written only under a literal name, so the
check can read it.

    PYTHONPATH="$COMFYUI_DIR" python -m pytest tests/unit/test_comfyui_stand_ins.py
"""

import ast
import os

import _harness

TESTS = os.path.join(_harness.PKG_DIR, "tests")
# every .py file under tests/ but the test outputs
SKIP = {"__pycache__", "results"}


def comfyui_names():
    """The top-level module and package names of the ComfyUI checkout this process imports."""
    import comfy

    # comfy/ has no __init__.py: a namespace package, located by its __path__
    root = os.path.dirname(os.path.abspath(next(iter(comfy.__path__))))
    names = set()
    for entry in os.listdir(root):
        path = os.path.join(root, entry)
        if entry.endswith(".py"):
            names.add(entry[:-3])
        # a package, with an __init__.py or without one (comfy, comfy_api, comfy_execution and comfy_extras have none)
        elif entry.isidentifier() and os.path.isdir(path) and any(f.endswith(".py") for f in os.listdir(path)):
            names.add(entry)
    return names


def _is_sys_modules(node):
    return isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.value, ast.Name) \
        and node.value.id == "sys"


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _string_names(scope, outer):
    """The names a scope (the module, a function) reads as a string: each it binds exactly once (an assignment, a loop
    target, a parameter and a nested function's bindings all count), that once to a string literal; and the outer
    scope's, for the names it does not bind."""
    bindings, literals = {}, {}
    for node in ast.walk(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bindings[node.id] = bindings.get(node.id, 0) + 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] = bindings.get(node.arg, 0) + 1
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and _literal(node.value) is not None:
            literals[node.targets[0].id] = _literal(node.value)
    resolved = {name: value for name, value in literals.items() if bindings.get(name) == 1}
    return {**{name: value for name, value in outer.items() if name not in bindings}, **resolved}


def stand_ins(source, names, harness=False):
    """(line, what) for each module a source puts into sys.modules, or makes, under a ComfyUI name; and for each
    write to sys.modules whose name cannot be read: neither a literal nor a name its scope binds once to a literal.
    The pack's binding (tests/_harness.py bind_package, `harness`) writes under the name it is given: its write is
    left to its calls, each checked as a write under the name it passes."""
    found = []

    def key_of(node, strings):
        key = _literal(node)
        return strings.get(node.id) if key is None and isinstance(node, ast.Name) else key

    def check(line, key_node, how, strings):
        key = key_of(key_node, strings)
        if key is None:
            found.append((line, f"{how} with a name that is not a literal"))
        elif key.split(".")[0] in names:
            found.append((line, f"{how} {key!r}, a ComfyUI module"))

    def visit(node, strings):
        if harness and isinstance(node, ast.FunctionDef) and node.name == "bind_package":
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            strings = _string_names(node, strings)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Subscript) and _is_sys_modules(target.value):
                    check(node.lineno, target.slice, "sys.modules[...] =", strings)
        elif isinstance(node, ast.Call):
            func, args = node.func, node.args
            if isinstance(func, ast.Attribute) and func.attr == "setitem" and len(args) >= 2 and _is_sys_modules(args[0]):
                check(node.lineno, args[1], "setitem(sys.modules, ...)", strings)
            elif isinstance(func, ast.Attribute) and func.attr in ("setdefault", "__setitem__") and _is_sys_modules(func.value) and args:
                check(node.lineno, args[0], f"sys.modules.{func.attr}", strings)
            elif isinstance(func, ast.Attribute) and func.attr == "update" and _is_sys_modules(func.value):
                for arg in args:
                    for key in (arg.keys if isinstance(arg, ast.Dict) else [arg]):
                        check(node.lineno, key, "sys.modules.update", strings)
            elif (isinstance(func, ast.Attribute) and func.attr == "ModuleType" or isinstance(func, ast.Name)
                  and func.id == "ModuleType") and args:
                key = key_of(args[0], strings)
                if key is not None and key.split(".")[0] in names:
                    found.append((node.lineno, f"ModuleType({key!r}), a ComfyUI module"))
            elif (isinstance(func, ast.Attribute) and func.attr == "bind_package" or isinstance(func, ast.Name)
                  and func.id == "bind_package") and args:
                check(node.lineno, args[0], "bind_package", strings)
        for child in ast.iter_child_nodes(node):
            visit(child, strings)

    tree = ast.parse(source)
    visit(tree, _string_names(tree, {}))
    return sorted(found)


def _files():
    for dirpath, dirnames, filenames in os.walk(TESTS):
        dirnames[:] = [d for d in dirnames if d not in SKIP]
        yield from (os.path.join(dirpath, f) for f in sorted(filenames) if f.endswith(".py"))


def test_no_test_stands_in_for_a_comfyui_module():
    names = comfyui_names()
    found = []
    for path in _files():
        with open(path, encoding="utf-8") as f:
            source = f.read()
        harness = path == os.path.join(TESTS, "_harness.py")
        found += [f"{os.path.relpath(path, _harness.PKG_DIR)}:{line}: {what}"
                  for line, what in stand_ins(source, names, harness)]
    assert not found, "a ComfyUI module stood in for; replace one function of the real module instead:\n" + "\n".join(found)


def test_the_check_finds_every_way_a_module_is_put_in_place():
    source = "\n".join((
        'sys.modules["comfy.utils"] = fake',
        'monkeypatch.setitem(sys.modules, "folder_paths", fake)',
        'sys.modules.setdefault("nodes", fake)',
        'sys.modules.update({"comfy_execution.graph": fake})',
        'm = types.ModuleType("node_helpers")',
        'for name in ("a", "b"): sys.modules[name] = fake',
        'sys.modules["pynvml"] = fake',
        'pack = "/custom_nodes/some_x_pack"',
        'monkeypatch.setitem(sys.modules, pack, fake)',
        'core = "comfy.ops"',
        'sys.modules[core] = fake',
        'monkeypatch.setattr(comfy.model_management, "get_free_memory", lambda *a: 0)',
        'bind_package("nodes")',
        '_harness.bind_package("bcnodes_x")',
    ))
    names = {"comfy", "folder_paths", "nodes", "comfy_execution", "node_helpers"}
    # 7: a third-party module; 9: a name bound once to a literal that is not ComfyUI's; 12: one function replaced;
    # 14: the pack bound under a name of its own
    assert [line for line, _ in stand_ins(source, names)] == [1, 2, 3, 4, 5, 6, 11, 13]


def test_only_the_harness_binding_writes_under_the_name_it_is_given():
    source = "def bind_package(name):\n    sys.modules[name] = pkg\n"
    assert [line for line, _ in stand_ins(source, set())] == [2]
    assert stand_ins(source, set(), harness=True) == []


def test_the_names_come_from_the_comfyui_checkout():
    assert {"comfy", "comfy_execution", "comfy_api", "comfy_extras", "folder_paths", "nodes", "node_helpers",
            "execution", "server"} <= comfyui_names()
