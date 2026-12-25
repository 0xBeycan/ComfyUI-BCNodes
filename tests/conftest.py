import os
from pathlib import Path

import pytest

import _harness

# test_import_time.py is a script (it exits at import): not collected.
collect_ignore = ["test_import_time.py"]

def _main_checkout(path):
    """The main checkout `path` belongs to: the nearest folder up from it whose .git is a folder. A git worktree
    (.git a file) under <main>/.claude/worktrees/ shares its main checkout's testmon data, so a change there runs only
    the tests it can affect."""
    for folder in (path, *(str(p) for p in Path(path).parents)):
        if os.path.isdir(os.path.join(folder, ".git")):
            return folder
    return path


# The tests' outputs, pytest-testmon's data file among them, go to $TEST_RESULTS_DIR/<the checkout's folder> when it is
# set (ComfyUI-Docker's dev service sets it to its cache volume, so nothing lands in the checkout), else to
# tests/results/ (git-ignored); tests/playwright.config.ts follows the same rule. testmon reads the path in its
# pytest_configure, after this conftest (an initial one: tests/ holds every test path).
RESULTS = (os.path.join(os.environ["TEST_RESULTS_DIR"], os.path.basename(_main_checkout(_harness.PKG_DIR)))
           if os.environ.get("TEST_RESULTS_DIR") else os.path.join(_harness.PKG_DIR, "tests", "results"))
os.makedirs(RESULTS, exist_ok=True)
os.environ.setdefault("TESTMON_DATAFILE", os.path.join(RESULTS, "testmondata"))


def pytest_addoption(parser, pluginmanager):
    # pyproject.toml sets cache_dir; with pytest's cache plugin blocked (the dev image's PYTEST_ADDOPTS=-p
    # no:cacheprovider) nothing declares the key and pytest warns of an unknown one. pytest checks the keys after the
    # conftest files are loaded, so the key is declared here.
    if pluginmanager.is_blocked("cacheprovider"):
        parser.addini("cache_dir", "pytest's cache folder; its cache is off in this run")


class _RepoRootAsDirectory:
    """The repo root is pytest's rootdir (pyproject.toml), so pytest-testmon, which traces only files under the
    rootdir, sees the pack's modules. The root is also the ComfyUI package entry (its __init__.py does relative
    imports), which pytest would import as a Package before the first test; this collects it as a plain directory.
    Registered as a plugin: pytest asks only the conftest files above a directory how to collect it."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collect_directory(self, path, parent):
        if str(path) == _harness.PKG_DIR:
            return pytest.Dir.from_parent(parent, path=path)


def pytest_configure(config):
    config.pluginmanager.register(_RepoRootAsDirectory())
