"""
conftest.py — pytest configuration for lerobot-isaac-autoresearch tests.

In standalone (post-spinout) mode: detect that we are NOT inside the
monorepo and auto-skip tests marked `requires_workspace_root`. The same
tests still execute and pass when run from the monorepo.

A tree is considered "monorepo" when BOTH of these are true:
  - a sibling directory is found containing at least one OTHER
    lerobot-isaac-* package alongside autoresearch itself. Two layouts
    are recognized:
      1. classic monorepo:     <root>/packages/lerobot-isaac-<sibling>/
      2. thin-meta-repo:       <root>/archive/packages/lerobot-isaac-<sibling>/
  - that same `<root>` contains a top-level workspace marker file
    declaring a uv or pixi workspace (`[tool.uv.workspace]` in
    pyproject.toml OR `[workspace]` in pixi.toml).

Search order (each candidate root is tested for both layouts):
  1. parents[3] of this file — classic monorepo where this conftest
     lives at `<root>/packages/lerobot-isaac-autoresearch/tests/`.
  2. parents[4] of this file — thin-meta-repo where this conftest
     lives at `<root>/archive/packages/lerobot-isaac-autoresearch/tests/`.
  3. current working directory and its ancestors — covers the case
     where the autoresearch source has been cloned to /tmp but tests
     are being run from inside a monorepo CWD.

A spun-out subtree under /tmp without any of these signals is considered
standalone and `requires_workspace_root` tests auto-skip.

The autoresearch e2e tests subprocess-spawn `lerobot_isaac_autoresearch.train_wrapper`
which in turn spawns `lerobot_isaac_adapters.train --dry_run` as a nested subprocess.
In a spun-out tree the `lerobot_isaac_adapters` package is not installed, so the
nested subprocess fails with `ModuleNotFoundError`. These tests must therefore be
gated behind `requires_workspace_root`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

# Sibling packages that must exist alongside autoresearch for "in monorepo" to be true.
_REQUIRED_SIBLINGS = (
    "lerobot-isaac-adapters",
    "lerobot-isaac-configs",
    "lerobot-isaac-env",
)

# Directory layouts under which siblings may live, relative to a candidate root.
_SIBLING_LAYOUTS = ("packages", "archive/packages")


def _has_workspace_marker(root: Path) -> bool:
    """True iff `root` declares a uv-workspace or pixi-workspace table."""
    py = root / "pyproject.toml"
    if py.is_file():
        try:
            if "[tool.uv.workspace]" in py.read_text():
                return True
        except OSError:
            pass
    pixi = root / "pixi.toml"
    if pixi.is_file():
        try:
            text = pixi.read_text()
            if "[workspace]" in text or "[tool.pixi.workspace]" in text:
                return True
        except OSError:
            pass
    return False


def _siblings_present(root: Path) -> bool:
    """True iff at least one required sibling package lives under `root`
    in any recognized layout (packages/ or archive/packages/)."""
    for layout in _SIBLING_LAYOUTS:
        base = root / layout
        if not base.is_dir():
            continue
        if any((base / s).is_dir() for s in _REQUIRED_SIBLINGS):
            return True
    return False


def _is_monorepo_root(root: Path) -> bool:
    """True iff `root` is a recognizable monorepo workspace root."""
    return _has_workspace_marker(root) and _siblings_present(root)


def _in_monorepo() -> bool:
    """Return True iff this tree (or its invocation CWD) sits in a monorepo."""
    here = Path(__file__).resolve()
    # Candidate 1: classic monorepo (conftest at <root>/packages/<pkg>/tests/conftest.py)
    if len(here.parents) >= 4 and _is_monorepo_root(here.parents[3]):
        return True
    # Candidate 2: thin-meta-repo (conftest at <root>/archive/packages/<pkg>/tests/conftest.py)
    if len(here.parents) >= 5 and _is_monorepo_root(here.parents[4]):
        return True
    # Candidate 3: CWD walk — covers test runs against a /tmp clone while inside the monorepo.
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if _is_monorepo_root(candidate):
            return True
    return False


_MONOREPO = _in_monorepo()


@pytest.fixture(autouse=True)
def _skip_requires_workspace_root_when_standalone(request):
    """Auto-skip tests marked `requires_workspace_root` when not in monorepo.

    In monorepo mode this fixture is a no-op — the marked tests still run.
    """
    if request.node.get_closest_marker("requires_workspace_root") and not _MONOREPO:
        pytest.skip(
            "requires monorepo workspace layout (sibling packages); "
            "skipped in standalone/spun-out tree"
        )
