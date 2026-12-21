"""AST-based acyclic tier DAG checker and forbidden-import guard for src/pack_llama/."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "pack_llama"

MODULE_TIERS: dict[str, int] = {
    # Tier 0
    "specs": 0,
    "cuda_patch": 0,
    "calibrate": 0,
    # Tier 1
    "traits": 1,
    "pool": 1,
    "hessian": 1,
    # Tier 2
    "contract": 2,
    "geometry": 2,
    "encode": 2,
    # Tier 3
    "allocate": 3,
    "polish": 3,
    "draft": 3,
    # Tier 4
    "runner": 4,
    "verify": 4,
    # Tier 5
    "publish": 5,
    "qbench": 5,
    # Tier 6
    "cli": 6,
    "__init__": 6,
}

FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset({"honkquant", "blockquant"})


def _module_name_for(path: Path) -> str:
    rel = path.relative_to(PACKAGE_ROOT)
    if len(rel.parts) == 1:
        return rel.stem
    return rel.parts[0]


def _extract_imports(path: Path) -> tuple[set[str], set[str]]:
    """Return (internal_targets, root_external_imports) parsed from a Python file's AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    internal: set[str] = set()
    external_roots: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                external_roots.add(root)
                if root == "pack_llama" and len(parts) >= 2:
                    internal.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                if mod:
                    internal.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            internal.add(alias.name.split(".")[0])
            elif mod:
                parts = mod.split(".")
                root = parts[0]
                external_roots.add(root)
                if root == "pack_llama" and len(parts) >= 2:
                    internal.add(parts[1])
    return internal, external_roots


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Standard 3-color DFS cycle detector returning the cycle path if any exists."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if v == u:
                return [u, u]
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                return [*stack[idx:], v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[u] = 2
        return None

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            cyc = dfs(node)
            if cyc is not None:
                return cyc
    return None


def test_pack_llama_zero_forbidden_imports() -> None:
    py_files = sorted(PACKAGE_ROOT.rglob("*.py"))
    assert py_files, f"no python files found under {PACKAGE_ROOT}"
    violations: list[str] = []
    for py_file in py_files:
        _, roots = _extract_imports(py_file)
        bad = roots & FORBIDDEN_ROOT_IMPORTS
        if bad:
            rel = py_file.relative_to(PACKAGE_ROOT)
            violations.append(f"{rel} imports forbidden modules: {sorted(bad)}")
    assert not violations, "\n".join(violations)


def test_pack_llama_strictly_acyclic_tier_dag() -> None:
    py_files = sorted(PACKAGE_ROOT.glob("*.py"))
    assert py_files, f"no top-level modules found under {PACKAGE_ROOT}"

    graph: dict[str, set[str]] = {}
    tier_violations: list[str] = []

    for py_file in py_files:
        src = _module_name_for(py_file)
        internal_targets, _ = _extract_imports(py_file)
        # Keep only targets that are actual sibling modules in pack_llama.
        known_targets = {t for t in internal_targets if t in MODULE_TIERS and t != src}
        graph[src] = known_targets

        if src in MODULE_TIERS:
            src_tier = MODULE_TIERS[src]
            for dst in sorted(known_targets):
                dst_tier = MODULE_TIERS[dst]
                if src_tier < dst_tier:
                    tier_violations.append(
                        f"{src} (Tier {src_tier}) imports {dst} (Tier {dst_tier})"
                    )

    assert not tier_violations, "Tier ordering violations:\n" + "\n".join(tier_violations)

    cycle = _find_cycle(graph)
    assert cycle is None, f"Circular import cycle detected: {' -> '.join(cycle)}"
