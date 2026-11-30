"""AST + coverage knowledge graph builder for generated Python projects.

Nodes:
  - file:<rel_path>
  - class:<rel_path>:<ClassName>
  - func:<rel_path>:<qualname>
  - test:<nodeid>

Edges:
  - defines (file -> class/func, class -> method)
  - imports (file -> file)
  - calls   (func/file -> func/class)
  - covers  (test -> func/file) derived from per-test line coverage
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from harness.report.schema import GraphSummary

EXCLUDED_PARTS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "reports",
    "data",
    "tests",
    "security_tests",
}


@dataclass
class CodeKnowledgeGraph:
    graph: nx.MultiDiGraph
    summary: GraphSummary

    def to_dict(self) -> dict[str, Any]:
        """Serialize graph nodes, edges, and summary into deterministic JSON-safe dict."""
        nodes = [
            {"id": nid, **attrs}
            for nid, attrs in sorted(self.graph.nodes(data=True), key=lambda kv: kv[0])
        ]
        edges = [
            {"source": u, "target": v, **attrs}
            for u, v, attrs in sorted(
                self.graph.edges(data=True),
                key=lambda item: (item[0], item[1], str(item[2].get("relation", ""))),
            )
        ]
        return {
            "summary": self.summary.model_dump(),
            "nodes": nodes,
            "edges": edges,
        }


def _module_name_from_relpath(rel_posix: str) -> str:
    no_ext = rel_posix[:-3] if rel_posix.endswith(".py") else rel_posix
    if no_ext.endswith("/__init__"):
        no_ext = no_ext[: -len("/__init__")]
    return no_ext.replace("/", ".")


def _extract_call_name(call_node: ast.Call) -> str | None:
    func = call_node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _resolve_import_targets(
    module_to_file: dict[str, str],
    imported_module: str,
    imported_names: list[str] | None = None,
) -> list[str]:
    targets: list[str] = []
    if imported_module in module_to_file:
        targets.append(module_to_file[imported_module])
    for name in imported_names or []:
        full = f"{imported_module}.{name}" if imported_module else name
        if full in module_to_file:
            targets.append(module_to_file[full])
    # Fallback: match top-level or leaf module name if unambiguous
    if not targets and imported_module:
        prefix = imported_module.split(".")[0]
        if prefix in module_to_file:
            targets.append(module_to_file[prefix])
    return sorted(set(targets))


def build_knowledge_graph(
    workspace_dir: Path,
    test_line_coverage: dict[str, dict[str, list[int]]] | None = None,
    *,
    include_coverage_edges: bool = True,
) -> CodeKnowledgeGraph:
    """Parse Python files in workspace_dir and link imports, definitions, calls, and test coverage."""
    g = nx.MultiDiGraph()
    root = workspace_dir.resolve()

    py_files: list[tuple[str, Path]] = []
    if root.exists():
        for path in sorted(root.rglob("*.py")):
            rel_parts = path.relative_to(root).parts
            if any(part in EXCLUDED_PARTS for part in rel_parts):
                continue
            py_files.append((path.relative_to(root).as_posix(), path))

    module_to_file: dict[str, str] = {
        _module_name_from_relpath(rel): rel for rel, _ in py_files
    }

    # Index symbol name -> list of node IDs for call edge resolution
    symbol_index: dict[str, list[str]] = {}
    # Index file -> list of (start_line, end_line, node_id) for mapping lines to enclosing functions
    file_func_spans: dict[str, list[tuple[int, int, str]]] = {}

    parsed_trees: dict[str, ast.AST] = {}
    files_indexed = 0
    classes_indexed = 0
    functions_indexed = 0

    # Pass 1: Add file, class, and function/method nodes + `defines` edges
    for rel, path in py_files:
        files_indexed += 1
        src = path.read_text(encoding="utf-8", errors="replace")
        line_count = max(1, len(src.splitlines()))
        file_nid = f"file:{rel}"
        g.add_node(
            file_nid,
            type="file",
            file=rel,
            symbol=rel,
            start_line=1,
            end_line=line_count,
        )

        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError:
            continue
        parsed_trees[rel] = tree

        spans: list[tuple[int, int, str]] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions_indexed += 1
                fn_nid = f"func:{rel}:{node.name}"
                end_line = getattr(node, "end_lineno", None) or node.lineno
                g.add_node(
                    fn_nid,
                    type="function",
                    file=rel,
                    symbol=node.name,
                    start_line=node.lineno,
                    end_line=end_line,
                )
                g.add_edge(file_nid, fn_nid, relation="defines")
                symbol_index.setdefault(node.name, []).append(fn_nid)
                spans.append((node.lineno, end_line, fn_nid))

            elif isinstance(node, ast.ClassDef):
                classes_indexed += 1
                cls_nid = f"class:{rel}:{node.name}"
                cls_end = getattr(node, "end_lineno", None) or node.lineno
                g.add_node(
                    cls_nid,
                    type="class",
                    file=rel,
                    symbol=node.name,
                    start_line=node.lineno,
                    end_line=cls_end,
                )
                g.add_edge(file_nid, cls_nid, relation="defines")
                symbol_index.setdefault(node.name, []).append(cls_nid)

                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        functions_indexed += 1
                        qual = f"{node.name}.{item.name}"
                        m_nid = f"func:{rel}:{qual}"
                        m_end = getattr(item, "end_lineno", None) or item.lineno
                        g.add_node(
                            m_nid,
                            type="function",
                            file=rel,
                            symbol=qual,
                            start_line=item.lineno,
                            end_line=m_end,
                        )
                        g.add_edge(cls_nid, m_nid, relation="defines")
                        symbol_index.setdefault(item.name, []).append(m_nid)
                        symbol_index.setdefault(qual, []).append(m_nid)
                        spans.append((item.lineno, m_end, m_nid))

        file_func_spans[rel] = spans

    # Pass 2: Add `imports` and `calls` edges
    import_edges = 0
    call_edges = 0

    for rel, tree in parsed_trees.items():
        file_nid = f"file:{rel}"
        imported_files: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for target_rel in _resolve_import_targets(module_to_file, alias.name):
                        if target_rel != rel:
                            imported_files.add(target_rel)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                names = [a.name for a in node.names]
                for target_rel in _resolve_import_targets(module_to_file, mod, names):
                    if target_rel != rel:
                        imported_files.add(target_rel)

        for target_rel in sorted(imported_files):
            g.add_edge(file_nid, f"file:{target_rel}", relation="imports")
            import_edges += 1

        # Collect call edges per function/method body
        def _index_calls_in_scope(scope_node: ast.AST, caller_nid: str) -> None:
            nonlocal call_edges
            seen_targets: set[str] = set()
            for sub in ast.walk(scope_node):
                if not isinstance(sub, ast.Call):
                    continue
                callee = _extract_call_name(sub)
                if not callee or callee not in symbol_index:
                    continue
                candidates = symbol_index[callee]
                # Prefer same-file or imported-file matches to reduce false call edges
                preferred = [
                    cid
                    for cid in candidates
                    if g.nodes[cid]["file"] == rel
                    or g.nodes[cid]["file"] in imported_files
                ]
                chosen = preferred if preferred else (candidates if len(candidates) <= 2 else [])
                for target_nid in chosen:
                    if target_nid == caller_nid or target_nid in seen_targets:
                        continue
                    seen_targets.add(target_nid)
                    g.add_edge(caller_nid, target_nid, relation="calls")
                    call_edges += 1

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _index_calls_in_scope(node, f"func:{rel}:{node.name}")
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _index_calls_in_scope(item, f"func:{rel}:{node.name}.{item.name}")

    # Pass 3: Add test nodes and `covers` edges from per-test line coverage
    tests_indexed = 0
    coverage_edges = 0
    if include_coverage_edges and test_line_coverage:
        for test_nodeid, file_map in sorted(test_line_coverage.items()):
            tests_indexed += 1
            test_nid = f"test:{test_nodeid}"
            test_file = test_nodeid.split("::")[0] if "::" in test_nodeid else test_nodeid
            g.add_node(
                test_nid,
                type="test",
                file=test_file,
                symbol=test_nodeid.split("::")[-1],
                nodeid=test_nodeid,
            )
            for rel_file, lines in sorted(file_map.items()):
                file_nid = f"file:{rel_file}"
                if file_nid not in g:
                    continue
                matched_funcs: set[str] = set()
                spans = file_func_spans.get(rel_file, [])
                for ln in lines:
                    for start_ln, end_ln, fn_nid in spans:
                        if start_ln <= ln <= end_ln:
                            matched_funcs.add(fn_nid)
                if matched_funcs:
                    for fn_nid in sorted(matched_funcs):
                        g.add_edge(test_nid, fn_nid, relation="covers")
                        coverage_edges += 1
                else:
                    g.add_edge(test_nid, file_nid, relation="covers")
                    coverage_edges += 1

    summary = GraphSummary(
        node_count=g.number_of_nodes(),
        edge_count=g.number_of_edges(),
        files_indexed=files_indexed,
        classes_indexed=classes_indexed,
        functions_indexed=functions_indexed,
        tests_indexed=tests_indexed,
        import_edges=import_edges,
        call_edges=call_edges,
        coverage_edges=coverage_edges,
    )
    return CodeKnowledgeGraph(graph=g, summary=summary)
