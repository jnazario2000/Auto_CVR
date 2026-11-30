"""Multi-hop fault localizer over the code knowledge graph.

Maps failing tests (via coverage edges + traceback frames), syntax errors,
static findings, and security findings onto graph nodes, computes spectrum-
weighted suspicion scores, and propagates suspicion across `hop_depth` hops
along `calls`, `imports`, and `defines` relationships.
"""

from __future__ import annotations

import math
import re
from collections import deque

import networkx as nx

from harness.config import GraphConfig
from harness.graph.builder import CodeKnowledgeGraph
from harness.report.schema import Finding, SuspectRegion, VerificationResult

TRACEBACK_FILE_LINE_RE = re.compile(
    r'File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>[^\n]+))?'
)
SHORT_TB_RE = re.compile(r"^(?P<file>[A-Za-z0-9_./\\-]+\.py):(?P<line>\d+):")
IMPORT_ERROR_MOD_RE = re.compile(
    r"(?:cannot import name ['\"][^'\"]+['\"] from ['\"](?P<mod>[A-Za-z0-9_.]+)['\"]"
    r"|No module named ['\"](?P<mod2>[A-Za-z0-9_.]+)['\"])"
)

CATEGORY_BASE_WEIGHT: dict[str, float] = {
    "syntax": 10.0,
    "test": 6.0,
    "security": 4.5,
    "static": 2.5,
}


def _normalize_path(raw: str) -> str:
    clean = raw.replace("\\", "/")
    if "/app/" in clean:
        clean = clean.split("/app/", 1)[1]
    return clean.lstrip("./")


def _find_enclosing_node(g: nx.MultiDiGraph, rel_file: str, line: int | None) -> str | None:
    """Resolve a (file, line) location to the tightest enclosing function/class/file node."""
    best_func: tuple[int, str] | None = None
    best_cls: tuple[int, str] | None = None
    file_nid = f"file:{rel_file}"

    if line is not None:
        for nid, attrs in g.nodes(data=True):
            if attrs.get("file") != rel_file:
                continue
            ntype = attrs.get("type")
            start = attrs.get("start_line")
            end = attrs.get("end_line")
            if start is None or end is None:
                continue
            if start <= line <= end:
                span = end - start
                if ntype == "function":
                    if best_func is None or span < best_func[0]:
                        best_func = (span, nid)
                elif ntype == "class":
                    if best_cls is None or span < best_cls[0]:
                        best_cls = (span, nid)

    if best_func:
        return best_func[1]
    if best_cls:
        return best_cls[1]
    if file_nid in g:
        return file_nid
    return None


def _extract_traceback_locations(traceback_text: str) -> list[tuple[str, int]]:
    locs: list[tuple[str, int]] = []
    for match in TRACEBACK_FILE_LINE_RE.finditer(traceback_text):
        rel = _normalize_path(match.group("file"))
        if rel.startswith("tests/") or rel.startswith("security_tests/"):
            continue
        if "site-packages/" in rel or rel.startswith("/usr/"):
            continue
        locs.append((rel, int(match.group("line"))))
    for line in traceback_text.splitlines():
        m2 = SHORT_TB_RE.match(line.strip())
        if m2:
            rel = _normalize_path(m2.group("file"))
            if not rel.startswith(("tests/", "security_tests/")):
                locs.append((rel, int(m2.group("line"))))
    for m3 in IMPORT_ERROR_MOD_RE.finditer(traceback_text):
        mod = m3.group("mod") or m3.group("mod2") or ""
        if mod and not mod.startswith(("tests.", "security_tests.")):
            locs.append((mod.replace(".", "/") + ".py", 1))
    return locs


def localize_faults(
    kg: CodeKnowledgeGraph,
    verification: VerificationResult,
    graph_config: GraphConfig,
) -> list[SuspectRegion]:
    """Rank likely fault regions using direct evidence + multi-hop graph propagation."""
    g = kg.graph
    if g.number_of_nodes() == 0:
        return []

    scores: dict[str, float] = {}
    min_hop: dict[str, int] = {}
    reasons: dict[str, list[str]] = {}
    related_tests: dict[str, set[str]] = {}
    related_findings: dict[str, list[str]] = {}

    def _add_seed(
        nid: str,
        weight: float,
        reason: str,
        *,
        test_id: str | None = None,
        finding_label: str | None = None,
    ) -> None:
        if nid not in g or g.nodes[nid].get("type") == "test":
            return
        scores[nid] = scores.get(nid, 0.0) + weight
        min_hop[nid] = 0
        if reason not in reasons.setdefault(nid, []):
            reasons[nid].append(reason)
        if test_id:
            related_tests.setdefault(nid, set()).add(test_id)
        if finding_label:
            if finding_label not in related_findings.setdefault(nid, []):
                related_findings[nid].append(finding_label)

    # 1. Map failing tests via coverage edges using Ochiai-style spectrum weighting
    failing_tests = [
        t for t in verification.test_results if t.outcome not in ("passed", "skipped")
    ]
    passing_test_ids = {
        t.nodeid for t in verification.test_results if t.outcome == "passed"
    }
    failing_test_ids = {t.nodeid for t in failing_tests}
    total_failed = max(1, len(failing_test_ids))

    # Count passing & failing tests covering each code node
    node_fail_cov: dict[str, set[str]] = {}
    node_pass_cov: dict[str, set[str]] = {}
    for u, v, attrs in g.edges(data=True):
        if attrs.get("relation") != "covers":
            continue
        test_id = g.nodes[u].get("nodeid", "")
        if test_id in failing_test_ids:
            node_fail_cov.setdefault(v, set()).add(test_id)
        elif test_id in passing_test_ids:
            node_pass_cov.setdefault(v, set()).add(test_id)

    for nid, f_tests in node_fail_cov.items():
        ef = len(f_tests)
        ep = len(node_pass_cov.get(nid, set()))
        ochiai = ef / math.sqrt(total_failed * (ef + ep))
        weight = 5.0 * ochiai
        for tid in sorted(f_tests):
            _add_seed(
                nid,
                weight / ef,
                f"Covered by failing test {tid} (ochiai={ochiai:.2f})",
                test_id=tid,
            )

    # 2. Map failing test tracebacks directly onto workspace code frames
    for tc in failing_tests:
        locs = _extract_traceback_locations(tc.traceback)
        # Innermost (deepest) workspace frames receive higher weight
        for idx, (rel, lineno) in enumerate(locs):
            nid = _find_enclosing_node(g, rel, lineno)
            if nid:
                recency_boost = 1.0 + (idx / max(1, len(locs)))
                _add_seed(
                    nid,
                    4.5 * recency_boost,
                    f"In traceback of failing test {tc.nodeid} ({rel}:{lineno})",
                    test_id=tc.nodeid,
                )

    # 3. Map syntax, static, and security findings onto graph nodes
    for finding in verification.findings:
        if finding.category == "test":
            continue
        rel = _normalize_path(finding.file)
        nid = _find_enclosing_node(g, rel, finding.line)
        if not nid:
            continue
        base = CATEGORY_BASE_WEIGHT.get(finding.category, 2.0)
        sev_mult = 0.5 + 0.25 * finding.severity_weight()
        label = f"[{finding.tool}/{finding.rule}] {rel}:{finding.line or 0}: {finding.message[:120]}"
        _add_seed(
            nid,
            base * sev_mult,
            f"{finding.category.title()} finding ({finding.tool} {finding.rule})",
            finding_label=label,
        )

    if not scores:
        return []

    # 4. Multi-hop propagation along structural edges (calls, imports, defines)
    hop_depth = graph_config.hop_depth
    decay = 0.55
    seed_snapshot = list(scores.items())

    for seed_nid, seed_score in seed_snapshot:
        if hop_depth <= 0:
            break
        visited = {seed_nid}
        queue: deque[tuple[str, int]] = deque([(seed_nid, 0)])
        while queue:
            curr, dist = queue.popleft()
            if dist >= hop_depth:
                continue
            next_dist = dist + 1
            # Traverse both outgoing (callees/imports) and incoming (callers/importers)
            neighbors: list[tuple[str, str]] = []
            for _, nbr, edata in g.out_edges(curr, data=True):
                rel_kind = edata.get("relation", "")
                if rel_kind in ("calls", "imports", "defines"):
                    neighbors.append((nbr, rel_kind))
            for nbr, _, edata in g.in_edges(curr, data=True):
                rel_kind = edata.get("relation", "")
                if rel_kind in ("calls", "imports"):
                    neighbors.append((nbr, f"called_or_imported_by:{rel_kind}"))

            fanout_norm = math.sqrt(max(1, len(neighbors)))
            for nbr, rel_kind in neighbors:
                if nbr in visited or g.nodes[nbr].get("type") == "test":
                    continue
                visited.add(nbr)
                # Normalize by hub fanout (Personalized PageRank style) so broad
                # hubs like file-level defines or shared get_db() don't drown out
                # directly implicated functions.
                rel_damp = 0.35 if rel_kind == "defines" else 1.0
                propagated = (seed_score * rel_damp * (decay**next_dist)) / fanout_norm
                if propagated >= 0.25:
                    scores[nbr] = scores.get(nbr, 0.0) + propagated
                    min_hop[nbr] = min(min_hop.get(nbr, next_dist), next_dist)
                    seed_sym = g.nodes[seed_nid].get("symbol", seed_nid)
                    msg = f"{next_dist}-hop neighbor of {seed_sym} via {rel_kind}"
                    if msg not in reasons.setdefault(nbr, []):
                        reasons[nbr].append(msg)
                    related_tests.setdefault(nbr, set()).update(
                        related_tests.get(seed_nid, set())
                    )
                queue.append((nbr, next_dist))

    # 5. Rank and emit top-K SuspectRegion objects
    ranked = sorted(
        scores.items(),
        key=lambda kv: (-kv[1], min_hop.get(kv[0], 99), kv[0]),
    )[: graph_config.top_k_suspects]

    suspects: list[SuspectRegion] = []
    for rank_idx, (nid, score) in enumerate(ranked, start=1):
        attrs = g.nodes[nid]
        nbr_labels: list[str] = []
        for _, v, edata in g.out_edges(nid, data=True):
            if g.nodes[v].get("type") != "test":
                nbr_labels.append(f"--{edata.get('relation')}--> {g.nodes[v].get('file')}:{g.nodes[v].get('symbol')}")
        for u, _, edata in g.in_edges(nid, data=True):
            if g.nodes[u].get("type") != "test":
                nbr_labels.append(f"<--{edata.get('relation')}-- {g.nodes[u].get('file')}:{g.nodes[u].get('symbol')}")
        nbr_labels = sorted(set(nbr_labels))[: graph_config.max_context_neighbors]

        suspects.append(
            SuspectRegion(
                rank=rank_idx,
                node_id=nid,
                node_type=attrs.get("type", "file"),
                file=str(attrs.get("file", "")),
                symbol=str(attrs.get("symbol", "")),
                start_line=attrs.get("start_line"),
                end_line=attrs.get("end_line"),
                score=round(score, 3),
                hop_distance=min_hop.get(nid, 0),
                reasons=reasons.get(nid, [])[:6],
                related_tests=sorted(related_tests.get(nid, set()))[:8],
                related_findings=related_findings.get(nid, [])[:6],
                neighbors=nbr_labels,
            )
        )
    return suspects
