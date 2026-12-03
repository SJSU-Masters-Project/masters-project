"""ESCO v1.2.1 multiple-inheritance DAG, hybrid IC, directional w_tax, and Hearst anchoring."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sqlite3
import statistics
from collections import deque
from pathlib import Path

logger = logging.getLogger(__name__)

VIRTUAL_ROOT = "esco:virtual_root"

_STOP_MODIFIERS = frozenset(
    {
        "a",
        "an",
        "the",
        "free",
        "open-source",
        "opensource",
        "open",
        "source",
        "popular",
        "modern",
        "high-level",
        "general-purpose",
        "widely",
        "used",
        "widely-used",
        "major",
        "new",
        "standard",
        "relational",
        "distributed",
        "object-oriented",
    }
)
_CLAUSE_CUT_RE = re.compile(
    r"\b(?:that|which|who|where|when|used\s+for|designed\s+for|built\s+on|developed\s+by|"
    r"originally\s+developed|written\s+in|for\s+building|allowing)\b",
    re.IGNORECASE,
)


def _norm_label(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


class EscoTaxonomyGraph:
    """Multiple-inheritance ESCO DAG with hybrid IC and asymmetric w_tax scoring."""

    def __init__(
        self,
        skills: list[dict],
        groups: list[dict],
        *,
        djinni_counts: dict[str, int] | dict[str, dict[str, int]] | None = None,
        alpha_corpus: float | None = None,
    ) -> None:
        self.nodes: dict[str, dict] = {}
        self.skill_uris: set[str] = set()
        self.group_uris: set[str] = set()

        for grp in groups:
            uri = grp["uri"]
            self.group_uris.add(uri)
            self.nodes[uri] = {
                "uri": uri,
                "kind": "group",
                "preferred_label": grp.get("label") or "",
                "alt_labels": [],
                "hidden_labels": [],
                "reuse_level": [],
                "essential_for_occupations": [],
                "optional_for_occupations": [],
                "essential_skills": [],
                "broader": list(grp.get("broader") or []),
                "broader_skills": [],
                "narrower_skills": [],
            }

        for sk in skills:
            uri = sk["uri"]
            self.skill_uris.add(uri)
            self.nodes[uri] = {
                "uri": uri,
                "kind": "skill",
                "preferred_label": sk.get("preferred_label") or "",
                "alt_labels": list(sk.get("alt_labels") or []),
                "hidden_labels": list(sk.get("hidden_labels") or []),
                "reuse_level": list(sk.get("reuse_level") or []),
                "essential_for_occupations": list(sk.get("essential_for_occupations") or []),
                "optional_for_occupations": list(sk.get("optional_for_occupations") or []),
                "essential_skills": list(sk.get("essential_skills") or []),
                "broader": list(sk.get("broader") or []),
                "broader_skills": list(sk.get("broader_skills") or []),
                "narrower_skills": list(sk.get("narrower_skills") or []),
            }

        self.nodes[VIRTUAL_ROOT] = {
            "uri": VIRTUAL_ROOT,
            "kind": "virtual_root",
            "preferred_label": "VIRTUAL_ROOT",
            "alt_labels": [],
            "hidden_labels": [],
            "reuse_level": [],
            "essential_for_occupations": [],
            "optional_for_occupations": [],
            "essential_skills": [],
            "broader": [],
            "broader_skills": [],
            "narrower_skills": [],
        }

        raw_parents: dict[str, set[str]] = {uri: set() for uri in self.nodes}
        for uri, node in self.nodes.items():
            if uri == VIRTUAL_ROOT:
                continue
            for parent in node["broader"] + node["broader_skills"]:
                if parent in self.nodes and parent != uri:
                    raw_parents[uri].add(parent)
            for child in node["narrower_skills"]:
                if child in self.nodes and child != uri:
                    raw_parents[child].add(uri)

        self.broken_cycle_edges: list[tuple[str, str]] = []
        clean_parents = self._break_cycles(raw_parents)

        # Attach every root node (except VIRTUAL_ROOT) to VIRTUAL_ROOT.
        for uri in sorted(self.nodes):
            if uri != VIRTUAL_ROOT and not clean_parents[uri]:
                clean_parents[uri].add(VIRTUAL_ROOT)

        clean_children: dict[str, set[str]] = {uri: set() for uri in self.nodes}
        for child, plist in clean_parents.items():
            for parent in plist:
                clean_children[parent].add(child)

        self.parents: dict[str, tuple[str, ...]] = {
            u: tuple(sorted(ps)) for u, ps in clean_parents.items()
        }
        self.children: dict[str, tuple[str, ...]] = {
            u: tuple(sorted(cs)) for u, cs in clean_children.items()
        }

        # Index URIs for compact C-speed bitmask propagation across the full DAG.
        self._uris: tuple[str, ...] = tuple(sorted(self.nodes))
        self._uri_to_idx: dict[str, int] = {u: i for i, u in enumerate(self._uris)}

        self._topo_order = self._compute_topological_order()
        self._anc_mask, self._desc_mask, self._leaf_mask = self._compute_bitmasks()
        self._subsumer_counts = {u: self._anc_mask[u].bit_count() for u in self._uris}
        self._leaf_counts = {u: self._leaf_mask[u].bit_count() for u in self._uris}

        self._occupations: dict[str, frozenset[str]] = {
            u: frozenset(
                self.nodes[u]["essential_for_occupations"]
                + self.nodes[u]["optional_for_occupations"]
            )
            for u in self._uris
        }
        self._label_index = self._build_label_index()
        self._prereq_closure = self._build_prerequisite_closure()

        self.ic_sanchez, self.max_leaves, self.max_ic_sanchez_raw = self._compute_sanchez_ic()
        self.alpha_corpus, self.ic_djinni, self.ic_hyb = self._compute_hybrid_ic(
            djinni_counts=djinni_counts,
            alpha_corpus=alpha_corpus,
        )

    @classmethod
    def from_esco_dir(
        cls,
        esco_dir: str | Path,
        *,
        djinni_counts: dict[str, int] | dict[str, dict[str, int]] | None = None,
        alpha_corpus: float | None = None,
    ) -> EscoTaxonomyGraph:
        root = Path(esco_dir)
        skills = _load_jsonl(root / "skills.jsonl")
        groups = _load_jsonl(root / "groups.jsonl")
        return cls(skills, groups, djinni_counts=djinni_counts, alpha_corpus=alpha_corpus)

    def _break_cycles(self, raw_parents: dict[str, set[str]]) -> dict[str, set[str]]:
        """Deterministically remove back-edges in child->parent DFS traversal."""
        state: dict[str, int] = {}  # 0/absent=unvisited, 1=visiting, 2=visited
        clean: dict[str, set[str]] = {u: set() for u in self.nodes}

        for start in sorted(self.nodes):
            if state.get(start, 0) != 0:
                continue
            stack: list[tuple[str, list[str], int]] = [
                (start, sorted(raw_parents[start]), 0)
            ]
            state[start] = 1
            while stack:
                node, neighbors, idx = stack[-1]
                if idx < len(neighbors):
                    nxt = neighbors[idx]
                    stack[-1] = (node, neighbors, idx + 1)
                    nxt_state = state.get(nxt, 0)
                    if nxt_state == 1:
                        self.broken_cycle_edges.append((node, nxt))
                        logger.warning("Broke ESCO taxonomy cycle edge %s -> %s", node, nxt)
                    else:
                        clean[node].add(nxt)
                        if nxt_state == 0:
                            state[nxt] = 1
                            stack.append((nxt, sorted(raw_parents[nxt]), 0))
                else:
                    state[node] = 2
                    stack.pop()
        return clean

    def _compute_topological_order(self) -> list[str]:
        """Return nodes ordered from VIRTUAL_ROOT downward to leaves."""
        in_deg = {u: len(self.parents[u]) for u in self._uris}
        queue = deque(sorted(u for u, deg in in_deg.items() if deg == 0))
        order: list[str] = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for child in self.children[u]:
                in_deg[child] -= 1
                if in_deg[child] == 0:
                    queue.append(child)
        if len(order) != len(self._uris):
            raise RuntimeError("Cycle remained in ESCO taxonomy graph after cycle breaking.")
        return order

    def _compute_bitmasks(self) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
        anc_mask: dict[str, int] = {
            u: (1 << self._uri_to_idx[u]) for u in self._uris
        }
        for u in self._topo_order:
            u_anc = anc_mask[u]
            for child in self.children[u]:
                anc_mask[child] |= u_anc

        desc_mask: dict[str, int] = {
            u: (1 << self._uri_to_idx[u]) for u in self._uris
        }
        leaf_mask: dict[str, int] = {
            u: ((1 << self._uri_to_idx[u]) if not self.children[u] else 0)
            for u in self._uris
        }
        for u in reversed(self._topo_order):
            u_desc = desc_mask[u]
            u_leaf = leaf_mask[u]
            for parent in self.parents[u]:
                desc_mask[parent] |= u_desc
                leaf_mask[parent] |= u_leaf
        return anc_mask, desc_mask, leaf_mask

    def _decode_mask(self, mask: int) -> frozenset[str]:
        uris: list[str] = []
        while mask:
            lsb = mask & -mask
            idx = lsb.bit_length() - 1
            uris.append(self._uris[idx])
            mask ^= lsb
        return frozenset(uris)

    def _build_label_index(self) -> dict[str, list[str]]:
        buckets: dict[str, dict[str, int]] = {}
        for uri in self._uris:
            if uri == VIRTUAL_ROOT:
                continue
            node = self.nodes[uri]
            entries: list[tuple[int, str]] = [(0, node["preferred_label"])]
            entries.extend((1, lbl) for lbl in node["alt_labels"])
            entries.extend((2, lbl) for lbl in node["hidden_labels"])
            for prio, raw in entries:
                norm = _norm_label(raw)
                if not norm:
                    continue
                bucket = buckets.setdefault(norm, {})
                if uri not in bucket or prio < bucket[uri]:
                    bucket[uri] = prio
        return {
            norm: [u for u, _ in sorted(uri_prios.items(), key=lambda kv: (kv[1], kv[0]))]
            for norm, uri_prios in buckets.items()
        }

    def _build_prerequisite_closure(self) -> dict[str, frozenset[str]]:
        """Precompute directed prerequisite reachability over asymmetric essential_skills."""
        direct_prereqs: dict[str, set[str]] = {u: set() for u in self._uris}
        for uri, node in self.nodes.items():
            for ess in node["essential_skills"]:
                if ess in self.nodes and ess != uri:
                    # Only record directional prerequisite when not mutually symmetric.
                    if uri not in self.nodes[ess]["essential_skills"]:
                        direct_prereqs[uri].add(ess)

        closure: dict[str, frozenset[str]] = {}
        for uri in self._uris:
            if not direct_prereqs[uri]:
                closure[uri] = frozenset()
                continue
            seen: set[str] = set()
            stack = list(direct_prereqs[uri])
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(direct_prereqs[cur] - seen)
            closure[uri] = frozenset(seen)
        return closure

    def _compute_sanchez_ic(self) -> tuple[dict[str, float], int, float]:
        max_leaves = max(self._leaf_counts.values()) if self._leaf_counts else 1
        raw_ic: dict[str, float] = {}
        for u in self._uris:
            if u == VIRTUAL_ROOT:
                raw_ic[u] = 0.0
                continue
            ratio = self._leaf_counts[u] / max(1, self._subsumer_counts[u])
            raw_ic[u] = -math.log((ratio + 1.0) / (max_leaves + 1.0))

        max_raw = max(raw_ic.values()) if raw_ic else 1.0
        if max_raw <= 0.0:
            return {u: 0.0 for u in self._uris}, max_leaves, 0.0
        normalized = {u: raw_ic[u] / max_raw for u in self._uris}
        normalized[VIRTUAL_ROOT] = 0.0
        return normalized, max_leaves, max_raw

    def _compute_hybrid_ic(
        self,
        *,
        djinni_counts: dict[str, int] | dict[str, dict[str, int]] | None,
        alpha_corpus: float | None,
    ) -> tuple[float, dict[str, float], dict[str, float]]:
        if djinni_counts is None:
            eff_alpha = 0.0 if alpha_corpus is None else float(alpha_corpus)
            counts: dict[str, int] = {}
        else:
            eff_alpha = 0.5 if alpha_corpus is None else float(alpha_corpus)
            raw_map = (
                djinni_counts["counts_by_uri"]
                if isinstance(djinni_counts.get("counts_by_uri"), dict)
                else djinni_counts
            )
            counts = {
                u: max(0, int(v))
                for u, v in raw_map.items()
                if u in self.nodes and u != VIRTUAL_ROOT and isinstance(v, (int, float))
            }

        total_count = sum(counts.values())
        if eff_alpha <= 0.0 or total_count <= 0:
            ic_djinni = {u: 0.0 for u in self._uris}
            ic_hyb = dict(self.ic_sanchez)
            return (0.0 if djinni_counts is None else eff_alpha), ic_djinni, ic_hyb

        # Upward propagation over descendants: sum_{u in descendants(s)} count(u).
        prop_counts: dict[str, int] = {u: counts.get(u, 0) for u in self._uris}
        for u in reversed(self._topo_order):
            if u == VIRTUAL_ROOT:
                continue
            # Sum direct counts across descendant bitmask once per node when counts are sparse,
            # or accumulate by bitmask for exact DAG deduplication (no double-counting!).
            if len(counts) <= 2000:
                desc_m = self._desc_mask[u]
                s_total = 0
                for cu, cval in counts.items():
                    if desc_m & (1 << self._uri_to_idx[cu]):
                        s_total += cval
                prop_counts[u] = s_total
            else:
                prop_counts[u] = sum(
                    counts[du] for du in self._decode_mask(self._desc_mask[u]) if du in counts
                )

        n_nodes = max(1, len(self._uris) - 1)  # exclude VIRTUAL_ROOT
        denom = float(n_nodes + total_count)
        p_min = 1.0 / denom
        log_p_min = -math.log(p_min)

        ic_djinni: dict[str, float] = {VIRTUAL_ROOT: 0.0}
        for u in self._uris:
            if u == VIRTUAL_ROOT:
                continue
            p_hat = (1.0 + prop_counts[u]) / denom
            val = (-math.log(p_hat)) / log_p_min if log_p_min > 0 else 0.0
            ic_djinni[u] = min(1.0, max(0.0, val))

        ic_hyb = {
            u: (1.0 - eff_alpha) * self.ic_sanchez[u] + eff_alpha * ic_djinni[u]
            for u in self._uris
        }
        ic_hyb[VIRTUAL_ROOT] = 0.0
        return eff_alpha, ic_djinni, ic_hyb

    def has_node(self, uri: str, *, include_virtual_root: bool = False) -> bool:
        if uri == VIRTUAL_ROOT and not include_virtual_root:
            return False
        return uri in self.nodes

    def ancestors(self, uri: str) -> frozenset[str]:
        if uri not in self._anc_mask:
            return frozenset()
        return self._decode_mask(self._anc_mask[uri])

    def subsumers(self, uri: str) -> frozenset[str]:
        return self.ancestors(uri)

    def descendants(self, uri: str) -> frozenset[str]:
        if uri not in self._desc_mask:
            return frozenset()
        return self._decode_mask(self._desc_mask[uri])

    def leaves(self, uri: str) -> frozenset[str]:
        if uri not in self._leaf_mask:
            return frozenset()
        return self._decode_mask(self._leaf_mask[uri])

    def leaf_count(self, uri: str) -> int:
        return self._leaf_counts.get(uri, 0)

    def subsumer_count(self, uri: str) -> int:
        return self._subsumer_counts.get(uri, 0)

    def resolve_label(self, text: str) -> list[str]:
        return list(self._label_index.get(_norm_label(text), []))

    def ic(self, uri: str) -> float:
        return self.ic_hyb.get(uri, 0.0)

    def verify_monotonicity(
        self, tol: float = 1e-9
    ) -> tuple[bool, list[tuple[str, str, float, float]]]:
        violations: list[tuple[str, str, float, float]] = []
        for child, parents in self.parents.items():
            ic_c = self.ic_hyb[child]
            for parent in parents:
                ic_p = self.ic_hyb[parent]
                if ic_c < ic_p - tol:
                    violations.append((child, parent, ic_c, ic_p))
        return len(violations) == 0, violations

    def mica(self, s_c: str, s_r: str) -> str | None:
        if s_c not in self._anc_mask or s_r not in self._anc_mask:
            return None
        common = self._anc_mask[s_c] & self._anc_mask[s_r]
        if not common:
            return None
        best_uri: str | None = None
        best_ic = -1.0
        while common:
            lsb = common & -common
            idx = lsb.bit_length() - 1
            cand = self._uris[idx]
            cand_ic = self.ic_hyb[cand]
            if best_uri is None or cand_ic > best_ic + 1e-15 or (
                abs(cand_ic - best_ic) <= 1e-15 and cand < best_uri
            ):
                best_uri = cand
                best_ic = cand_ic
            common ^= lsb
        return best_uri

    def w_tax(
        self,
        s_c: str,
        s_r: str,
        *,
        beta: float = 0.1,
        gamma: float = 1.0,
    ) -> float:
        if not self.has_node(s_c) or not self.has_node(s_r):
            return 0.0
        if s_c == s_r:
            return 1.0
        m = self.mica(s_c, s_r)
        if m is None:
            return 0.0
        ic_c = self.ic_hyb[s_c]
        ic_r = self.ic_hyb[s_r]
        ic_m = self.ic_hyb[m]
        if ic_m <= 0.0:
            return 0.0
        if gamma == 1.0:
            denom = ic_r + beta * max(0.0, ic_c - ic_m)
        else:
            denom = ic_m + beta * max(0.0, ic_c - ic_m) + gamma * max(0.0, ic_r - ic_m)
        if denom <= 0.0:
            return 0.0
        return min(1.0, max(0.0, ic_m / denom))

    def w_sym_faith(self, s_c: str, s_r: str) -> float:
        return self.w_tax(s_c, s_r, beta=1.0, gamma=1.0)

    def classify_relation(self, s_c: str, s_r: str) -> str:
        if not self.has_node(s_c) or not self.has_node(s_r):
            return "oov"
        if s_c == s_r:
            return "exact"
        idx_c = 1 << self._uri_to_idx[s_c]
        idx_r = 1 << self._uri_to_idx[s_r]
        if self._anc_mask[s_c] & idx_r:
            return "child_to_parent"
        if self._anc_mask[s_r] & idx_c:
            return "parent_to_child"

        shared_non_root_parent = bool(
            (set(self.parents[s_c]) & set(self.parents[s_r])) - {VIRTUAL_ROOT}
        )
        m = self.mica(s_c, s_r)
        if shared_non_root_parent or (
            m is not None and m != VIRTUAL_ROOT and self.ic_hyb[m] > 0.0
        ):
            return "sibling"
        if self._occupations[s_c] & self._occupations[s_r]:
            return "occupation_related"
        return "distant"

    def is_transversal(self, uri: str) -> bool:
        node = self.nodes.get(uri)
        if not node:
            return False
        return any("transversal" in r.lower() for r in node["reuse_level"])

    def non_transversal_mask(self, s_c: str, s_r: str) -> int:
        if s_c == s_r:
            return 1
        if self.is_transversal(s_c) or self.is_transversal(s_r):
            return 0
        return 1

    def prerequisite_relation(self, s_c: str, s_r: str) -> str:
        if not self.has_node(s_c) or not self.has_node(s_r) or s_c == s_r:
            return "none"
        c_prereqs = self._prereq_closure.get(s_c, frozenset())
        r_prereqs = self._prereq_closure.get(s_r, frozenset())
        if s_r in c_prereqs and s_c not in r_prereqs:
            return "adv_to_prereq"
        if s_c in r_prereqs and s_r not in c_prereqs:
            return "prereq_to_adv"
        return "none"

    def score_pair(self, s_c: str, s_r: str, *, beta: float = 0.1) -> dict:
        if not self.has_node(s_c) or not self.has_node(s_r):
            return {
                "s_c": s_c,
                "s_r": s_r,
                "relation_type": "oov",
                "mica": None,
                "ic_c": self.ic(s_c),
                "ic_r": self.ic(s_r),
                "ic_mica": 0.0,
                "w_tax": 0.0,
                "w_sym_faith": 0.0,
                "non_transversal_mask": self.non_transversal_mask(s_c, s_r),
                "prereq_relation": "none",
                "s_c_reuse_level": list(self.nodes.get(s_c, {}).get("reuse_level", [])),
                "s_r_reuse_level": list(self.nodes.get(s_r, {}).get("reuse_level", [])),
            }

        m = self.mica(s_c, s_r)
        return {
            "s_c": s_c,
            "s_r": s_r,
            "relation_type": self.classify_relation(s_c, s_r),
            "mica": m,
            "ic_c": self.ic_hyb[s_c],
            "ic_r": self.ic_hyb[s_r],
            "ic_mica": self.ic_hyb[m] if m is not None else 0.0,
            "w_tax": self.w_tax(s_c, s_r, beta=beta, gamma=1.0),
            "w_sym_faith": self.w_sym_faith(s_c, s_r),
            "non_transversal_mask": self.non_transversal_mask(s_c, s_r),
            "prereq_relation": self.prerequisite_relation(s_c, s_r),
            "s_c_reuse_level": list(self.nodes[s_c]["reuse_level"]),
            "s_r_reuse_level": list(self.nodes[s_r]["reuse_level"]),
        }

    def sanchez_compression_stats(self) -> dict:
        vals = sorted(self.ic_sanchez[u] for u in self._uris if u != VIRTUAL_ROOT)
        if not vals:
            return {"count": 0}
        n = len(vals)
        leaf_vals = sorted(
            self.ic_sanchez[u] for u in self.skill_uris if not self.children[u]
        )
        non_leaf_vals = sorted(
            self.ic_sanchez[u] for u in self._uris if u != VIRTUAL_ROOT and self.children[u]
        )
        return {
            "count": n,
            "min": vals[0],
            "p10": vals[int(0.10 * (n - 1))],
            "median": statistics.median(vals),
            "mean": statistics.mean(vals),
            "p90": vals[int(0.90 * (n - 1))],
            "max": vals[-1],
            "leaf_count": len(leaf_vals),
            "leaf_min": leaf_vals[0] if leaf_vals else None,
            "leaf_median": statistics.median(leaf_vals) if leaf_vals else None,
            "non_leaf_count": len(non_leaf_vals),
            "non_leaf_median": statistics.median(non_leaf_vals) if non_leaf_vals else None,
        }


def _candidate_parent_phrases(raw_phrase: str) -> list[str]:
    """Generate normalized candidate parent phrases by stripping modifiers/clauses."""
    cleaned = _CLAUSE_CUT_RE.split(raw_phrase, maxsplit=1)[0]
    cleaned = re.sub(r"[^A-Za-z0-9\s\-/+]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t]
    while tokens and tokens[0].lower() in _STOP_MODIFIERS:
        tokens.pop(0)
    if not tokens:
        return []
    candidates: list[str] = []
    # Full phrase first, then contiguous n-grams (longest first) and head-suffixes.
    max_len = min(len(tokens), 6)
    for length in range(max_len, 0, -1):
        for start in range(0, len(tokens) - length + 1):
            phrase = " ".join(tokens[start : start + length])
            if phrase not in candidates:
                candidates.append(phrase)
    return candidates


def _list_contains_term(list_text: str, term_norm: str) -> bool:
    items = re.split(r",|\band\b|\bor\b", list_text, flags=re.IGNORECASE)
    for item in items:
        item_norm = _norm_label(item)
        if not item_norm:
            continue
        if item_norm == term_norm or re.search(rf"\b{re.escape(term_norm)}\b", item_norm):
            return True
    return False


def extract_hearst_parents(
    term: str, lead_text: str, graph: EscoTaxonomyGraph
) -> list[dict]:
    """Extract candidate ESCO parent URIs from lead text using Hearst subsumption patterns."""
    if not term or not lead_text:
        return []
    term_norm = _norm_label(term)
    esc_term = re.escape(term.strip())

    raw_matches: list[tuple[str, str]] = []
    # 1. Y such as ... X ...
    for m in re.finditer(
        r"([A-Za-z][A-Za-z0-9\s\-/]{1,80}?)\s+such\s+as\s+([^.;\n]+)",
        lead_text,
        flags=re.IGNORECASE,
    ):
        if _list_contains_term(m.group(2), term_norm):
            raw_matches.append(("such_as", m.group(1)))

    # 2. such Y as ... X ...
    for m in re.finditer(
        r"\bsuch\s+([A-Za-z][A-Za-z0-9\s\-/]{1,80}?)\s+as\s+([^.;\n]+)",
        lead_text,
        flags=re.IGNORECASE,
    ):
        if _list_contains_term(m.group(2), term_norm):
            raw_matches.append(("such_NP_as", m.group(1)))

    # 3. X is/are a/an [type/kind of] Y
    for m in re.finditer(
        rf"\b{esc_term}\b\s+(?:is|are)\s+(?:a|an)\s+(?:type\s+of\s+|kind\s+of\s+)?([^.,;\n]+)",
        lead_text,
        flags=re.IGNORECASE,
    ):
        raw_matches.append(("is_a", m.group(1)))

    # 4. X [, ...] and/or other Y
    for m in re.finditer(
        rf"\b{esc_term}\b(?:\s*,\s*[^,.;\n]+)*\s*,?\s+(?:and|or)\s+other\s+([^.,;\n]+)",
        lead_text,
        flags=re.IGNORECASE,
    ):
        raw_matches.append(("and_other", m.group(1)))

    # 5. Y [,] including/especially ... X ...
    for m in re.finditer(
        r"([A-Za-z][A-Za-z0-9\s\-/]{1,80}?)\s*,?\s+(?:including|especially)\s+([^.;\n]+)",
        lead_text,
        flags=re.IGNORECASE,
    ):
        if _list_contains_term(m.group(2), term_norm):
            raw_matches.append(("including", m.group(1)))

    resolved: dict[str, dict] = {}
    for pattern_name, raw_parent in raw_matches:
        for phrase in _candidate_parent_phrases(raw_parent):
            uris = graph.resolve_label(phrase)
            if not uris:
                continue
            for uri in uris:
                if uri in resolved:
                    continue
                resolved[uri] = {
                    "uri": uri,
                    "preferred_label": graph.nodes[uri]["preferred_label"],
                    "parent_phrase": phrase,
                    "pattern": pattern_name,
                    "ic_hyb": graph.ic(uri),
                }
            break  # Longest matching phrase per Hearst span is most specific.

    return sorted(resolved.values(), key=lambda d: (-d["ic_hyb"], d["uri"]))


def anchor_oov_from_wikipedia_sqlite(
    term: str,
    sqlite_path: str | Path,
    graph: EscoTaxonomyGraph,
    *,
    k: int = 3,
) -> list[dict]:
    """Query frozen Wikipedia FTS5 SQLite DB for OOV Hearst parent URIs; [] if missing."""
    db_path = Path(sqlite_path)
    if not term or not db_path.is_file():
        return []
    words = re.findall(r"\w+", term.lower())[:6]
    if not words:
        return []

    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return []

    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            ).fetchall()
        }
        if not {"pages", "fts"} <= tables:
            return []

        fts_query = " AND ".join(f'"{w}"' for w in words)
        rows = con.execute(
            "SELECT p.title, p.description, p.abstract, p.url "
            "FROM (SELECT rowid, bm25(fts) AS score FROM fts WHERE fts MATCH ? "
            "ORDER BY score, rowid LIMIT ?) AS hits "
            "JOIN pages AS p ON p.id = hits.rowid ORDER BY hits.score, p.id",
            (fts_query, k),
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()

    merged: dict[str, dict] = {}
    for title, description, abstract, url in rows:
        lead_parts = []
        if title and description:
            lead_parts.append(f"{title} is a {description}.")
        if abstract:
            lead_parts.append(str(abstract))
        lead_text = " ".join(lead_parts)
        for hit in extract_hearst_parents(term, lead_text, graph):
            uri = hit["uri"]
            if uri not in merged:
                merged[uri] = {
                    **hit,
                    "wikipedia_title": title,
                    "wikipedia_url": url,
                }
    return sorted(merged.values(), key=lambda d: (-d["ic_hyb"], d["uri"]))


_CANONICAL_SANITY_PAIRS = [
    ("PostgreSQL", "database management systems"),
    ("database management systems", "PostgreSQL"),
    ("PostgreSQL", "SQL"),
    ("SQL", "PostgreSQL"),
    ("PostgreSQL", "MySQL"),
    ("PyTorch", "TensorFlow"),
    ("React", "Angular"),
    ("Docker", "Python"),
    ("communication", "Python"),
    ("show initiative", "Python"),
]


def _resolve_first(graph: EscoTaxonomyGraph, label: str) -> str:
    hits = graph.resolve_label(label)
    return hits[0] if hits else f"OOV:{label}"


def build_sanity_report(
    graph: EscoTaxonomyGraph,
    *,
    knowledge_db: Path | None = None,
) -> dict:
    ok, violations = graph.verify_monotonicity()
    pair_rows: list[dict] = []
    for src_label, dst_label in _CANONICAL_SANITY_PAIRS:
        s_c = _resolve_first(graph, src_label)
        s_r = _resolve_first(graph, dst_label)
        scored = graph.score_pair(s_c, s_r, beta=0.1)
        pair_rows.append(
            {
                "s_c_label": src_label,
                "s_r_label": dst_label,
                **scored,
            }
        )

    oov_hearst_checks = {}
    for oov_term, sample_lead in [
        ("PyTorch", "PyTorch is an open-source machine learning framework in Python."),
        ("React", "React is a JavaScript web development library for user interfaces."),
        ("Docker", "Docker is a containerization software platform."),
    ]:
        wiki_hits = (
            anchor_oov_from_wikipedia_sqlite(oov_term, knowledge_db, graph)
            if knowledge_db is not None
            else []
        )
        lead_hits = extract_hearst_parents(oov_term, sample_lead, graph)
        oov_hearst_checks[oov_term] = {
            "in_esco": bool(graph.resolve_label(oov_term)),
            "wikipedia_db_hits": wiki_hits,
            "synthetic_lead_hearst_hits": lead_hits,
        }

    return {
        "skill_count": len(graph.skill_uris),
        "group_count": len(graph.group_uris),
        "virtual_root": VIRTUAL_ROOT,
        "broken_cycle_edges_count": len(graph.broken_cycle_edges),
        "broken_cycle_edges": graph.broken_cycle_edges[:20],
        "alpha_corpus": graph.alpha_corpus,
        "monotonicity_verified": ok,
        "monotonicity_violations_count": len(violations),
        "sanchez_ic_stats": graph.sanchez_compression_stats(),
        "canonical_pairs": pair_rows,
        "oov_hearst_checks": oov_hearst_checks,
    }


def _format_markdown_report(report: dict) -> str:
    stats = report["sanchez_ic_stats"]
    lines = [
        "# ESCO v1.2.1 ATSW Taxonomy Sanity Report",
        "",
        f"- Skills: `{report['skill_count']}` | Groups: `{report['group_count']}`",
        f"- Broken cycle edges: `{report['broken_cycle_edges_count']}`",
        f"- Monotonicity verified: `{report['monotonicity_verified']}` "
        f"(violations: `{report['monotonicity_violations_count']}`)",
        f"- Sanchez IC range: min=`{stats['min']:.4f}`, p10=`{stats['p10']:.4f}`, "
        f"median=`{stats['median']:.4f}`, mean=`{stats['mean']:.4f}`, "
        f"p90=`{stats['p90']:.4f}`, max=`{stats['max']:.4f}`",
        "",
        "## Canonical Software Pairs (beta=0.1)",
        "",
        "| s_c -> s_r | relation | ic_c | ic_r | ic_mica | w_tax | w_sym_faith | mask | prereq |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["canonical_pairs"]:
        lines.append(
            f"| {row['s_c_label']} -> {row['s_r_label']} | `{row['relation_type']}` | "
            f"{row['ic_c']:.4f} | {row['ic_r']:.4f} | {row['ic_mica']:.4f} | "
            f"{row['w_tax']:.4f} | {row['w_sym_faith']:.4f} | "
            f"{row['non_transversal_mask']} | `{row['prereq_relation']}` |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ESCO v1.2.1 DAG and ATSW taxonomy.")
    parser.add_argument(
        "--esco-dir", required=True, help="Directory with skills.jsonl & groups.jsonl"
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for sanity report")
    parser.add_argument("--djinni-counts", default=None, help="Optional Djinni URI counts JSON")
    parser.add_argument(
        "--alpha-corpus", type=float, default=None, help="Optional hybrid IC weight"
    )
    parser.add_argument("--knowledge-db", default=None, help="Optional Wikipedia FTS5 SQLite path")
    args = parser.parse_args(argv)

    counts = None
    if args.djinni_counts:
        counts = json.loads(Path(args.djinni_counts).read_text(encoding="utf-8"))

    graph = EscoTaxonomyGraph.from_esco_dir(
        args.esco_dir,
        djinni_counts=counts,
        alpha_corpus=args.alpha_corpus,
    )
    knowledge_path = Path(args.knowledge_db) if args.knowledge_db else None
    report = build_sanity_report(graph, knowledge_db=knowledge_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "taxonomy_sanity_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md = _format_markdown_report(report)
    (out_dir / "taxonomy_sanity_report.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
