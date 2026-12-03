"""Asymmetric ESCO/Djinni role similarity and job-only complementarity.

Raw scores are descriptive association features, not validated substitutes, hiring
probabilities, causal effects, or a trained model. See corpus provenance before use.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse

try:
    from .djinni_corpus_stats import JOB_SHA256, aliases, load_skills, sha256
except ImportError:  # direct CLI without a package initializer
    from djinni_corpus_stats import JOB_SHA256, aliases, load_skills, sha256

OCCUPATIONS_SHA256 = "e224db28c11712e37b949034a91823134a7a5e1edd0191207eed88cfb52a666c"


def row_l2(matrix):
    matrix = matrix.tocsr().astype(np.float64)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    inv = np.zeros_like(norms)
    np.divide(1.0, norms, out=inv, where=norms > 0)
    return (sparse.diags(inv) @ matrix).tocsr()


def role_matrix(skills, occupations, stats):
    extra_uris = {uri for uri in stats.get("counts_by_uri", {}) if str(uri).startswith("oov:")}
    uris = sorted({row["uri"] for row in skills} | extra_uris)
    index = {uri: i for i, uri in enumerate(uris)}
    occupation_ids = sorted({row["uri"] for row in occupations})
    occ_index = {uri: i for i, uri in enumerate(occupation_ids)}
    entries = {}
    for row in skills:
        for key, weight in [("essential_for_occupations", 1.0), ("optional_for_occupations", 0.5)]:
            for occ in row.get(key) or []:
                if occ in occ_index:
                    pair = (index[row["uri"]], occ_index[occ])
                    entries[pair] = max(entries.get(pair, 0), weight)
    # Occupation-side links are accepted too; same edge uses maximum weight.
    for row in occupations:
        for key, weight in [("essential_skills", 1.0), ("optional_skills", 0.5)]:
            for uri in row.get(key) or []:
                if uri in index:
                    pair = (index[uri], occ_index[row["uri"]])
                    entries[pair] = max(entries.get(pair, 0), weight)

    def csr(entries, shape):
        if not entries:
            return sparse.csr_matrix(shape, dtype=np.float64)
        return sparse.coo_matrix(
            (list(entries.values()), (list(x[0] for x in entries), list(x[1] for x in entries))),
            shape=shape,
        ).tocsr()

    esco = csr(entries, (len(uris), len(occupation_ids)))
    roles = sorted({row[1] for row in stats["role_counts"]})
    role_index = {role: i for i, role in enumerate(roles)}
    sr = {}
    skill_totals = {}
    role_totals = {}
    total = 0
    for uri, role, n in stats["role_counts"]:
        if uri not in index or n < 0:
            raise ValueError("invalid skill/role count")
        key = (uri, role)
        if key in sr:
            raise ValueError("duplicate skill/role count")
        sr[key] = n
        skill_totals[uri] = skill_totals.get(uri, 0) + n
        role_totals[role] = role_totals.get(role, 0) + n
        total += n
    ppmi = {}
    for (uri, role), n in sr.items():
        if n > 0 and total:
            value = max(0.0, math.log(n * total / (skill_totals[uri] * role_totals[role])))
            if value:
                ppmi[index[uri], role_index[role]] = value
    djinni = csr(ppmi, (len(uris), len(roles)))
    matrix = sparse.hstack([row_l2(esco), row_l2(djinni)], format="csr")
    return (
        uris,
        matrix,
        {
            "esco_occupations": len(occupation_ids),
            "djinni_roles": len(roles),
            "esco_nnz": int(esco.nnz),
            "djinni_ppmi_nnz": int(djinni.nnz),
            "normalization": (
                "each skill row L2-normalized separately within each ESCO and Djinni block"
            ),
        },
    )


def npmi_positive(co_count, count_a, count_b, n_jobs):
    if not n_jobs or not co_count or not count_a or not count_b:
        return 0.0
    if (
        min(co_count, count_a, count_b) < 0
        or max(count_a, count_b) > n_jobs
        or co_count > min(count_a, count_b)
    ):
        raise ValueError("incoherent document frequency")
    p = co_count / n_jobs
    if p >= 1:
        return 0.0  # undefined 0/0; no useful association information
    value = math.log((co_count * n_jobs) / (count_a * count_b)) / -math.log(p)
    return min(1.0, max(0.0, value))


class SubstitutabilityIndex:
    def __init__(
        self,
        uris,
        matrix,
        counts,
        pairs,
        n_jobs,
        *,
        lambda_0=1.0,
        min_or=3,
        alt_weight=0.5,
        mlm_provider=None,
        mlm_weight=0.0,
        balanced_second_order=False,
        metadata=None,
    ):
        self.uris = list(uris)
        self.lookup = {uri: i for i, uri in enumerate(self.uris)}
        if len(self.lookup) != len(self.uris):
            raise ValueError("duplicate skill URI")
        self.matrix = sparse.csr_matrix(matrix, dtype=np.float64)
        if (
            self.matrix.shape[0] != len(self.uris)
            or np.any(~np.isfinite(self.matrix.data))
            or np.any(self.matrix.data < 0)
        ):
            raise ValueError("invalid nonnegative context matrix")
        if (
            n_jobs < 0
            or lambda_0 <= 0
            or not math.isfinite(lambda_0)
            or min_or < 1
            or not 0 <= alt_weight <= 1
            or not 0 <= mlm_weight <= 1
        ):
            raise ValueError("invalid configuration")
        self.n_jobs = int(n_jobs)
        self.counts = {str(k): int(v) for k, v in counts.items()}
        self.pairs = {tuple(sorted(k)): tuple(map(int, v)) for k, v in pairs.items()}
        if any(v < 0 or v > self.n_jobs for v in self.counts.values()):
            raise ValueError("invalid skill frequency")
        for (a, b), (n_or, n_and) in self.pairs.items():
            if (
                a == b
                or a not in self.lookup
                or b not in self.lookup
                or min(n_or, n_and) < 0
                or n_or + n_and > min(self.counts.get(a, 0), self.counts.get(b, 0))
            ):
                raise ValueError("invalid pair counts")
        self.lambda_0 = float(lambda_0)
        self.min_or = int(min_or)
        self.alt_weight = float(alt_weight)
        self.mlm_provider = mlm_provider
        self.mlm_weight = float(mlm_weight)
        self.balanced_second_order = bool(balanced_second_order)
        self.metadata = metadata or {}
        if self.mlm_weight and mlm_provider is None:
            raise ValueError("MLM provider required when MLM weight is nonzero")
        self.row_sums = np.asarray(self.matrix.sum(axis=1)).ravel()
        self.norms = np.sqrt(np.asarray(self.matrix.multiply(self.matrix).sum(axis=1)).ravel())

    def score_pair(self, s_c: str, s_r: str, *, eta: float = 0.7) -> dict:
        if not 0 <= eta <= 1 or not math.isfinite(eta):
            raise ValueError("eta must be in [0,1]")
        if s_c not in self.lookup or s_r not in self.lookup:
            raise KeyError("unknown ESCO skill URI")
        ci, ri = self.lookup[s_c], self.lookup[s_r]
        c = self.matrix.getrow(ci)
        r = self.matrix.getrow(ri)
        overlap = float(c.minimum(r).sum())
        denom = self.row_sums[ci]
        inc = overlap / denom if denom else 0.0
        den = self.norms[ci] * self.norms[ri]
        sym = float(c.multiply(r).sum()) / den if den else 0.0
        n_or, n_and = self.pairs.get(tuple(sorted((s_c, s_r))), (0, 0)) if s_c != s_r else (0, 0)
        comp = (
            npmi_positive(n_and, self.counts.get(s_c, 0), self.counts.get(s_r, 0), self.n_jobs)
            if s_c != s_r
            else 0.0
        )
        base_second = (
            math.sqrt(max(0.0, inc) * max(0.0, sym)) if self.balanced_second_order else inc
        )
        dist = base_second * (1 - eta * comp)
        alt = (n_or + self.lambda_0) / (n_or + n_and + 2 * self.lambda_0)
        combined = (
            (1 - self.alt_weight) * dist + self.alt_weight * alt if n_or >= self.min_or else dist
        )
        if self.mlm_weight:
            mlm = float(self.mlm_provider(s_c, s_r))
            if not math.isfinite(mlm) or not 0 <= mlm <= 1:
                raise ValueError("MLM score must be finite and in [0,1]")
            combined = (1 - self.mlm_weight) * combined + self.mlm_weight * mlm
        return {
            "s_c": s_c,
            "s_r": s_r,
            "s_2nd_inc": float(np.clip(inc, 0, 1)),
            "s_2nd_sym": float(np.clip(sym, 0, 1)),
            "comp_conj": comp,
            "s_sub_dist": float(np.clip(dist, 0, 1)),
            "n_or": n_or,
            "n_and": n_and,
            "s_alt": alt,
            "s_sub": float(np.clip(combined, 0, 1)),
        }

    def top_substitutes(
        self, uri: str, k: int = 5, *, min_score: float = 0.55, min_corpus_count: int = 0
    ) -> list[tuple[str, float]]:
        if uri not in self.lookup:
            raise KeyError("unknown ESCO skill URI")
        if k < 0 or not 0 <= min_score <= 1 or min_corpus_count < 0:
            raise ValueError("invalid threshold, k, or min_corpus_count")
        q = self.matrix.getrow(self.lookup[uri])
        possible = set((self.matrix @ q.T).nonzero()[0].tolist())
        for (a, b), (n_or, _) in self.pairs.items():
            if n_or >= self.min_or:
                if a == uri:
                    possible.add(self.lookup[b])
                elif b == uri:
                    possible.add(self.lookup[a])
        if self.mlm_weight or min_score == 0:
            possible = set(
                range(len(self.uris))
            )  # an arbitrary provider may score zero-overlap rows
        result = []
        for i in possible:
            candidate = self.uris[i]
            if candidate == uri:
                continue
            if min_corpus_count and self.counts.get(candidate, 0) < min_corpus_count:
                continue
            value = self.score_pair(candidate, uri)["s_sub"]
            if value >= min_score:
                result.append((candidate, value))
        return sorted(result, key=lambda x: (-x[1], x[0]))[:k]

    def save(self, out_dir):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(out / "context.npz", self.matrix, compressed=True)
        keys = sorted(self.pairs)
        np.savez_compressed(
            out / "pair_counts.npz",
            a=np.asarray([self.lookup[x[0]] for x in keys], dtype=np.int32),
            b=np.asarray([self.lookup[x[1]] for x in keys], dtype=np.int32),
            n_or=np.asarray([self.pairs[x][0] for x in keys], dtype=np.int64),
            n_and=np.asarray([self.pairs[x][1] for x in keys], dtype=np.int64),
        )
        (out / "djinni_skill_counts.json").write_text(
            json.dumps(self.counts, sort_keys=True) + "\n"
        )
        info = {
            "schema_version": "atsw.substitutability.v1",
            "uris": self.uris,
            "n_jobs": self.n_jobs,
            "lambda_0": self.lambda_0,
            "min_or": self.min_or,
            "alt_weight": self.alt_weight,
            "mlm_weight": self.mlm_weight,
            "metadata": self.metadata,
            "files_sha256": {
                name: sha256(out / name)
                for name in ("context.npz", "pair_counts.npz", "djinni_skill_counts.json")
            },
        }
        (out / "index.json").write_text(
            json.dumps(info, sort_keys=True, separators=(",", ":")) + "\n"
        )

    @classmethod
    def load(
        cls,
        out_dir,
        *,
        mlm_provider=None,
        min_or=None,
        alt_weight=None,
        lambda_0=None,
        balanced_second_order=False,
    ):
        out = Path(out_dir)
        info = json.loads((out / "index.json").read_text())
        uris = info["uris"]
        if info["schema_version"] != "atsw.substitutability.v1":
            raise ValueError("unknown index version")
        for name in ("context.npz", "pair_counts.npz", "djinni_skill_counts.json"):
            if info.get("files_sha256", {}).get(name) != sha256(out / name):
                raise ValueError(f"index artifact checksum mismatch: {name}")
        with np.load(out / "pair_counts.npz", allow_pickle=False) as data:
            pairs = {
                (uris[int(a)], uris[int(b)]): (int(o), int(n))
                for a, b, o, n in zip(
                    data["a"], data["b"], data["n_or"], data["n_and"], strict=True
                )
            }
        return cls(
            uris,
            sparse.load_npz(out / "context.npz"),
            json.loads((out / "djinni_skill_counts.json").read_text()),
            pairs,
            info["n_jobs"],
            lambda_0=info["lambda_0"] if lambda_0 is None else lambda_0,
            min_or=info["min_or"] if min_or is None else min_or,
            alt_weight=info["alt_weight"] if alt_weight is None else alt_weight,
            mlm_weight=info["mlm_weight"],
            mlm_provider=mlm_provider,
            balanced_second_order=balanced_second_order,
            metadata=info["metadata"],
        )


def build_index(skills, occupations, stats, **kwargs):
    uris, matrix, dimensions = role_matrix(skills, occupations, stats)
    pairs = {(a, b): (n_or, n_and) for a, b, n_or, n_and in stats["pairs"]}
    if len(pairs) != len(stats["pairs"]):
        raise ValueError("duplicate pair counts")
    return SubstitutabilityIndex(
        uris,
        matrix,
        stats["counts_by_uri"],
        pairs,
        stats["n_jobs"],
        metadata={"matrix": dimensions, "corpus_provenance": stats.get("provenance", {})},
        **kwargs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skills", type=Path, required=True)
    p.add_argument("--occupations", type=Path, required=True)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    skills = load_skills(args.skills)
    occupations = load_skills(args.occupations)
    if sha256(args.occupations) != OCCUPATIONS_SHA256:
        raise ValueError("ESCO occupations checksum mismatch")
    stats = json.loads(args.stats.read_text())
    if stats.get("schema_version") != "atsw.djinni_stats.v1":
        raise ValueError("unknown corpus statistics version")
    if stats.get("provenance", {}).get("jobs_sha256") != JOB_SHA256:
        raise ValueError("statistics do not use the pinned Djinni job source")
    if not stats.get("provenance", {}).get("excludes_test_and_historical"):
        raise ValueError("statistics did not verify sealed test exclusion")
    if stats.get("provenance", {}).get("esco_skills_sha256") != sha256(args.skills):
        raise ValueError("statistics use a different ESCO skills file")
    idx = build_index(skills, occupations, stats)
    idx.metadata["occupations_sha256"] = sha256(args.occupations)
    idx.metadata["corpus_stats_sha256"] = sha256(args.stats)
    idx.save(args.output)
    include_oov = bool(stats.get("provenance", {}).get("include_oov_lexicon", False))
    surface, _ = aliases(skills, include_oov_lexicon=include_oov)
    pairs = [
        ("substitute", "PostgreSQL", "MySQL"),
        ("substitute", "PyTorch", "TensorFlow"),
        ("substitute", "React", "Vue"),
        ("substitute", "React", "Angular"),
        ("substitute", "AWS", "GCP"),
        ("complement", "Docker", "Python"),
        ("complement", "SQL", "Git"),
        ("complement", "Python", "Linux"),
        ("complement", "React", "TypeScript"),
    ]
    results = []
    preferred = {row["uri"]: row.get("preferred_label", "") for row in skills}
    for category, a, b in pairs:
        u = surface.get(a.casefold())
        v = surface.get(b.casefold())
        entry = {
            "hypothesis": category,
            "candidate_name": a,
            "requirement_name": b,
            "candidate_uri": u,
            "requirement_uri": v,
            "status": "available" if u and v else "unresolved_esco_surface",
            "candidate_esco_label": preferred.get(u, u),
            "requirement_esco_label": preferred.get(v, v),
        }
        if u and v:
            if (u in preferred and preferred[u].casefold() != a.casefold()) or (
                v in preferred and preferred[v].casefold() != b.casefold()
            ):
                entry["status"] = "esco_alias_proxy"
                entry["mapping_note"] = (
                    "One or both exact aliases map to a different ESCO preferred concept; "
                    "this is a proxy, not verification of the named technologies."
                )
            elif str(u).startswith("oov:") or str(v).startswith("oov:"):
                entry["status"] = "stage_u_oov_lexicon"
            entry["scores"] = idx.score_pair(u, v)
            entry["scores_reverse"] = idx.score_pair(v, u)
        results.append(entry)
    (args.output / "diagnostics.json").write_text(
        json.dumps(
            {
                "interpretation": (
                    "Exploratory labels are hypotheses, not ground truth; missing/ambiguous "
                    "ESCO surfaces remain unresolved. Scores are not validated."
                ),
                "pairs": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "skills": len(idx.uris),
                "jobs": idx.n_jobs,
                "matrix_shape": idx.matrix.shape,
                "matrix_nnz": idx.matrix.nnz,
                "pair_count": len(idx.pairs),
                "diagnostic_pairs_available": sum(r["status"] == "available" for r in results),
                "diagnostic_alias_proxies": sum(r["status"] == "esco_alias_proxy" for r in results),
            }
        )
    )


if __name__ == "__main__":
    main()
