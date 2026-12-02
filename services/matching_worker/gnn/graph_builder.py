"""New-input heterogeneous skill-graph construction using JobBERT + ESCO + MiniLM.

Builds a fresh job-skill-candidate graph for arbitrary current inputs without
reusing any stored training score matrix. Compacts skill nodes to the active
linked ESCO subset for the current run (mathematically identical for message
passing since degree-0 skills transmit no messages).
"""

import json
import re
from pathlib import Path

import numpy as np
import torch

from services.matching_worker.gnn.model import RELATIONS


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip(" .,;:\n\t")


def decode_bio_spans(text: str, offsets: list, word_ids: list, labels: list[str]) -> list[dict]:
    """BIO first-subword decoding preserving exact original character offsets."""
    words = []
    for (start, end), word, label in zip(offsets, word_ids, labels, strict=True):
        if word is None or end <= start:
            continue
        if words and words[-1][0] == word:
            words[-1][2] = end
        else:
            words.append([word, start, end, label])

    spans = []
    current = None
    for _, start, end, label in words:
        tag = label.split("-")[0]
        if tag == "O":
            if current:
                spans.append(current)
                current = None
        elif tag == "B" or current is None:
            if current:
                spans.append(current)
            current = {"start": start, "end": end}
        else:
            current["end"] = end
    if current:
        spans.append(current)

    for span in spans:
        span["text"] = text[span["start"] : span["end"]]
    return spans


class LiveSkillGraphBuilder:
    """Extracts JobBERT skill/knowledge spans, links to ESCO, and builds PyG tensors."""

    def __init__(
        self,
        *,
        minilm_scorer,
        esco_path: Path,
        tagger_dir: Path,
        link_threshold: float = 0.6,
        local_files_only: bool = True,
    ):
        self.minilm_scorer = minilm_scorer
        self.esco_path = Path(esco_path)
        self.tagger_dir = Path(tagger_dir)
        self.link_threshold = link_threshold
        self.local_files_only = local_files_only

        self._skills: list[dict] | None = None
        self._aliases: dict[str, set[int]] | None = None
        self._skill_embeddings: np.ndarray | None = None
        self._taggers: dict[str, tuple] = {}

    def _load_esco(self):
        if self._skills is not None:
            return
        skills = [
            json.loads(line)
            for line in self.esco_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        aliases: dict[str, set[int]] = {}
        for idx, skill in enumerate(skills):
            for label in [skill["label"]] + list(skill.get("alternatives") or []):
                aliases.setdefault(_normalized(label), set()).add(idx)

        model = self.minilm_scorer._load()
        skill_emb = model.encode(
            [s["label"] for s in skills],
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self._skills = skills
        self._aliases = aliases
        self._skill_embeddings = skill_emb

    def _load_taggers(self):
        if self._taggers:
            return
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        for name in ("jobbert_skill_extraction", "jobbert_knowledge_extraction"):
            path = self.tagger_dir / name
            if not path.is_dir():
                raise FileNotFoundError(f"JobBERT tagger directory not found: {name}")
            tok = AutoTokenizer.from_pretrained(path, local_files_only=self.local_files_only)
            mdl = AutoModelForTokenClassification.from_pretrained(
                path, local_files_only=self.local_files_only
            ).eval()
            self._taggers[name] = (tok, mdl)

    def _extract_spans(self, texts: list[str]) -> list[list[dict]]:
        """Run both JobBERT taggers on texts and return deduplicated spans per text."""
        self._load_taggers()
        per_doc: list[dict[tuple[int, int, str], dict]] = [{} for _ in texts]
        for tagger_name, (tok, mdl) in self._taggers.items():
            short_kind = "skill" if "skill" in tagger_name else "knowledge"
            encoded = tok(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                stride=32,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = encoded.pop("offset_mapping").tolist()
            mapping = encoded.pop("overflow_to_sample_mapping").tolist()
            with torch.inference_mode():
                logits = mdl(**encoded).logits
                preds = logits.argmax(-1).tolist()

            for chunk_idx, doc_idx in enumerate(mapping):
                spans = decode_bio_spans(
                    texts[doc_idx],
                    offsets[chunk_idx],
                    encoded.word_ids(batch_index=chunk_idx),
                    [mdl.config.id2label[v] for v in preds[chunk_idx]],
                )
                for span in spans:
                    key = (span["start"], span["end"], short_kind)
                    per_doc[doc_idx][key] = {**span, "tagger": short_kind}
        return [
            sorted(spans.values(), key=lambda s: (s["start"], s["end"], s["tagger"]))
            for spans in per_doc
        ]

    def _link_terms(self, terms: list[str]) -> dict[str, dict]:
        self._load_esco()
        assert self._skills is not None
        assert self._aliases is not None
        assert self._skill_embeddings is not None

        if not terms:
            return {}
        model = self.minilm_scorer._load()
        term_emb = model.encode(
            terms,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        sims = term_emb @ self._skill_embeddings.T
        links: dict[str, dict] = {}
        for idx, term in enumerate(terms):
            exact = self._aliases.get(_normalized(term), set())
            if len(exact) == 1:
                skill_idx = next(iter(exact))
                sim_val = 1.0
                method = "exact_label_or_alias"
            else:
                skill_idx = int(sims[idx].argmax())
                sim_val = float(sims[idx, skill_idx])
                method = "MiniLM_preferred_label"
            links[term] = {
                "esco_index": skill_idx,
                "similarity": sim_val,
                "method": method,
                "accepted": sim_val >= self.link_threshold,
            }
        return links

    def build(
        self,
        candidate_source: dict,
        job_sources: list[dict],
        *,
        weighted: bool = False,
    ) -> dict:
        """Build fresh PyG x_dict, edge_index_dict, optional edge_weight_dict, and metadata."""
        self._load_esco()
        assert self._skills is not None
        assert self._skill_embeddings is not None

        model = self.minilm_scorer._load()
        max_chars = self.minilm_scorer.config.max_chars

        cand_text = candidate_source["text"][:max_chars]
        job_texts = [js["text"][:max_chars] for js in job_sources]

        cand_emb = model.encode(
            [cand_text],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        job_emb = (
            model.encode(
                job_texts,
                batch_size=self.minilm_scorer.config.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if job_texts
            else np.zeros((0, cand_emb.shape[1]), dtype=np.float32)
        )

        # Extract spans from candidate sources and job descriptions
        # Keep exact source reference for every candidate span
        cand_sources = list(candidate_source.get("sources", []))
        all_texts = [s["text"] for s in cand_sources] + [js["text"] for js in job_sources]
        all_spans = self._extract_spans(all_texts)

        cand_spans_by_src = all_spans[: len(cand_sources)]
        job_spans_list = all_spans[len(cand_sources) :]

        unique_terms = sorted(
            {span["text"] for spans in all_spans for span in spans if _normalized(span["text"])}
        )
        links = self._link_terms(unique_terms)

        # Compact ESCO skill indices to the active linked subset for this run
        active_esco_indices: list[int] = []
        esco_to_local: dict[int, int] = {}

        def _local_skill(esco_idx: int) -> int:
            if esco_idx not in esco_to_local:
                esco_to_local[esco_idx] = len(active_esco_indices)
                active_esco_indices.append(esco_idx)
            return esco_to_local[esco_idx]

        edge_sets: dict[tuple[str, str, str], set[tuple[int, int]]] = {r: set() for r in RELATIONS}
        evidence_records: list[dict] = []

        # Candidate -> skill edges
        for src, spans in zip(cand_sources, cand_spans_by_src, strict=True):
            for span in spans:
                link = links.get(span["text"])
                if not link or not link["accepted"]:
                    continue
                local_idx = _local_skill(link["esco_index"])
                esco_skill = self._skills[link["esco_index"]]
                edge_sets[RELATIONS[2]].add((0, local_idx))
                edge_sets[RELATIONS[3]].add((local_idx, 0))
                evidence_records.append(
                    {
                        "kind": "candidate",
                        "node_index": 0,
                        "skill_index": local_idx,
                        "esco_uri": esco_skill["id"],
                        "skill_label": esco_skill["label"],
                        "source_kind": src["kind"],
                        "source_id": src["source_id"],
                        "text_sha256": src["text_sha256"],
                        "quote": span["text"],
                        "start": span["start"],
                        "end": span["end"],
                        "tagger": span["tagger"],
                        "link_method": link["method"],
                        "link_similarity": link["similarity"],
                    }
                )

        # Job -> skill edges
        for job_idx, (js, spans) in enumerate(zip(job_sources, job_spans_list, strict=True)):
            for span in spans:
                link = links.get(span["text"])
                if not link or not link["accepted"]:
                    continue
                local_idx = _local_skill(link["esco_index"])
                esco_skill = self._skills[link["esco_index"]]
                edge_sets[RELATIONS[0]].add((job_idx, local_idx))
                edge_sets[RELATIONS[1]].add((local_idx, job_idx))
                evidence_records.append(
                    {
                        "kind": "job",
                        "node_index": job_idx,
                        "skill_index": local_idx,
                        "esco_uri": esco_skill["id"],
                        "skill_label": esco_skill["label"],
                        "source_kind": js["kind"],
                        "source_id": js["source_id"],
                        "text_sha256": js["text_sha256"],
                        "quote": span["text"],
                        "start": span["start"],
                        "end": span["end"],
                        "tagger": span["tagger"],
                        "link_method": link["method"],
                        "link_similarity": link["similarity"],
                    }
                )

        if active_esco_indices:
            skill_x = torch.tensor(self._skill_embeddings[active_esco_indices], dtype=torch.float32)
            local_skills = [
                {"id": self._skills[i]["id"], "label": self._skills[i]["label"]}
                for i in active_esco_indices
            ]
        else:
            # Keep a single dummy skill feature row with zero edges so HeteroConv is valid
            skill_x = torch.zeros((1, cand_emb.shape[1]), dtype=torch.float32)
            local_skills = []

        x_dict = {
            "job": torch.tensor(job_emb, dtype=torch.float32),
            "candidate": torch.tensor(cand_emb, dtype=torch.float32),
            "skill": skill_x,
        }
        edge_index_dict = {
            rel: torch.tensor(sorted(pairs), dtype=torch.long).reshape(-1, 2).t().contiguous()
            for rel, pairs in edge_sets.items()
        }
        edge_weight_dict = (
            {
                rel: torch.ones(idx.shape[1], dtype=torch.float32)
                for rel, idx in edge_index_dict.items()
            }
            if weighted
            else None
        )

        return {
            "x_dict": x_dict,
            "edge_index_dict": edge_index_dict,
            "edge_weight_dict": edge_weight_dict,
            "skills": local_skills,
            "evidence_records": evidence_records,
            "stats": {
                "job_nodes": len(job_sources),
                "candidate_nodes": 1,
                "active_skill_nodes": len(local_skills),
                "evidence_mentions": len(evidence_records),
            },
        }
