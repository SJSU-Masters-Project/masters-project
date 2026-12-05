# Ported from the screening study's code (what-screening-cannot-read); logic, constants and prompts unchanged.
"""Skill span extraction with the two JobBERT taggers released with SkillSpan (skills and knowledge components),
applied to whole documents.

Text is split into word tokens and segments. Each segment is tagged by both models, and every word takes the
label of its first sub-word token. The SkillSpan evaluation and the study pipeline both go through `Tagger.tag`,
so the reproduction check covers the code the study runs. Spans keep character offsets into the original text.
"""
import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from screening.assets import MODELS

WORD = re.compile(r"\w+(?:[.'+#&/]\w+)*[+#]*|[^\w\s]")
SEGMENT_END = re.compile(r"\n+|(?<=[.!?;])\s+")
ALNUM = re.compile(r"[^\W_]")
MAX_WORDS = 128  # longer segments are tagged in consecutive windows; a span crossing a window edge is split


@dataclass(frozen=True)
class Span:
    start: int  # character offsets into the document
    end: int
    text: str
    kind: str  # "skill" or "knowledge", from the tagger that found it


def segments(text):
    """Word lists [(word, start, end), ...] per segment. No segment is dropped for being short."""
    out, pos = [], 0
    for cut in [*(m.start() for m in SEGMENT_END.finditer(text)), len(text)]:
        words = [(m.group(), pos + m.start(), pos + m.end()) for m in WORD.finditer(text[pos:cut])]
        for i in range(0, len(words), MAX_WORDS):
            out.append(words[i:i + MAX_WORDS])
        pos = cut
    return out


def bio_spans(tags):
    """Token index spans [(i, j), ...] from B/I/O tags. An I that does not continue a span starts one, the
    convention of conlleval and seqeval's default mode."""
    spans, start = [], None
    for i, t in enumerate([*tags, "O"]):
        if t == "B" or (t == "I" and start is None) or t == "O":
            if start is not None:
                spans.append((start, i))
            start = i if t in ("B", "I") else None
    return spans


class Tagger:
    def __init__(self, key, device=None, batch_size=64):
        repo, revision = MODELS[key]
        self.kind = key.removesuffix("_tagger")
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.model = AutoModelForTokenClassification.from_pretrained(repo, revision=revision).eval().to(device)
        self.labels = self.model.config.id2label
        self.batch_size = batch_size

    @torch.inference_mode()
    def tag(self, token_lists):
        """B/I/O tag per word for each list of words."""
        out = []
        for b in range(0, len(token_lists), self.batch_size):
            batch = token_lists[b:b + self.batch_size]
            enc = self.tokenizer(batch, is_split_into_words=True, truncation=True, max_length=512,
                                 padding=True, return_tensors="pt").to(self.model.device)
            pred = self.model(**enc).logits.argmax(-1).cpu()
            for i, words in enumerate(batch):
                first = {}
                for pos, w in enumerate(enc.word_ids(i)):
                    if w is not None and w not in first:
                        first[w] = pos
                out.append([self.labels[int(pred[i, first[w]])] if w in first else "O" for w in range(len(words))])
        return out

    def spans(self, texts):
        """Spans per document."""
        segs = [segments(t) for t in texts]
        flat = [s for doc in segs for s in doc]
        tags = iter(self.tag([[w for w, _, _ in s] for s in flat]))
        out = []
        for text, doc in zip(texts, segs):
            found = []
            for seg in doc:
                for i, j in bio_spans(next(tags)):
                    start, end = seg[i][1], seg[j - 1][2]
                    found.append(Span(start, end, text[start:end], self.kind))
            out.append(found)
        return out


def extract(texts, taggers):
    """Union of the spans every tagger finds, per document, ordered by position. Spans without a letter or
    digit (a lone punctuation mark) cannot name a skill and are dropped."""
    per_tagger = [t.spans(texts) for t in taggers]
    return [sorted((s for s in set().union(*doc) if ALNUM.search(s.text)), key=lambda s: (s.start, s.end, s.kind))
            for doc in zip(*per_tagger)]
