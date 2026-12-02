# Producer Source Attribution & License (`wscr`)

`services/screening_worker/vendor_wscr.py` selectively ports pure-Python extraction,
section-heading parsing, weighted-coverage scoring, ESCO graph licensing, quote
matching, U/T prompt schemas, and SQLite FTS5 knowledge-search functions from the
MIT-licensed `what-screening-cannot-read` (`wscr`) producer source snapshot.

## MIT License

Copyright (c) 2026 The authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Source Snapshot Provenance (`PRODUCER_SOURCE_MANIFEST.json`)

The ported functions correspond to the immutable snapshot files below (no claim of
equivalence to any earlier uncommitted/dirty historical run):

- `src/wscr/extract.py`: word tokenization (`WORD`), segment splitting (`SEGMENT_END`, `MAX_WORDS=128`), `bio_spans`, `Span`
- `src/wscr/link.py`: ESCOX skill text formatting (`preferred_label + alt_labels + description`), strict `> 0.6` threshold
- `src/wscr/score.py`: `heading_text`, `OPTIONAL`, `EXCLUDED`, `sections`, `section_kind`, `requirements` (`optional_weight=0.5`), `score`, `add_evidence`
- `src/wscr/esco_graph.py`: `EscoGraph` (`ORDER`, `ALLOWED`, `relation`, `licence`)
- `src/wscr/mechanisms.py`: `normalize`, `find_quote`, `VERSION`, `OUTCOMES`, `CONFIDENCE`, `U_SYSTEM`, `u_schema`, `T_SYSTEM`, `t_schema`
- `src/wscr/knowledge.py`: SQLite FTS5 read-only `search` and `search_in_context`
- `src/wscr/configurations.py`: `OCCUPATION_THRESHOLD=0.55`, `PASSAGE_CANDIDATES=3`, `context_of`, `evidence_sets`, `check_nesting`
