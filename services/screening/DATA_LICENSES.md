# Data and model licences

This directory's own code is covered by the repository's licence. The data files under `fixtures/` and the assets the
setup script downloads are not; they keep their own licences:

| Source | Used for | Licence |
|---|---|---|
| ESCO v1.2.1, European Commission | Skill taxonomy, labels and descriptions | CC BY 4.0 |
| TalentCLEF 2026 Task A (Zenodo, doi:10.5281/zenodo.19652670) | Test and demo resumes and job postings | CC BY 4.0 |
| Wikipedia (Structured Wikipedia, Wikimedia Enterprise) | Passages for term resolution | CC BY-SA 4.0 |
| Djinni Recruitment Dataset (lang-uk) | Downloaded by tests only, never committed | MIT |
| `jjzha/jobbert_skill_extraction`, `jjzha/jobbert_knowledge_extraction` | Skill and knowledge taggers | No licence stated on the model cards |
| `sentence-transformers/all-MiniLM-L6-v2` | ESCO linking | Apache 2.0 |

`fixtures/parity/` is built by `tools/build_fixture.py` from the study's TalentCLEF calibration run. It holds TalentCLEF resumes and job postings (CC BY 4.0), ESCO skill identifiers (CC BY 4.0), and in `u_calls.jsonl` the Wikipedia article titles and lead sections shown to agent U in those runs (CC BY-SA 4.0; each article is attributed by its title on en.wikipedia.org).

`fixtures/wikipedia/dev_snapshot.parquet` holds the 2,673 Wikipedia articles (title, short description, lead, link, revision) shown to agent U in the parity fixture's prompts, exported from the pinned Structured Wikipedia revision by `tools/export_wiki_fixtures.py` (CC BY-SA 4.0; each article is attributed by its link).
