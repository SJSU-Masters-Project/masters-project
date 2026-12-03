# Verified Peer-Reviewed Literature Survey (2023–2026 Core + Foundations)

*Citation hygiene rule: all blog posts, aggregator summaries, and unverified URLs from exploratory searches are excluded. Every entry below maps to a verified peer-reviewed venue or primary arXiv/ACL/CEUR preprint.*

## 1. Skill Extraction, ESCO Linking & OOV Taxonomy Expansion
- **Zhang et al. (ACL 2023) — ESCOXLM-R** (`arXiv:2305.12092`): Continual pretraining over 27 ESCO languages with MLM + ESCO Relation Prediction; strong span-F1 on emerging long-tail skills.
- **Solatorio / GISTEmbed (2024)** (`arXiv:2402.16829`): Guided in-sample negative selection masking in-batch false negatives using a frozen guide model; directly eliminates false-negative collapse in ESCO contrastive fine-tuning.
- **Decorte et al. (IEEE Access 2025) — ConTeXT-Match** (`arXiv:2505.24640`): 109M MPNet token-weighted softmax attention sentence-to-skill matcher; `73.99 RP@10` on SkillSpan-ESCO TECH, outperforming LLM Skill-RAG (`72.27`).
- **Saroglou et al. (2025)** (`arXiv:2512.03195`): Entity Linking (EL) markedly outperforms Sentence Linking (SL) for IT skill extraction by avoiding administrative-framing context pollution.
- **TalentCLEF 2025 & 2026** (`arXiv:2507.13275`, `arXiv:2606.31692`, CEUR-WS Vol. 4283): Demonstrates (a) alias + official description indexing boosts graded nDCG by `+0.116`, (b) two-stage contrastive bi-encoder + fine-tuned cross-encoder reranker adds `+0.1095 MAP`, and (c) top Task A systems fuse ESCO/KG signals with neural rankers.
- **Mishra et al. (WWW 2026) — TaxoBell** (`arXiv:2601.09633`): Axis-aligned multivariate Gaussian Box Embeddings `(mu, diag(sigma^2))` with forward KL parent-child containment, Bhattacharyya overlap, and reverse-KL sibling divergence; natively supports multi-parent DAGs and outperforms TaxBox / BoxTaxo / TaxoEnrich.
- **Roller, Kiela & Nickel (ACL 2018)** (`P18-2057` / `arXiv:1806.03191`): Truncated PPMI-SVD over Hearst patterns (`spmi`) achieves `0.96` directionality accuracy on BLESS vs `0.75` for SLQS.

## 2. Asymmetric Skill Transfer & Substitutability vs. Complementarity
- **Sánchez et al. (2011, 2012)** & **Pirro & Euzenat (FaITH, hal-00793283)** & **Harispe et al. (2013, `arXiv:1704.05295`)**: Intrinsic DAG IC over MICA and Tversky asymmetric ratio (`w_tax`); Gene Ontology audit (`PMC5259995`) documents 87% intrinsic leaf compression above 0.90, motivating Hybrid ESCO + Djinni IC.
- **Alabdulkareem et al. / Dawson et al. (`PMC8336878`) & Giabelli et al. (Applied Soft Computing 2021, Skills2Job)**: RCA co-occurrence captures syntagmatic *complementarity*, NOT paradigmatic *substitutability*.
- **Zhou et al. (ACL 2019) — BERT-LS** (`P19-1328`): Target-word embedding dropout (`p = 0.3`) + attention-weighted contextual validation (`s_v`, `alpha = 0.01`) raises LS07 P@1 from `5.7%` (naive `[MASK]`) to `51.1%`.
- **Sato et al. (ICML 2022)** (`sato22b`): Properly normalized WMD performs comparably to TF-IDF, cautioning against uncalibrated symmetric OT/WMD.
- **Khattab & Zaharia (SIGIR 2020) — ColBERT** & **GTE-ModernColBERT-v1 (2025)**: Set-level recall asymmetry via MaxSim; `88.39` LongEmbed (32k), beating single-vector encoders by 24–41 pts.

## 3. Low-Label Long-Document Neural Ranking & Distillation
- **Warner et al. (ACL 2025) — ModernBERT** (`arXiv:2412.13663`): 149M encoder-only transformer, native 8,192-token window (alternating global + 128-tok sliding-window attention), code-pretrained with code-aware tokenizer — ideal L4 backbone for IT JDs/CVs.
- **Yu et al. (2024, 2025, 2026) — ConFit v1/v2/v3** (`arXiv:2401.16349`, `2502.12361`, `2605.09760`): HyRe hypothetical resume + RUM (Runner-Up Mining, top 3%–4% percentile hard negatives) + listwise reranking.
- **Morand et al. (CIKM 2026)** (`arXiv:2603.03010`): Across 9 cross-encoder backbones and 6 losses, `MarginMSE` (distillation) and `InfoNCE` (labeled hard negatives) consistently beat pointwise BCE, and encoder-only cross-encoders remain Pareto-superior to decoder-only LLMs at fixed parameter budgets.
- **Wang et al. (EMNLP 2021 / NAACL 2022) — TSDAE & GPL** (`2022.naacl-main.168`): Pretrain on unlabeled domain corpus *first*, distill/fine-tune *second*.
- **Schlatt et al. (ECIR 2025 Best Short Paper) — Rank-DistiLLM** & **Lee et al. (EMNLP 2025) — CheckEval** (`2025.emnlp-main.796`): Atomic Boolean checklists raise LLM inter-evaluator agreement by `+0.45` and yield calibrated teacher margins for `MarginMSE` distillation at up to 173x inference speedup.
- **Soboroff (SIGIR 2024)** & **Clarke & Dietz (`arXiv:2412.17156`)**: Never evaluate final test sets with LLM judges; keep test evaluation strictly on ground-truth labels.

## 4. Neuro-Symbolic Fusion, Counter-Evidence & Statistical Rigor
- **When Occupation-Derived Skills Don't Help (2026)** (`arXiv:2610.20186`): Naive ESCO injection into strong text encoders fails due to text-skill redundancy, coarse occupation overlap, and transversal hub noise.
- **Chekin et al. (EMNLP 2026 Industry)** (`2026.emnlp-industry.71`): Multi-dimensional recruitment decomposition + interpretable features.
- **Cawley & Talbot (JMLR 2010)**, **Sakai (SIGIR 2007, 2016)**, **Smucker et al. (CIKM 2007)**, **Fabris et al. (ACM 2025, `arXiv:2309.13933`)**: Nested job-grouped CV, exact paired power analysis (`N=40` test MDE `0.0584` at `m=2`), condensed `nDCG@10`, `bpref`, paired randomization (`B=10,000`), Holm–Bonferroni, and algorithmic hiring fairness auditing.
