# Evidence-Centered Retrieval-Augmented Question Answering

**Georgia Tech CS 6400 · Group 21** — Olivia Li, Joseph Seo, Wesley Jeong  
**Project option:** RAG System (Option 1) · **Benchmarks:** HotpotQA and QASPER

RAG retrieval-quality study comparing five retrieval systems (BM25, dense, hybrid RRF, hybrid + cross-encoder rerank, and hybrid + rerank + LLM query decomposition) on 500 evaluation questions per benchmark. The final report describes the methodology and findings. Final tables with confidence intervals and paired tests are in [`results/SUMMARY.md`](results/SUMMARY.md); latency and cost are in [`results/LATENCY_COST.md`](results/LATENCY_COST.md); error analysis and provenance examples are in [`results/QA_ERROR_ANALYSIS.md`](results/QA_ERROR_ANALYSIS.md). Design decisions and failed attempts are logged in [`LESSONS.md`](LESSONS.md).

## Report-to-code guide

All code under `src/rag/` and `tests/` was written for this project (**NEW**); no existing codebase was forked or modified. Reused libraries and models are called through their public APIs and are listed under [External components](#external-components-and-ai-attribution). Section numbers refer to the final report.

**Section 2.1 (System architecture: shared data pipeline, Figure 1)**
- `src/rag/schema.py`: NEW. Dataclasses `Document`, `Section`, `EvidenceUnit`, `Chunk`, `Question` shared by both benchmarks, plus JSONL read/write.
- `src/rag/parse_hotpot.py::HotpotParser`: NEW. Turns HotpotQA rows into one-section documents, deduplicates paragraphs by title, and maps supporting facts to sentence character offsets.
- `src/rag/parse_qasper.py::EvidenceMapper.map()`: NEW. Maps QASPER evidence strings to paragraphs by substring or fuzzy match (similarity ≥ 0.90); `parse_paper()` builds documents and questions.
- `src/rag/chunker.py::chunk_documents()`, `label_questions()`: NEW. 1,000-character section-local windows with 100-character overlap; labels a chunk as containing an evidence unit if it covers ≥ 50% of min(unit length, chunk size).
- `src/rag/sampling.py::sample_questions()`: NEW. Deterministic 500 eval / 50 dev split (seed 6400, no overlap).
- `src/rag/build.py::build_hotpotqa()`, `build_qasper()`: NEW. Loads the datasets (Hugging Face `datasets`, reused), runs parsing, pooling, chunking and labeling, and writes the processed corpus and corpus statistics.

**Section 2.2 (Proposed retrieval approach)**
- `src/rag/retrieval.py::BM25Retriever.search()`: NEW wrapper around reused `rank_bm25.BM25Okapi`; lowercase tokenization and mapping results back to chunk IDs.
- `src/rag/retrieval.py::DenseRetriever.search()`: NEW. Encodes chunks with reused `all-MiniLM-L6-v2`, L2-normalizes them into a NumPy matrix, and ranks by exact dot product (replacing FAISS).
- `src/rag/retrieval.py::rrf_fuse()`, `HybridRetriever.candidates()`: NEW. Reciprocal Rank Fusion (constant 60) of the top 50 from each index (the `HYBRID_CANDIDATES` pseudocode).
- `src/rag/retrieval.py::RerankRetriever.rerank()`: NEW wrapper; scores the 50 fused candidates against the question with reused `ms-marco-MiniLM-L-6-v2` and keeps the top k (the `HYBRID_RERANK` pseudocode).
- `src/rag/decompose.py::DecompositionRetriever.run()`: NEW. The `DECOMPOSE_AND_RETRIEVE` loop: up to four sub-questions from Claude Haiku 4.5, placeholder filling (`fill_placeholders()`), hybrid retrieval per sub-question, intermediate answers, `interleave()` and deduplication, then a final rerank against the original question.
- `src/rag/generate.py::generate_answer()`: NEW. Shared answer prompt and tool schema for all five systems; keeps only citations that point to chunks the model was given.
- `src/rag/llm.py::LLM.call_tool()`: NEW wrapper around the reused Anthropic SDK, with a disk response cache, token and cost accounting, and a lifetime spend cap.

**Section 3.3 (Metrics)**
- `src/rag/metrics.py::score_question()`: NEW. Recall@k, Complete Recall@k and MRR@k for one question (best gold evidence set for QASPER).
- `src/rag/metrics.py::bootstrap_ci()`, `paired_bootstrap()`: NEW. Question-level bootstrap confidence intervals and paired differences with p-values.
- `src/rag/qa_metrics.py::score_answer()`: NEW. Answer normalization, exact match and token F1 following the official HotpotQA and QASPER evaluation formulas.

**Section 4.1 (Retrieval quality and ablations: Tables 1–2)**
- `src/rag/report.py::run()` (`python -m rag.report`): runs systems 1–4 and scores them. Output: `results/{hotpotqa,qasper}/report.{json,md}`.
- `src/rag/decomp_run.py::run_decomposition()` (`python -m rag.decomp_run`): runs system 5. Output: `results/{hotpotqa,qasper}/decomp_eval.json` (rankings, metrics and per-question decomposition traces).
- `src/rag/summary.py::build()` (`python -m rag.summary`): combines all five systems into the tables with CIs and paired tests. Output: [`results/SUMMARY.md`](results/SUMMARY.md) and [`results/summary.json`](results/summary.json), the source of Tables 1–2 and the paired differences quoted in Section 4.1.

**Section 4.2 (End-to-end answer quality and provenance: Table 3)**
- `src/rag/qa.py::run_qa()` (`python -m rag.qa`): generates cited answers for each system and scores them. Output: `results/{hotpotqa,qasper}/qa/<system>_eval.jsonl` (answers, citations with document titles, tokens, cost, latency) and `*_summary.json`.
- [`results/SUMMARY.md`](results/SUMMARY.md) "Answer quality" tables: Table 3 and the citation-validity counts.
- [`results/QA_ERROR_ANALYSIS.md`](results/QA_ERROR_ANALYSIS.md) and [`results/qa_accuracy.png`](results/qa_accuracy.png): citation audit and the worked examples (Marietta Air Force Station, TENER).
- `src/rag/qa_analysis.py::analyze_benchmark()` (`python -m rag.qa_analysis`): recomputes every table in `QA_ERROR_ANALYSIS.md` from the saved answer logs and rankings: answer accuracy, the citation audit (`citation_audit`: 499/500 and 500/500 valid; 483/500 and 101/500 citing gold), and `qa_accuracy.png` with `--plot`. `--examples` prints the saved records behind the worked examples.
- `results/{hotpotqa,qasper}/qa_old_prompt/`: superseded first run, kept for the Section 5 discussion; not used for reported scores.

**Section 4.3 (Retrieval depth, latency and cost: Figure 2, Table 4)**
- `src/rag/k_sweep.py::sweep()`, `plot()` (`python -m rag.k_sweep`): rescoring of ranking prefixes at k = 1, 3, 5, 10. Input: `results/{hotpotqa,qasper}/sweep/rankings_k10.json`. Output: `results/{hotpotqa,qasper}/sweep/k_sweep.{json,png}`, the data for Figure 2.
- [`results/LATENCY_COST.md`](results/LATENCY_COST.md): Table 4 (per-stage latency, LLM calls, tokens and cost).
- `src/rag/latency_cost.py::cost_table()` (`python -m rag.latency_cost`): recomputes Table 4's LLM calls, tokens and cost per question (2.690 calls and $0.00511 for the HotpotQA full system) exactly from the `qa/*_eval.jsonl` logs and the `decomp_eval.json` traces. `time_local()` (`--time-local`) re-times the local stages sequentially on a seeded sample; fresh wall-clock timings vary by machine and sample, so they approximate rather than reproduce the latency columns.

**Section 4.4 (Error analysis and limitations)**
- `src/rag/qa_analysis.py::analyze_benchmark()`: the error-pattern counts (QASPER complete / partial / no evidence = 124 / 20 / 356; 318 questions citing only other papers; HotpotQA 333 complete-evidence questions with 204 exact matches), plus the decomposition and BM25-vs-dense win counts.
- `src/rag/qa_analysis.py::own_paper_bm25()`: the diagnostic that restricts BM25 to each QASPER question's own paper (Recall@5 0.18 → 0.50); also logged in [`LESSONS.md`](LESSONS.md). Not one of the five systems.

**Section 5 (Lessons learned)**
- [`LESSONS.md`](LESSONS.md): dated log of each failure and design change (FAISS/MPS crash, QASPER Parquet loading, evidence-overlap rule, temperature, citation requirement).

## Setup

Requires Python 3.10+ and an internet connection for the initial dataset/model downloads. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,retrieval,llm,plot]"
python -m pytest
```

The test suite (74 tests) makes no API calls and needs no downloaded data. The recorded environment, library versions, models and settings are in [`results/environment.json`](results/environment.json). Key settings: seed `6400`; 500 evaluation and 50 development questions per benchmark (HotpotQA `hard` questions only); 1,000-character chunks with 100-character overlap; evidence overlap threshold `0.5`; primary cutoff `k = 5`; RRF constant `60`; fusion candidate pool `50`.

## Reproducing results

**Build the processed corpora** (downloads HotpotQA and QASPER):

```sh
python -m rag.build --benchmark hotpotqa --out data/processed/hotpotqa
python -m rag.build --benchmark qasper --out data/processed/qasper
```

**Run the first four retrieval systems** (no LLM API calls):

```sh
python -m rag.report --data data/processed/hotpotqa --out data/results/hotpotqa
python -m rag.report --data data/processed/qasper --out data/results/qasper
```

**Rebuild the summary tables** from the committed results (no model or API calls):

```sh
python -m rag.summary --results results
```

**Recompute the QA, error and citation analysis and the cost table** (Sections 4.2–4.4, Table 4; no API calls). The citation audit and the own-paper diagnostic need the processed corpora; the cost table needs only `results/`:

```sh
python -m rag.qa_analysis --results results --data-root data/processed \
  --out data/results/qa_analysis --plot --examples
python -m rag.latency_cost --results results --out data/results/latency_cost
# optional: re-time the local stages (loads the models; system 5 replays the
# local LLM cache and refuses to make live calls on a cache miss)
python -m rag.latency_cost --results results --out data/results/latency_cost \
  --data-root data/processed --time-local --sample 50
```

For the fifth system, see `python -m rag.decomp_run --help`; for generated answers, see `python -m rag.qa --help`. These make **paid Anthropic API calls** and need `ANTHROPIC_API_KEY` in the environment or a gitignored `.env`. The original response cache is not committed, so fresh answers may differ. Review the spend cap in [`src/rag/llm.py`](src/rag/llm.py) before making calls.

### Retrieval k sweep

Generate a wide ranking once, then score each prefix. The default cutoffs are
1, 3, 5, and 10 on the eval split. The sweep reports mean Recall@k, Complete
Recall@k, and MRR@k for each system.

```sh
python -m rag.report --data data/processed/hotpotqa --k 10 --out data/results/hotpotqa/k10
python -m rag.k_sweep --data data/processed/hotpotqa \
  --rankings data/results/hotpotqa/k10/report.json \
  --k 1 3 5 10 --out data/results/hotpotqa/sweep
```

The sweep writes `k_sweep.json`. To also write `k_sweep.png`, install the plot
extra with `pip install -e '.[plot]'` and add `--plot`.

To include decomposition, run `rag.decomp_run` with
`--k 10 --splits eval` and append its output JSON to `--rankings` for the same
benchmark. Repeat with the QASPER processed corpus to get a separate plot.
Use the same split and overlap threshold for all ranking files in a sweep.

The committed top-10 rankings used for the report (all five systems) are in
`results/{hotpotqa,qasper}/sweep/rankings_k10.json`; pass one as `--rankings` to
reproduce `results/{hotpotqa,qasper}/sweep/k_sweep.json` without rerunning retrieval.

## External components and AI attribution

The project implements benchmark parsing, evidence labeling, chunking, RRF fusion, retrieval and decomposition orchestration, citation-checked answer generation, metrics, statistical tests and experiment scripts. These components are **reused**, not implemented or trained from scratch:

| External source | Usage |
|---|---|
| [`rank_bm25`](https://pypi.org/project/rank-bm25/) | BM25 scoring (`BM25Okapi`) |
| [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) via [`sentence-transformers`](https://www.sbert.net/) | Dense text embeddings |
| [`ms-marco-MiniLM-L-6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Cross-encoder reranking |
| [NumPy](https://numpy.org/) | Exact cosine ranking of normalized vectors (instead of FAISS) |
| [Hugging Face Datasets](https://huggingface.co/docs/datasets) | HotpotQA and QASPER loading (QASPER via its converted Parquet files) |
| [Anthropic API](https://docs.anthropic.com/) | Claude Haiku 4.5 answer generation and query decomposition |

Dataset sources: [HotpotQA](https://github.com/hotpotqa/hotpot) and [QASPER](https://huggingface.co/datasets/allenai/qasper). Research citations are in the final report.

### Generative AI assistance

AI tools, including Claude Code (Claude Sonnet 5.5), ChatGPT and Codex, assisted with coding, debugging, code review, documentation, and checking the answer-scoring formulas against the official HotpotQA and QASPER evaluation scripts. The team reviewed AI-assisted code against the unit tests and recorded results, and remains responsible for all code and conclusions. The report contains the team-wide AI Usage Statement.

The table below comes from the Git history: commits written with Claude Code carry a `Co-Authored-By` trailer naming it.

| Files (`src/rag/` unless noted) | Commit(s) | AI assistance |
|---|---|---|
| `schema.py`, `parse_hotpot.py`, `chunker.py`, `sampling.py`, `build.py` and their tests | `042cf5b` | Written with Claude Code as co-author; checked by `test_parse_hotpot.py`, `test_chunker.py`, `test_sampling_and_build.py` |
| `parse_qasper.py`; QASPER support in `build.py`, `chunker.py`, `schema.py`, `report.py` | `e88c3dc` | Written with Claude Code as co-author; checked by `test_parse_qasper.py` |
| `retrieval.py` (BM25, dense, `rrf_fuse`, hybrid, rerank), `metrics.py`, `evaluate.py`, `report.py` | `a3075dc`, `1592f68`, `6e116e0` | Written with Claude Code as co-author; checked by `test_retrieval_metrics.py`, `test_hybrid_rerank.py` |
| `generate.py`, `llm.py`, `qa.py`, `qa_metrics.py` | `1d77f99`, `d27d468` | Written with Claude Code as co-author; checked by `test_generate_qa.py` |
| `decompose.py`, `decomp_run.py` | `ddfabfe`, `94413f9` | Written with Claude Code as co-author; prompt revised on the dev split; checked by `test_decompose.py` |
| `summary.py` | `0634b59` | Written with Claude Code as co-author |
| NumPy exact-cosine dense ranking in `retrieval.py` | `dcec45f` | No AI co-author recorded in the commit |
| `k_sweep.py`, `tests/test_k_sweep.py`, `results/LATENCY_COST.md`, `results/QA_ERROR_ANALYSIS.md` | `c9d8e10` | No AI co-author recorded in the commit |
| `qa_analysis.py`, `latency_cost.py`, `tests/test_analysis_scripts.py` | added for submission | Written with Claude Code (Claude Opus 5.5) to recompute the committed `QA_ERROR_ANALYSIS.md` and `LATENCY_COST.md` numbers from the saved logs; these are re-implementations, not the original analysis code. Checked by matching every count and cost the report quotes, and by `test_analysis_scripts.py` |
