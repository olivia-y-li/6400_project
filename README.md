# 6400_project

RAG retrieval-quality study (CS6400 Group 21) on HotpotQA and QASPER. Start with [HANDOFF.md](HANDOFF.md): current results, repo map, setup, and what is left. Design decisions and failed attempts are logged in [LESSONS.md](LESSONS.md); final tables are in `results/SUMMARY.md`.

## Retrieval k sweep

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
