"""Per-question LLM cost and per-stage latency for the five systems (Table 4, results/LATENCY_COST.md).

python -m rag.latency_cost --results results --out data/results/latency_cost
python -m rag.latency_cost --results results --out data/results/latency_cost \
    --data-root data/processed --time-local --sample 50

Cost, token and LLM-call columns are recomputed exactly from the saved answer logs
(qa/<system>_eval.jsonl) and decomposition traces (decomp_eval.json) over all 500
eval questions. API latency comes from the request timings recorded in those logs.

With --time-local, the local stages (BM25 search, dense query encoding, dense
ranking, RRF fusion, cross-encoder reranking) are timed sequentially on a seeded
sample of eval questions after one untimed warm-up question. System 5 is replayed
through the LLM response cache (data/llm_cache, not committed), so its retrieval and
rerank stages are re-timed while its API stages keep their recorded timings. Fresh
wall-clock timings depend on the machine and on the sample, so they will not match
results/LATENCY_COST.md exactly; the cost columns do.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

from .qa import percentile

BENCHMARKS = ("hotpotqa", "qasper")
SYSTEMS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_decomp")
FULL = "hybrid_rerank_decomp"
STAGES = ("bm25_retrieval", "dense_query_encoding", "dense_ranking", "fusion", "subquestion_retrieval",
          "intermediate_rerank", "final_rerank", "decomposition_api", "intermediate_answer_api",
          "final_answer_api", "estimated_total")
LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + rerank",
          FULL: "Hybrid + rerank + decomposition"}


def read_jsonl_dicts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load(results: Path, bench: str) -> tuple[dict[str, dict[str, dict]], dict[str, dict]]:
    answers = {s: {r["qid"]: r for r in read_jsonl_dicts(results / bench / "qa" / f"{s}_eval.jsonl")}
               for s in SYSTEMS}
    decomp = json.loads((results / bench / "decomp_eval.json").read_text())["per_question"][f"{FULL}/eval"]
    return answers, {r["qid"]: r["trace"] for r in decomp}


def cost_table(answers: dict[str, dict[str, dict]], traces: dict[str, dict]) -> dict[str, dict]:
    """Mean LLM calls, tokens and USD per question; decomposition adds its traced calls."""
    out = {}
    for s in SYSTEMS:
        rows = list(answers[s].values())
        n = len(rows)
        tr = [traces[r["qid"]] if s == FULL else None for r in rows]
        calls = [1 + (t["llm_calls"] if t else 0) for t in tr]
        tin = [r["input_tokens"] + (t["input_tokens"] if t else 0) for r, t in zip(rows, tr)]
        tout = [r["output_tokens"] + (t["output_tokens"] if t else 0) for r, t in zip(rows, tr)]
        dec = [t["cost_usd"] if t else 0.0 for t in tr]
        fin = [r["cost_usd"] for r in rows]
        out[s] = {"n": n, "llm_calls": sum(calls) / n, "input_tokens": sum(tin) / n,
                  "output_tokens": sum(tout) / n, "decomp_usd": sum(dec) / n, "answer_usd": sum(fin) / n,
                  "total_usd": (sum(dec) + sum(fin)) / n, "eval_total_usd": sum(dec) + sum(fin)}
    return out


def stats_ms(values_s: Sequence[float]) -> dict[str, float]:
    ms = [v * 1000 for v in values_s]
    return {"mean": statistics.fmean(ms), "p50": percentile(ms, 0.5), "p95": percentile(ms, 0.95)} if ms else {}


def api_latency(answers: dict[str, dict[str, dict]], traces: dict[str, dict], qids: Sequence[str]) -> dict:
    """Recorded API stage timings (seconds per question) for the given questions."""
    out = {s: {"final_answer_api": [answers[s][q]["gen_latency_s"] for q in qids]} for s in SYSTEMS}
    out[FULL]["decomposition_api"] = [traces[q]["stage_latency_s"]["decompose"] for q in qids]
    out[FULL]["intermediate_answer_api"] = [traces[q]["stage_latency_s"]["intermediate_answer"] for q in qids]
    return out


class _NoLiveCalls:
    """Stands in for the Anthropic client so a cache miss fails instead of making a paid call."""

    @property
    def messages(self):
        raise RuntimeError("LLM cache miss during timing replay; refusing to make a live API call")


def time_local(data: Path, bench: str, qids: Sequence[str], cache_dir: str) -> dict[str, dict[str, list[float]]]:
    """Sequential wall-clock timings (seconds per question) of each local stage."""
    import numpy as np

    from .decompose import DecompositionRetriever
    from .llm import LLM
    from .retrieval import POOL, build_systems, rrf_fuse, tokenize
    from .schema import Chunk, Question, read_jsonl

    chunks = list(read_jsonl(data / bench / "chunks.jsonl", Chunk))
    questions = {q.qid: q for q in read_jsonl(data / bench / "questions_eval.jsonl", Question)}
    systems = build_systems(chunks)
    bm25, dense, hybrid, rerank = (systems[s] for s in ("bm25", "dense", "hybrid", "hybrid_rerank"))
    decomp = DecompositionRetriever(hybrid, rerank, chunks, LLM(client=_NoLiveCalls(), cache_dir=cache_dir))

    def bm25_top(query: str, k: int):
        t = time.perf_counter()
        scores = bm25.bm25.get_scores(tokenize(query))
        ids = [bm25.ids[i] for i in np.argsort(-scores, kind="stable")[:k]]
        return ids, time.perf_counter() - t

    def dense_top(query: str, k: int):
        t = time.perf_counter()
        qv = dense.model.encode([query], normalize_embeddings=True).astype("float32")
        t_enc = time.perf_counter() - t
        t = time.perf_counter()
        ids = [dense.ids[i] for i in np.argsort(-(dense.embeddings @ qv[0]), kind="stable")[:k]]
        return ids, t_enc, time.perf_counter() - t

    stages: dict[str, dict[str, list[float]]] = {s: {} for s in SYSTEMS}

    def add(system: str, stage: str, seconds: float) -> None:
        stages[system].setdefault(stage, []).append(seconds)

    def one(question: str, record: bool) -> None:
        _, t = bm25_top(question, 5)
        if record:
            add("bm25", "bm25_retrieval", t)
        _, te, tr = dense_top(question, 5)
        if record:
            add("dense", "dense_query_encoding", te)
            add("dense", "dense_ranking", tr)
        for s in ("hybrid", "hybrid_rerank"):
            b_ids, tb = bm25_top(question, POOL)
            d_ids, te, tr = dense_top(question, POOL)
            t = time.perf_counter()
            fused = rrf_fuse([b_ids, d_ids])[:POOL]
            tf = time.perf_counter() - t
            if s == "hybrid_rerank":
                t = time.perf_counter()
                rerank.rerank(question, fused, 5)
                trr = time.perf_counter() - t
            if record:
                add(s, "bm25_retrieval", tb)
                add(s, "dense_query_encoding", te)
                add(s, "dense_ranking", tr)
                add(s, "fusion", tf)
                if s == "hybrid_rerank":
                    add(s, "final_rerank", trr)
        _, trace = decomp.run(question, 5)
        if record:
            lat = trace.stage_latency_s
            add(FULL, "subquestion_retrieval", lat["retrieval"])
            add(FULL, "intermediate_rerank", lat["intermediate_rerank"])
            add(FULL, "final_rerank", lat["final_rerank"])

    one(questions[qids[0]].question, record=False)  # untimed warm-up
    for qid in qids:
        one(questions[qid].question, record=True)
    return stages


def to_markdown(res: dict[str, Any]) -> str:
    lines = ["# Recomputed LLM cost and latency (eval split, k = 5)", "",
             "Generated by `python -m rag.latency_cost`. Cost columns cover all eval questions and match "
             "results/LATENCY_COST.md; latency cells are mean / p50 / p95 in ms.", ""]
    for bench in BENCHMARKS:
        r = res[bench]
        lines += [f"## {bench}", "", "| System | LLM calls/q | Input tokens/q | Output tokens/q | Decomp USD/q "
                  "| Final answer USD/q | Total USD/q | Eval total USD |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for s in SYSTEMS:
            c = r["cost"][s]
            lines.append(f"| {LABELS[s]} | {c['llm_calls']:.3f} | {c['input_tokens']:,.1f} | {c['output_tokens']:,.1f} "
                         f"| {c['decomp_usd']:.6f} | {c['answer_usd']:.6f} | {c['total_usd']:.6f} | {c['eval_total_usd']:.4f} |")
        lat = r["latency_ms"]
        stage_names = [st for st in STAGES if any(st in lat[s] for s in SYSTEMS)]
        lines += ["", f"Latency on {r['n_sampled']} sampled questions (seed {r['seed']}):", "",
                  "| Stage (ms) | " + " | ".join(LABELS[s] for s in SYSTEMS) + " |",
                  "|---|" + "---:|" * len(SYSTEMS)]
        for st in stage_names:
            cells = [f"{lat[s][st]['mean']:.2f} / {lat[s][st]['p50']:.2f} / {lat[s][st]['p95']:.2f}"
                     if st in lat[s] else "—" for s in SYSTEMS]
            lines.append(f"| {st} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag.latency_cost", description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    p.add_argument("--out", required=True)
    p.add_argument("--sample", type=int, default=50, help="questions for the latency tables")
    p.add_argument("--seed", type=int, default=6400)
    p.add_argument("--time-local", action="store_true",
                   help="also time local stages (needs --data-root and the models)")
    p.add_argument("--data-root", help="processed corpora from rag.build")
    p.add_argument("--cache-dir", default="data/llm_cache", help="LLM response cache for replaying system 5")
    a = p.parse_args(argv)
    if a.time_local and not a.data_root:
        p.error("--time-local needs --data-root")

    res: dict[str, Any] = {}
    for bench in BENCHMARKS:
        answers, traces = load(Path(a.results), bench)
        qids = random.Random(a.seed).sample(sorted(answers[FULL]), a.sample)
        api = api_latency(answers, traces, qids)
        local = time_local(Path(a.data_root), bench, qids, a.cache_dir) if a.time_local else {s: {} for s in SYSTEMS}
        per_q = {s: {**api[s], **local[s]} for s in SYSTEMS}
        for s in SYSTEMS:  # estimated total: local stages plus recorded API time, question by question
            per_q[s]["estimated_total"] = [sum(v[i] for v in per_q[s].values()) for i in range(len(qids))]
        res[bench] = {"cost": cost_table(answers, traces), "n_sampled": len(qids), "seed": a.seed,
                      "local_timed": a.time_local,
                      "latency_ms": {s: {st: stats_ms(v) for st, v in per_q[s].items()} for s in SYSTEMS}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency_cost.json").write_text(json.dumps(res, indent=2))
    (out / "latency_cost.md").write_text(to_markdown(res))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
