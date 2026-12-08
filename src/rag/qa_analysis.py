"""Recompute the end-to-end QA, error-pattern and citation tables in results/QA_ERROR_ANALYSIS.md.

python -m rag.qa_analysis --results results --data-root data/processed --out data/results/qa_analysis

Reads only saved outputs: report.json (systems 1-4), decomp_eval.json (system 5) and
qa/<system>_eval.jsonl for each benchmark, plus the processed chunks and questions
(rebuild them with rag.build) for the citation audit. Makes no model or API calls.
Writes qa_analysis.md (tables), qa_analysis.json (all counts) and, with --plot,
qa_accuracy.png. The worked examples in QA_ERROR_ANALYSIS.md were picked by hand;
--examples prints the saved records for given question IDs so they can be checked.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import score_question
from .schema import Chunk, Question, read_jsonl

BENCHMARKS = ("hotpotqa", "qasper")
SYSTEMS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_decomp")
LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + rerank",
          "hybrid_rerank_decomp": "Hybrid + rerank + decomposition"}
FULL = "hybrid_rerank_decomp"
REPORT_EXAMPLES = ("5a8d7b1755429941ae14dfc6", "25a8d432bf94af1662837877bc6c284e2fc3fbe2",
                   "00df1ff914956d4d23299d02fd44e4c985bb61fa", "00aea97f69290b496ed11eb45a201ad28d741460",
                   "5add97c15542997545bbbd80")


def load_retrieval(results: Path, bench: str) -> dict[str, dict[str, dict]]:
    """system -> qid -> {retrieved, recall, complete_recall, mrr} on the eval split."""
    report = json.loads((results / bench / "report.json").read_text())["per_question"]
    decomp = json.loads((results / bench / "decomp_eval.json").read_text())["per_question"]
    out = {s: {r["qid"]: r for r in report[f"{s}/eval"]} for s in SYSTEMS if s != FULL}
    out[FULL] = {r["qid"]: r for r in decomp[f"{FULL}/eval"]}
    return out


def load_answers(results: Path, bench: str) -> dict[str, dict[str, dict]]:
    """system -> qid -> saved answer record."""
    return {s: {r["qid"]: r for r in read_jsonl_dicts(results / bench / "qa" / f"{s}_eval.jsonl")}
            for s in SYSTEMS}


def read_jsonl_dicts(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def evidence_class(r: dict) -> str:
    if r["complete_recall"] == 1:
        return "Complete"
    return "Miss" if r["recall"] == 0 else "Partial"


def wins(a: dict[str, dict], b: dict[str, dict], key) -> tuple[int, int]:
    """(questions where b beats a, questions where a beats b) on key(record)."""
    better = sum(key(b[q]) > key(a[q]) for q in a)
    worse = sum(key(b[q]) < key(a[q]) for q in a)
    return better, worse


def paper_of(q: Question) -> str:
    """QASPER paper ID, from the gold unit IDs (qa::<paper>::sec<i>::p<j>)."""
    return q.gold_evidence_sets[0][0].split("::")[1]


def analyze_benchmark(results: Path, data: Path | None, bench: str) -> dict[str, Any]:
    ret, ans = load_retrieval(results, bench), load_answers(results, bench)
    out: dict[str, Any] = {"n_questions": len(ans[FULL])}

    out["accuracy"] = {s: {"em": mean(r["em"] for r in ans[s].values()),
                           "f1": mean(r["f1"] for r in ans[s].values())} for s in SYSTEMS}
    out["retrieval"] = {s: {m: mean(r[m] for r in ret[s].values())
                            for m in ("recall", "complete_recall", "mrr")} for s in SYSTEMS}

    patterns = {}
    for cls in ("Complete", "Partial", "Miss"):
        qids = [q for q, r in ret[FULL].items() if evidence_class(r) == cls]
        em = sum(ans[FULL][q]["em"] == 1 for q in qids)
        patterns[cls] = {"questions": len(qids), "exact_matches": em, "em_errors": len(qids) - em,
                         "f1_zero": sum(ans[FULL][q]["f1"] == 0 for q in qids)}
    out["error_patterns"] = patterns

    rr, full = ret["hybrid_rerank"], ret[FULL]
    f1_up, f1_down = wins(ans["hybrid_rerank"], ans[FULL], lambda r: r["f1"])
    out["decomposition"] = {
        "top5_changed": sum(set(full[q]["retrieved"]) != set(rr[q]["retrieved"]) for q in full),
        "f1_improved": f1_up, "f1_reduced": f1_down}

    dense_only, bm25_only = wins(ret["bm25"], ret["dense"], lambda r: r["complete_recall"])
    dense_f1, bm25_f1 = wins(ans["bm25"], ans["dense"], lambda r: r["f1"])
    out["bm25_vs_dense"] = {"complete_dense_only": dense_only, "complete_bm25_only": bm25_only,
                            "f1_favors_dense": dense_f1, "f1_favors_bm25": bm25_f1}

    if data is not None:
        chunks = {c.chunk_id: c for c in read_jsonl(data / bench / "chunks.jsonl", Chunk)}
        questions = {q.qid: q for q in read_jsonl(data / bench / "questions_eval.jsonl", Question)}
        audit = {}
        for s in SYSTEMS:
            rows = ans[s].values()
            scored = [score_question(questions[r["qid"]], r["citations"], chunks, k=len(r["citations"]))
                      for r in rows if r["citations"]]
            audit[s] = {"valid_citation": sum(bool(r["citations"]) for r in rows),
                        "cite_gold_unit": sum(x["recall"] > 0 for x in scored),
                        "cite_complete_set": sum(x["complete_recall"] == 1 for x in scored)}
        out["citation_audit"] = audit
        if bench == "qasper":
            out["all_citations_other_paper"] = sum(
                bool(r["citations"]) and all(chunks[c].doc_id.split("::")[1] != paper_of(questions[r["qid"]])
                                             for c in r["citations"])
                for r in ans[FULL].values())
    return out


def own_paper_bm25(data: Path, k: int = 5) -> dict[str, float]:
    """Section 4.4 diagnostic: BM25 restricted to each QASPER question's own paper.

    Not one of the five systems; it removes the paper-identification step to show how
    much of the QASPER gap comes from the pooled corpus.
    """
    from .retrieval import BM25Retriever

    chunks = list(read_jsonl(data / "qasper" / "chunks.jsonl", Chunk))
    by_id = {c.chunk_id: c for c in chunks}
    by_paper: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_paper.setdefault(c.doc_id.split("::")[1], []).append(c)
    indexes: dict[str, BM25Retriever] = {}
    scores = []
    for q in read_jsonl(data / "qasper" / "questions_eval.jsonl", Question):
        paper = paper_of(q)
        if paper not in indexes:
            indexes[paper] = BM25Retriever(by_paper[paper])
        scores.append(score_question(q, indexes[paper].search(q.question, k), by_id, k))
    return {m: mean(s[m] for s in scores) for m in ("recall", "complete_recall", "mrr")}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def to_markdown(res: dict[str, Any]) -> str:
    h, q = res["hotpotqa"], res["qasper"]
    lines = ["# Recomputed QA analysis (eval split, k = 5)", "",
             "Generated by `python -m rag.qa_analysis`; compare with results/QA_ERROR_ANALYSIS.md.", "",
             "## Answer accuracy", "",
             "| System | HotpotQA EM | HotpotQA F1 | QASPER EM | QASPER F1 |", "|---|---:|---:|---:|---:|"]
    for s in SYSTEMS:
        a, b = h["accuracy"][s], q["accuracy"][s]
        lines.append(f"| {LABELS[s]} | {pct(a['em'])} | {pct(a['f1'])} | {pct(b['em'])} | {pct(b['f1'])} |")
    lines += ["", "## Retrieval quality", "",
              "| System | HotpotQA Recall@5 | Complete Recall@5 | MRR@5 | QASPER Recall@5 | Complete Recall@5 | MRR@5 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s in SYSTEMS:
        a, b = h["retrieval"][s], q["retrieval"][s]
        lines.append(f"| {LABELS[s]} | {pct(a['recall'])} | {pct(a['complete_recall'])} | {a['mrr']:.3f} "
                     f"| {pct(b['recall'])} | {pct(b['complete_recall'])} | {b['mrr']:.3f} |")
    lines += ["", "## Error patterns (full decomposition system)", "",
              "| Benchmark | Evidence retrieved | Questions | Exact matches | EM errors | Token F1 = 0 |",
              "|---|---|---:|---:|---:|---:|"]
    for bench, r in (("HotpotQA", h), ("QASPER", q)):
        for cls, p in r["error_patterns"].items():
            lines.append(f"| {bench} | {cls} | {p['questions']} | {p['exact_matches']} | {p['em_errors']} | {p['f1_zero']} |")
    lines += ["", "## Decomposition and BM25 vs dense", ""]
    for bench, r in (("HotpotQA", h), ("QASPER", q)):
        d, v = r["decomposition"], r["bm25_vs_dense"]
        lines.append(f"- **{bench}:** decomposition changed the top-5 set on {d['top5_changed']} questions; "
                     f"vs hybrid + rerank it improved answer F1 on {d['f1_improved']} and reduced it on "
                     f"{d['f1_reduced']}. Dense alone completed the gold set on {v['complete_dense_only']} "
                     f"questions, BM25 alone on {v['complete_bm25_only']}; answer F1 favored dense on "
                     f"{v['f1_favors_dense']} and BM25 on {v['f1_favors_bm25']}.")
    if "all_citations_other_paper" in q:
        lines.append(f"- **QASPER:** every cited chunk came from another paper on "
                     f"{q['all_citations_other_paper']} questions (full system).")
    if "citation_audit" in h:
        lines += ["", "## Citation audit", "",
                  "| Benchmark | System | Valid model citation | Cite >=1 gold unit | Cite a complete gold set |",
                  "|---|---|---:|---:|---:|"]
        for bench, r in (("HotpotQA", h), ("QASPER", q)):
            n = r["n_questions"]
            for s in SYSTEMS:
                a = r["citation_audit"][s]
                lines.append(f"| {bench} | {LABELS[s]} | {a['valid_citation']}/{n} | {a['cite_gold_unit']}/{n} "
                             f"| {a['cite_complete_set']}/{n} |")
    if "own_paper_bm25" in res:
        o, b = res["own_paper_bm25"], q["retrieval"]["bm25"]
        lines += ["", "## Diagnostic: QASPER BM25 restricted to the question's own paper", "",
                  f"Recall@5 {b['recall']:.3f} (pooled corpus) -> {o['recall']:.3f} (own paper); "
                  f"Complete Recall@5 {b['complete_recall']:.3f} -> {o['complete_recall']:.3f}. "
                  "Not one of the five systems."]
    return "\n".join(lines) + "\n"


def plot(res: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    x = np.arange(len(SYSTEMS))
    for ax, bench, title in zip(axes, BENCHMARKS, ("HotpotQA", "QASPER")):
        r = res[bench]
        series = [("Answer EM", [r["accuracy"][s]["em"] for s in SYSTEMS]),
                  ("Answer F1", [r["accuracy"][s]["f1"] for s in SYSTEMS]),
                  ("Complete Recall@5", [r["retrieval"][s]["complete_recall"] for s in SYSTEMS])]
        for i, (name, vals) in enumerate(series):
            ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=name)
        ax.set_xticks(x, [LABELS[s].replace(" + ", "\n+ ") for s in SYSTEMS], fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def examples(results: Path, qids: list[str]) -> list[dict]:
    """Saved records (rerank and full system) for the given question IDs."""
    out = []
    for bench in BENCHMARKS:
        ans = load_answers(results, bench)
        for qid in qids:
            if qid in ans[FULL]:
                out.append({"benchmark": bench, "qid": qid,
                            **{s: {k: ans[s][qid][k] for k in ("answer", "em", "f1", "citations", "retrieved")}
                               for s in ("hybrid_rerank", FULL)},
                            "question": ans[FULL][qid]["question"], "gold_answers": ans[FULL][qid]["gold_answers"]})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rag.qa_analysis", description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results", help="committed results directory")
    p.add_argument("--data-root", help="processed corpora (from rag.build); enables the citation audit")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--plot", action="store_true", help="also write qa_accuracy.png (requires matplotlib)")
    p.add_argument("--examples", nargs="*", metavar="QID",
                   help="print saved records for these question IDs (default: the report's examples)")
    a = p.parse_args(argv)
    results, out = Path(a.results), Path(a.out)
    data = Path(a.data_root) if a.data_root else None
    res: dict[str, Any] = {b: analyze_benchmark(results, data, b) for b in BENCHMARKS}
    if data is not None:
        res["own_paper_bm25"] = own_paper_bm25(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "qa_analysis.json").write_text(json.dumps(res, indent=2))
    (out / "qa_analysis.md").write_text(to_markdown(res))
    if a.plot:
        plot(res, out / "qa_accuracy.png")
    if a.examples is not None:
        print(json.dumps(examples(results, a.examples or list(REPORT_EXAMPLES)), indent=2))
    print(to_markdown(res))


if __name__ == "__main__":
    main()
