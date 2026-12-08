"""Score retrieval at several cutoffs from saved rankings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .metrics import METRICS, aggregate, score_question
from .schema import Chunk, Question, read_jsonl

DEFAULT_CUTOFFS = (1, 3, 5, 10)


def sweep(data_dir: Path, reports: Sequence[Path], cutoffs: Sequence[int] = DEFAULT_CUTOFFS,
          split: str = "eval") -> dict:
    cutoffs = sorted(set(cutoffs))
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError("provide at least one positive k")

    chunks = {c.chunk_id: c for c in read_jsonl(data_dir / "chunks.jsonl", Chunk)}
    questions = {q.qid: q for q in read_jsonl(data_dir / f"questions_{split}.jsonl", Question)}
    if not questions:
        raise ValueError(f"no questions in the {split} split")

    results = {}
    min_overlap = None
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["k"] < cutoffs[-1]:
            raise ValueError(f"{path} was run at k={report['k']}. Rerun it at k={cutoffs[-1]} or higher.")
        if report.get("error"):
            raise ValueError(f"{path} reports an incomplete run ({report['error']})")
        if min_overlap is not None and report["min_overlap"] != min_overlap:
            raise ValueError(f"{path} uses a different min_overlap than the other reports")
        min_overlap = report["min_overlap"]

        split_results = {key: rows for key, rows in report["per_question"].items()
                         if key.endswith(f"/{split}")}
        if not split_results:
            raise ValueError(f"{path} has no rankings for the {split} split")
        for key, rows in split_results.items():
            system = key.rsplit("/", 1)[0]
            if system in results:
                raise ValueError(f"duplicate rankings for {key}")
            rankings = {row["qid"]: row["retrieved"] for row in rows}
            if len(rankings) != len(rows) or rankings.keys() != questions.keys():
                raise ValueError(f"{path} must contain one ranking per {split} question for {system}")
            results[system] = [
                {"k": k, **aggregate([
                    score_question(q, rankings[q.qid], chunks, k, min_overlap)
                    for q in questions.values()
                ])}
                for k in cutoffs
            ]

    if not results:
        raise ValueError("provide at least one report")
    return {"benchmark": data_dir.name, "split": split, "cutoffs": cutoffs,
            "min_overlap": min_overlap, "n_questions": len(questions), "results": results}


def plot(result: dict, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(METRICS), sharey=True)
    labels = ("Recall@k", "Complete Recall@k", "MRR@k")
    for ax, metric, label in zip(axes, METRICS, labels):
        for system, scores in result["results"].items():
            ax.plot(result["cutoffs"], [row[metric] for row in scores], marker="o", label=system)
        ax.set(title=label, xlabel="Retrieved chunks (k)", xticks=result["cutoffs"], ylim=(0, 1.02))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean over questions")
    axes[-1].legend(fontsize="small")
    figure.suptitle(f"{result['benchmark']} retrieval ({result['split']})")
    figure.savefig(path, dpi=160)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="processed benchmark directory")
    parser.add_argument("--rankings", type=Path, nargs="+", required=True,
                        help="report.json and optionally a decomposition rankings JSON")
    parser.add_argument("--k", type=int, nargs="+", default=DEFAULT_CUTOFFS)
    parser.add_argument("--split", choices=["dev", "eval"], default="eval")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--plot", action="store_true", help="also write k_sweep.png (requires matplotlib)")
    args = parser.parse_args(argv)
    try:
        result = sweep(args.data, args.rankings, args.k, args.split)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "k_sweep.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.plot:
            plot(result, args.out / "k_sweep.png")
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.error("--plot requires matplotlib. Install with pip install -e '.[plot]'.")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
