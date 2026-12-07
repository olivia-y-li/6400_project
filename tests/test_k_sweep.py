import json

import pytest

from rag.k_sweep import main, sweep
from rag.schema import write_jsonl
from tests.test_retrieval_metrics import CHUNKS, question


def test_sweep_scores_saved_prefixes(tmp_path):
    write_jsonl(tmp_path / "chunks.jsonl", CHUNKS.values())
    write_jsonl(tmp_path / "questions_eval.jsonl", [question([["u1", "u2"]], ["c1", "c2"])])
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "k": 10,
        "min_overlap": 0.5,
        "per_question": {"bm25/eval": [{"qid": "q", "retrieved": ["c3", "c1", "c2"]}]},
    }))

    out = tmp_path / "out"
    main(["--data", str(tmp_path), "--rankings", str(report), "--out", str(out)])
    scores = json.loads((out / "k_sweep.json").read_text())["results"]["bm25"]
    assert scores == [
        {"k": 1, "recall": 0, "complete_recall": 0, "mrr": 0},
        *[{"k": k, "recall": 1, "complete_recall": 1, "mrr": 0.5} for k in (3, 5, 10)],
    ]

    with pytest.raises(ValueError, match="was run at k=10"):
        sweep(tmp_path, [report], [11])
