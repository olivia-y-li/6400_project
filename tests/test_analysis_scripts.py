import pytest

from rag.latency_cost import FULL, SYSTEMS, _NoLiveCalls, cost_table, stats_ms
from rag.llm import LLM
from rag.qa_analysis import evidence_class, wins


def test_evidence_class():
    assert evidence_class({"recall": 1.0, "complete_recall": 1.0}) == "Complete"
    assert evidence_class({"recall": 0.5, "complete_recall": 0.0}) == "Partial"
    assert evidence_class({"recall": 0.0, "complete_recall": 0.0}) == "Miss"


def test_wins_counts_each_direction():
    a = {"q1": {"f1": 0.5}, "q2": {"f1": 1.0}, "q3": {"f1": 0.0}}
    b = {"q1": {"f1": 1.0}, "q2": {"f1": 0.0}, "q3": {"f1": 0.0}}
    assert wins(a, b, lambda r: r["f1"]) == (1, 1)  # b better on q1, worse on q2, tie on q3


def test_cost_table_adds_decomposition_calls_to_the_final_answer():
    answer = {"qid": "q1", "input_tokens": 100, "output_tokens": 10, "cost_usd": 0.002}
    answers = {s: {"q1": dict(answer)} for s in SYSTEMS}
    traces = {"q1": {"llm_calls": 2, "input_tokens": 50, "output_tokens": 5, "cost_usd": 0.001}}
    t = cost_table(answers, traces)
    assert t["bm25"]["llm_calls"] == 1 and t["bm25"]["decomp_usd"] == 0.0
    assert t[FULL]["llm_calls"] == 3
    assert t[FULL]["input_tokens"] == 150 and t[FULL]["output_tokens"] == 15
    assert t[FULL]["total_usd"] == pytest.approx(0.003)


def test_stats_ms_converts_seconds():
    s = stats_ms([0.001, 0.002, 0.003])
    assert s["mean"] == pytest.approx(2.0) and s["p50"] == pytest.approx(2.0)


def test_timing_replay_never_makes_a_live_call(tmp_path):
    llm = LLM(client=_NoLiveCalls(), cache_dir=tmp_path)  # empty cache: every request misses
    with pytest.raises(RuntimeError, match="refusing to make a live API call"):
        llm.call_tool("system", "user", {"name": "t", "input_schema": {"type": "object"}})
