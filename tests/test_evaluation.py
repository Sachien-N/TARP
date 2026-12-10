import numpy as np
import pandas as pd

from xlrag.evaluation import aggregate_metrics, paired_inference


def test_evidence_language_table_uses_language_specific_recall():
    row = {
        "holdout": "toy", "reranker": "coverage_aware", "question_id": "q1", "example_id": "q1::en",
        "query_language": "en", "supporting_languages": ["en", "ta"], "evidence_stratum": "both",
        "verification_group": "verified_tamil_evidence", "evidence_recall_at_k": 0.5,
        "evidence_recall_en": 0.0, "evidence_recall_ta": 1.0,
    }
    for metric in ("full_evidence_recall", "answer_correctness_human", "citation_precision", "abstention_accuracy", "unanswerable_abstention_accuracy", "off_target_rate", "context_tokens", "latency_ms"):
        row[metric] = np.nan
    table = aggregate_metrics(pd.DataFrame([row]))
    en = table[(table.group_type == "evidence_language") & (table.group == "en") & (table.metric == "evidence_recall_at_k")].iloc[0]
    ta = table[(table.group_type == "evidence_language") & (table.group == "ta") & (table.metric == "evidence_recall_at_k")].iloc[0]
    assert en.value == 0.0
    assert ta.value == 1.0


def test_paired_inference_reports_question_clustered_language_groups():
    rows = []
    for qid, base, covered in (("q1", 0.0, 1.0), ("q2", 0.5, 1.0)):
        for language in ("en", "ta"):
            for method, value in (("relevance_only", base), ("coverage_aware", covered)):
                rows.append({
                    "holdout": "toy", "reranker": method, "question_id": qid, "example_id": f"{qid}::{language}",
                    "query_language": language, "supporting_languages": ["ta"], "evidence_recall_at_k": value,
                    "evidence_recall_en": np.nan, "evidence_recall_ta": value,
                    "full_evidence_recall": value, "answer_correctness_human": np.nan,
                    "citation_precision": np.nan, "abstention_accuracy": 1.0,
                    "unanswerable_abstention_accuracy": np.nan,
                })
    intervals, tests = paired_inference(pd.DataFrame(rows), replicates=50, seed=3901)
    result = intervals[(intervals.group_type == "evidence_language") & (intervals.group == "ta") & (intervals.metric == "evidence_recall_at_k")].iloc[0]
    assert result.n_questions == 2
    assert result.difference > 0
    assert "p_holm" in tests.columns
