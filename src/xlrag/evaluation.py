"""Question-level metrics, cluster bootstrap intervals, paired tests and report tables."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


METRICS = (
    "evidence_recall_at_k",
    "full_evidence_recall",
    "answer_correctness_human",
    "citation_precision",
    "abstention_accuracy",
    "unanswerable_abstention_accuracy",
    "off_target_rate",
    "context_tokens",
    "latency_ms",
)


def score_prediction(
    question: dict[str, Any], label: dict[str, Any], context: list[dict[str, Any]], answer: str,
    citation_check: dict[str, Any], human_judgment: dict[str, Any] | None, latency_ms: float, context_token_count: int,
) -> dict[str, Any]:
    support = set(label["supporting_passage_ids"])
    context_ids = [p["passage_id"] for p in context]
    retrieved_support = support.intersection(context_ids)
    answerable = question["evidence_stratum"] != "unanswerable"
    selected_citations = citation_check["citation_ids"]
    good_citations = sum(pid in support for pid in selected_citations)
    citation_precision = good_citations / len(selected_citations) if selected_citations else np.nan
    reserved = [p for p in context if p.get("quota_slot")]
    off_target = sum(p["passage_id"] not in support for p in reserved) / len(reserved) if reserved else np.nan
    abstained = _looks_like_abstention(answer, question["query_language"])
    abstention_accuracy = float(abstained == (not answerable))
    unanswerable_abstention_accuracy = float(abstained) if not answerable else np.nan
    if answerable:
        recall = len(retrieved_support) / len(support)
        full = float(support.issubset(context_ids))
        evidence_recall_en = sum(pid in retrieved_support for pid in support if pid.rsplit("__", 2)[-2] == "en") / max(1, sum(pid.rsplit("__", 2)[-2] == "en" for pid in support))
        evidence_recall_ta = sum(pid in retrieved_support for pid in support if pid.rsplit("__", 2)[-2] == "ta") / max(1, sum(pid.rsplit("__", 2)[-2] == "ta" for pid in support))
    else:
        recall = np.nan
        full = np.nan
        evidence_recall_en = np.nan
        evidence_recall_ta = np.nan
    languages = sorted(set(label["supporting_languages"]))
    verification_group = label.get("verification_group", "no_tamil_evidence")
    return {
        "question_id": question["question_id"],
        "example_id": f"{question['question_id']}::{question['query_language']}",
        "query_language": question["query_language"],
        "evidence_stratum": question["evidence_stratum"],
        "supporting_languages": label["supporting_languages"],
        "evidence_languages": languages,
        "verification_group": verification_group,
        "answerable": answerable,
        "evidence_recall_at_k": recall,
        "evidence_recall_en": evidence_recall_en,
        "evidence_recall_ta": evidence_recall_ta,
        "full_evidence_recall": full,
        "answer_correctness_human": (bool(human_judgment["correct"]) if human_judgment else np.nan),
        "language_fluent_human": (bool(human_judgment["language_fluent"]) if human_judgment and "language_fluent" in human_judgment else np.nan),
        "citation_precision": citation_precision,
        "citation_valid": citation_check["citation_valid"],
        "all_claim_sentences_cited": citation_check["all_claim_sentences_cited"],
        "abstention_accuracy": abstention_accuracy,
        "unanswerable_abstention_accuracy": unanswerable_abstention_accuracy,
        "off_target_rate": off_target,
        "context_tokens": context_token_count,
        "latency_ms": latency_ms,
        "context_passage_ids": context_ids,
        "answer": answer,
        "human_failure_cause": (human_judgment or {}).get("failure_cause", ""),
    }


def _looks_like_abstention(answer: str, language: str) -> bool:
    del language
    return answer.lstrip().startswith("[ABSTAIN]")


def _mean(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    return float(clean.mean()) if not clean.empty else math.nan


def aggregate_metrics(question_metrics: pd.DataFrame) -> pd.DataFrame:
    if question_metrics.empty:
        return pd.DataFrame(columns=["holdout", "reranker", "metric", "group_type", "group", "value", "question_count", "metric_n"])
    records = []
    group_specs: list[tuple[str, Any]] = [("overall", lambda d: pd.Series(True, index=d.index))]
    for lang in ("en", "ta"):
        group_specs.append((f"query_language:{lang}", lambda d, lang=lang: d["query_language"] == lang))
        group_specs.append((f"evidence_language:{lang}", lambda d, lang=lang: d["supporting_languages"].map(lambda x: lang in x)))
    for stratum in ("en_only", "ta_only", "both", "unanswerable"):
        group_specs.append((f"stratum:{stratum}", lambda d, value=stratum: d["evidence_stratum"] == value))
    for status in ("verified_tamil_evidence", "contains_unverified_tamil_evidence", "no_tamil_evidence"):
        group_specs.append((f"verification:{status}", lambda d, value=status: d["verification_group"] == value))
    for group, predicate in group_specs:
        subset = question_metrics[predicate(question_metrics)]
        if subset.empty:
            continue
        group_type, group_value = group.split(":", 1) if ":" in group else ("overall", "all")
        for (holdout, reranker), frame in subset.groupby(["holdout", "reranker"], dropna=False):
            for metric in METRICS:
                metric_column = f"evidence_recall_{group_value}" if group_type == "evidence_language" and metric == "evidence_recall_at_k" else metric
                records.append({
                    "holdout": holdout,
                    "reranker": reranker,
                    "metric": metric,
                    "group_type": group_type,
                    "group": group_value,
                    "value": _mean(frame[metric_column]),
                    "question_count": int(frame["question_id"].nunique()),
                    "metric_n": int(frame.loc[pd.to_numeric(frame[metric_column], errors="coerce").notna(), "question_id"].nunique()),
                })
    return pd.DataFrame(records)


def worst_language_metrics(aggregates: pd.DataFrame) -> pd.DataFrame:
    if aggregates.empty:
        return pd.DataFrame(columns=["holdout", "reranker", "metric", "by", "value", "worst_group", "question_count", "metric_n"])
    rows = []
    metrics = ("evidence_recall_at_k", "answer_correctness_human")
    for by in ("query_language", "evidence_language"):
        for (holdout, reranker, metric), group in aggregates[
            (aggregates["group_type"] == by) & aggregates["metric"].isin(metrics)
        ].groupby(["holdout", "reranker", "metric"]):
            eligible = group[group["value"].notna()]
            if eligible.empty:
                rows.append({"holdout": holdout, "reranker": reranker, "metric": metric, "by": by, "value": np.nan, "worst_group": "", "question_count": 0, "metric_n": 0})
            else:
                ix = eligible["value"].idxmin()
                row = eligible.loc[ix]
                rows.append({"holdout": holdout, "reranker": reranker, "metric": metric, "by": by, "value": row["value"], "worst_group": row["group"], "question_count": row["question_count"], "metric_n": row["metric_n"]})
    return pd.DataFrame(rows)


def bootstrap_interval(values: np.ndarray, clusters: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    frame = pd.DataFrame({"value": values, "cluster": clusters}).dropna()
    means = frame.groupby("cluster", sort=True)["value"].mean().to_numpy(dtype=float)
    if means.size == 0:
        return math.nan, math.nan
    if means.size == 1:
        return float(means[0]), float(means[0])
    rng = np.random.default_rng(seed)
    samples = rng.choice(means, size=(replicates, len(means)), replace=True).mean(axis=1)
    return tuple(float(x) for x in np.quantile(samples, [0.025, 0.975]))


def paired_difference_test(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    frame = pd.DataFrame({"a": a, "b": b, "cluster": clusters}).dropna()
    grouped = frame.groupby("cluster", sort=True)[["a", "b"]].mean()
    diffs = (grouped["b"] - grouped["a"]).to_numpy(dtype=float)
    if len(diffs) == 0:
        return math.nan, math.nan
    observed = float(diffs.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(replicates, len(diffs)), replace=True)
    p = (1 + np.count_nonzero(np.abs((signs * diffs).mean(axis=1)) >= abs(observed))) / (replicates + 1)
    return observed, float(p)


def holm_adjust(p_values: list[float]) -> list[float]:
    valid = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    order = sorted(valid, key=lambda x: x[1])
    adjusted = [math.nan] * len(p_values)
    running = 0.0
    m = len(order)
    for rank, (index, p) in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[index] = running
    return adjusted


def paired_inference(question_metrics: pd.DataFrame, replicates: int, seed: int, permutation_replicates: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return question-cluster bootstrap intervals and paired tests by holdout/group/metric."""
    if question_metrics.empty:
        empty = pd.DataFrame(columns=["holdout", "group_type", "group", "metric", "difference", "ci_low", "ci_high", "n_questions", "p_value", "p_holm"])
        return empty.copy(), empty.copy()
    metrics = ["evidence_recall_at_k", "full_evidence_recall", "answer_correctness_human", "citation_precision", "abstention_accuracy", "unanswerable_abstention_accuracy"]
    records = []
    for holdout in question_metrics["holdout"].dropna().unique():
        frame = question_metrics[question_metrics["holdout"] == holdout]
        base = frame[frame["reranker"] == "relevance_only"].set_index("example_id")
        cov = frame[frame["reranker"] == "coverage_aware"].set_index("example_id")
        paired = base.join(cov, lsuffix="_base", rsuffix="_coverage", how="inner")
        group_specs: list[tuple[str, str]] = [("overall", "all")]
        group_specs.extend(("query_language", lang) for lang in ("en", "ta"))
        group_specs.extend(("evidence_language", lang) for lang in ("en", "ta"))
        for group_type, group_value in group_specs:
            grouped_pairs = paired
            if group_type == "query_language":
                grouped_pairs = paired[paired["query_language_base"] == group_value]
            elif group_type == "evidence_language":
                grouped_pairs = paired[paired["supporting_languages_base"].map(lambda langs: group_value in langs)]
            for metric in metrics:
                metric_column = f"evidence_recall_{group_value}" if group_type == "evidence_language" and metric == "evidence_recall_at_k" else metric
                av = pd.to_numeric(grouped_pairs.get(metric_column + "_base"), errors="coerce").to_numpy(dtype=float)
                bv = pd.to_numeric(grouped_pairs.get(metric_column + "_coverage"), errors="coerce").to_numpy(dtype=float)
                keep = np.isfinite(av) & np.isfinite(bv)
                av, bv = av[keep], bv[keep]
                cluster = grouped_pairs.loc[keep, "question_id_base"].to_numpy()
                if len(av):
                    diff = bv - av
                    lo, hi = bootstrap_interval(diff, cluster, replicates, seed)
                    point, p = paired_difference_test(av, bv, cluster, permutation_replicates or replicates * 5, seed + 17)
                else:
                    lo = hi = point = p = math.nan
                records.append({"holdout": holdout, "group_type": group_type, "group": group_value, "metric": metric, "difference": point, "ci_low": lo, "ci_high": hi, "n_questions": len(set(cluster)), "p_value": p})
    result = pd.DataFrame(records)
    result["p_holm"] = holm_adjust(result["p_value"].tolist())
    ci_columns = ["holdout", "group_type", "group", "metric", "difference", "ci_low", "ci_high", "n_questions"]
    test_columns = ["holdout", "group_type", "group", "metric", "difference", "n_questions", "p_value", "p_holm"]
    return result[ci_columns].copy(), result[test_columns].copy()


def make_tradeoff_plot(dev_ablation: pd.DataFrame, output_path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    if not dev_ablation.empty:
        data = dev_ablation.dropna(subset=["average_evidence_recall", "worst_language_evidence_recall"])
        if not data.empty:
            scatter = ax.scatter(data["average_evidence_recall"], data["worst_language_evidence_recall"], c=data["m"], cmap="viridis", s=45)
            fig.colorbar(scatter, ax=ax, label="m")
            for row in data.itertuples():
                ax.annotate(f"m={row.m}, floor={row.relevance_floor:.2f}", (row.average_evidence_recall, row.worst_language_evidence_recall), fontsize=7, alpha=0.8)
        else:
            ax.text(0.5, 0.5, "Not run: no development questions", transform=ax.transAxes, ha="center", va="center", color="#555555")
    else:
        ax.text(0.5, 0.5, "Not run: no development questions", transform=ax.transAxes, ha="center", va="center", color="#555555")
    ax.set_xlabel("Average evidence recall@K (development only)")
    ax.set_ylabel("Worst-language evidence recall@K (development only)")
    ax.set_title("Development-set coverage/relevance trade-off")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path

