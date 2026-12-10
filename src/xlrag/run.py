"""Single-command corpus-to-results pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .data import build_passages, double_annotation_agreement, export_hf_datasets, load_questions_and_labels, verification_summary
from .context import match_context_token_counts as _match_context_token_counts, pick_context as _pick_context
from .evaluation import aggregate_metrics, make_tradeoff_plot, paired_inference, score_prediction, worst_language_metrics
from .generation import TransformersGenerator, check_citations
from .retrieval import DenseIndex, TransformerEncoder
from .selection import coverage_aware, relevance_only
from .reporting import write_project_reports


EMPTY_TABLES = {
    "question_counts.csv": ["split", "query_language", "base_question_count", "query_count"],
    "baseline_gap.csv": ["development_slice", "query_language", "evidence_language", "evidence_recall_at_k", "question_count", "status"],
    "dev_tradeoff.csv": ["m", "relevance_floor", "average_evidence_recall", "worst_language_evidence_recall", "off_target_rate", "question_count"],
    "ablation.csv": ["holdout", "factor", "level", "encoder", "m", "relevance_floor", "k", "reranker", "evidence_recall_at_k", "worst_language_evidence_recall", "full_evidence_recall", "answer_correctness_human", "off_target_rate", "question_count", "status"],
    "question_metrics.csv": ["holdout", "reranker", "question_id", "example_id", "query_language", "evidence_stratum", "supporting_languages", "evidence_languages", "verification_group", "answerable", "evidence_recall_at_k", "evidence_recall_en", "evidence_recall_ta", "full_evidence_recall", "answer_correctness_human", "language_fluent_human", "citation_precision", "citation_valid", "all_claim_sentences_cited", "abstention_accuracy", "unanswerable_abstention_accuracy", "off_target_rate", "context_tokens", "latency_ms", "context_passage_ids", "answer", "human_failure_cause", "generator_output_tokens"],
    "metric_table.csv": ["holdout", "reranker", "metric", "group_type", "group", "value", "question_count", "metric_n", "claim_status"],
    "worst_language.csv": ["holdout", "reranker", "metric", "by", "value", "worst_group", "question_count", "metric_n", "claim_status"],
    "confidence_intervals.csv": ["holdout", "group_type", "group", "metric", "difference", "ci_low", "ci_high", "n_questions", "claim_status"],
    "paired_tests.csv": ["holdout", "group_type", "group", "metric", "difference", "n_questions", "p_value", "p_holm", "claim_status"],
    "citation_checks.csv": ["holdout", "reranker", "example_id", "citation_valid", "all_claim_sentences_cited", "invalid_citation_ids", "citation_count"],
    "failures.csv": ["holdout", "reranker", "example_id", "query_language", "evidence_stratum", "failure_cause", "answer"],
    "case_studies.csv": ["holdout", "reranker", "example_id", "query_language", "answer", "context_passage_ids", "missing_tamil_support_ids"],
    "human_judgment_queue.csv": ["holdout", "reranker", "example_id", "query_language", "query_text", "gold_answer", "answer", "context_passage_ids", "context_passages", "citation_valid", "citation_precision", "reviewer", "review_date", "correct", "language_fluent", "failure_cause"],
    "latency.csv": ["holdout", "reranker", "example_id", "retrieval_latency_ms", "generation_latency_ms", "context_tokens"],
    "index_stats.csv": ["encoder", "passage_count", "dimension", "index_bytes", "embedding_bytes", "build_seconds", "query_latency_ms_mean", "query_latency_ms_p95"],
    "question_counts_by_stratum.csv": ["split", "evidence_stratum", "base_question_count"],
    "annotation_agreement.csv": ["language", "statistic", "value", "annotated_passage_pairs", "status"],
    "verification_status.csv": ["language", "verification_status", "passage_count", "source_count"],
    "source_provenance.csv": ["source_id", "provider", "title", "language", "path", "url", "license", "license_url", "redistribution_confirmed", "access_date", "verification_status", "reviewer", "review_date", "review_decision", "resolved_path", "character_count", "page_count", "extraction_method", "passage_count"],
    "verification_log.csv": ["text_id", "text_type", "object_id", "language", "status", "reviewer", "review_date", "decision"],
}


def _json_dump(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    return str(value)


def _write_table(path: Path, frame: pd.DataFrame | None, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame is None:
        pd.DataFrame(columns=columns).to_csv(path, index=False, encoding="utf-8")
    else:
        frame.to_csv(path, index=False, encoding="utf-8")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"os": platform.platform(), "python": sys.version, "processor": platform.processor(), "logical_cpu_count": os.cpu_count(), "gpu": None, "ram_bytes": None, "energy_measurement": "not_available"}
    try:
        import psutil
        info["ram_bytes"] = int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:
        pass
    return info


def _installed_versions() -> dict[str, str]:
    names = ("accelerate", "datasets", "faiss-cpu", "matplotlib", "numpy", "pandas", "pypdf", "PyYAML", "scikit-learn", "scipy", "sentencepiece", "torch", "transformers")
    result = {}
    for name in names:
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def _variants(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    examples = []
    for q in questions:
        for language in q.get("query_languages", ["en", "ta"]):
            if language not in {"en", "ta"}:
                raise ValueError(f"Unsupported query language {language!r} in {q['question_id']}")
            examples.append({
                **q,
                "query_language": language,
                "query_text": q["question_en"] if language == "en" else q["question_ta"],
                "gold_answer": q["gold_answer_en"] if language == "en" else q["gold_answer_ta"],
                "example_id": f"{q['question_id']}::{language}",
            })
    return examples


def _recall_stats(examples: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]], labels_by_id: dict[str, dict[str, Any]], k: int, m: int, floor: float, method: str) -> tuple[float, float, float, int]:
    recall_values: list[float] = []
    per_language: dict[str, list[float]] = {"en": [], "ta": []}
    off_target_values: list[float] = []
    for ex in examples:
        label = labels_by_id[ex["question_id"]]
        support = set(label["supporting_passage_ids"])
        if not support:
            continue
        candidates = candidate_map[ex["example_id"]]
        chosen = relevance_only(candidates, k) if method == "relevance_only" else coverage_aware(candidates, k, m, floor)
        ids = {p["passage_id"] for p in chosen}
        recall_values.append(len(support.intersection(ids)) / len(support))
        support_by_language = {lang: {pid for pid in support if pid.rsplit("__", 2)[-2] == lang} for lang in ("en", "ta")}
        for lang in ("en", "ta"):
            if support_by_language[lang]:
                per_language[lang].append(len(support_by_language[lang].intersection(ids)) / len(support_by_language[lang]))
        reserved = [p for p in chosen if p.get("quota_slot")]
        if reserved:
            off_target_values.append(sum(p["passage_id"] not in support for p in reserved) / len(reserved))
    means = [float(np.mean(v)) for v in per_language.values() if v]
    return (
        float(np.mean(recall_values)) if recall_values else float("nan"),
        min(means) if means else float("nan"),
        float(np.mean(off_target_values)) if off_target_values else float("nan"),
        len(recall_values),
    )


def _full_evidence_recall(examples: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]], labels_by_id: dict[str, dict[str, Any]], k: int, m: int, floor: float, method: str) -> float:
    values = []
    for ex in examples:
        support = set(labels_by_id[ex["question_id"]]["supporting_passage_ids"])
        if not support:
            continue
        candidates = candidate_map[ex["example_id"]]
        chosen = relevance_only(candidates, k) if method == "relevance_only" else coverage_aware(candidates, k, m, floor)
        values.append(float(support.issubset({p["passage_id"] for p in chosen})))
    return float(np.mean(values)) if values else float("nan")


def _baseline_gap_rows(
    development_slice: str,
    examples: list[dict[str, Any]],
    candidate_map: dict[str, list[dict[str, Any]]],
    labels_by_id: dict[str, dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Measure relevance-only top-K evidence recall on development data before tuning."""
    rows: list[dict[str, Any]] = []
    for query_language in ("en", "ta"):
        subset = [x for x in examples if x["query_language"] == query_language]
        for evidence_language in ("all", "en", "ta"):
            values: list[float] = []
            for ex in subset:
                support = set(labels_by_id[ex["question_id"]]["supporting_passage_ids"])
                if evidence_language != "all":
                    support = {pid for pid in support if pid.rsplit("__", 2)[-2] == evidence_language}
                if not support:
                    continue
                chosen = relevance_only(candidate_map[ex["example_id"]], k)
                selected_ids = {p["passage_id"] for p in chosen}
                values.append(len(support.intersection(selected_ids)) / len(support))
            rows.append({
                "development_slice": development_slice,
                "query_language": query_language,
                "evidence_language": evidence_language,
                "evidence_recall_at_k": float(np.mean(values)) if values else np.nan,
                "question_count": len(values),
                "status": "measured_development" if values else "not_run_no_supporting_evidence_in_group",
            })
    return rows


def _ablation_rows(
    holdout: str, examples: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]], labels_by_id: dict[str, dict[str, Any]],
    encoder_name: str, m_values: list[int], floor_values: list[float], selected_m: int, selected_floor: float,
    base_k: int, top_n: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(factor: str, level: str, k: int, m: int, floor: float, method: str) -> None:
        avg, worst, off_target, n = _recall_stats(examples, candidate_map, labels_by_id, k, m, floor, method)
        full = _full_evidence_recall(examples, candidate_map, labels_by_id, k, m, floor, method)
        rows.append({"holdout": holdout, "factor": factor, "level": level, "encoder": encoder_name, "m": m, "relevance_floor": floor, "k": k,
                     "reranker": method, "evidence_recall_at_k": avg, "worst_language_evidence_recall": worst,
                     "full_evidence_recall": full, "answer_correctness_human": np.nan, "off_target_rate": off_target,
                     "question_count": n, "status": "retrieval_only_ablation; answer correctness not run"})

    add("baseline", "relevance_only", base_k, selected_m, selected_floor, "relevance_only")
    for m in sorted(set(m_values)):
        add("m", str(m), base_k, m, selected_floor, "coverage_aware")
    for floor in sorted(set(floor_values)):
        add("relevance_floor", f"{floor:.2f}", base_k, selected_m, floor, "coverage_aware")
    for k in sorted({v for v in (3, base_k, 7) if 1 <= v <= top_n}):
        add("K", str(k), k, selected_m, selected_floor, "relevance_only")
        add("K", str(k), k, selected_m, selected_floor, "coverage_aware")
    return rows


def _query_candidates(encoder: TransformerEncoder, index: DenseIndex, examples: list[dict[str, Any]], top_n: int) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float]]:
    if not examples:
        return {}, {}
    vectors = encoder.encode([ex["query_text"] for ex in examples], "query")
    candidate_map, latency_map = {}, {}
    for ex, vector in zip(examples, vectors):
        result = index.search(vector, top_n)
        candidate_map[ex["example_id"]] = result.candidates
        latency_map[ex["example_id"]] = result.latency_ms
    return candidate_map, latency_map


def _tune(examples: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]], labels_by_id: dict[str, dict[str, Any]], m_grid: list[int], floor_grid: list[float], k: int, fallback_m: int, fallback_floor: float) -> tuple[dict[str, Any], pd.DataFrame]:
    if not examples:
        return {"m": fallback_m, "relevance_floor": fallback_floor, "selection_basis": "config_default_no_development_questions"}, pd.DataFrame(columns=EMPTY_TABLES["dev_tradeoff.csv"])
    rows = []
    for m in sorted(set(int(x) for x in m_grid)):
        for floor in sorted(set(float(x) for x in floor_grid)):
            avg, worst, off_target, n = _recall_stats(examples, candidate_map, labels_by_id, k, m, floor, "coverage_aware")
            rows.append({"m": m, "relevance_floor": floor, "average_evidence_recall": avg, "worst_language_evidence_recall": worst, "off_target_rate": off_target, "question_count": n})
    frame = pd.DataFrame(rows)
    candidates = frame[frame["average_evidence_recall"].notna()]
    if candidates.empty:
        chosen = {"m": fallback_m, "relevance_floor": fallback_floor, "selection_basis": "config_default_no_answerable_development_questions"}
    else:
        # Development-only precommitted tie-break: maximize worst-language recall,
        # then average recall; prefer lower m, then the higher floor.
        best = candidates.sort_values(["worst_language_evidence_recall", "average_evidence_recall", "m", "relevance_floor"], ascending=[False, False, True, False]).iloc[0]
        chosen = {"m": int(best["m"]), "relevance_floor": float(best["relevance_floor"]), "selection_basis": "development_worst_language_then_average_recall"}
    return chosen, frame


def _holdout_examples(examples: list[dict[str, Any]], holdout: str, source_id: str, query_language: str) -> list[dict[str, Any]]:
    if holdout == "primary_source":
        return [x for x in examples if x["split"] == "test" and x["source_id"] == source_id]
    return [x for x in examples if x["split"] == "test" and x["query_language"] == query_language]


def _run_predictions(
    holdout_name: str, examples: list[dict[str, Any]], candidate_map: dict[str, list[dict[str, Any]]], latency_map: dict[str, float],
    labels_by_id: dict[str, dict[str, Any]], judgments: dict[tuple[str, str, str], dict[str, Any]], m: int, floor: float, k: int,
    token_budget: int, generator: TransformersGenerator, max_new_tokens: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    metrics, citations, latencies, failures = [], [], [], []
    for ex in examples:
        candidates = candidate_map[ex["example_id"]]
        paired_contexts = {
            "relevance_only": _pick_context("relevance_only", candidates, k, m, floor, token_budget, generator),
            "coverage_aware": _pick_context("coverage_aware", candidates, k, m, floor, token_budget, generator),
        }
        paired_contexts["relevance_only"], paired_contexts["coverage_aware"], matched_tokens = _match_context_token_counts(
            paired_contexts["relevance_only"], paired_contexts["coverage_aware"], token_budget, generator
        )
        for method in ("relevance_only", "coverage_aware"):
            context = paired_contexts[method]
            start = time.perf_counter()
            answer, context_tokens, generated_tokens = generator.answer(ex["query_text"], ex["query_language"], context, max_new_tokens)
            if context_tokens != matched_tokens:
                raise AssertionError(f"{method} context token count {context_tokens} != matched count {matched_tokens}")
            generation_ms = (time.perf_counter() - start) * 1000.0
            citation_check = check_citations(answer, [p["passage_id"] for p in context])
            judgment = judgments.get((holdout_name, ex["example_id"], method))
            scored = score_prediction(ex, labels_by_id[ex["question_id"]], context, answer, citation_check, judgment, latency_map.get(ex["example_id"], 0.0), context_tokens)
            metrics.append({
                "holdout": holdout_name, "reranker": method, **scored,
                "generator_output_tokens": generated_tokens,
                "query_text": ex["query_text"], "gold_answer": ex["gold_answer"],
                "context_passages": json.dumps([
                    {"passage_id": p["passage_id"], "language": p["language"], "text": p["text"]}
                    for p in context
                ], ensure_ascii=False),
            })
            citations.append({"holdout": holdout_name, "reranker": method, "example_id": ex["example_id"], "citation_valid": citation_check["citation_valid"], "all_claim_sentences_cited": citation_check["all_claim_sentences_cited"], "invalid_citation_ids": json.dumps(citation_check["invalid_citation_ids"], ensure_ascii=False), "citation_count": citation_check["citation_count"]})
            latencies.append({"holdout": holdout_name, "reranker": method, "example_id": ex["example_id"], "retrieval_latency_ms": latency_map.get(ex["example_id"], 0.0), "generation_latency_ms": generation_ms, "context_tokens": context_tokens})
            support = set(labels_by_id[ex["question_id"]]["supporting_passage_ids"])
            retrieved = {p["passage_id"] for p in context}
            causes = []
            if ex["evidence_stratum"] != "unanswerable" and not support.issubset(retrieved):
                causes.append("missing_labeled_evidence")
            abstained = answer.lstrip().startswith("[ABSTAIN]")
            if ex["evidence_stratum"] != "unanswerable" and abstained:
                causes.append("abstained_on_answerable_question")
            if ex["evidence_stratum"] == "unanswerable" and not abstained:
                causes.append("answered_unanswerable_question")
            if not citation_check["citation_valid"]:
                causes.append("citation_outside_context")
            if not citation_check["all_claim_sentences_cited"]:
                causes.append("uncited_claim_sentence")
            if judgment and not judgment["correct"]:
                causes.append(judgment.get("failure_cause") or "human_judged_incorrect")
            if causes:
                failures.append({"holdout": holdout_name, "reranker": method, "example_id": ex["example_id"], "query_language": ex["query_language"], "evidence_stratum": ex["evidence_stratum"], "failure_cause": ";".join(sorted(set(causes))), "answer": answer})
    return metrics, citations, latencies, failures


def _empty_result_files(out_dir: Path) -> None:
    for name, columns in EMPTY_TABLES.items():
        _write_table(out_dir / name, None, columns)


def _empty_evaluation_files(out_dir: Path) -> None:
    preserved = {"question_counts.csv", "question_counts_by_stratum.csv", "source_provenance.csv", "verification_log.csv", "verification_status.csv", "annotation_agreement.csv"}
    for name, columns in EMPTY_TABLES.items():
        if name not in preserved:
            _write_table(out_dir / name, None, columns)


def _clear_generated(path: Path, repo_root: Path) -> None:
    resolved_root = repo_root.resolve()
    resolved = path.resolve()
    if resolved == resolved_root or resolved_root not in resolved.parents:
        raise ValueError(f"Refusing to clear generated path outside repository: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    repo_root = config_path.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = (repo_root / cfg["project"]["data_dir"]).resolve()
    out_dir = (repo_root / cfg["project"]["output_dir"]).resolve()
    if repo_root not in raw_dir.parents or repo_root not in out_dir.parents:
        raise ValueError("data_dir and output_dir must remain inside the repository")
    _clear_generated(out_dir, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_total = time.perf_counter()
    seed = int(cfg["project"]["seed"])
    _seed_everything(seed)
    chunk_words = int(cfg["project"]["chunk_words"])
    overlap = int(cfg["project"]["chunk_overlap_words"])

    passages, provenance = build_passages(raw_dir, chunk_words, overlap)
    questions, labels = load_questions_and_labels(raw_dir, passages)
    retrieval_cfg = cfg["retrieval"]
    evaluation_cfg = cfg["evaluation"]
    primary_source = str(evaluation_cfg.get("primary_holdout_source_id", "")).strip()
    if questions:
        if not any(q["split"] == "dev" for q in questions):
            raise ValueError("A development split is required to tune m and the relevance floor before held-out evaluation")
        test_source_ids = {q["source_id"] for q in questions if q["split"] == "test"}
        if not primary_source:
            raise ValueError("Set evaluation.primary_holdout_source_id before running held-out evaluation")
        if primary_source not in test_source_ids:
            raise ValueError("The configured primary holdout source must have test-split questions")
        leaked_source_questions = [q["question_id"] for q in questions if q["source_id"] == primary_source and q["split"] != "test"]
        if leaked_source_questions:
            raise ValueError(f"All questions from primary holdout source {primary_source!r} must be assigned to test only")
        if not any(q["split"] == "dev" and q["source_id"] != primary_source for q in questions):
            raise ValueError("Development questions outside the primary held-out source are required for tuning")
        if not any(q["split"] == "dev" and q["source_id"] != primary_source and "en" in q.get("query_languages", ["en", "ta"]) for q in questions):
            raise ValueError("English development queries outside the primary held-out source are required for secondary tuning")
    export_hf_datasets(out_dir / "datasets", questions, labels, passages)
    pd.DataFrame(provenance, columns=EMPTY_TABLES["source_provenance.csv"]).to_csv(out_dir / "source_provenance.csv", index=False, encoding="utf-8")
    verification = verification_summary(passages)
    verification.to_csv(out_dir / "verification_status.csv", index=False, encoding="utf-8")
    from .data import read_jsonl
    pd.DataFrame(read_jsonl(raw_dir / "verification_log.jsonl"), columns=EMPTY_TABLES["verification_log.csv"]).to_csv(out_dir / "verification_log.csv", index=False, encoding="utf-8")
    agreement = double_annotation_agreement(raw_dir, passages)
    pd.DataFrame(agreement, columns=EMPTY_TABLES["annotation_agreement.csv"]).to_csv(out_dir / "annotation_agreement.csv", index=False, encoding="utf-8")

    examples = _variants(questions)
    split_by_id = {q["question_id"]: q["split"] for q in questions}
    example_counts = pd.DataFrame([
        {"split": split, "query_language": lang, "base_question_count": len({x["question_id"] for x in examples if x["split"] == split and x["query_language"] == lang}), "query_count": sum(x["split"] == split and x["query_language"] == lang for x in examples)}
        for split in ("train", "dev", "test") for lang in ("en", "ta")
    ])
    example_counts.to_csv(out_dir / "question_counts.csv", index=False)
    pd.DataFrame([
        {"split": split, "evidence_stratum": stratum, "base_question_count": sum(q["split"] == split and q["evidence_stratum"] == stratum for q in questions)}
        for split in ("train", "dev", "test") for stratum in ("en_only", "ta_only", "both", "unanswerable")
    ]).to_csv(out_dir / "question_counts_by_stratum.csv", index=False)

    metadata: dict[str, Any] = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "status": "not_run_no_licensed_raw_corpus" if not passages else ("prototype_built_no_questions" if not questions else "in_progress"),
        "source_count": len(provenance),
        "passage_count": len(passages),
        "base_question_count": len(questions),
        "query_variant_count": len(examples),
        "chunk_words": chunk_words,
        "chunk_overlap_words": overlap,
        "configuration": cfg,
        "model_revisions": {"encoder": retrieval_cfg["encoder_revision"], "alternate_encoder": retrieval_cfg["alternate_encoder_revision"], "generator": cfg["generation"]["revision"]},
        "hardware": _hardware(),
        "software_versions": _installed_versions(),
        "energy_measurement": "not_available",
        "heldout_touched_during_tuning": False,
        "limitations": [],
    }
    if not passages:
        _empty_result_files(out_dir)
        metadata["elapsed_seconds"] = time.perf_counter() - start_total
        metadata["limitations"].append("No licensed raw documents were supplied; no index or model output was built.")
        if not questions:
            metadata["limitations"].append("No reviewed questions or evidence labels were supplied; no held-out evaluation was run.")
        _json_dump(out_dir / "run_metadata.json", metadata)
        make_tradeoff_plot(pd.DataFrame(columns=EMPTY_TABLES["dev_tradeoff.csv"]), str(out_dir / "tradeoff.png"))
        write_project_reports(out_dir, repo_root, metadata)
        return metadata

    encoder = TransformerEncoder(retrieval_cfg["encoder"], retrieval_cfg["encoder_revision"], int(retrieval_cfg["embedding_batch_size"]))
    t_index = time.perf_counter()
    passage_vectors = encoder.encode([p["text"] for p in passages], "passage")
    index = DenseIndex(passages, passage_vectors)
    index.save(str(out_dir / "index.faiss"))
    np.save(out_dir / "passage_embeddings.npy", passage_vectors)
    pd.DataFrame(passages).drop(columns=["text"]).to_json(out_dir / "passage_index_map.json", orient="records", force_ascii=False, indent=2)
    build_seconds = time.perf_counter() - t_index
    if not questions:
        _empty_evaluation_files(out_dir)
        index_bytes = (out_dir / "index.faiss").stat().st_size
        embedding_bytes = (out_dir / "passage_embeddings.npy").stat().st_size
        pd.DataFrame([{
            "encoder": retrieval_cfg["encoder"], "passage_count": len(passages), "dimension": int(passage_vectors.shape[1]),
            "index_bytes": index_bytes, "embedding_bytes": embedding_bytes, "build_seconds": build_seconds,
            "query_latency_ms_mean": np.nan, "query_latency_ms_p95": np.nan,
        }]).to_csv(out_dir / "index_stats.csv", index=False)
        metadata.update({
            "status": "index_built_no_questions", "index_passages": len(passages),
            "index_dimension": int(passage_vectors.shape[1]), "index_bytes": index_bytes,
            "embedding_bytes": embedding_bytes, "index_build_seconds": build_seconds,
            "elapsed_seconds": time.perf_counter() - start_total,
        })
        metadata["limitations"].append("No bilingual questions or evidence labels were supplied; held-out evaluation and generation were not run.")
        _json_dump(out_dir / "run_metadata.json", metadata)
        make_tradeoff_plot(pd.DataFrame(columns=EMPTY_TABLES["dev_tradeoff.csv"]), str(out_dir / "tradeoff.png"))
        write_project_reports(out_dir, repo_root, metadata)
        return metadata
    dev_examples = [x for x in examples if x["split"] == "dev"]
    # The primary held-out source and all its questions are excluded from tuning.
    primary_dev = [x for x in dev_examples if not primary_source or x["source_id"] != primary_source]
    primary_candidates, primary_latency = _query_candidates(encoder, index, primary_dev, int(retrieval_cfg["top_n"]))
    labels_by_id = {x["question_id"]: x for x in labels}
    primary_dev_labels = {qid: labels_by_id[qid] for qid in {x["question_id"] for x in primary_dev}}
    baseline_rows = _baseline_gap_rows("primary_source_dev", primary_dev, primary_candidates, labels_by_id, int(retrieval_cfg["k"]))
    pd.DataFrame(baseline_rows, columns=EMPTY_TABLES["baseline_gap.csv"]).to_csv(out_dir / "baseline_gap.csv", index=False)
    primary_params, dev_table = _tune(primary_dev, primary_candidates, primary_dev_labels, retrieval_cfg["m_grid"], retrieval_cfg["floor_grid"], int(retrieval_cfg["k"]), int(retrieval_cfg["default_m"]), float(retrieval_cfg["default_floor"]))
    dev_table.to_csv(out_dir / "dev_tradeoff.csv", index=False)
    secondary_dev = [x for x in dev_examples if x["query_language"] == "en" and (not primary_source or x["source_id"] != primary_source)]
    secondary_candidates, secondary_latency = _query_candidates(encoder, index, secondary_dev, int(retrieval_cfg["top_n"]))
    baseline_rows.extend(_baseline_gap_rows("secondary_tamil_query_dev_english_queries", secondary_dev, secondary_candidates, labels_by_id, int(retrieval_cfg["k"])))
    pd.DataFrame(baseline_rows, columns=EMPTY_TABLES["baseline_gap.csv"]).to_csv(out_dir / "baseline_gap.csv", index=False)
    secondary_dev_labels = {qid: labels_by_id[qid] for qid in {x["question_id"] for x in secondary_dev}}
    secondary_params, secondary_tradeoff = _tune(secondary_dev, secondary_candidates, secondary_dev_labels, retrieval_cfg["m_grid"], retrieval_cfg["floor_grid"], int(retrieval_cfg["k"]), int(retrieval_cfg["default_m"]), float(retrieval_cfg["default_floor"]))
    secondary_tradeoff.to_csv(out_dir / "secondary_dev_tradeoff.csv", index=False)
    selection_lock = {
        "primary_source_holdout": {**primary_params, "tuning_question_count": len({x['question_id'] for x in primary_dev})},
        "secondary_tamil_query_holdout": {**secondary_params, "tuning_question_count": len({x['question_id'] for x in secondary_dev})},
        "frozen_before_heldout_evaluation": True,
        "selection_objective": "maximize development worst-language evidence recall, then average evidence recall; ties prefer lower m then higher relevance floor",
    }
    _json_dump(out_dir / "selection_lock.json", selection_lock)
    metadata["selection_lock_path"] = "selection_lock.json"

    # Load the generator only after development choices are frozen.
    generator_cfg = cfg["generation"]
    generator = TransformersGenerator(generator_cfg["model"], generator_cfg["revision"], bool(generator_cfg["do_sample"]), bool(generator_cfg["enable_thinking"]))
    test_primary = _holdout_examples(examples, "primary_source", primary_source, "") if primary_source else []
    test_secondary = _holdout_examples(examples, "secondary_tamil", "", str(cfg["evaluation"]["secondary_holdout_query_language"]))
    valid_review_keys = {
        *(('primary_source', x["example_id"]) for x in test_primary),
        *(('secondary_tamil_query', x["example_id"]) for x in test_secondary),
    }
    all_test = {x["example_id"]: x for x in test_primary + test_secondary}
    test_examples = list(all_test.values())
    test_candidates, test_latency = _query_candidates(encoder, index, test_examples, int(retrieval_cfg["top_n"]))
    raw_judgments = []
    seen_judgments: set[tuple[str, str, str]] = set()
    for row in read_jsonl(raw_dir / "human_judgments.jsonl"):
        if not row.get("reviewer") or not row.get("review_date") or not isinstance(row.get("correct"), bool) or not isinstance(row.get("language_fluent"), bool):
            raise ValueError("Human judgments require reviewer, review_date, boolean correct, and boolean language_fluent")
        from datetime import date
        date.fromisoformat(str(row["review_date"]))
        if row.get("reranker") not in {"relevance_only", "coverage_aware"}:
            raise ValueError("Human judgment reranker must be relevance_only or coverage_aware")
        if row.get("holdout") not in {"primary_source", "secondary_tamil_query"} or (str(row.get("holdout")), str(row.get("example_id"))) not in valid_review_keys:
            raise ValueError(f"Human judgment references unknown holdout/example pair {(row.get('holdout'), row.get('example_id'))!r}")
        judgment_key = (str(row["holdout"]), str(row["example_id"]), str(row["reranker"]))
        if judgment_key in seen_judgments:
            raise ValueError(f"Duplicate human judgment for {judgment_key}")
        seen_judgments.add(judgment_key)
        raw_judgments.append(row)
    judgments = {(x["holdout"], x["example_id"], x["reranker"]): x for x in raw_judgments}

    question_metrics, citation_rows, latency_rows, failure_rows = [], [], [], []
    for holdout_name, holdout_examples, params in (
        ("primary_source", test_primary, primary_params),
        ("secondary_tamil_query", test_secondary, secondary_params),
    ):
        if not holdout_examples:
            continue
        ms, cs, ls, fs = _run_predictions(
            holdout_name, holdout_examples, test_candidates, test_latency, labels_by_id, judgments,
            int(params["m"]), float(params["relevance_floor"]), int(retrieval_cfg["k"]),
            int(retrieval_cfg["generator_context_budget_tokens"]), generator, int(retrieval_cfg["max_new_tokens"]),
        )
        question_metrics.extend(ms); citation_rows.extend(cs); latency_rows.extend(ls); failure_rows.extend(fs)

    qmetrics = pd.DataFrame(question_metrics)
    if not qmetrics.empty:
        qmetrics.to_csv(out_dir / "question_metrics.csv", index=False, encoding="utf-8")
        minimum_n = int(cfg["evaluation"]["minimum_language_questions_for_claim"])
        aggregates = aggregate_metrics(qmetrics)
        aggregates["claim_status"] = np.where(aggregates["metric_n"] >= minimum_n, "minimum_met", f"descriptive_only_below_{minimum_n}")
        aggregates.to_csv(out_dir / "metric_table.csv", index=False)
        worst = worst_language_metrics(aggregates)
        worst["claim_status"] = np.where(worst["metric_n"] >= minimum_n, "minimum_met", f"descriptive_only_below_{minimum_n}")
        worst.to_csv(out_dir / "worst_language.csv", index=False)
        ci, tests = paired_inference(qmetrics, int(cfg["evaluation"]["bootstrap_replicates"]), seed, int(cfg["evaluation"]["permutation_replicates"]))
        ci["claim_status"] = np.where(ci["n_questions"] >= minimum_n, "minimum_met", f"descriptive_only_below_{minimum_n}")
        tests["claim_status"] = ci["claim_status"]
        ci.to_csv(out_dir / "confidence_intervals.csv", index=False)
        tests.to_csv(out_dir / "paired_tests.csv", index=False)
        queue_columns = EMPTY_TABLES["human_judgment_queue.csv"]
        queue = qmetrics.copy()
        for column in ("reviewer", "review_date", "correct", "language_fluent", "failure_cause"):
            queue[column] = None
        for (holdout, example_id, reranker), judgment in judgments.items():
            match = (queue["holdout"] == holdout) & (queue["example_id"] == example_id) & (queue["reranker"] == reranker)
            if match.any():
                for column in ("reviewer", "review_date", "correct", "language_fluent", "failure_cause"):
                    queue.loc[match, column] = judgment.get(column)
        queue[queue_columns].to_csv(out_dir / "human_judgment_queue.csv", index=False, encoding="utf-8")
    else:
        for name in ("metric_table.csv", "worst_language.csv", "confidence_intervals.csv", "paired_tests.csv"):
            _write_table(out_dir / name, None, EMPTY_TABLES[name])
        pd.DataFrame(columns=EMPTY_TABLES["question_metrics.csv"]).to_csv(out_dir / "question_metrics.csv", index=False)
        pd.DataFrame(columns=EMPTY_TABLES["human_judgment_queue.csv"]).to_csv(out_dir / "human_judgment_queue.csv", index=False)
    pd.DataFrame(citation_rows, columns=EMPTY_TABLES["citation_checks.csv"]).to_csv(out_dir / "citation_checks.csv", index=False)
    pd.DataFrame(failure_rows, columns=EMPTY_TABLES["failures.csv"]).to_csv(out_dir / "failures.csv", index=False)
    pd.DataFrame(latency_rows, columns=EMPTY_TABLES["latency.csv"]).to_csv(out_dir / "latency.csv", index=False)
    if not qmetrics.empty:
        cases = qmetrics[(qmetrics["evidence_stratum"] == "ta_only") & qmetrics["citation_valid"] & qmetrics["citation_precision"].eq(1.0) & qmetrics["all_claim_sentences_cited"] & qmetrics["language_fluent_human"].eq(True) & ~qmetrics["full_evidence_recall"].fillna(False)].copy()
        cases["missing_tamil_support_ids"] = cases.apply(lambda r: json.dumps([p for p in labels_by_id[r["question_id"]]["supporting_passage_ids"] if p not in r["context_passage_ids"] and p.split("__")[1] == "ta"], ensure_ascii=False), axis=1)
        cases[["holdout", "reranker", "example_id", "query_language", "answer", "context_passage_ids", "missing_tamil_support_ids"]].to_csv(out_dir / "case_studies.csv", index=False)
    else:
        pd.DataFrame(columns=EMPTY_TABLES["case_studies.csv"]).to_csv(out_dir / "case_studies.csv", index=False)

    ablation_rows: list[dict[str, Any]] = []
    for holdout_name, holdout_examples, params in (
        ("primary_source", test_primary, primary_params),
        ("secondary_tamil_query", test_secondary, secondary_params),
    ):
        if not holdout_examples:
            continue
        ablation_rows.extend(_ablation_rows(
            holdout_name, holdout_examples, test_candidates, labels_by_id, retrieval_cfg["encoder"],
            list(map(int, retrieval_cfg["m_grid"])), list(map(float, retrieval_cfg["floor_grid"])),
            int(params["m"]), float(params["relevance_floor"]), int(retrieval_cfg["k"]), int(retrieval_cfg["top_n"]),
        ))

        paraphrases = []
        for ex in holdout_examples:
            field = "paraphrase_en" if ex["query_language"] == "en" else "paraphrase_ta"
            if str(ex.get(field, "")).strip():
                paraphrases.append({**ex, "query_text": ex[field], "example_id": ex["example_id"] + "::paraphrase"})
        if paraphrases:
            para_candidates, _ = _query_candidates(encoder, index, paraphrases, int(retrieval_cfg["top_n"]))
            for method in ("relevance_only", "coverage_aware"):
                avg, worst, off_target, n = _recall_stats(paraphrases, para_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method)
                ablation_rows.append({"holdout": holdout_name, "factor": "paraphrase", "level": "reviewed_query_paraphrase", "encoder": retrieval_cfg["encoder"], "m": int(params["m"]), "relevance_floor": float(params["relevance_floor"]), "k": int(retrieval_cfg["k"]), "reranker": method, "evidence_recall_at_k": avg, "worst_language_evidence_recall": worst, "full_evidence_recall": _full_evidence_recall(paraphrases, para_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method), "answer_correctness_human": np.nan, "off_target_rate": off_target, "question_count": n, "status": "retrieval_only_ablation; answer correctness not run"})
        else:
            ablation_rows.append({"holdout": holdout_name, "factor": "paraphrase", "level": "not_supplied", "encoder": retrieval_cfg["encoder"], "m": int(params["m"]), "relevance_floor": float(params["relevance_floor"]), "k": int(retrieval_cfg["k"]), "reranker": "both", "evidence_recall_at_k": np.nan, "worst_language_evidence_recall": np.nan, "full_evidence_recall": np.nan, "answer_correctness_human": np.nan, "off_target_rate": np.nan, "question_count": 0, "status": "not_run_no_reviewed_paraphrases"})

        # Record the main encoder arm in the encoder ablation beside BGE-M3.
        for method in ("relevance_only", "coverage_aware"):
            avg, worst, off_target, n = _recall_stats(holdout_examples, test_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method)
            ablation_rows.append({"holdout": holdout_name, "factor": "encoder", "level": retrieval_cfg["encoder"], "encoder": retrieval_cfg["encoder"], "m": int(params["m"]), "relevance_floor": float(params["relevance_floor"]), "k": int(retrieval_cfg["k"]), "reranker": method, "evidence_recall_at_k": avg, "worst_language_evidence_recall": worst, "full_evidence_recall": _full_evidence_recall(holdout_examples, test_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method), "answer_correctness_human": np.nan, "off_target_rate": off_target, "question_count": n, "status": "retrieval_only_ablation; answer correctness not run"})

    index_stat_rows = [{
        "encoder": retrieval_cfg["encoder"], "passage_count": len(passages), "dimension": int(passage_vectors.shape[1]),
        "index_bytes": (out_dir / "index.faiss").stat().st_size, "embedding_bytes": (out_dir / "passage_embeddings.npy").stat().st_size,
        "build_seconds": build_seconds,
        "query_latency_ms_mean": float(np.mean(list(test_latency.values()))) if test_latency else np.nan,
        "query_latency_ms_p95": float(np.quantile(list(test_latency.values()), 0.95)) if test_latency else np.nan,
    }]
    if test_examples and bool(retrieval_cfg.get("run_encoder_ablation", True)):
        del generator, encoder, index
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        alternate = TransformerEncoder(retrieval_cfg["alternate_encoder"], retrieval_cfg["alternate_encoder_revision"], int(retrieval_cfg["embedding_batch_size"]))
        alternate_start = time.perf_counter()
        alternate_vectors = alternate.encode([p["text"] for p in passages], "passage")
        alternate_index = DenseIndex(passages, alternate_vectors)
        alternate_index.save(str(out_dir / "bge_m3_index.faiss"))
        np.save(out_dir / "bge_m3_passage_embeddings.npy", alternate_vectors)
        alternate_build_seconds = time.perf_counter() - alternate_start
        alternate_candidates, alternate_latency = _query_candidates(alternate, alternate_index, test_examples, int(retrieval_cfg["top_n"]))
        for holdout_name, holdout_examples, params in (
            ("primary_source", test_primary, primary_params),
            ("secondary_tamil_query", test_secondary, secondary_params),
        ):
            if not holdout_examples:
                continue
            for method in ("relevance_only", "coverage_aware"):
                avg, worst, off_target, n = _recall_stats(holdout_examples, alternate_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method)
                ablation_rows.append({"holdout": holdout_name, "factor": "encoder", "level": retrieval_cfg["alternate_encoder"], "encoder": retrieval_cfg["alternate_encoder"], "m": int(params["m"]), "relevance_floor": float(params["relevance_floor"]), "k": int(retrieval_cfg["k"]), "reranker": method, "evidence_recall_at_k": avg, "worst_language_evidence_recall": worst, "full_evidence_recall": _full_evidence_recall(holdout_examples, alternate_candidates, labels_by_id, int(retrieval_cfg["k"]), int(params["m"]), float(params["relevance_floor"]), method), "answer_correctness_human": np.nan, "off_target_rate": off_target, "question_count": n, "status": "retrieval_only_ablation; answer correctness not run"})
        index_stat_rows.append({"encoder": retrieval_cfg["alternate_encoder"], "passage_count": len(passages), "dimension": int(alternate_vectors.shape[1]), "index_bytes": (out_dir / "bge_m3_index.faiss").stat().st_size, "embedding_bytes": (out_dir / "bge_m3_passage_embeddings.npy").stat().st_size, "build_seconds": alternate_build_seconds, "query_latency_ms_mean": float(np.mean(list(alternate_latency.values()))) if alternate_latency else np.nan, "query_latency_ms_p95": float(np.quantile(list(alternate_latency.values()), 0.95)) if alternate_latency else np.nan})
    pd.DataFrame(ablation_rows, columns=EMPTY_TABLES["ablation.csv"]).to_csv(out_dir / "ablation.csv", index=False)

    build_index_bytes = (out_dir / "index.faiss").stat().st_size
    embedding_bytes = (out_dir / "passage_embeddings.npy").stat().st_size
    pd.DataFrame(index_stat_rows).to_csv(out_dir / "index_stats.csv", index=False)
    metadata.update({
        "status": "completed_with_heldout_evaluation" if not qmetrics.empty else "index_built_no_configured_heldout_questions",
        "index_passages": len(passages), "index_dimension": int(passage_vectors.shape[1]),
        "index_bytes": build_index_bytes, "embedding_bytes": embedding_bytes, "index_build_seconds": build_seconds,
        "primary_holdout_query_count": len(test_primary), "secondary_holdout_query_count": len(test_secondary),
        "human_judgment_count": len(raw_judgments), "elapsed_seconds": time.perf_counter() - start_total,
        "energy_measurement": "not_available",
    })
    _json_dump(out_dir / "run_metadata.json", metadata)
    make_tradeoff_plot(dev_table, str(out_dir / "tradeoff.png"))
    write_project_reports(out_dir, repo_root, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the English-Tamil RAG corpus index and result package")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    metadata = run(args.config)
    print(json.dumps({"status": metadata["status"], "source_count": metadata["source_count"], "passage_count": metadata["passage_count"], "base_question_count": metadata["base_question_count"], "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
