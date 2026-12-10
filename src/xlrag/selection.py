"""Matched-budget relevance and language-coverage selectors."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable


def relevance_only(candidates: Iterable[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Return the top K by descending similarity with deterministic ID tie-breaks."""
    ranked = sorted(candidates, key=lambda x: (-float(x["score"]), str(x["passage_id"])))
    chosen = []
    for item in ranked:
        if item["passage_id"] in {x["passage_id"] for x in chosen}:
            continue
        chosen.append({**item, "selection_reason": "relevance", "quota_slot": False})
        if len(chosen) == k:
            break
    return chosen


def coverage_aware(
    candidates: Iterable[dict[str, Any]], k: int, m: int, relevance_floor: float
) -> list[dict[str, Any]]:
    """Reserve up to m above-floor candidates per represented language, then fill by relevance.

    No below-floor candidate can occupy a reserved slot. If the nominal reservations
    exceed K, m is lowered to floor(K / number_of_eligible_languages).
    """
    if k < 1 or m < 0:
        raise ValueError("k must be positive and m must be non-negative")
    ranked = sorted(candidates, key=lambda x: (-float(x["score"]), str(x["passage_id"])))
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in ranked:
        if float(item["score"]) >= relevance_floor:
            by_language[str(item["language"])].append(item)

    eligible = sorted(by_language)
    effective_m = min(m, k // len(eligible)) if eligible else 0
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # Reserve each eligible language's strongest items. Sorting languages and then
    # restoring global relevance order makes the result reproducible and auditable.
    for language in eligible:
        for item in by_language[language][:effective_m]:
            if item["passage_id"] not in selected_ids:
                selected.append({**item, "selection_reason": "language_reservation", "quota_slot": True})
                selected_ids.add(item["passage_id"])

    for item in ranked:
        if item["passage_id"] in selected_ids:
            continue
        selected.append({**item, "selection_reason": "relevance_fill", "quota_slot": False})
        selected_ids.add(item["passage_id"])
        if len(selected) == k:
            break

    # A high-scoring selection order is shared by both systems at generation time.
    selected.sort(key=lambda x: (-float(x["score"]), str(x["passage_id"])))
    return selected[:k]


def validate_context_budget(
    selected: list[dict[str, Any]], token_budget: int, token_count: Any
) -> list[dict[str, Any]]:
    """Pack passages in their shared relevance order under a fixed generator token budget."""
    kept: list[dict[str, Any]] = []
    used = 0
    for passage in selected:
        rendered = f"[{passage['passage_id']}] {passage['text']}"
        needed = int(token_count(rendered))
        if needed <= 0:
            continue
        if used + needed <= token_budget:
            kept.append({**passage, "context_tokens": needed})
            used += needed
    return kept
