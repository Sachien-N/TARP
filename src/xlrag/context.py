"""Passage packing under an identical generator-token context budget."""

from __future__ import annotations

from typing import Any

from .generation import render_context
from .selection import coverage_aware, relevance_only


def pick_context(method: str, candidates: list[dict[str, Any]], k: int, m: int, floor: float, token_budget: int, generator: Any) -> list[dict[str, Any]]:
    selected = relevance_only(candidates, k) if method == "relevance_only" else coverage_aware(candidates, k, m, floor)
    packed = []
    used = 0
    for passage in selected:
        count = generator.token_count(f"[{passage['passage_id']}] {passage['text']}")
        if used + count <= token_budget:
            packed.append({**passage, "context_tokens": count})
            used += count
    return packed


def match_context_token_counts(baseline: list[dict[str, Any]], coverage: list[dict[str, Any]], token_budget: int, generator: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Trim/drop only relevance-ordered tail text/passages to equalize context token counts."""
    target_max = min(token_budget, generator.token_count(render_context(baseline)), generator.token_count(render_context(coverage)))

    def feasible(context: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        available: dict[int, list[dict[str, Any]]] = {0: []}
        # Try shorter relevance-ordered prefixes and whole-word truncations of
        # their final passage, preserving IDs and Tamil graphemes.
        for length in range(1, len(context) + 1):
            prefix = context[:length]
            prior, last = prefix[:-1], prefix[-1]
            words = str(last["text"]).split()
            for end in range(len(words) + 1):
                trial = [*prior, {**last, "text": " ".join(words[:end])}]
                count = generator.token_count(render_context(trial))
                if count <= target_max:
                    available[count] = trial
            full_count = generator.token_count(render_context(prefix))
            if full_count <= target_max:
                available[full_count] = prefix
        return available

    base_options, cov_options = feasible(baseline), feasible(coverage)
    common = set(base_options).intersection(cov_options)
    if not common:
        raise RuntimeError("Could not construct equal-token contexts without splitting passage IDs")
    matched = max(common)
    base_context, cov_context = base_options[matched], cov_options[matched]
    if generator.token_count(render_context(base_context)) != generator.token_count(render_context(cov_context)):
        raise AssertionError("Matched context token count invariant failed")
    return base_context, cov_context, matched
