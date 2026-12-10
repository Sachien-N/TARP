from xlrag.selection import coverage_aware, relevance_only


def candidates():
    return [
        {"passage_id": "S1__en__p00000", "language": "en", "score": 0.91, "text": "high English"},
        {"passage_id": "S2__en__p00000", "language": "en", "score": 0.88, "text": "second English"},
        {"passage_id": "S3__ta__p00000", "language": "ta", "score": 0.82, "text": "Tamil support"},
        {"passage_id": "S4__ta__p00000", "language": "ta", "score": 0.42, "text": "below floor Tamil"},
        {"passage_id": "S5__en__p00000", "language": "en", "score": 0.30, "text": "below floor English"},
    ]


def test_relevance_baseline_is_top_k_and_score_ordered():
    selected = relevance_only(candidates(), k=3)
    assert [p["passage_id"] for p in selected] == ["S1__en__p00000", "S2__en__p00000", "S3__ta__p00000"]
    assert all(not p["quota_slot"] for p in selected)


def test_coverage_reserves_only_above_floor_passages_and_fills_relevance():
    selected = coverage_aware(candidates(), k=3, m=1, relevance_floor=0.6)
    ids = {p["passage_id"] for p in selected}
    assert len(selected) == 3
    assert "S3__ta__p00000" in ids
    assert "S4__ta__p00000" not in ids
    assert all(p["score"] >= 0.6 for p in selected)
    assert sum(p["quota_slot"] for p in selected) == 2


def test_reservations_lower_m_when_they_would_exceed_k():
    selected = coverage_aware(candidates(), k=3, m=3, relevance_floor=0.2)
    # Two eligible languages and K=3 reduce the per-language reservation to one.
    assert sum(p["quota_slot"] for p in selected) == 2
    assert len(selected) == 3


def test_missing_language_candidates_do_not_create_quota_fillers():
    rows = [p for p in candidates() if p["language"] == "en"]
    selected = coverage_aware(rows, k=2, m=1, relevance_floor=0.6)
    assert [p["passage_id"] for p in selected] == ["S1__en__p00000", "S2__en__p00000"]
    assert all(p["score"] >= 0.6 for p in selected)
