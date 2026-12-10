from xlrag.context import match_context_token_counts


class WordCount:
    @staticmethod
    def token_count(text):
        return len(text.split())


def test_paired_contexts_have_identical_token_counts():
    baseline = [{"passage_id": "A__en__p00000", "text": "one two three four", "score": 0.9}]
    coverage = [{"passage_id": "B__ta__p00000", "text": "one two", "score": 0.8}]
    base, covered, matched = match_context_token_counts(baseline, coverage, 100, WordCount())
    assert matched == 3
    assert WordCount.token_count("\n\n".join(f"[{p['passage_id']}] {p['text']}" for p in base)) == matched
    assert WordCount.token_count("\n\n".join(f"[{p['passage_id']}] {p['text']}" for p in covered)) == matched
    assert all(p["passage_id"] in {"A__en__p00000", "B__ta__p00000"} for p in base + covered)
