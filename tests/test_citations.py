from xlrag.generation import check_citations


def test_citations_must_belong_to_context():
    context = ["Doc-1__ta__p00000", "Doc-2__en__p00000"]
    result = check_citations("உதாரணம் [Doc-1__ta__p00000].", context)
    assert result["citation_valid"] is True
    assert result["all_claim_sentences_cited"] is True


def test_out_of_context_citation_is_flagged():
    result = check_citations("The fee is ten [Other__en__p00001].", ["Doc-1__en__p00000"])
    assert result["citation_valid"] is False
    assert result["invalid_citation_ids"] == ["Other__en__p00001"]


def test_malformed_bracketed_reference_is_not_silently_ignored():
    result = check_citations("The fee is ten [P42].", ["Doc-1__en__p00000"])
    assert result["citation_valid"] is False
    assert result["invalid_citation_ids"] == ["P42"]


def test_uncited_claim_is_flagged_even_when_another_sentence_has_a_citation():
    result = check_citations("First claim [Doc-1__en__p00000]. Second unsupported claim.", ["Doc-1__en__p00000"])
    assert result["all_claim_sentences_cited"] is False
    assert result["uncited_claim_sentence_count"] == 1
