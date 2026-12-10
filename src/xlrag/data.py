"""Raw corpus loading, validation, chunking and Hugging Face dataset export."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd


SPLITS = ("train", "dev", "test")
STRATA = {"en_only", "ta_only", "both", "unanswerable"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def _safe_source_path(raw_dir: Path, rel_path: str) -> Path:
    resolved_root = raw_dir.resolve()
    resolved_file = (raw_dir / rel_path).resolve()
    if resolved_root not in resolved_file.parents:
        raise ValueError(f"Source path escapes data/raw: {rel_path}")
    if not resolved_file.is_file():
        raise FileNotFoundError(f"Source document does not exist: {rel_path}")
    return resolved_file


def _read_source_text(path: Path) -> tuple[str, str, int | None]:
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8").strip(), "utf8_text", None
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        content = "\n".join(pages).strip()
        if not content:
            raise ValueError(f"No selectable text extracted from PDF (OCR is not run): {path}")
        return content, "pypdf_text_extraction", len(reader.pages)
    raise ValueError(f"Supported source formats are UTF-8 .txt/.md and text-based .pdf: {path.name}")


def chunk_text(text: str, words_per_chunk: int, overlap_words: int) -> list[str]:
    if words_per_chunk < 1 or overlap_words < 0 or overlap_words >= words_per_chunk:
        raise ValueError("chunk_words must be positive and overlap must be in [0, chunk_words)")
    words = text.split()
    step = words_per_chunk - overlap_words
    return [" ".join(words[i : i + words_per_chunk]) for i in range(0, len(words), step) if words[i : i + words_per_chunk]]


def build_passages(raw_dir: Path, chunk_words: int, overlap_words: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_rows = read_jsonl(raw_dir / "sources.jsonl")
    passages: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in source_rows:
        required = {"source_id", "provider", "title", "language", "path", "url", "license", "license_url", "redistribution_confirmed", "access_date", "verification_status", "reviewer", "review_date", "review_decision"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"Source row missing keys: {sorted(missing)}")
        language = row["language"]
        if language not in {"en", "ta"}:
            raise ValueError(f"Unsupported source language {language!r}")
        if not re.fullmatch(r"[A-Za-z0-9.-]+", str(row["source_id"])):
            raise ValueError(f"source_id must use letters, digits, period, or hyphen so stable IDs remain parseable: {row['source_id']}")
        if not str(row["license"]).strip() or not str(row["url"]).startswith(("https://", "http://")) or not str(row["license_url"]).startswith(("https://", "http://")):
            raise ValueError(f"Source {row['source_id']} needs source and license URLs plus an explicit license")
        if row["redistribution_confirmed"] is not True:
            raise ValueError(f"Source {row['source_id']} must be reviewed for redistribution permission before inclusion")
        date.fromisoformat(str(row["access_date"]))
        verification = row["verification_status"]
        if verification not in {"verified", "unverified", "not_applicable"}:
            raise ValueError(f"Invalid verification_status for {row['source_id']}")
        if language == "ta" and verification == "verified":
            if not row["reviewer"] or not row["review_date"] or row["review_decision"] not in {"approved", "approved_with_edits"}:
                raise ValueError(f"Verified Tamil source {row['source_id']} needs reviewer/date/approved decision")
            date.fromisoformat(str(row["review_date"]))
        path = _safe_source_path(raw_dir, str(row["path"]))
        content, extraction_method, page_count = _read_source_text(path)
        if not content:
            raise ValueError(f"Source text is empty: {path}")
        parts = chunk_text(content, chunk_words, overlap_words)
        provenance.append({**row, "resolved_path": path.relative_to(raw_dir.resolve()).as_posix(), "character_count": len(content), "page_count": page_count, "extraction_method": extraction_method, "passage_count": len(parts)})
        for index, part in enumerate(parts):
            passage_id = f"{row['source_id']}__{language}__p{index:05d}"
            if passage_id in seen_ids:
                raise ValueError(f"Duplicate passage ID: {passage_id}")
            seen_ids.add(passage_id)
            passages.append({
                "passage_id": passage_id,
                "source_id": str(row["source_id"]),
                "language": language,
                "chunk_index": index,
                "title": str(row["title"]),
                "text": part,
                "source_url": str(row["url"]),
                "license": str(row["license"]),
                "access_date": str(row["access_date"]),
                "verification_status": verification,
                "reviewer": row["reviewer"],
                "review_date": row["review_date"],
                "review_decision": row["review_decision"],
            })
    return passages, provenance


def _span_to_id(span: dict[str, Any]) -> str:
    language = span["language"]
    return f"{span['source_id']}__{language}__p{int(span['chunk_index']):05d}"


def validate_verification_log(raw_dir: Path, questions: list[dict[str, Any]], sources: list[dict[str, Any]]) -> pd.DataFrame:
    rows = read_jsonl(raw_dir / "verification_log.jsonl")
    by_text: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        required = {"text_id", "text_type", "object_id", "language", "status", "reviewer", "review_date", "decision"}
        if required - row.keys():
            raise ValueError(f"Verification log row missing keys: {sorted(required - row.keys())}")
        if row["language"] != "ta" or row["text_type"] not in {"source", "question", "gold_answer", "paraphrase"} or row["status"] not in {"verified", "unverified"}:
            raise ValueError(f"Invalid Tamil verification row {row.get('text_id')}")
        if (row["text_type"], str(row["object_id"])) in by_text:
            raise ValueError(f"Duplicate Tamil verification row for {row['text_type']}:{row['object_id']}")
        if row["status"] == "verified":
            if not row["reviewer"] or not row["review_date"] or row["decision"] not in {"approved", "approved_with_edits"}:
                raise ValueError(f"Verified Tamil item {row['text_id']} needs reviewer/date/approved decision")
            date.fromisoformat(str(row["review_date"]))
        elif row["decision"] != "pending":
            raise ValueError(f"Unverified item {row['text_id']} must use decision=pending")
        by_text[(row["text_type"], str(row["object_id"]))] = row

    required_refs = [("source", str(s["source_id"])) for s in sources if s["language"] == "ta"]
    required_refs.extend(("question", str(q["question_id"])) for q in questions)
    required_refs.extend(("gold_answer", str(q["question_id"])) for q in questions)
    required_refs.extend(("paraphrase", f"{q['question_id']}:ta") for q in questions if str(q.get("paraphrase_ta", "")).strip())
    missing = [f"{kind}:{obj}" for kind, obj in required_refs if (kind, obj) not in by_text]
    if missing:
        raise ValueError(f"Missing Tamil verification-log row(s): {missing}")
    for s in sources:
        if s["language"] == "ta":
            row = by_text[("source", str(s["source_id"]))]
            if row["status"] != s["verification_status"]:
                raise ValueError(f"Source verification status disagrees with verification_log.jsonl for {s['source_id']}")
    for q in questions:
        q["tamil_pair_verified"] = all(by_text[(kind, str(q["question_id"]))]["status"] == "verified" for kind in ("question", "gold_answer"))
    return pd.DataFrame(rows, columns=["text_id", "text_type", "object_id", "language", "status", "reviewer", "review_date", "decision"])


def load_questions_and_labels(raw_dir: Path, passages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source_rows = read_jsonl(raw_dir / "sources.jsonl")
    passage_ids = {p["passage_id"] for p in passages}
    questions = read_jsonl(raw_dir / "questions.jsonl")
    validate_verification_log(raw_dir, questions, source_rows)
    label_rows = read_jsonl(raw_dir / "labels.jsonl")
    labels_by_id = {str(x["question_id"]): x for x in label_rows}
    if len(labels_by_id) != len(label_rows):
        raise ValueError("Duplicate question_id in labels.jsonl")
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question_id in questions.jsonl")
    normalized_questions = []
    normalized_labels = []
    required = {"question_id", "source_id", "question_en", "question_ta", "gold_answer_en", "gold_answer_ta", "split", "evidence_stratum"}
    source_ids = {str(s["source_id"]) for s in source_rows}
    for q in questions:
        q["question_id"] = str(q["question_id"])
        q["source_id"] = str(q["source_id"])
        missing = required - q.keys()
        if missing:
            raise ValueError(f"Question row missing keys: {sorted(missing)}")
        if q["split"] not in SPLITS or q["evidence_stratum"] not in STRATA:
            raise ValueError(f"Invalid split or evidence stratum for question {q['question_id']}")
        query_languages = q.get("query_languages", ["en", "ta"])
        if set(query_languages) != {"en", "ta"} or len(query_languages) != 2:
            raise ValueError(f"Question {q['question_id']} must be evaluated in both English and Tamil")
        q["query_languages"] = ["en", "ta"]
        if str(q["source_id"]) not in source_ids:
            raise ValueError(f"Question {q['question_id']} references unknown source {q['source_id']}")
        if any(not str(q[key]).strip() for key in ("question_en", "question_ta", "gold_answer_en", "gold_answer_ta")):
            raise ValueError(f"Question and gold answer must be supplied in both languages: {q['question_id']}")
        if q["question_id"] not in labels_by_id:
            raise ValueError(f"Missing support labels for question {q['question_id']}")
        label = labels_by_id[q["question_id"]]
        spans = label.get("supporting_spans", [])
        ids = [_span_to_id(s) for s in spans]
        unknown = set(ids) - passage_ids
        if unknown:
            raise ValueError(f"Labels reference absent passage(s): {sorted(unknown)}")
        if q["evidence_stratum"] == "unanswerable" and ids:
            raise ValueError(f"Unanswerable question {q['question_id']} must have no supporting passages")
        if q["evidence_stratum"] != "unanswerable" and not ids:
            raise ValueError(f"Answerable question {q['question_id']} needs at least one supporting passage")
        labels_by_passage = {p["passage_id"]: p for p in passages}
        langs = {labels_by_passage[pid]["language"] for pid in ids}
        expected = {"en_only": {"en"}, "ta_only": {"ta"}, "both": {"en", "ta"}, "unanswerable": set()}[q["evidence_stratum"]]
        if langs != expected:
            raise ValueError(f"Question {q['question_id']} has evidence languages {langs}, expected {expected}")
        normalized_questions.append({**q, "question_id": str(q["question_id"])})
        tamil_support = [labels_by_passage[pid] for pid in ids if labels_by_passage[pid]["language"] == "ta"]
        verification_group = (
            "no_tamil_evidence" if not tamil_support else
            ("verified_tamil_evidence" if q["tamil_pair_verified"] and all(p["verification_status"] == "verified" for p in tamil_support) else "contains_unverified_tamil_evidence")
        )
        normalized_labels.append({"question_id": str(q["question_id"]), "split": q["split"], "supporting_passage_ids": ids, "supporting_languages": sorted(langs), "evidence_stratum": q["evidence_stratum"], "verification_group": verification_group})
    orphan_labels = set(labels_by_id) - {str(q["question_id"]) for q in questions}
    if orphan_labels:
        raise ValueError(f"Labels have no question: {sorted(orphan_labels)}")
    return normalized_questions, normalized_labels


def export_hf_datasets(output_dir: Path, questions: list[dict[str, Any]], labels: list[dict[str, Any]], passages: list[dict[str, Any]]) -> None:
    """Persist question/label DatasetDicts with explicit splits and an indexed corpus split."""
    from datasets import Dataset, DatasetDict, Features, Sequence, Value

    output_dir.mkdir(parents=True, exist_ok=True)
    question_features = Features({
        "question_id": Value("string"), "source_id": Value("string"),
        "question_en": Value("string"), "question_ta": Value("string"),
        "gold_answer_en": Value("string"), "gold_answer_ta": Value("string"),
        "split": Value("string"), "evidence_stratum": Value("string"),
        "tamil_pair_verified": Value("bool"),
        "query_languages": Sequence(Value("string")),
        "paraphrase_en": Value("string"), "paraphrase_ta": Value("string"),
    })
    label_features = Features({
        "question_id": Value("string"), "split": Value("string"),
        "supporting_passage_ids": Sequence(Value("string")),
        "supporting_languages": Sequence(Value("string")),
        "evidence_stratum": Value("string"), "verification_group": Value("string"),
    })
    passage_features = Features({
        "passage_id": Value("string"), "source_id": Value("string"),
        "language": Value("string"), "chunk_index": Value("int32"),
        "title": Value("string"), "text": Value("string"),
        "source_url": Value("string"), "license": Value("string"),
        "access_date": Value("string"), "verification_status": Value("string"),
        "reviewer": Value("string"), "review_date": Value("string"),
        "review_decision": Value("string"),
    })
    for name, rows, features in (("questions", questions, question_features), ("labels", labels, label_features)):
        normalized = []
        for row in rows:
            item = {key: row.get(key) for key in features}
            if name == "questions":
                item["query_languages"] = row.get("query_languages", ["en", "ta"])
                item["paraphrase_en"] = row.get("paraphrase_en", "")
                item["paraphrase_ta"] = row.get("paraphrase_ta", "")
            normalized.append(item)
        mapping = {}
        for split in SPLITS:
            selected = [r for r in normalized if r["split"] == split]
            mapping[split] = Dataset.from_dict({key: [row[key] for row in selected] for key in features}, features=features)
        DatasetDict(mapping).save_to_disk(str(output_dir / name))
    passage_data = {key: [row[key] for row in passages] for key in passage_features}
    DatasetDict({"corpus": Dataset.from_dict(passage_data, features=passage_features)}).save_to_disk(str(output_dir / "passages"))


def double_annotation_agreement(raw_dir: Path, passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = read_jsonl(raw_dir / "double_annotations.jsonl")
    if not rows:
        return [{"language": lang, "statistic": "cohen_kappa", "value": None, "annotated_passage_pairs": 0, "status": "not_run_no_double_annotations"} for lang in ("overall", "en", "ta")]
    from sklearn.metrics import cohen_kappa_score

    passage_ids = {p["passage_id"] for p in passages}
    seen_pairs = set()
    for row in rows:
        required = {"question_id", "source_id", "language", "chunk_index", "annotator_a", "supports_a", "annotator_b", "supports_b"}
        if required - row.keys():
            raise ValueError(f"Double-annotation row missing keys: {sorted(required - row.keys())}")
        if row["language"] not in {"en", "ta"} or row["annotator_a"] == row["annotator_b"]:
            raise ValueError("Double annotations require en/ta labels from two different annotators")
        if not isinstance(row["supports_a"], bool) or not isinstance(row["supports_b"], bool):
            raise ValueError("supports_a and supports_b must be booleans")
        pid = f"{row['source_id']}__{row['language']}__p{int(row['chunk_index']):05d}"
        if pid not in passage_ids:
            raise ValueError(f"Double annotation references missing passage {pid}")
        pair_key = (str(row["question_id"]), pid)
        if pair_key in seen_pairs:
            raise ValueError(f"Duplicate double-annotation pair: {pair_key}")
        seen_pairs.add(pair_key)
    results = []
    for language in ("overall", "en", "ta"):
        subset = rows if language == "overall" else [row for row in rows if row["language"] == language]
        a = [int(bool(row["supports_a"])) for row in subset]
        b = [int(bool(row["supports_b"])) for row in subset]
        value = float(cohen_kappa_score(a, b)) if a and (len(set(a)) > 1 or len(set(b)) > 1) else None
        status = "computed" if value is not None else ("not_run_no_double_annotations" if not subset else "undefined_single_class")
        results.append({"language": language, "statistic": "cohen_kappa", "value": value, "annotated_passage_pairs": len(subset), "status": status})
    return results


def verification_summary(passages: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for language in ("en", "ta"):
        for status in ("verified", "unverified", "not_applicable"):
            subset = [p for p in passages if p["language"] == language and p["verification_status"] == status]
            rows.append({"language": language, "verification_status": status, "passage_count": len(subset), "source_count": len({p['source_id'] for p in subset})})
    return pd.DataFrame(rows)
