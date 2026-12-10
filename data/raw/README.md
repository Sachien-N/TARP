# Raw corpus input area

This directory intentionally contains no research documents or annotations yet. Add only public-service documents that permit redistribution and contain no personal data. Add UTF-8 `.txt`/`.md` files or text-based PDFs; scanned PDF OCR is not run. Record each document in `sources.jsonl`; retain the exact source URL, item-level license, access date, language, and actual verification record. Do not label a Tamil passage verified until a fluent reviewer has checked that exact extracted text.

## Files to provide

- `sources.jsonl`: one JSON object per source-language document. Required keys: `source_id`, `provider`, `title`, `language` (`en` or `ta`), `path` (relative to this folder), `url`, `license`, `license_url`, `redistribution_confirmed: true` (only after checking the item), `access_date` (`YYYY-MM-DD`), `verification_status` (`verified`, `unverified`, or `not_applicable`), `reviewer`, `review_date`, and `review_decision`.
- `verification_log.jsonl`: one row per Tamil source, question, gold answer, and any Tamil paraphrase. Required keys: `text_id`, `text_type` (`source`, `question`, `gold_answer`, or `paraphrase`), `object_id`, `language`, `status` (`verified` or `unverified`), `reviewer`, `review_date`, and `decision`. For unverified text, use empty reviewer/date and `decision: "pending"`; verified Tamil text requires a real reviewer, date, and approved decision. A row is required even for unchecked Tamil text. A Tamil paraphrase uses `object_id: "<question_id>:ta"`.
- `questions.jsonl`: one row per bilingual question. Required keys: `question_id`, `source_id`, `question_en`, `question_ta`, `gold_answer_en`, `gold_answer_ta`, `split` (`train`, `dev`, or `test`), and `evidence_stratum` (`en_only`, `ta_only`, `both`, or `unanswerable`). Optionally include reviewed `paraphrase_en`/`paraphrase_ta`.
- `labels.jsonl`: one row per question with `question_id` and `supporting_spans`, an array of `{source_id, language, chunk_index}` objects. For unanswerable questions, use an empty array. `chunk_index` is zero-based and derives from the configured word chunking rule.
- `double_annotations.jsonl`: subset of question-passage pairs with `question_id`, `source_id`, `language`, `chunk_index`, `annotator_a`, `supports_a`, `annotator_b`, and `supports_b`.
- `human_judgments.jsonl`: reviewed generated examples with `holdout` (`primary_source` or `secondary_tamil_query`), `example_id`, `reranker`, `reviewer`, `review_date`, boolean `correct`, boolean `language_fluent`, and optional `failure_cause`.

Use [`data/HUMAN_EVALUATION_GUIDE.md`](../HUMAN_EVALUATION_GUIDE.md) for the human correctness and fluency rubric.

Set `evaluation.primary_holdout_source_id` to a `source_id` in `sources.jsonl`. Every question carrying that `source_id` must be assigned to `test`; the pipeline rejects it from either development tuning path while retaining every approved document in the retrieval index. The secondary Tamil-query holdout is tuned using English `dev` queries from other sources and tested using Tamil `test` queries.

The pipeline refuses paths outside this directory, missing source metadata, sources without item-level redistribution confirmation, unsupported language codes, unknown question splits, missing Tamil verification-log rows, or labels that refer to nonexistent passages. Empty starter files are supplied to make the expected format visible; they are not an evaluation dataset.
