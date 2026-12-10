# Human answer review guide

Review a generated answer against the gold answer in the same language as the query and against the cited context. Do not see which reranker produced it during the first judgment if a blinded presentation is practical.

- `correct=true` only when every material claim is supported by the supplied context and the answer conveys the gold answer without a material error. For unanswerable questions, a clear abstention is correct.
- `language_fluent=true` only when a fluent reviewer judges the answer understandable and grammatical in the requested language, including Tamil script/register. Fluency does not imply factual correctness.
- Record `reviewer`, ISO `review_date`, and a failure cause when `correct=false`. Keep judgments separate for each `example_id` and reranker.

## Reproducible review workflow

1. Run the rebuild once to generate predictions and `results/human_judgment_queue.csv`.
2. For each sampled row, inspect the query, gold answer, generated answer, and only the passages listed in `context_passages`. Judge English responses in English and Tamil responses with a fluent Tamil reviewer. Keep the `example_id` and `reranker` unchanged.
3. Add one JSONL record per reviewed `(holdout, example_id, reranker)` to `data/raw/human_judgments.jsonl`, with `reviewer`, `review_date`, `correct`, `language_fluent`, and optional `failure_cause`. Keep the holdout field because a question can appear in both evaluations with different tuned settings. The queue is an export; it is not a judgment.
4. Rerun the same rebuild command. The pipeline checks dates, IDs, reranker names, and duplicate judgments before scoring. Unreviewed rows remain missing and are not counted as incorrect.

The queue contains the retrieved passage text because the reviewer must assess support using the exact generator context. Keep it within the research team and do not add personal information. If the team chooses a subset for efficiency, record the sampling rule and report the number reviewed by language and reranker.

The project does not use an automatic semantic judge. Token overlap, if added later, must be labeled as a proxy and validated against these human judgments separately for English and Tamil before it is used as an answer-correctness claim.
