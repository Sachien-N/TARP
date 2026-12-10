# Evidence labeling guide

## Unit of annotation

For each bilingual question, annotate each candidate corpus passage as `supports` or `does_not_support`. Use the stable passage ID emitted by the configured chunker. Review the English and Tamil question forms and gold answers together, but assign support only when the passage itself contains enough information to substantiate the gold answer.

## Definition: “supports the answer”

A passage supports an answer when it directly states the needed fact or rule, or provides a necessary premise that can be combined with the other labeled passages to derive the gold answer without relying on outside knowledge. Topical similarity, a mention of the service, or an answer that is merely plausible is not support. A passage contradicting the answer is not supporting evidence; record the conflict in the annotation note for adjudication.

For multi-passage answers, label every passage needed for the complete answer. If multiple independent passages each fully support the answer, label each. If the corpus does not contain sufficient evidence, use the `unanswerable` stratum and an empty support list. Do not infer support from the question wording.

## Evidence strata

- `en_only`: at least one English supporting passage and no Tamil supporting passage.
- `ta_only`: at least one Tamil supporting passage and no English supporting passage. This is the decisive-Tamil stratum.
- `both`: supporting evidence exists in both English and Tamil.
- `unanswerable`: no corpus passage supports an answer.

Each question must include the question and gold answer in English and Tamil. A fluent Tamil reviewer must check Tamil text, question wording, and gold answers. Record reviewer, review date, and a decision for every checked text. Until that check is recorded, mark the item `unverified` and exclude it from verified-only claims.

## Double annotation and adjudication

Two annotators independently label the same question-passage pairs for the predeclared subset. Compute Cohen’s kappa over the binary passage-support decisions with scikit-learn, report the number of pairs and the handling of prevalence/undefined single-class cases, then adjudicate disagreements before using final labels. Store both initial judgments and the adjudicated labels; never replace the original annotations.
