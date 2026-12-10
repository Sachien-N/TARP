# Design document: Cross-Lingual RAG with Minority-Language Evidence Coverage

**Course:** CSI3901 Technical Answers for Real World Problems (TARP)  
**Status:** Approved by the user on 2026-12-10; implementation proceeded after approval.  
**Decision question:** At the same retrieval budget, does language-aware passage selection improve worst-language evidence recall and answer correctness over relevance-only selection?

## Candidate approaches

1. **Relevance-only top-K.** Rank the shared top-N cosine candidates and pass the first K to the generator. This is the baseline and has no coverage mechanism.
2. **Hard, relevance-gated language reservations (chosen).** For each language represented among candidates above a development-tuned relevance floor, reserve up to *m* slots for that language's highest-scoring candidates. If reservations exceed K, reduce *m* deterministically. Fill remaining slots by relevance. Never select below-floor passages to satisfy a quota. Order the final context by relevance.
3. **Soft language bonus or diversity reranking.** Add a development-tuned score bonus to underrepresented languages, or use a diversity objective such as maximal marginal relevance. These methods can be smoother, but the bonus is harder to interpret and neither gives the requested, directly testable minimum coverage target as clearly.

The hard reservation is selected because it changes only the selection step, is deterministic and auditable, and has an explicit guard against irrelevant quota fillers. The primary comparison will use one fixed encoder and candidate pool; E5/BGE-M3 is an ablation, not a change to the primary comparison.

## Proposed prototype and evaluation

- **Documents and labels:** Build a compact English/Tamil public-service corpus from public documents whose item-level terms permit redistribution. Prefer official parallel text. Store source URL, exact license, retrieval/access date, language, and reviewer verification record. Use no personal data. Questions have English and Tamil forms, gold answers in both languages, answerability, evidence-language stratum, source ID, and labeled supporting passage IDs. Tamil review status is explicit per text; unreviewed text is not reported as verified.
- **Data split:** Store questions, passages, and evidence labels as Hugging Face Datasets with fixed train/dev/test splits. Tune *m* and the relevance floor on development questions only. Primary test questions come from a held-out document source while the index retains all sources, as required. Secondary evaluation tunes on English development questions and tests Tamil questions. Do not inspect either holdout's labels or outputs before freezing the configuration and evaluation plan.
- **Retrieval and selection:** Main encoder: `intfloat/multilingual-e5-small` (revision `0a1c1d9ee03224db176563ffcfbc3bbc38f35266`); encode queries with `query: ` and passages with `passage: `, L2-normalize, and retrieve top-N by cosine similarity in FAISS. Baseline and coverage-aware methods share N, K, candidate pool, generator, prompt, decoding, ordering, and an exactly matched context-token count per query; trailing selected text/passages are truncated/dropped only as a shared post-selection budget match. Record context token counts for both. Keep passages above the relevance floor only for reserved slots; fill remaining slots from the common ranked candidates.
- **Generation:** Use `Qwen/Qwen3-1.7B` (revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) through Transformers in non-thinking mode, with fixed deterministic decoding. The generator sees only selected passages, each with its stable passage ID. Require the requested answer language, a passage ID for each factual claim, and abstention when evidence is insufficient. Programmatically reject citations outside the supplied context.
- **Evaluation:** Pre-register evidence recall@K (overall, language, stratum), full-evidence recall, answer correctness, worst-language results by query and evidence language, citation precision, unanswerable abstention accuracy, off-target quota rate, human-reviewed answer correctness, judge validation by language, question counts, bootstrap intervals, paired corrected tests, latency, and index size. Report the relevance-only per-language baseline gap first. Avoid conclusions for under-sized language groups. Plot average vs. worst-language recall across development-tuned *m*/floor settings; include ablations for floor, *m*, K, E5/BGE-M3, and paraphrases. Every reported number must be generated into a result file and referenced from the report.
- **Reproduction:** One pinned-environment command rebuilds the corpus artifacts, embeddings/FAISS index, predictions, metrics, tables, plot, and report from raw documents. Fixed seeds and hardware/software details are recorded. Tests cover the selector and citation validation.

## Success criteria to freeze before holdout evaluation

On each holdout, the coverage-aware method succeeds only if (a) worst-language evidence recall improves by at least 5 percentage points and its paired question-bootstrap 95% interval has a lower bound above zero; (b) answer correctness is non-inferior, with the lower bound of the paired 95% interval for the difference above -5 percentage points; and (c) no below-floor passage is selected to satisfy a language reservation. These are decision thresholds, not results. If a holdout language has fewer than 20 questions, report its estimates descriptively and make no success claim for that language. Use Holm correction across the pre-specified paired primary metric tests.

## Assumptions and unresolved inputs

1. The repository can be a local project in the current workspace; no GitHub repository name or permission to publish externally was supplied.
2. At least one eligible document source will have both English and Tamil public-service text, explicit redistribution rights (the initial search target is Government Open Data License–India material), and no personal data. License eligibility is checked per item; a general portal statement is not treated as blanket permission.
3. A fluent Tamil reviewer can review the Tamil text, questions, gold answers, and the sampled generated answers. No reviewer identity, verification, translation, question, answer, label, or result is assumed in advance.
4. The initial generator is Qwen3-1.7B (Apache-2.0 model card; multilingual instruction support) and the initial retriever is multilingual-E5-small. Model downloads and inference require network access at setup time and sufficient local memory; if the environment cannot run them, the report will mark those experiments not run rather than substitute fabricated outputs.
5. The source-held-out split is a question-source evaluation while the complete approved document collection remains indexed, matching the supplied protocol. It does not establish generalization to unseen documents.
6. The requested eight hours is treated as total team effort, not a guarantee of reviewer availability, compute availability, statistical power, or full completion of every optional ablation.

## Checked background and model/data references

- Multilingual dense retrieval: [Multilingual E5 technical report](https://arxiv.org/abs/2402.05672); [BGE-M3 paper](https://arxiv.org/abs/2402.03216). The E5 model card specifies query/passage prefixes: [multilingual-E5-small](https://huggingface.co/intfloat/multilingual-e5-small).
- Cross-lingual RAG: [XRAG (Findings of EMNLP 2025)](https://aclanthology.org/2025.findings-emnlp.849/) studies mismatched query and retrieval languages and reports generation and cross-language reasoning challenges.
- Language bias in multilingual retrieval: [Language Bias in Multilingual Information Retrieval (2024)](https://aclanthology.org/2024.mrl-1.23/) analyzes disparities across multilingual retrieval methods.
- Fair exposure and reranking: [Fairness-Aware Exposure Allocation via Adaptive Reranking (SIGIR 2024)](https://doi.org/10.1145/3626772.3657794) studies relevance-aware exposure reranking; [Towards Fair RAG (ICTIR 2025)](https://doi.org/10.1145/3731120.3744599) evaluates fair ranking inside RAG.
- License/model checks: [Government Open Data License–India Gazette notification](https://www.meity.gov.in/static/uploads/2024/02/Gazette-Notification_OpenDataLicense_13.02.2017.pdf); [Qwen3-1.7B model card and pinned revision](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e); [BGE-M3 pinned revision](https://huggingface.co/BAAI/bge-m3/tree/be9f7f99731dba86ab44550821489908ef3b4baa).

This design claims no new ranking theory. The proposed project contribution is a small, reproducible, Tamil-focused measurement of a relevance-gated coverage selector, including evidence labels, answer outcomes, and matched-budget diagnostics. Whether results support a benefit remains an empirical question.
