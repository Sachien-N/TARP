# Consolidated course report

## Project and SDG link

**Cross-Lingual RAG with Minority-Language Evidence Coverage** examines whether public-service question answering retrieves decisive English and Tamil evidence evenly enough to support grounded answers. The evaluation is relevant to SDG 10 (Reduced Inequalities) and SDG 16 (Peace, Justice and Strong Institutions) as a measurement question. No social or policy effect is claimed.

## Research question and design

The question, candidate approaches, chosen relevance-gated reservation selector, assumptions, and success criteria were approved in [`DESIGN.md`](../DESIGN.md). The chosen approach reserves up to *m* context slots per language among above-floor candidates, reduces *m* when reservations exceed K, fills remaining slots by similarity, and returns passages in relevance order. It never selects below-floor passages solely to meet a language quota.

## Assumptions

The complete assumption list from the approved design document follows. These are unresolved inputs or operating assumptions, not observed facts.

1. The repository can be a local project in the current workspace; no GitHub repository name or permission to publish externally was supplied.
2. At least one eligible document source will have both English and Tamil public-service text, explicit redistribution rights (the initial search target is Government Open Data License–India material), and no personal data. License eligibility is checked per item; a general portal statement is not treated as blanket permission.
3. A fluent Tamil reviewer can review the Tamil text, questions, gold answers, and the sampled generated answers. No reviewer identity, verification, translation, question, answer, label, or result is assumed in advance.
4. The initial generator is Qwen3-1.7B (Apache-2.0 model card; multilingual instruction support) and the initial retriever is multilingual-E5-small. Model downloads and inference require network access at setup time and sufficient local memory; if the environment cannot run them, the report will mark those experiments not run rather than substitute fabricated outputs.
5. The source-held-out split is a question-source evaluation while the complete approved document collection remains indexed, matching the supplied protocol. It does not establish generalization to unseen documents.
6. The requested eight hours is treated as total team effort, not a guarantee of reviewer availability, compute availability, statistical power, or full completion of every optional ablation.

## State of the art and novelty

## Related work survey (sources checked 2026-12-10)

### Multilingual dense retrieval

Multilingual E5 is a multilingual dense-embedding family trained with multilingual text pairs. Its model guidance requires `query:` and `passage:` prefixes for asymmetric retrieval, including non-English text ([E5 technical report](https://arxiv.org/abs/2402.05672); [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)). BGE-M3 supports multilingual dense retrieval as well as sparse and multi-vector retrieval, so it is a useful encoder ablation rather than an interchangeable implementation detail ([BGE-M3](https://arxiv.org/abs/2402.03216)). These general retrieval evaluations do not establish effectiveness on Tamil public-service passages.

### Cross-lingual RAG and language bias

XRAG evaluates settings where question and retrieved-document languages differ, and reports response-language and cross-language reasoning challenges; its benchmark uses news and four non-English languages, so its findings do not directly cover Tamil public-service questions ([XRAG](https://aclanthology.org/2025.findings-emnlp.849/)). Yang et al. compare rankings for semantically equivalent multilingual queries, report language-dependent retrieval disparities, and propose LaKDA ([Language Bias in Multilingual Information Retrieval](https://aclanthology.org/2024.mrl-1.23/)). More directly, Wang et al. analyze language bias in multilingual RAG reranking, including suppression of answer-critical evidence, and propose a language-agnostic utility-driven reranker ([All Languages Matter](https://aclanthology.org/2026.acl-long.338/)). This 2026 study is close prior work and makes a broad claim of language-bias mitigation inappropriate here.

### Fair exposure and reranking

Jänich et al. study adaptive reranking policies that improve group exposure while retaining ranking utility in fair-ranking test collections ([Fairness-Aware Exposure Allocation via Adaptive Reranking](https://doi.org/10.1145/3626772.3657794)). Kim and Diaz evaluate fair-ranked RAG, measuring relevant-item exposure and attribution as well as ranking and generation quality ([Towards Fair RAG](https://doi.org/10.1145/3731120.3744599)). These works establish that exposure and downstream RAG quality can be studied together, but they do not validate the selector or claims in this project.

### Scope of this project relative to prior work

The project does not claim a new general ranking theory, a first fair RAG method, or a demonstrated improvement. The proposed experimental contribution is a small, auditable English–Tamil public-service evaluation of a deterministic selector that reserves up to *m* slots per language only among candidates above a tuned relevance floor. It labels answer-supporting passages, separates Tamil-only decisive evidence, holds retrieval and generation settings fixed, and evaluates worst-language evidence recall together with answer and citation outcomes. Relative to the 2026 multilingual-RAG reranking study, this narrows the method and test domain to threshold-gated language reservations and English–Tamil public-service evidence; whether that distinction is useful or novel remains untested. All cited publication and model-card records were opened or searched on 2026-12-10; no unverified literature citations are included.


## Data, provenance, labels, and verification

The data description and exact accepted source records are in [`data/DATASET.md`](../data/DATASET.md) and the generated `results/source_provenance.csv`. The candidate-source screening and exclusion rationale are in [`data/SOURCE_RESEARCH.md`](../data/SOURCE_RESEARCH.md). Candidate providers were screened, but none established all of item-level redistribution rights, aligned English/Tamil content, and reviewed Tamil text; the raw input area therefore remains empty. No questions, translations, support labels, or review decisions were fabricated. The labeling guide is in [`data/LABELING_GUIDE.md`](../data/LABELING_GUIDE.md). The annotation-agreement value is generated using scikit-learn from `double_annotations.jsonl`; no agreement is claimed without those annotations.

## Method and implementation

The configured primary retriever is multilingual-E5-small via Transformers with the model-required query/passage prefixes, masked-mean pooling, normalized vectors, cosine search via FAISS, top-N candidates, and paired top-K contexts. The alternate encoder is BGE-M3, whose dense representation uses the first-token ([CLS]) vector. The configured instruction model is [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) through Transformers; its model card reports support for 100+ languages, but Tamil answer quality is untested here. The generator receives only selected passage text and stable IDs; the prompt requests the query language, per-claim citations, and abstention when evidence is missing. Programmatic checks flag citations outside the context and unsupported citations. Baseline and coverage-aware methods share encoder, N, K, exact per-query context token count, prompt, decoding, ordering, and generator. The shared post-selection step trims trailing selected text/passages to match total context tokens.

The single rebuild entry point is `python -m xlrag.run --config config.yaml`. It records software/hardware details, corpus and index sizes, timings, question counts, retrieval contexts, generated answers when enabled, and pandas result tables. Fixed seeds and package pins are in `config.yaml` and `requirements-lock.txt`.

### Rebuild evidence for this report

The current raw-data rebuild took 9.03 seconds; its exact timestamp and environment are in `results/run_metadata.json`. That run found 0 eligible source records, 0 passages, and 0 questions. The host reported 20 logical CPUs, 16,791,498,752 bytes of RAM, GPU: none detected, and energy measurement: not_available. No eligible corpus was available, so the encoder, index, and generator were not run. No index size was measured. No API charges were incurred by this local run; no monetary cost estimate or energy use is claimed. Software versions are recorded in the same metadata file.

## Component interfaces

| Component | Interface and artifact |
|---|---|
| Data and translation QA | `data/raw/*.jsonl` plus source files → validated bilingual questions, source provenance, passages, evidence labels, and Tamil verification records (`data.py`). |
| Indexing and retrieval | Passage records → E5/BGE vectors and top-N FAISS cosine candidates (`TransformerEncoder`, `DenseIndex` in `retrieval.py`). |
| Reranking | Candidate records plus K, *m*, and floor → selected, relevance-ordered contexts (`relevance_only` / `coverage_aware` in `selection.py`; token matching in `context.py`). |
| Generation and citation | Query plus selected ID-bearing passages → answer, context-token count, and citation validity checks (`generation.py`). |
| Evaluation and statistics | Per-question predictions and labels → metric tables, question-bootstrap intervals, paired corrected tests, and failure records (`evaluation.py`). |
| Reporting | CSV/JSON result files and run metadata → plot, course report, and manuscript (`reporting.py`). |

For manual answer review, the run exports `results/human_judgment_queue.csv`; reviewed labels are added to `data/raw/human_judgments.jsonl` and incorporated on the next rebuild. No automatic judge is implemented, so no automatic-judge validation is claimed.

## Evaluation plan and results

Evaluation thresholds were fixed in [`DESIGN.md`](../DESIGN.md) before any held-out result. The primary holdout is a source-held-out question set while all approved sources remain indexed; the secondary holdout tests Tamil queries after tuning on English development queries. Tuning uses development labels only. The significance tests are paired and Holm-adjusted; intervals use question-cluster bootstrap samples. Languages below the predeclared minimum question count are descriptive only.

**Current run status: `not_run_no_licensed_raw_corpus`.** A row count of zero or empty result table means not run; it is not evidence of zero performance. No held-out label or output has been inspected for tuning.

The exact run timestamp, model revisions, hardware, package versions, and elapsed time are recorded in `results/run_metadata.json`.

### Relevance-only development baseline gap by query and evidence language

No rows: the relevant experiment was not run or no eligible examples were available. See `results/baseline_gap.csv`.

### Question counts by split and language

No rows: the relevant experiment was not run or no eligible examples were available. See `results/question_counts.csv`.

### Question counts by evidence stratum

No rows: the relevant experiment was not run or no eligible examples were available. See `results/question_counts_by_stratum.csv`.

### Metric table and per-language/per-stratum breakdown

No rows: the relevant experiment was not run or no eligible examples were available. See `results/metric_table.csv`.

### Worst-language evidence recall and human answer correctness

No rows: the relevant experiment was not run or no eligible examples were available. See `results/worst_language.csv`.

### Paired question-bootstrap confidence intervals

No rows: the relevant experiment was not run or no eligible examples were available. See `results/confidence_intervals.csv`.

### Paired tests with Holm correction

No rows: the relevant experiment was not run or no eligible examples were available. See `results/paired_tests.csv`.

### Development-only average/worst-language trade-off

No rows: the relevant experiment was not run or no eligible examples were available. See `results/dev_tradeoff.csv`.

### Encoder, floor, m, K, and paraphrase ablations

No rows: the relevant experiment was not run or no eligible examples were available. See `results/ablation.csv`.

### Double-annotation agreement

No rows: the relevant experiment was not run or no eligible examples were available. See `results/annotation_agreement.csv`.

### Tamil verification status

No rows: the relevant experiment was not run or no eligible examples were available. See `results/verification_status.csv`.

The chart is [`results/tradeoff.png`](../results/tradeoff.png).

### Human-reviewed fluent, cited answers with missing Tamil evidence

No rows: the relevant experiment was not run or no eligible examples were available. See `results/case_studies.csv`.

### Human answer-review queue

No rows: the relevant experiment was not run or no eligible examples were available. See `results/human_judgment_queue.csv`.

### Citation validity checks

No rows: the relevant experiment was not run or no eligible examples were available. See `results/citation_checks.csv`.

### Failure records by language and cause

No rows: the relevant experiment was not run or no eligible examples were available. See `results/failures.csv`.

### Retrieval/generation latency and context tokens

No rows: the relevant experiment was not run or no eligible examples were available. See `results/latency.csv`.

### Index size, dimensions, build time, and retrieval latency

No rows: the relevant experiment was not run or no eligible examples were available. See `results/index_stats.csv`.

### Document source provenance and licensing

No rows: the relevant experiment was not run or no eligible examples were available. See `results/source_provenance.csv`.

## Feasibility assessment

| Dimension | Evidence and limits |
|---|---|
| Technical | The implementation is built with Python, Hugging Face Datasets, Transformers, FAISS, pandas, scikit-learn, and a fixed configuration. Runtime tests cover selection and citation checks. Model inference, accuracy, and source licensing remain unverified until local corpus and weights are available. |
| Economic | The configured stack is local and uses no paid API. The model and index require storage and compute; actual time, device, index bytes, and any energy measurement are written to run metadata. Costs are not estimated from unobserved hardware. |
| Social | The intended beneficiary is a Tamil-speaking user seeking public-service information. The experiment tests retrieval and answer quality only; it does not measure access, trust, uptake, or real-world benefit. |
| Environmental | No cloud service is required by design. Energy is not measured by default on this host; report it only if the run records a supported device-level measurement. |
| Political | The prototype uses public-service information and measures source support. It is not an eligibility authority and must not replace official channels or assert policy effects. Source licenses and attribution are checked item by item. |
| Demographic | Coverage is limited to English and Tamil and to the selected documents and reviewers. Small groups are not generalized; dialect, literacy, disability, and demographic representativeness are not established by this corpus. |

## Limitations and ethics

No corpus is currently present in the raw input directory, no Tamil reviewer or annotators were identified, no human correctness judgments exist, and no model weights were downloaded or run. Accordingly, current results are not run. A source-level holdout with the source still indexed tests held-out questions, not unseen-document generalization. Small sample sizes, translations, model limitations in Tamil, annotation choices, and generation stochasticity can affect conclusions. The fixed decoding setting is deterministic, and no personal data should enter the corpus.

## Team contributions and progress

The contribution log contains placeholders because no team member names or actual member contributions were provided. It must be completed by the team before submission. Milestones are in [`MILESTONES.md`](MILESTONES.md). The project was designed for the course's eight-hour team-work requirement, but actual team time must be recorded by the team.

## Reproduction

Follow [`README.md`](../README.md). The one-command rebuild reads only the declared raw input files, rebuilds chunks/datasets/index, freezes settings from development data before evaluating holdouts, and regenerates result files and reports. With the current empty corpus it records an explicit not-run status instead of producing empirical values.
