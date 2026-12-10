"""Generate publication-ready project artifacts without inventing missing results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    headers = [cell(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


BACKGROUND = """## Related work survey (sources checked 2026-12-10)

### Multilingual dense retrieval

Multilingual E5 is a multilingual dense-embedding family trained with multilingual text pairs. Its model guidance requires `query:` and `passage:` prefixes for asymmetric retrieval, including non-English text ([E5 technical report](https://arxiv.org/abs/2402.05672); [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small)). BGE-M3 supports multilingual dense retrieval as well as sparse and multi-vector retrieval, so it is a useful encoder ablation rather than an interchangeable implementation detail ([BGE-M3](https://arxiv.org/abs/2402.03216)). These general retrieval evaluations do not establish effectiveness on Tamil public-service passages.

### Cross-lingual RAG and language bias

XRAG evaluates settings where question and retrieved-document languages differ, and reports response-language and cross-language reasoning challenges; its benchmark uses news and four non-English languages, so its findings do not directly cover Tamil public-service questions ([XRAG](https://aclanthology.org/2025.findings-emnlp.849/)). Yang et al. compare rankings for semantically equivalent multilingual queries, report language-dependent retrieval disparities, and propose LaKDA ([Language Bias in Multilingual Information Retrieval](https://aclanthology.org/2024.mrl-1.23/)). More directly, Wang et al. analyze language bias in multilingual RAG reranking, including suppression of answer-critical evidence, and propose a language-agnostic utility-driven reranker ([All Languages Matter](https://aclanthology.org/2026.acl-long.338/)). This 2026 study is close prior work and makes a broad claim of language-bias mitigation inappropriate here.

### Fair exposure and reranking

Jänich et al. study adaptive reranking policies that improve group exposure while retaining ranking utility in fair-ranking test collections ([Fairness-Aware Exposure Allocation via Adaptive Reranking](https://doi.org/10.1145/3626772.3657794)). Kim and Diaz evaluate fair-ranked RAG, measuring relevant-item exposure and attribution as well as ranking and generation quality ([Towards Fair RAG](https://doi.org/10.1145/3731120.3744599)). These works establish that exposure and downstream RAG quality can be studied together, but they do not validate the selector or claims in this project.

### Scope of this project relative to prior work

The project does not claim a new general ranking theory, a first fair RAG method, or a demonstrated improvement. The proposed experimental contribution is a small, auditable English–Tamil public-service evaluation of a deterministic selector that reserves up to *m* slots per language only among candidates above a tuned relevance floor. It labels answer-supporting passages, separates Tamil-only decisive evidence, holds retrieval and generation settings fixed, and evaluates worst-language evidence recall together with answer and citation outcomes. Relative to the 2026 multilingual-RAG reranking study, this narrows the method and test domain to threshold-gated language reservations and English–Tamil public-service evidence; whether that distinction is useful or novel remains untested. All cited publication and model-card records were opened or searched on 2026-12-10; no unverified literature citations are included.
"""


def _table(path: Path, title: str) -> str:
    result_ref = f"results/{path.name}"
    if not path.exists():
        return f"### {title}\n\nNot generated."
    frame = pd.read_csv(path)
    if frame.empty:
        return f"### {title}\n\nNo rows: the relevant experiment was not run or no eligible examples were available. See `{result_ref}`."
    return f"### {title}\n\n{_markdown_table(frame)}\n\nSource: `{result_ref}`."


def write_project_reports(output_dir: Path, root_dir: Path, metadata: dict[str, Any]) -> None:
    reports = root_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    status = metadata.get("status", "not_run")
    design_text = (root_dir / "DESIGN.md").read_text(encoding="utf-8")
    assumptions_start = design_text.index("## Assumptions and unresolved inputs")
    assumptions_end = design_text.index("## Checked background and model/data references", assumptions_start)
    assumptions_text = design_text[assumptions_start:assumptions_end].split("\n", 1)[1].strip()
    hardware = metadata.get("hardware", {})
    elapsed = metadata.get("elapsed_seconds")
    elapsed_text = f"{elapsed:.2f} seconds" if isinstance(elapsed, (int, float)) else "not recorded"
    ram = hardware.get("ram_bytes")
    ram_text = f"{ram:,} bytes" if isinstance(ram, int) else "not available"
    gpu = hardware.get("gpu") or "none detected"
    if not metadata.get("passage_count"):
        run_scope = "No eligible corpus was available, so the encoder, index, and generator were not run."
    elif not metadata.get("base_question_count"):
        run_scope = "The document index was built, but no bilingual questions were available for retrieval evaluation or generation."
    else:
        run_scope = "The populated-corpus pipeline ran; per-stage measurements and any model errors are recorded in the result files."
    index_size_text = (
        f"The FAISS index used {metadata['index_bytes']:,} bytes and passage embeddings used {metadata['embedding_bytes']:,} bytes."
        if "index_bytes" in metadata and "embedding_bytes" in metadata else "No index size was measured."
    )
    course = f"""# Consolidated course report

## Project and SDG link

**Cross-Lingual RAG with Minority-Language Evidence Coverage** examines whether public-service question answering retrieves decisive English and Tamil evidence evenly enough to support grounded answers. The evaluation is relevant to SDG 10 (Reduced Inequalities) and SDG 16 (Peace, Justice and Strong Institutions) as a measurement question. No social or policy effect is claimed.

## Research question and design

The question, candidate approaches, chosen relevance-gated reservation selector, assumptions, and success criteria were approved in [`DESIGN.md`](../DESIGN.md). The chosen approach reserves up to *m* context slots per language among above-floor candidates, reduces *m* when reservations exceed K, fills remaining slots by similarity, and returns passages in relevance order. It never selects below-floor passages solely to meet a language quota.

## Assumptions

The complete assumption list from the approved design document follows. These are unresolved inputs or operating assumptions, not observed facts.

{assumptions_text}

## State of the art and novelty

{BACKGROUND}

## Data, provenance, labels, and verification

The data description and exact accepted source records are in [`data/DATASET.md`](../data/DATASET.md) and the generated `results/source_provenance.csv`. The candidate-source screening and exclusion rationale are in [`data/SOURCE_RESEARCH.md`](../data/SOURCE_RESEARCH.md). Candidate providers were screened, but none established all of item-level redistribution rights, aligned English/Tamil content, and reviewed Tamil text; the raw input area therefore remains empty. No questions, translations, support labels, or review decisions were fabricated. The labeling guide is in [`data/LABELING_GUIDE.md`](../data/LABELING_GUIDE.md). The annotation-agreement value is generated using scikit-learn from `double_annotations.jsonl`; no agreement is claimed without those annotations.

## Method and implementation

The configured primary retriever is multilingual-E5-small via Transformers with the model-required query/passage prefixes, masked-mean pooling, normalized vectors, cosine search via FAISS, top-N candidates, and paired top-K contexts. The alternate encoder is BGE-M3, whose dense representation uses the first-token ([CLS]) vector. The configured instruction model is [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) through Transformers; its model card reports support for 100+ languages, but Tamil answer quality is untested here. The generator receives only selected passage text and stable IDs; the prompt requests the query language, per-claim citations, and abstention when evidence is missing. Programmatic checks flag citations outside the context and unsupported citations. Baseline and coverage-aware methods share encoder, N, K, exact per-query context token count, prompt, decoding, ordering, and generator. The shared post-selection step trims trailing selected text/passages to match total context tokens.

The single rebuild entry point is `python -m xlrag.run --config config.yaml`. It records software/hardware details, corpus and index sizes, timings, question counts, retrieval contexts, generated answers when enabled, and pandas result tables. Fixed seeds and package pins are in `config.yaml` and `requirements-lock.txt`.

### Rebuild evidence for this report

The current raw-data rebuild took {elapsed_text}; its exact timestamp and environment are in `results/run_metadata.json`. That run found {metadata.get('source_count', 0)} eligible source records, {metadata.get('passage_count', 0)} passages, and {metadata.get('base_question_count', 0)} questions. The host reported {hardware.get('logical_cpu_count') or 'unknown'} logical CPUs, {ram_text} of RAM, GPU: {gpu}, and energy measurement: {metadata.get('energy_measurement', 'not available')}. {run_scope} {index_size_text} No API charges were incurred by this local run; no monetary cost estimate or energy use is claimed. Software versions are recorded in the same metadata file.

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

**Current run status: `{status}`.** A row count of zero or empty result table means not run; it is not evidence of zero performance. No held-out label or output has been inspected for tuning.

The exact run timestamp, model revisions, hardware, package versions, and elapsed time are recorded in `results/run_metadata.json`.

{_table(output_dir / 'baseline_gap.csv', 'Relevance-only development baseline gap by query and evidence language')}

{_table(output_dir / 'question_counts.csv', 'Question counts by split and language')}

{_table(output_dir / 'question_counts_by_stratum.csv', 'Question counts by evidence stratum')}

{_table(output_dir / 'metric_table.csv', 'Metric table and per-language/per-stratum breakdown')}

{_table(output_dir / 'worst_language.csv', 'Worst-language evidence recall and human answer correctness')}

{_table(output_dir / 'confidence_intervals.csv', 'Paired question-bootstrap confidence intervals')}

{_table(output_dir / 'paired_tests.csv', 'Paired tests with Holm correction')}

{_table(output_dir / 'dev_tradeoff.csv', 'Development-only average/worst-language trade-off')}

{_table(output_dir / 'ablation.csv', 'Encoder, floor, m, K, and paraphrase ablations')}

{_table(output_dir / 'annotation_agreement.csv', 'Double-annotation agreement')}

{_table(output_dir / 'verification_status.csv', 'Tamil verification status')}

The chart is [`results/tradeoff.png`](../results/tradeoff.png).

{_table(output_dir / 'case_studies.csv', 'Human-reviewed fluent, cited answers with missing Tamil evidence')}

{_table(output_dir / 'human_judgment_queue.csv', 'Human answer-review queue')}

{_table(output_dir / 'citation_checks.csv', 'Citation validity checks')}

{_table(output_dir / 'failures.csv', 'Failure records by language and cause')}

{_table(output_dir / 'latency.csv', 'Retrieval/generation latency and context tokens')}

{_table(output_dir / 'index_stats.csv', 'Index size, dimensions, build time, and retrieval latency')}

{_table(output_dir / 'source_provenance.csv', 'Document source provenance and licensing')}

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
"""
    (reports / "COURSE_REPORT.md").write_text(course, encoding="utf-8")

    manuscript = f"""# Manuscript draft

## Abstract

We propose a matched-budget evaluation of a relevance-gated language-coverage reranker for English-Tamil public-service retrieval-augmented generation. The selector reserves up to a tuned number of slots per language among candidates above a tuned relevance floor and fills remaining slots by relevance. It is compared with relevance-only selection while holding retrieval, generation, prompting, decoding, context-token budget, and ordering fixed. **This is a protocol and research prototype, not a completed empirical result:** current run status is `{status}`, and no outcome is claimed. Exact run statistics are stored in `results/run_metadata.json`; metric values and uncertainty are stored in the linked result tables.

## Introduction

Multilingual question answering may retrieve high-resource-language evidence while overlooking a decisive Tamil passage. A fluent answer can conceal this failure. We ask whether evidence coverage can be improved without selecting passages below a relevance floor, and whether answer correctness is preserved at the same retrieval budget. The intended relevance is to reducing language access disparities; no social impact is inferred from retrieval metrics alone.

## Related work

Multilingual dense encoders such as [E5](https://arxiv.org/abs/2402.05672) and [BGE-M3](https://arxiv.org/abs/2402.03216) support cross-language retrieval. [XRAG](https://aclanthology.org/2025.findings-emnlp.849/) evaluates cross-lingual retrieval-augmented generation, while multilingual retrieval-bias work ([Yang et al.](https://aclanthology.org/2024.mrl-1.23/)) and a directly relevant 2026 study ([All Languages Matter](https://aclanthology.org/2026.acl-long.338/)) analyze language disparities in retrieval and RAG reranking. [Fair exposure reranking](https://doi.org/10.1145/3626772.3657794) and [fair RAG](https://doi.org/10.1145/3731120.3744599) study relevance/exposure trade-offs. Relative to this literature, the proposed contribution is an English–Tamil public-service evaluation of a deterministic, relevance-floor-gated language reservation selector with support labels and answer/citation outcomes. It does not claim a first fair RAG reranker, algorithmic novelty, or an improvement before measurement.

## Method

The configured main encoder is `intfloat/multilingual-e5-small` with the model-required query/passage prefixes and normalized cosine search in FAISS. For each query, both methods retrieve the same top-N candidate pool. Relevance-only selects top K. Coverage-aware reserves up to *m* passages per language among candidates scoring at least the development-tuned floor, lowers *m* if reservations exceed K, then fills remaining slots by relevance. Both contexts are relevance ordered and share the configured maximum context-token budget. The generator is open-weight [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e), an instruction-following model whose card reports support for 100+ languages and Transformers use; Tamil answer quality has not been run or validated in this project. It receives only selected passages with IDs and is prompted to answer in the requested language, cite each factual claim, and abstain when unsupported. Citations are checked against context IDs. Source and passage labels, language verification, question splits, evaluation code, and config are versioned in the repository.

## Experiments

The primary evaluation holds out questions from a selected source while retaining all approved sources in the index. A secondary evaluation tunes on English development queries and tests Tamil queries. Metrics include evidence recall@K, full-evidence recall, worst-language recall/correctness, citation precision, abstention accuracy, off-target quota rate, context token counts, and latency. Human correctness judgments are required for answer correctness; no automatic judge is implemented. If one is added later, validation must be reported separately in each language. Paired question-cluster bootstrap intervals and paired tests with Holm correction are generated by code. Current tables: `results/baseline_gap.csv`, `results/metric_table.csv`, `results/worst_language.csv`, `results/confidence_intervals.csv`, and `results/paired_tests.csv`. Trade-off and ablation files are `results/dev_tradeoff.csv`, `results/ablation.csv`, and `results/tradeoff.png`.

## Limitations

No documents, translations, labels, reviewer records, model outputs, or human judgments are present in the current raw corpus. Therefore all empirical claims remain untested. Results from a small English-Tamil public-service set would not establish fairness across languages, populations, services, or settings. Model generation and reviewer agreement remain separate sources of uncertainty. See `reports/COURSE_REPORT.md` for feasibility and ethics discussion.
"""
    (reports / "MANUSCRIPT_DRAFT.md").write_text(manuscript, encoding="utf-8")

