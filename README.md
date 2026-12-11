# Cross-Lingual RAG with Minority-Language Evidence Coverage

Research prototype for CSI3901 Technical Answers for Real World Problems (TARP). It tests whether a relevance-gated Tamil/English coverage reranker improves evidence recall and answer quality at the same candidate set, passage limit, context-token budget, generator, prompt, decoding, and output order as relevance-only selection.

## Google Colab

[Open the self-contained Colab notebook](https://colab.research.google.com/github/Sachien-N/TARP/blob/main/notebooks/cross_lingual_rag_colab.ipynb). It includes the project modules, tests, pinned dependencies, configuration, and run guide. Run all cells top to bottom; leave Drive disabled for the empty starter run, or enable Drive and provide the approved files described in [`data/raw/README.md`](data/raw/README.md).

For detailed setup steps, expected outputs, and the path for running with reviewed data, see [`RUN_GUIDE.md`](RUN_GUIDE.md).

## Current research-data status

The raw corpus starter files are empty. No public-service documents, translations, questions, labels, reviewer decisions, or human judgments were provided. The code and tests are implemented, but the current result package must report experiments as not run. The test fixtures are artificial unit examples and never enter the research dataset.

## Setup

Use Python 3.11–3.13. The project uses exact dependency versions in `requirements-lock.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install --no-build-isolation --no-deps -e .
```

Model weights are downloaded by Hugging Face on the first real corpus run. The default generation model is Qwen3-1.7B; it needs enough local RAM/VRAM to load. No API service is used. The latest smoke-run hardware record is in `results/run_metadata.json` (20 logical CPUs, about 15.6 GiB RAM, and no detected GPU); hardware, software, and elapsed time are refreshed by each run. Energy use was unavailable to measure.

## Populate the corpus

Follow [`data/raw/README.md`](data/raw/README.md), [`data/DATASET.md`](data/DATASET.md), [`data/SOURCE_RESEARCH.md`](data/SOURCE_RESEARCH.md), and [`data/LABELING_GUIDE.md`](data/LABELING_GUIDE.md). Include only redistribution-permitted, non-personal public-service text. `sources.jsonl` records source and license URLs, exact license, provider, and access date. A Tamil verification log row is required for each Tamil source, question, and gold answer. Never enter a verified status without an actual fluent reviewer, date, and decision.

Chunk IDs are stable: `{source_id}__{language}__p{chunk_index:05d}`. Chunk size is in whitespace words and is declared in `config.yaml`. Evidence labels refer to `(source_id, language, chunk_index)` so chunk IDs can be rebuilt from raw text. Questions and labels carry `train`, `dev`, or `test` splits. The primary source ID must be selected in `config.yaml` before inspecting its test labels/results.

## Rebuild all datasets, index, results, and reports

From the repository root, run:

```powershell
python -m xlrag.run --config config.yaml
```

The command rebuilds passage chunks, Hugging Face `DatasetDict` files, normalized cosine FAISS index, dev-tuned selection lock, test predictions when the source holdout is configured, pandas metric/CI/test/ablation tables, trade-off plot, run metadata, course report, and manuscript. It overwrites the generated `results/` directory only. It does not change `data/raw/`.

After predictions are generated, review `results/human_judgment_queue.csv` using [`data/HUMAN_EVALUATION_GUIDE.md`](data/HUMAN_EVALUATION_GUIDE.md), add reviewed rows to `data/raw/human_judgments.jsonl`, then rerun the same command to include answer-correctness results.

With the current empty starter data, the command creates an explicit `not_run_no_licensed_raw_corpus` result status and empty result tables. It does not download models or invent metrics. Once real raw data are added, a complete evaluation run requires model downloads and enough compute for E5, Qwen3-1.7B, and (for the BGE-M3 ablation) BGE-M3.

## Run tests

```powershell
python -m pytest
```

Tests exercise selector constraints and citations with local toy fixtures. They do not constitute research results or validate model quality.

## Repository map

- `DESIGN.md` — approved design, alternatives, assumptions, and predeclared success criteria.
- `src/xlrag/` — data validation, chunking, Hugging Face export, E5/BGE-compatible dense encoder, FAISS retrieval, selection, generation, evaluation, and reporting.
- `config.yaml`, `requirements-lock.txt`, `pyproject.toml` — experiment configuration and pinned software stack.
- `data/raw/` — empty raw-input schemas; no fabricated examples.
- `data/DATASET.md`, `data/SOURCE_RESEARCH.md`, `data/LABELING_GUIDE.md` — provenance, screened source candidates, and annotation protocol.
- `results/` — generated outputs; every empirical metric is computed from question-level rows.
- `reports/` — consolidated course report and manuscript draft, rewritten by the rebuild command.
- `CONTRIBUTIONS.md`, `MILESTONES.md`, `PRESENTATION_OUTLINE.md` — course deliverables.

## Method and checked sources

The main retriever is `intfloat/multilingual-e5-small` using `query: ` and `passage: ` prefixes; the ablation encoder is BGE-M3. The instruction model is `Qwen/Qwen3-1.7B`. All three Hugging Face model revisions are pinned in `config.yaml`; each run records those revisions. Source references checked during design are listed in `DESIGN.md`. See the source-level GODL-India terms at [data.gov.in](https://data.gov.in/Godl); item-level eligibility and attribution still require review.

The course report distinguishes retrieval metrics from human answer correctness, reports verified and unverified Tamil evidence separately, and makes no language-level claim below the predeclared question minimum. No impact, licensing, or model-performance conclusion should be presented beyond evidence recorded in `results/`.
