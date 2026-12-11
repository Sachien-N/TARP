"""Build the self-contained Google Colab notebook from the project sources."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "cross_lingual_rag_colab.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


cells = [
    markdown(
        """# Cross-Lingual RAG with Minority-Language Evidence Coverage

## Google Colab run guide

This notebook contains the project code, tests, pinned dependencies, and configuration. You do not need to clone the repository to run it.

1. Open this notebook in Google Colab. For an optional GPU, choose **Runtime → Change runtime type → T4 GPU** before running all cells. CPU also works but model inference can be slow.
2. Run the cells from top to bottom. The dependency installation may take several minutes.
3. To run with the current repository contents, leave `USE_GOOGLE_DRIVE = False`. The pipeline will create the Hugging Face dataset schemas and report `not_run_no_licensed_raw_corpus`, because no research documents or annotations are included.
4. To run the experiment, put the approved input files described in `data/raw/README.md` into `MyDrive/TARP/data/raw/`, set `USE_GOOGLE_DRIVE = True`, and set `PRIMARY_HOLDOUT_SOURCE_ID` in the configuration cell to the appropriate source ID. Then run all cells again. The data must have redistribution permission, no personal data, and actual fluent Tamil review records.
5. When Drive is enabled, the notebook copies generated `results/` to `MyDrive/TARP/colab_results/`.

The notebook never invents source documents, translations, labels, reviewer decisions, or results. First model downloads can require several gigabytes of free storage. The current default run does not download models because its corpus is empty.

Repository guide: [README](https://github.com/Sachien-N/TARP/blob/main/README.md) · [step-by-step run guide](https://github.com/Sachien-N/TARP/blob/main/RUN_GUIDE.md) · [source data requirements](https://github.com/Sachien-N/TARP/blob/main/data/raw/README.md) · [approved design and assumptions](https://github.com/Sachien-N/TARP/blob/main/DESIGN.md)
"""
    ),
    code(
        """from pathlib import Path
import os

PROJECT_DIR = Path("/content/TARP")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT_DIR)
for folder in ("src/xlrag", "tests", "data/raw", "notebooks"):
    (PROJECT_DIR / folder).mkdir(parents=True, exist_ok=True)
print(f"Project directory: {PROJECT_DIR}")
"""
    ),
]


def writefile_cell(relative_path: str) -> dict:
    source_path = ROOT / relative_path
    source_text = source_path.read_text(encoding="utf-8")
    normalized_path = relative_path.replace("\\", "/")
    body = f"%%writefile {normalized_path}\n{source_text}"
    return code(body)


for relative_path in [
    "requirements-lock.txt",
    "config.yaml",
    "src/xlrag/__init__.py",
    "src/xlrag/context.py",
    "src/xlrag/data.py",
    "src/xlrag/evaluation.py",
    "src/xlrag/generation.py",
    "src/xlrag/reporting.py",
    "src/xlrag/retrieval.py",
    "src/xlrag/run.py",
    "src/xlrag/selection.py",
    "data/raw/README.md",
    "data/raw/sources.jsonl",
    "data/raw/questions.jsonl",
    "data/raw/labels.jsonl",
    "data/raw/verification_log.jsonl",
    "data/raw/double_annotations.jsonl",
    "data/raw/human_judgments.jsonl",
    "data/DATASET.md",
    "data/LABELING_GUIDE.md",
    "data/HUMAN_EVALUATION_GUIDE.md",
    "tests/test_citations.py",
    "tests/test_context.py",
    "tests/test_evaluation.py",
    "tests/test_retrieval_pooling.py",
    "tests/test_selection.py",
]:
    cells.append(writefile_cell(relative_path))

cells.extend(
    [
        markdown(
            """## Colab options

Set these before the test and rebuild cells. Keep the holdout source ID empty only for the empty-corpus smoke run. For the actual experiment, set it to the approved `source_id` whose questions are assigned to the test split.
"""
        ),
        code(
            """USE_GOOGLE_DRIVE = False
DRIVE_RAW_DIR = Path("/content/drive/MyDrive/TARP/data/raw")
DRIVE_RESULTS_DIR = Path("/content/drive/MyDrive/TARP/colab_results")
PRIMARY_HOLDOUT_SOURCE_ID = ""  # Fill in for the primary source holdout.
"""
        ),
        markdown("## Install the pinned environment\n\nRun this cell once per fresh Colab runtime."),
        code("""%pip install -q -r requirements-lock.txt
"""),
        markdown(
            """## Prepare input data

Leave Drive disabled to run the empty starter project. For real data, create `MyDrive/TARP/data/raw/` and place the required JSONL annotation files plus redistribution-cleared `.txt`, `.md`, or text-based `.pdf` documents there. The input guide written above lists each required field. Scanned PDF OCR is not run.
"""
        ),
        code(
            """if USE_GOOGLE_DRIVE:
    from google.colab import drive
    import shutil

    drive.mount("/content/drive")
    if DRIVE_RAW_DIR.exists():
        shutil.copytree(DRIVE_RAW_DIR, PROJECT_DIR / "data/raw", dirs_exist_ok=True)
        print(f"Copied input files from {DRIVE_RAW_DIR}")
    else:
        print(f"No input folder found at {DRIVE_RAW_DIR}; the starter data remain empty.")

cfg_path = PROJECT_DIR / "config.yaml"
if PRIMARY_HOLDOUT_SOURCE_ID:
    import yaml

    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["evaluation"]["primary_holdout_source_id"] = PRIMARY_HOLDOUT_SOURCE_ID
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Configured primary holdout source: {PRIMARY_HOLDOUT_SOURCE_ID}")
"""
        ),
        markdown("## Run the tests\n\nThese check the selector, context budget, encoder pooling rules, and citation validation."),
        code(
            """import os
import subprocess
import sys

env = os.environ.copy()
env["PYTHONPATH"] = str(PROJECT_DIR / "src")
subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=PROJECT_DIR, env=env, check=True)
"""
        ),
        markdown(
            """## Rebuild the index and results

The pipeline reads only the raw files in `data/raw/`. If the corpus is empty, it produces the explicit not-run status and does not download model weights. If approved documents and labeled questions are present, it builds the FAISS index, generates the configured evaluations, and writes the pandas tables and report files.
"""
        ),
        code(
            """env = os.environ.copy()
env["PYTHONPATH"] = str(PROJECT_DIR / "src")
subprocess.run(
    [sys.executable, "-m", "xlrag.run", "--config", "config.yaml"],
    cwd=PROJECT_DIR,
    env=env,
    check=True,
)
"""
        ),
        code(
            """import json
metadata = json.loads((PROJECT_DIR / "results/run_metadata.json").read_text(encoding="utf-8"))
print("Status:", metadata["status"])
print("Sources:", metadata.get("source_count", 0))
print("Passages:", metadata.get("passage_count", 0))
print("Questions:", metadata.get("base_question_count", 0))
"""
        ),
        markdown("## Save results to Drive (optional)\n\nIf Google Drive is enabled, this copies generated outputs to the persistent folder."),
        code(
            """if USE_GOOGLE_DRIVE:
    import shutil

    shutil.copytree(PROJECT_DIR / "results", DRIVE_RESULTS_DIR, dirs_exist_ok=True)
    print(f"Saved results to {DRIVE_RESULTS_DIR}")
else:
    print("Drive saving is disabled. Download files from /content/TARP/results before closing the runtime.")
"""
        ),
        markdown(
            """## Reading the output

- `results/run_metadata.json` records the run status, selected settings, hardware, software versions, and elapsed time.
- `results/baseline_gap.csv` measures the relevance-only evidence recall gap on development questions.
- `results/metric_table.csv`, `worst_language.csv`, `confidence_intervals.csv`, and `paired_tests.csv` contain evaluation summaries when eligible labeled data exist.
- `results/human_judgment_queue.csv` is for fluent reviewers to judge generated answers; it is not itself a correctness result.
- `reports/COURSE_REPORT.md` and `reports/MANUSCRIPT_DRAFT.md` are regenerated from the run outputs.

Empty tables mean the corresponding experiment was not run. Do not report them as zero performance.
"""
        ),
    ]
)

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {"name": OUTPUT.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {OUTPUT} with {len(cells)} cells")
