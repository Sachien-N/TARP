# Step-by-step Google Colab run guide

This project is packaged as a self-contained notebook. The notebook writes the project modules, tests, configuration, and empty raw-data templates into its Colab runtime, installs pinned dependencies, runs the tests, then rebuilds the datasets, index, and result files.

## Option A: Open the published notebook

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/Sachien-N/TARP/blob/main/notebooks/cross_lingual_rag_colab.ipynb).
2. Sign in to Google if prompted, then choose **Connect**. For GPU execution, select **Runtime → Change runtime type → T4 GPU** first. The default empty-data run does not need a GPU.
3. In the **Colab options** cell, leave `USE_GOOGLE_DRIVE = False` for the starter run. Leave `PRIMARY_HOLDOUT_SOURCE_ID = ""` for that run.
4. Choose **Runtime → Run all** and approve the notebook prompts. The install cell may take several minutes.
5. Read the printed status. Since this repository intentionally has no research documents or annotations, the expected status is `not_run_no_licensed_raw_corpus`. This confirms the pipeline ran; it is not an experiment result and does not download the models.
6. Find generated files under `/content/TARP/results/` and reports under `/content/TARP/reports/`. Download them before the Colab runtime closes, or use the optional Drive output cell described below.

## Option B: Run the notebook from this ZIP

1. Download and extract `TARP_Colab_Project.zip` on your computer.
2. In Colab, choose **File → Upload notebook** and select `TARP/notebooks/cross_lingual_rag_colab.ipynb` from the extracted folder.
3. Follow steps 2–6 above.

The notebook is self-contained, so it does not need the remaining extracted files in the Colab session. They are included in the ZIP for review, local development, and course submission.

## Run the experiment with approved data

The current package has empty starter files, not a labeled dataset. Do not interpret empty metric tables as zero performance. To run the research experiment:

1. Collect only public-service documents whose item-level terms permit redistribution. Do not include personal data. Record provenance, exact license, source URL, and access date.
2. Prepare each file listed in [`data/raw/README.md`](data/raw/README.md): `sources.jsonl`, `verification_log.jsonl`, `questions.jsonl`, `labels.jsonl`, `double_annotations.jsonl`, and `human_judgments.jsonl`. Start with the schemas and labeling rules in `data/raw/README.md`, `data/DATASET.md`, and `data/LABELING_GUIDE.md`.
3. Write every question and gold answer in English and Tamil. Have a fluent Tamil reviewer check Tamil source text, questions, and gold answers; record the real reviewer, date, and decision. Keep unchecked text marked unverified.
4. Assign explicit `train`, `dev`, and `test` splits. For the primary source holdout, put every question from the selected source in `test`. Use only development questions to select the coverage parameters.
5. Upload the prepared files and their referenced documents to `MyDrive/TARP/data/raw/` in Google Drive. The paths in `sources.jsonl` must be relative to that `data/raw` folder.
6. In the notebook's **Colab options** cell, set `USE_GOOGLE_DRIVE = True` and set `PRIMARY_HOLDOUT_SOURCE_ID` to the held-out source's exact `source_id`.
7. Run all notebook cells from the top. The notebook mounts Drive, copies the inputs, runs the tests, and executes `python -m xlrag.run --config config.yaml`. First real runs download the configured embedding and generation models and may require substantial disk, RAM, and GPU time.
8. Results are written to `/content/TARP/results/` and copied to `MyDrive/TARP/colab_results/`. Review `run_metadata.json` first; only report metrics that exist in the generated result files. Empty or missing tables mean a measurement was not run.

## What the run produces

When eligible licensed documents and annotations are present, the pipeline rebuilds passage chunks, Hugging Face datasets, a normalized cosine FAISS index, development-tuned selection settings, evaluation tables, confidence intervals, paired tests, ablations, a trade-off plot, metadata, and refreshed course/manuscript reports. Answer correctness requires reviewed rows in `human_judgments.jsonl`; the generated judgment queue is not itself a correctness score.

The notebook runs the included unit tests before the pipeline. The tests check selection, context limits, retrieval pooling, metric calculations, and citation validation. They do not establish model quality or replace Tamil review.
