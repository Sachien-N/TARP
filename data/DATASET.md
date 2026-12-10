# Dataset description

## Current status

The repository contains no raw source documents, questions, support labels, double annotations, or human answer judgments yet. The empty JSONL starter files are schemas only. No empirical dataset is claimed, and no Tamil text is marked verified.

## Required provenance

The selection rationale is to focus on Government of India/Tamil Nadu public-service material with aligned English and Tamil versions, because it matches the intended citizen-information setting and permits language-specific evidence checks. GODL-India permits reuse, adaptation, publication, and translation with attribution for eligible shareable data, but portal membership does not automatically license every attachment; each item needs an item-level eligibility check. The screening of three candidate providers and the exclusion reasons are recorded in [`SOURCE_RESEARCH.md`](SOURCE_RESEARCH.md). No qualifying pair with established redistribution rights and a completed Tamil verification record is included in this run, so the raw input area remains empty until sources and fluent Tamil review are complete.

Attribution in generated tables includes source provider/title/URL, license, and access date. UTF-8 text and text-based PDFs are accepted; pinned pypdf extracts selectable PDF text, while scanned-page OCR is not run. The extraction method and PDF page count are recorded. No personal information, government logos, or third-party content may be included. Preserve links and content hashes for source snapshots as part of a populated release.

## Records and splits

- **Passages:** Stable IDs `{source_id}__{language}__p{chunk_index:05d}`. Chunk size and overlap are in `config.yaml`; split on whitespace words. The index corpus is exported as a Hugging Face `DatasetDict` under the explicit `corpus` key because every approved source remains indexed for retrieval.
- **Questions:** One bilingual row per base question; train/dev/test is explicit. At evaluation time, English and Tamil query variants are expanded into separate examples.
- **Evidence labels:** Supporting passage IDs and evidence-language set are exported to an explicit train/dev/test `DatasetDict`.
- **Verification:** `verification_log.jsonl` records reviewer, date, and decision for each Tamil document, question, and gold answer text. Verified and unverified Tamil evidence are reported separately. Empty verification records are not accepted as verified.
- **Double annotation:** A question-passage subset stores each annotator’s binary support decision; Cohen’s kappa is computed with scikit-learn.

The data pipeline does not create translations or labels. Team-authored Tamil text must stay `unverified` until a fluent reviewer checks it.
