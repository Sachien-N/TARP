# Course presentation outline

1. **Problem and SDG link:** How a fluent multilingual answer can hide missing Tamil evidence; frame this as a measured access-quality problem, not a demonstrated social impact.
2. **Research question and design decision:** Relevance-only baseline versus a relevance-gated language reservation at matched retrieval budget; show the predeclared success criteria.
3. **Dataset and annotation:** Public-service source provenance, redistribution terms, English/Tamil alignment, verification log, evidence strata, double annotation, and exclusions.
4. **System:** E5/BGE-M3 embeddings, normalized FAISS cosine retrieval, candidate floor, K context slots, Qwen3 generation, claim citations, and abstention.
5. **Evaluation and key results:** Present baseline language gap, average versus worst-language trade-off, paired intervals/tests, answer correctness, citations, abstentions, and verified-Tamil subgroup. Populate only from `results/` files.
6. **Failure cases and ablations:** Show a fluent answer missing decisive Tamil evidence, then floor/m/K/encoder/paraphrase checks and failure categories.
7. **Feasibility and limits:** Technical, economic, social, environmental, political, and demographic evidence; include compute, energy, licensing, reviewer coverage, and sample-size limits.
8. **Team contribution and next steps:** Use the completed contribution log and state what remains open.
