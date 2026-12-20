# 0002: Metadata Vector Index (`vector_index.py`)

- **Date:** 2026-12-21
- **Context:** User is an absolute beginner in Python and AI, exploring `src/gemini_vector_poc/vector_index.py`.
- **Key Insight Taught:** `MetadataVectorIndex` stores embedded `DocumentChunk` items, pre-filters them by metadata (`department`, `year`, `access_level`) before calling the embedding API for the query, and ranks matching candidates by `cosine_similarity` to return `top_k` results.
- **Artifacts Created/Updated:**
  - `lessons/0002-vector-index.html`
  - `reference/embedding-glossary.html`
