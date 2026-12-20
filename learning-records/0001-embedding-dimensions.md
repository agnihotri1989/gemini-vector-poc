# 0001: Embedding Dimensions (`EMBEDDING_DIM = 768`)

- **Date:** 2026-12-21
- **Context:** User is an absolute beginner in Python and AI, exploring `src/gemini_vector_poc/embedder.py`.
- **Key Insight Taught:** `EMBEDDING_DIM` defines the length of the `list[float]` vector returned by `gemini-embedding-001`. Choosing `768` instead of the default `3072` reduces storage by 4x while preserving meaning via Matryoshka Representation Learning (MRL).
- **Artifacts Created:**
  - `lessons/0001-embedding-dim-768.html`
  - `reference/embedding-glossary.html`
  - `assets/style.css`
