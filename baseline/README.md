# Frozen Baseline RAG Pipeline

This package (`baseline/`) is a frozen copy of the original RAG pipeline preserved from the `backup-original-rag` branch.

## Purpose
- Serves as the **control baseline** for Phase 8 statistical comparison against the upgraded Agentic RAG system.
- **Do not modify** its retrieval logic, whole-text chunking (`1000`/`200`), or prompt template.

## Differences from `backup-original-rag:utils/*`
1. Package imports updated from `utils.*` to `baseline.*`.
2. Storage directory changed from `vectorstore/` to `vectorstore_baseline/` (preserving the original `pickle` format `chunks.pkl` so it never collides with the new JSON `vectorstore/chunks.json` format).
3. `baseline/rag_pipeline.py` normalizes `response.content` with `generation.llm.extract_text` so answers are always plain strings.
