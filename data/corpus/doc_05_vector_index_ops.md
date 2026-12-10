# Vector Search & Embedding Index Operations

## Index Architecture & HNSW Parameters
The semantic search service indexes document chunk embeddings (`768` dimensions, L2-normalized) using Hierarchical Navigable Small World (HNSW) graphs in Qdrant.

- **Construction parameter `M = 32`**: Controls maximum bi-directional links per node. Higher `M` improves recall on dense clusters at the cost of ~1.4x memory overhead.
- **Construction parameter `ef_construct = 200`**: Graph build beam width; higher values produce cleaner neighborhood graphs during ingestion.
- **Query parameter `ef_search = 64` (default)**: Runtime beam width. Increasing `ef_search` to `128` raises Recall@10 from `0.91` to `0.97` while adding roughly `4 ms` p99 query latency.

## Quantization & Memory Trade-offs
Collections exceeding 20 million vectors enable **scalar quantization (`int8`)** with `oversampling = 2.0` and exact `rescore = true` against original `float32` vectors stored on disk. This reduces RAM footprint by ~70% with less than `0.5%` drop in nDCG@10.

## Zero-Downtime Re-Indexing
Whenever the embedding model version changes (for example, migrating from `bge-base-v1.5` to `bge-large-v1.5`), embeddings from old and new models are incompatible in the same vector space:

1. Provision a new versioned collection (`kb_chunks_v2`).
2. Dual-write live document updates to both `v1` and `v2` during backfill.
3. Run offline shadow evaluation (`Recall@5 >= 0.90` gate) on `kb_chunks_v2`.
4. Atomically flip the read alias `kb_chunks_active` from `v1` to `v2`, retaining `v1` for 72 hours for instant rollback.

## Hybrid Retrieval Scoring
Pure dense vector search frequently misses exact error codes, SKUs, and acronyms (`ERR_CONN_POOL`, `RS256`). Production queries fuse sparse BM25 scores and dense cosine scores using **Reciprocal Rank Fusion (RRF)** with smoothing constant `k = 60`.
