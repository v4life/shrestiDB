# ShrestiDB Design Decisions & Trade-offs

This document summarizes the core systems trade-offs behind **ShrestiDB**, an embedded relational and vector database kernel written in Rust.

---

## 1. Learned Indexing: PGM over Static RMI

- **Choice:** Piecewise Geometric Model (PGM) index with bounded error $\epsilon = 64$, paired with a dynamic delta buffer for mutations.
- **Alternative:** Recursive Model Index (RMI) or traditional B+Tree.
- **Rationale:** Static RMIs achieve slightly lower point-lookup latency on immutable datasets (0.37 µs vs. 0.44 µs at 1M keys), but require full retraining on inserts. PGM's streaming convex-hull segmentation builds in linear time $O(N)$ and supports incremental updates via a small buffered log, keeping memory overhead ~4× smaller than a B+Tree while preserving $O(\log \epsilon)$ bounded search.

## 2. Vector Search: In-Memory HNSW + SIMD Intrinsics

- **Choice:** Hierarchical Navigable Small World (HNSW) proximity graphs with AVX2/NEON SIMD distance kernels (cosine, L2, dot product).
- **Alternative:** IVF-Flat or brute-force flat scan.
- **Rationale:** For embedded workloads where vectors fit in RAM, HNSW delivers sub-millisecond approximate nearest neighbor (ANN) recall (>95% at `ef_search = 64`) without requiring a separate clustering/training phase like IVF.

## 3. Concurrency Control: MVCC + Row-Level 2PL

- **Choice:** Multi-Version Concurrency Control (MVCC) for snapshot-isolated reads, combined with row-level Two-Phase Locking (2PL) for write-write conflict detection and a Write-Ahead Log (WAL) for durability.
- **Alternative:** Coarse-grained table locking or Optimistic Concurrency Control (OCC).
- **Rationale:** MVCC ensures readers never block writers, which is critical for mixed OLTP + vector-search workloads. Row-level 2PL avoids abort storms under contended updates.

## 4. Adaptive Garbage Collection

- **Choice:** Online linear regression tracking transaction commit rate and version-chain length to trigger background MVCC tuple reclamation.
- **Alternative:** Fixed-interval `VACUUM` sweeps.
- **Rationale:** Fixed-interval sweeps either waste CPU during idle periods or fall behind during write bursts, causing memory bloat. Predicting bloat growth keeps tail read latency stable.

## 5. Hosted Studio Sandboxing

- **Choice:** Per-visitor ephemeral in-memory `QueryExecutor` instances keyed by a `shresti_session` cookie (30-minute idle TTL), combined with per-IP sliding-window rate limiting and `SHRESTIDB_DEMO_MODE` DDL guards.
- **Alternative:** Shared persistent WAL across all public visitors.
- **Rationale:** A shared database on a public URL allows any visitor to mutate or corrupt state for others. Ephemeral per-session executors give every visitor an isolated sandbox seeded with sample tables (`accounts`, `products`, `orders`) with zero cross-user interference.
