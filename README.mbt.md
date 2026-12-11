# 虎迹 Pounce

**English** | [简体中文](README.zh-CN.md)

[![CI](https://github.com/duobei/pounce/actions/workflows/ci.yml/badge.svg)](https://github.com/duobei/pounce/actions/workflows/ci.yml)
[![mooncakes.io](https://img.shields.io/badge/mooncakes.io-duobei%2Fpounce-blue)](https://mooncakes.io/docs/duobei/pounce)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

**Traversal-Informed Graph Enhancement with Query-Adaptive Search (TIGER)** for Out-of-Distribution (OOD) vector search, implemented in **MoonBit Native** with optional C11 SIMD (`NEON` / `AVX2+FMA`), software prefetching, and POSIX `pthreads` acceleration.

Based on *TIGER: Traversal-Informed Graph Enhancement with Query-Adaptive Search for OOD Vector Queries* (PVLDB 2027 / [`arXiv:2612.08964`](https://arxiv.org/abs/2612.08964)).

---

## Features

- **Offline Traversal-Guided Augmentation (Algorithm 2)**: Replays historical OOD queries in batches, bridges tractable-to-intractable neighbors, and retains top-utility shortcuts (`s = p + g`) under strict per-node degree budget `M_add`.
- **Online Query-Adaptive Search (Algorithm 3)**: Initializes query-specific seeds via auxiliary historical graph `G_H` (Eq. 2), gates traversal with dynamic distance cutoff `rho_q` (Eq. 3), and terminates tail stagnation early (`W = max(1, floor(eta * ef))`).
- **Hardware-Accelerated Native Kernels**: Zero-dependency C11 `native-stub` with 4-way unrolled ARM NEON / x86 AVX2+FMA distance kernels and multi-threaded `pthreads` exact Top-K batch precomputation (`wasm` / `wasm-gc` / `js` fall back to 100% pure MoonBit).
- **Incremental Updates & `PNC` v2 Persistence**: Online `insert_base`, `ingest_history` / `ingest_history_auto`, and single-buffer checksummed binary `save` / `load` (backward-compatible with `PNC` v1).
- **Standard ANN Formats**: Streaming `.fvecs` / `.ivecs` loader (`max_vecs` prefix reads for multi-GiB Big-ANN datasets), `Recall@K`, and `rderr@K`.

---

## Package Architecture

```text
pounce/
├── moon.mod
├── moon.pkg                 # Root facade (`duobei/pounce`) re-exporting public API
├── pounce.mbt
├── pounce_test.mbt          # End-to-end integration tests
├── docs/design.md           # Algorithm spec, design decisions & pure-MoonBit roadmap
└── src/
    ├── heap/                # ScoredNode, MinHeap, MaxHeap, O(1)-reset SearchScratch
    ├── dist/                # Metric, PounceError, VectorStore, SIMD/pthreads native-stub
    ├── graph/               # AugmentedGraph (E + E+), HNSW build/insert, Algorithm 1
    ├── tiger/               # TigerConfig, TigerIndex, Algorithms 2 & 3, PNC v1/v2 persistence
    ├── bench/               # .fvecs/.ivecs I/O, synthetic OOD generator, Recall@K & rderr@K
    └── main/                # Benchmark CLI executable
```

---

## Quick Start

```bash
# Run all unit & integration tests (native backend)
moon test --target native

# Run the 12K x 128d OOD stress benchmark (release build with NEON / AVX2)
moon run src/main --target native --release

# Or evaluate on your own .fvecs / .ivecs dataset
moon run src/main --target native --release -- \
  --base base.fvecs --hist hist.fvecs --query query.fvecs --metric l2 --k 10
```

### Minimal Usage

```mbt nocheck
// Build, persist, incrementally update, and query (all fallible APIs raise `PounceError`)

///|
fn demo(
  base_store : @pounce.VectorStore,
  hist_store : @pounce.VectorStore,
  hist_gt : Array[Array[Int32]],
  new_base_vecs : @pounce.VectorStore,
  new_hist_vecs : @pounce.VectorStore,
  query : Array[Float],
) -> Array[@pounce.ScoredNode] raise @pounce.PounceError {
  let idx = @pounce.TigerIndex::build(
    base_store,
    hist_store,
    hist_gt,
    m_base=16,
    m_add=48,
    ef_con=200,
  )

  idx.save("/tmp/index.pnc2")
  let loaded = @pounce.TigerIndex::load("/tmp/index.pnc2")

  loaded.insert_base(new_base_vecs, ef_con=64)
  loaded.ingest_history_auto(new_hist_vecs, 25)

  let (base_scratch, hist_scratch) = loaded.new_scratches()
  loaded.search(query, 10, 64, base_scratch, hist_scratch)
}
```

---

## Stress Benchmark (Apple Silicon, ARM NEON, 128-dim OOD)

Scale: `N_base = 10,000 + 2,000 (incremental)`, `N_hist = 2,000 + 500 (incremental)`, `N_test = 200`, `dim = 128`, `32 clusters` + cross-modal shift (`m_base = 12`, `m_add = 24`, **5,000 sustained queries per `ef`**).

- **Exact GT (`2,000 × 10,000 × 128d`)**: `231.9 ms` (1T) → **`31.2 ms` (multi-thread, 7.42x)**
- **Initial build (`10k base + 2k hist`)**: **`677.4 ms`** (`120,000` base edges, `2,351` TIGER edges)
- **Persistence (`PNC2`, `6.95 MB`)**: save `31.4 ms`, disk cold-load **`19.3 ms`** (~360 MB/s)
- **Online Incremental Update**: `insert_base(+2,000)` = `140.4 ms`, `ingest_history_auto(+500)` = `52.1 ms`
- **Peak Memory Footprint (RSS)**: **`41.3 MB`** (entire run: **4.88 s**)

| `ef` | Base `R@10` | Base `NDC` | Base `QPS` (`us/q`) | TIGER `R@10` | TIGER `NDC` | TIGER `QPS` (`us/q`) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.166 | 298.3 | 48.5k (20.6) | **0.414** | 308.9 | **54.5k (18.3)** | **1.12x** (+2.5x recall) |
| 64 | 0.368 | 491.5 | 22.1k (45.2) | **0.476** | **378.0** | **39.5k (25.3)** | **1.78x** (+29% recall) |
| 128 | 0.535 | 670.0 | 11.9k (84.2) | 0.524 | **469.9** | **25.5k (39.2)** | **2.15x** |
| 256 | 0.628 | 781.5 | 7.3k (137.1) | **0.635** | **597.3** | **14.3k (70.0)** | **1.96x** (-23.6% NDC) |

---

## License

Apache-2.0
