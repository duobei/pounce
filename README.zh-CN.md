# 虎迹 Pounce

[English](README.mbt.md) | **简体中文**

[![CI](https://github.com/duobei/pounce/actions/workflows/ci.yml/badge.svg)](https://github.com/duobei/pounce/actions/workflows/ci.yml)
[![mooncakes.io](https://img.shields.io/badge/mooncakes.io-duobei%2Fpounce-blue)](https://mooncakes.io/docs/duobei/pounce)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

面向 **OOD（分布外 / 跨模态）向量检索** 的 **TIGER**（*Traversal-Informed Graph Enhancement with Query-Adaptive Search*）引擎，采用 **MoonBit Native** 实现，并内置可选 C11 SIMD（`ARM NEON` / `x86 AVX2+FMA`）、软件预取与 POSIX `pthreads` 加速。

算法实现基于论文 *TIGER: Traversal-Informed Graph Enhancement with Query-Adaptive Search for OOD Vector Queries*（PVLDB 2027 / [`arXiv:2612.08964`](https://arxiv.org/abs/2612.08964)）。

---

## 核心特性

- **离线遍历引导图增强（Algorithm 2）**：按批次重放历史 OOD 查询，从易达近邻向难达近邻架设捷径边，并在严格节点度预算 `M_add` 下按效用分 `s = p + g` 动态淘汰。
- **在线查询自适应检索（Algorithm 3）**：通过辅助历史图 `G_H` 为每个查询动态选种（式 2），结合动态距离截断门槛 `rho_q`（式 3）与无进展早停窗口 `W = max(1, floor(eta * ef))` 消除末尾空转。
- **原生硬件加速**：零外部依赖的 C11 `native-stub`，提供 4 路展开 ARM NEON / x86 AVX2+FMA 批量预取距离内核与 `pthreads` 多核批量精确近邻预计算；`wasm` / `wasm-gc` / `js` 后端自动回退至 100% 纯 MoonBit。
- **在线增量更新 & `PNC` v2 持久化**：支持动态 `insert_base`、`ingest_history` / `ingest_history_auto`，以及单缓冲 FNV-1a 校验二进制落盘与秒级冷加载（向下兼容 `PNC` v1）。
- **标准 ANN 数据集支持**：支持 `.fvecs` / `.ivecs` 流式前缀读取（`max_vecs` 避免多 GB 大文件整文件读入）、`Recall@K` 与 `rderr@K` 评测。

---

## 模块结构

```text
pounce/
├── moon.mod
├── moon.pkg                 # 根包门面（duobei/pounce），统一导出公开 API
├── pounce.mbt
├── pounce_test.mbt          # 端到端集成测试
├── docs/design.md           # 算法规约、内存布局与纯 MoonBit 演进路线
└── src/
    ├── heap/                # ScoredNode、零分配 MinHeap / MaxHeap、O(1) stamp SearchScratch
    ├── dist/                # Metric、PounceError、VectorStore、C11 SIMD/pthreads native-stub
    ├── graph/               # AugmentedGraph（E + E+）、HNSW 底层建图/增量插点、Algorithm 1
    ├── tiger/               # TigerConfig、TigerIndex、Algorithms 2 & 3、PNC v1/v2 持久化
    ├── bench/               # .fvecs/.ivecs 流式读写、合成 OOD 生成器、Recall@K & rderr@K
    └── main/                # 压测与 .fvecs/.ivecs 评测 CLI
```

---

## 快速开始

```bash
# 添加依赖
moon add duobei/pounce

# 运行全部单测（Native 后端）
moon test --target native

# 运行内置 12K x 128d OOD 压测（Release + NEON / AVX2）
moon run src/main --target native --release

# 使用自己的 .fvecs / .ivecs 数据集评测
moon run src/main --target native --release -- \
  --base base.fvecs --hist hist.fvecs --query query.fvecs --metric l2 --k 10
```

### 最小使用示例

```mbt nocheck
// 构图、持久化、增量更新与自适应检索（所有可能失败的 API 均 raise `PounceError`）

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

## 压测数据（Apple Silicon, ARM NEON, 128d OOD）

规模：`N_base = 10,000 + 2,000（在线增量）`，`N_hist = 2,000 + 500（在线增量）`，`N_test = 200`，`dim = 128`，`32 clusters` + 跨模态偏移（`m_base = 12`，`m_add = 24`，每档持续压测 **5,000 次查询**）。

- **多核 Exact GT（`2,000 × 10,000 × 128d`）**：`231.9 ms`（单线程）→ **`31.2 ms`（多线程，7.42x）**
- **初始构图（`10k 底库 + 2k 历史`）**：**`677.4 ms`**（`120,000` 基础边，`2,351` TIGER 捷径边）
- **持久化（`PNC2`, `6.95 MB`）**：落盘 `31.4 ms`，磁盘冷加载 **`19.3 ms`**（~360 MB/s）
- **在线增量更新**：`insert_base(+2,000)` = `140.4 ms`，`ingest_history_auto(+500)` = `52.1 ms`
- **峰值内存占用（RSS）**：**`41.3 MB`**（全程耗时 **`4.88 s`**）

| `ef` | Base `R@10` | Base `NDC` | Base `QPS` (`us/q`) | TIGER `R@10` | TIGER `NDC` | TIGER `QPS` (`us/q`) | 加速比 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.166 | 298.3 | 48.5k (20.6) | **0.414** | 308.9 | **54.5k (18.3)** | **1.12x**（+2.5x 召回） |
| 64 | 0.368 | 491.5 | 22.1k (45.2) | **0.476** | **378.0** | **39.5k (25.3)** | **1.78x**（+29% 召回） |
| 128 | 0.535 | 670.0 | 11.9k (84.2) | 0.524 | **469.9** | **25.5k (39.2)** | **2.15x** |
| 256 | 0.628 | 781.5 | 7.3k (137.1) | **0.635** | **597.3** | **14.3k (70.0)** | **1.96x**（-23.6% NDC） |

---

## 开源协议

Apache-2.0
