# 虎迹 / Pounce

**面向分布外（OOD）与跨模态向量检索的原生图索引引擎（MoonBit Native）。**

> Traversal-informed graph enhancement & query-adaptive search for OOD vector queries in MoonBit — inspired by **TIGER** ([arXiv:2612.08964](https://arxiv.org/pdf/2612.08964)).

---

## 为什么叫「虎迹 / Pounce」？

- **虎迹（循迹修桥）**：传统图索引（如 HNSW）只按底库向量几何距离连边，在跨模态（文搜图/视频）或短问搜长文等 OOD 场景下容易在孤岛间迷路。虎迹通过回放历史查询的真实遍历路径，识别易达与难达近邻，并按真实效用（被提议次数 $p$ + 实际命中遍历次数 $g$）只保留真正有人走的捷径边。
- **Pounce（纵身一扑）**：线上来新查询时，不再从全局固定入口逐层硬爬，而是先在历史查询小图 $G_H$ 中找到最相似的 $m$ 条历史查询，直接借它们的近邻集合作为起跳种子空降目标区域，并配合动态距离截断 $\rho_q$ 与无进展早停窗口 $W$ 减少末尾空转。

## 设计与路线图

完整架构、扁平内存布局、3 个核心算法精确规约与分阶段实施计划见：[docs/design.md](docs/design.md)。

- **Phase 1（规划中）**：纯 MoonBit Native MVP（扁平 `VectorStore`、HNSW 底层底图 $G_0$、TIGER 分批回放建图 + 效用选边、查询自适应搜索、合成 OOD 基准评测 `Recall@K` / `QPS` / `NDC`）
- **Phase 2（规划中）**：C `native-stub` ARM NEON / AVX2 SIMD 距离内核与二进制索引持久化
- **Phase 3（规划中）**：多核并行回放建图与增量动态更新

## 快速验证

```bash
moon check --target native
moon test --target native
```

## 许可

[Apache-2.0](LICENSE)
