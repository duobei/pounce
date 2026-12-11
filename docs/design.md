# TIGER 实现设计文档（MoonBit Native 路线）

> **论文来源**：*TIGER: Traversal-Informed Graph Enhancement with Query-Adaptive Search for OOD Vector Queries*  
> **作者**：Junyao Wang, Xirui Liu, Chen Feng, Panagiotis Karras, Jieming Shi（PVLDB 2027 / `arXiv:2612.08964v1`）  
> **论文 PDF**：https://arxiv.org/pdf/2612.08964 ｜ **官方参考仓库**：https://github.com/wjy-yy/TIGER  
> **目标语言**：MoonBit（Native 后端 + C SIMD `native-stub` 可选加速）

---

## 1. 系统总览与架构

TIGER 在任意底层图索引 $G_0$（论文采用 HNSW 底层单层图）之上，分**离线增强**与**在线自适应搜索**两条链路，专门解决 OOD（分布外 / 跨模态）向量检索中“近邻分散、路径难通、末尾空转”的痛点：

```mermaid
flowchart LR
    subgraph Offline["离线建图阶段"]
        D["底库向量 D (N x d)"] --> G0["构建基础图 G0 (HNSW 底层)"]
        H["历史查询 H + 精确近邻 NN_k(h)"] --> GH["构建历史查询小图 G_H"]
        G0 --> Replay["分批小宽度回放 (ef_sim)"]
        H --> Replay
        Replay --> Bridge["易达 V_h -> 难达 U_h 提议捷径边"]
        Bridge --> Select["效用淘汰 s = p + g (上限 M_add)"]
        Select --> Gplus["增强图 G+ = (V, E U E+)"]
    end

    subgraph Online["在线查询阶段"]
        Q["新查询向量 q"] --> SearchGH["查 G_H 得 Top-m 历史查询 S(q)"]
        GH --> SearchGH
        SearchGH --> Seed["合并近邻得候选池 P(q), 截选前 l 个种子 P_l(q)"]
        Seed --> Cutoff["计算动态距离门槛 rho_q 与早停窗口 W"]
        Cutoff --> Beam["在 G+ 上执行剪枝 + 早停 Beam Search"]
        Gplus --> Beam
        Beam --> TopK["返回 Top-K 结果"]
    end
```

---

## 2. 论文默认超参数表

| 参数 | 含义 | 论文默认值 | 调参说明 |
| :--- | :--- | :--- | :--- |
| $M$ | 基础图 $G_0$ 最大出度 | `16` | HNSW 底层默认 |
| $ef_{\text{con}}$ | 基础图 $G_0$ 建图搜索宽度 | `500` | 越高底图质量越好 |
| $M_{\text{add}}$ | 每个节点允许**新增**的 TIGER 出边上限 | `48` | 控制索引膨胀与扫描开销 |
| $ef_{\text{sim}}$ | 离线回放模拟搜索宽度 | `50`（MainSearch 为 `30`） | 刻意设小以区分易达/难达近邻 |
| Batch Size | 离线历史查询分批大小 | `200,000` | 小规模实验可按总历史量切 5–10 批 |
| $M_H, ef_{\text{con},H}$ | 历史查询小图 $G_H$ 参数 | `16`, `50` | 只需轻量粗检索 |
| $m, ef_H$ | 在线查 $G_H$ 取相似历史查询数与宽度 | `m = 5`, `ef_H = 10` | 开销极小（占总耗时极少比例） |
| $\beta$ | 初始种子池缩放系数 | `0.6` | 用于 $\ell = \min(\lvert P(q)\rvert, \max(K, \lfloor \beta\sqrt{K\cdot ef}\rfloor))$ |
| $\eta$ | 无进展早停窗口比例 | `0.15` | 用于 $W = \max(1, \lfloor \eta \cdot ef \rfloor)$ |

---

## 3. 核心数据结构与内存布局（面向 MoonBit Native）

为了保证缓存局部性、避免 GC 抖动和指针追踪，所有核心结构均采用**扁平定长数组**：

### 3.1 向量存储 (`VectorStore`)
- `n: Int`, `dim: Int`
- `data: FixedArray[Float]`（长度 `n * dim`，第 `i` 个向量位于切片 `[i*dim, (i+1)*dim)`）
- 支持 3 种距离函数 $\delta(a, b)$：
  - **L2 平方距离**（比较排序等价于欧氏距离，省 `sqrt`）
  - **内积距离**：$1 - \langle a, b\rangle$ 或 $-\langle a, b\rangle$
  - **余弦距离**：入库前先做 L2 归一化，在线退化为 $1 - \langle a, b\rangle$

### 3.2 图结构 (`AugmentedGraph`)
- **基础边 $E$（只读）**：扁平定长槽 `base_edges: FixedArray[Int]`（`n * M`）+ `base_deg: FixedArray[Int]`（长度 `n`），离线增强阶段**绝不修改**原始边。
- **新增边 $E^+$（动态淘汰）**：扁平定长槽 `add_edges: FixedArray[Int]`（`n * M_add`）+ `add_deg: FixedArray[Int]`（长度 `n`）+ `add_batch: FixedArray[Int]`（记录每条新增边的插入批次号 $b$，用于同分淘汰）。
- **边效用表（仅离线建图期使用，建完可释放）**：
  - 键：`edge_key(u, x) = (u.to_int64() << 32) | x.to_int64()`
  - 值：`{ p: Int, g: Int }`（提议次数 `p` 与命中遍历次数 `g`；**注意：边被淘汰后不重置 `p`/`g`**，后续再次被提议时继续累加）。

### 3.3 搜索工作区 (`SearchScratch`，跨查询复用零分配)
- `visited_stamp: FixedArray[Int]`（长度 `n`）+ `cur_stamp: Int`：每次查询只需 `cur_stamp += 1`，**无需 $O(N)$ 清零 bitset**（仅在溢出 `Int.max_value` 时清零）。
- `cand_heap`：最小堆（按距离从小到大弹出当前最近待扩展点 $u$）。
- `res_heap`：最大堆（维护当前最优 `ef` 个候选，堆顶即当前第 `ef` 近的距离 $\max_{x\in R}\delta(q, x)$）。

---

## 4. 三个核心算法精确规约

### 4.1 Algorithm 1：基础 Beam Search
输入：图 $G=(V, E)$、查询 $q$、入口 $ep$、搜索宽度 $ef$、返回数 $K$。
1. 计算 $\delta(q, ep)$，标记 `visited[ep] = cur_stamp`；将 `(dist, ep)` 放入 `C`（最小堆）与 `R`（最大堆）。
2. 当 `C` 非空：
   - 弹出 `C` 中距离最小的点 $u$；
   - 若 `|R| >= ef` 且 $\delta(q, u) > \text{peek\_max}(R)$，则 `break`；
   - 遍历 $u$ 的每个未访问出邻居 $v$：
     - 标记 $v$ 已访问，计算 $\delta(q, v)$；
     - 若 `|R| < ef` 或 $\delta(q, v) < \text{peek\_max}(R)$：
       - 将 $v$ 加入 `C` 和 `R`；
       - 若 `|R| > ef`，弹出 `R` 的堆顶（最远点）。
3. 将 `R` 按距离升序返回前 $K$ 个。

### 4.2 Algorithm 2：TIGER 分批回放建图 + 效用选边
输入：底图 $G_0=(V, E)$、历史查询批次 $\{\mathcal{H}_1, \dots, \mathcal{H}_B\}$、每条历史查询的精确近邻 $\text{NN}_k(h)$、入口 $ep$、$ef_{\text{sim}}$、$M_{\text{add}}$。

对每个批次 $b = 1 \dots B$：
1. **回放模拟（可批次内并行）**：对每个 $h \in \mathcal{H}_b$，在当前图 $G_{b-1} = (V, E \cup E^+)$ 上用宽度 $ef_{\text{sim}}$ 跑 Algorithm 1：
   - **统计边命中**：每当通过一条**新增边** $\langle u, v\rangle \in E^+$ 访问到未访问节点 $v$ 且 $v \in \text{NN}_k(h)$ 时，执行 `g(u, v) += 1`。
   - **划分易达/难达**：
     - $V_h = \{v \in \text{NN}_k(h) \mid v \text{ 进入了结果集 } R\}$
     - $U_h = \text{NN}_k(h) \setminus V_h$
     - 边界处理：若 $V_h = \emptyset$，将 $U_h$ 中离 $h$ 最近的 $x_1$ 移入 $V_h$。
   - **由近到远架桥**：将 $U_h$ 按 $\delta(h, x)$ **升序**遍历每个 $x \in U_h$：
     - 找 $u = \arg\min_{v \in V_h} \delta(v, x)$；
     - 若 $\langle u, x\rangle \notin G_{b-1}$：加入候选集 $E_h$ 并执行 `p(u, x) += 1`；
     - **关键**：立即将 $x$ 加入 $V_h$（$V_h \leftarrow V_h \cup \{x\}$），供更远的难达点接力。
2. **合并批次候选边**：$E_{\text{cand}} = \bigcup_{h \in \mathcal{H}_b} E_h$。
3. **更新效用分**：对所有 $\langle u, x\rangle \in E^+ \cup E_{\text{cand}}$，令 $s(u, x) = p(u, x) + g(u, x)$。
4. **按预算淘汰**：对每条 $\langle u, x\rangle \in E_{\text{cand}}$：
   - 若 $|E^+(u)| < M_{\text{add}}$：直接插入 $E^+(u)$，记录插入批次为 $b$；
   - 否则：在 $E^+(u)$ 中找效用分 $s$ 最小的边 $e_{\min}$（**同分时选插入批次最早的**）；
   - 若 $s(u, x) > s(e_{\min})$，或（$s(u, x) = s(e_{\min})$ 且 $e_{\min}$ 的插入批次 $< b$）：用 $\langle u, x\rangle$ 替换 $e_{\min}$ 并记录批次为 $b$。

### 4.3 Algorithm 3：TIGER 在线自适应搜索
输入：增强图 $G^+$、历史查询图 $G_H$、查询 $q$、返回数 $K$、宽度 $ef$、参数 $m, \beta, \eta$。

1. **查询自适应种子初始化**：
   - 在 $G_H$ 上搜索离 $q$ 最近的 $m$ 条历史查询 $S(q)$（宽度 `10`）。
   - 合并去重它们的预计算近邻：$P(q) = \bigcup_{h \in S(q)} \text{NN}_k(h)$。
   - 对所有 $x \in P(q)$ 计算 $\delta(q, x)$ 并标记 `visited[x] = cur_stamp`。
   - 计算种子数量（Eq. 2）：
     $$\ell = \min\!\left(|P(q)|,\; \max\!\left(K,\; \left\lfloor \beta \sqrt{K \cdot ef} \right\rfloor\right)\right)$$
   - 从 $P(q)$ 中选离 $q$ 最近的 $\ell$ 个构成 $P_\ell(q)$，同时塞入 `C` 和 `R`（若 `|R| > ef` 则裁至 `ef`）。
2. **计算距离截断门槛 $\rho_q$（Eq. 3）与早停窗口 $W$**：
   - 若 $\ell \ge K$，则 $\rho_q = \max_{x \in P_\ell(q)} \delta(q, x)$；否则 $\rho_q = +\infty$。
   - $W = \max(1, \lfloor \eta \cdot ef \rfloor)$，停滞计数器 $c = 0$。
3. **带剪枝与早停的 Beam Search**：
   - 当 `C` 非空：
     - 弹出 `C` 中最近点 $u$；若 `|R| >= ef` 且 $\delta(q, u) > \text{peek\_max}(R)$，则 `break`。
     - `progress = false`；记录当前 `R` 中第 $K$ 近的距离阈值 `topk_thresh`（可用小辅助堆或维护有序前 $K$）。
     - 遍历 $u$ 在 $E \cup E^+$ 中每个未访问邻居 $v$：
       - 标记已访问，计算 $\delta(q, v)$；
       - **距离截断门控**：仅当 **$\delta(q, v) < \rho_q$** 且（`|R| < ef` 或 $\delta(q, v) < \text{peek\_max}(R)$）时，才加入 `C` 和 `R`（超出 `ef` 则弹出 `R` 堆顶）：
         - **进展条件 (i)**：若 $v$ 进入了 `TopK(R)`，则 `progress = true`；
         - **进展条件 (ii)**：若 $\delta(q, v) < \delta(q, u)$，则 `progress = true`。
     - 若 `|R| >= K`：若 `progress` 为真则 `c = 0`，否则 `c += 1`；若 `c >= W` 则 `break`。
4. 返回 `R` 中前 $K$ 个结果。

---

## 5. MoonBit 工程目录规划

```text
tiger-mbt/
├── moon.mod.json
├── src/
│   ├── dist/           # L2 / Dot / Cosine 距离（先纯 MoonBit，后接 C SIMD native-stub）
│   ├── heap/           # 零分配定长 MinHeap / MaxHeap + TopK 追踪器
│   ├── graph/          # VectorStore、扁平邻接表、HNSW 底层建图与 Beam Search
│   ├── tiger/          # Algorithm 2 离线增强 + Algorithm 3 在线自适应搜索
│   ├── bench/          # 合成 OOD 数据集生成器 + Recall@K / rderr@K / QPS / NDC 评测
│   └── main/           # CLI 入口（建图、保存/加载二进制索引、跑 benchmark）
└── c_stub/             # Phase 2: 30 行 NEON (Apple Silicon) / AVX2 距离内核
```

---

## 6. 分阶段实施路线

### Phase 1：纯 MoonBit 可验证 MVP（预计 1–2 天）
- [ ] 实现 `dist`、`heap`、`VectorStore` 与 `SearchScratch`（含 stamp 免清零机制）
- [ ] 实现基础 HNSW 底层建图 $G_0$ + Algorithm 1（单测对比暴力精确搜索 Recall@10）
- [ ] 构造**合成 OOD 基准**（例如底库从 $\mathcal{N}(0, I)$ 采样 20,000 条 128 维向量，查询加定向偏移向量模拟模态鸿沟，暴力预计算精确 `NN_k(h)`）
- [ ] 实现 Algorithm 2（单线程分批回放 + `s = p + g` 效用淘汰）与 Algorithm 3（$G_H$ 种子初始化 + $\rho_q$ + $W$ 早停）
- [ ] 跑通对比实验：验证在相同 `Recall@100 = 0.95` 下，TIGER 相对纯 HNSW 的 **NDC（距离计算次数）** 与 **QPS** 显著胜出

### Phase 2：硬件级性能冲刺（预计 2–3 天）
- [ ] 为 `dist` 接入 C `native-stub`（macOS Apple Silicon 用 ARM NEON `vmlaq_f32`，x86 用 AVX2 FMA）
- [ ] 实现二进制索引持久化格式（直接 dump/mmap 扁平数组，秒级冷启动）
- [ ] 引入真实公开数据集（如 SIFT-1M / 开源跨模态子集）做完整 Recall-QPS 曲线评测

### Phase 3：工程扩展（按需）
- [x] 通过 C `pthreads` stub 并行化批量精确近邻预计算（`exact_top_k_batch`，实测 6.8x 加速）
- [x] 支持增量动态插入新底库向量（`insert_base`）与新历史查询批次在线增强（`ingest_history` / `ingest_history_auto`）
- [x] `PNC` v2 持久化（保留 `next_batch_id` 与 `p`/`g` 效用状态，向下兼容 v1）
- [ ] 探索与 `cue` 项目的可选桥接（当单库向量规模跨过 10 万+ 门槛时无缝切换）

---

## 7. 备选路线记录：100% 纯 MoonBit 去 C 化路线（Route B）

当前采用 **路线 A（纯 MoonBit 主体 + 轻量 C11 `pounce_stub.c`）**，通过 `moon.pkg` 的 `targets` 仅在 `native` 启用 C stub，`wasm` / `wasm-gc` / `js` 仍通过 `simd_fallback.mbt` 保持 100% 纯 MoonBit 可编译。

若未来希望彻底移除 `pounce_stub.c` 实现 **100% 纯 MoonBit 零 FFI**，需等待或接受以下两个前提条件（基于 MoonBit `0.1.20261126` 实测核验）：
1. **SIMD 浮点硬件原语**：当前标准库 `moonbitlang/core/simd` 的 `f32x4_add` / `f32x4_sub` / `f32x4_mul` 仍是 `f32x4_zip` 标量拆包实现，且严格 IEEE-754 下 LLVM 自动向量化易在累加循环静默失效。待 `core/simd` 将 `f32x4` + FMA 直接 lowering 到 NEON / AVX2 指令后，可将 `dist.mbt` 的距离内核无缝切回纯 MoonBit `V128`。
2. **语言级多核线程**：当前 `moonbitlang/async` 为单线程事件循环（用户态代码仅运行于单核），且 RC 运行时非线程安全。待 MoonBit 提供语言级多核并行计算原语（或改由上层多进程分片并发），即可移除 `pounce_stub.c` 中的 `pthreads` 批量内核，同时用 `moonbitlang/x` 替代文件 I/O 与单调时钟，**对外公开 API 无需任何破坏性变更**。
