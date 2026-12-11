///|
/// Configuration for TIGER offline indexing and online query-adaptive search.
#derive(Eq, Debug)
pub(all) struct TigerConfig {
  /// Simulation beam width ef_sim during offline replay (paper default: 50).
  ef_sim : Int32
  /// Historical queries processed per batch (paper default: 200_000).
  batch_size : Int32
  /// Max out-degree for auxiliary historical query graph G_H (paper default: 16).
  m_hist : Int32
  /// Construction width for G_H (paper default: 50).
  ef_con_hist : Int32
  /// Number of closest historical queries retrieved online (paper default: 5).
  top_m : Int32
  /// Search width on G_H during online seed lookup (paper default: 10).
  ef_hist : Int32
  /// Seed pool scale factor beta in Eq. (2) (paper default: 0.6).
  beta : Double
  /// Progress-based stopping window ratio eta (paper default: 0.15).
  eta : Double
}

///|
pub fn TigerConfig::default() -> TigerConfig {
  {
    ef_sim: 50,
    batch_size: 200000,
    m_hist: 16,
    ef_con_hist: 50,
    top_m: 5,
    ef_hist: 10,
    beta: 0.6,
    eta: 0.15,
  }
}

///|
priv struct EdgeStats {
  mut p : Int32
  mut g : Int32
}

///|
fn pack_edge(u : Int32, x : Int32) -> Int64 {
  (u.to_int64() << 32) | (x.to_int64() & 0xFFFFFFFFL)
}

///|
fn unpack_src(key : Int64) -> Int32 {
  (key >> 32).to_int()
}

///|
fn unpack_dst(key : Int64) -> Int32 {
  (key & 0xFFFFFFFFL).to_int()
}

///|
fn edge_utility(stats : Map[Int64, EdgeStats], u : Int32, x : Int32) -> Int32 {
  match stats.get(pack_edge(u, x)) {
    Some(st) => st.p + st.g
    None => 0
  }
}

///|

///|
/// Max value for individual `p` or `g` counter so `p + g` never overflows signed `Int32`.
const MAX_EDGE_STAT : Int32 = 1073741823

///|
fn inc_p(stats : Map[Int64, EdgeStats], key : Int64) -> Unit {
  match stats.get(key) {
    Some(st) => if st.p < MAX_EDGE_STAT { st.p = st.p + 1 }
    None => stats[key] = { p: 1, g: 0, }
  }
}

///|
fn inc_g(stats : Map[Int64, EdgeStats], key : Int64) -> Unit {
  match stats.get(key) {
    Some(st) => if st.g < MAX_EDGE_STAT { st.g = st.g + 1 }
    None => stats[key] = { p: 0, g: 1, }
  }
}

///|
/// Validate historical store and deduplicate every ground-truth list `hist_gt[h]`.
fn validate_and_dedup_history(
  base_store : VectorStore,
  hist_store : VectorStore,
  hist_gt : Array[Array[Int32]],
) -> Array[Array[Int32]] raise PounceError {
  let n_base = base_store.len()
  let n_hist = hist_store.len()
  if n_hist > 0 && n_base > 0 {
    if hist_store.dim() != base_store.dim() {
      raise InvalidDimension(
        "hist_store dim \{hist_store.dim()} != base_store dim \{base_store.dim()}",
      )
    }
    if hist_store.metric() != base_store.metric() {
      raise MetricMismatch("hist_store metric does not match base_store metric")
    }
  }
  if hist_gt.length() != n_hist {
    raise InvalidLength(
      "hist_gt length \{hist_gt.length()} != hist_store len \{n_hist}",
    )
  }
  let clean : Array[Array[Int32]] = []
  for h = 0; h < n_hist; h = h + 1 {
    let row = hist_gt[h]
    let seen : Map[Int32, Bool] = Map([])
    let deduped : Array[Int32] = []
    for i = 0; i < row.length(); i = i + 1 {
      let id = row[i]
      if id < 0 || id >= n_base {
        raise InvalidId(
          "hist_gt[\{h}][\{i}] = \{id} out of range [0, \{n_base})",
        )
      }
      if !seen.contains(id) {
        seen[id] = true
        deduped.push(id)
      }
    }
    clean.push(deduped)
  }
  clean
}

///|
/// Apply a single batch's candidate edges to `E+` under degree budget `m_add`
/// with utility score `s = p + g` and earliest-batch tie-breaking.
fn AugmentedGraph::apply_batch_candidates(
  self : AugmentedGraph,
  batch_cands : Map[Int64, Bool],
  stats : Map[Int64, EdgeStats],
  batch_num : Int32,
) -> Unit {
  // Deterministic ordering by (utility desc, packed edge key asc)
  let keys : Array[Int64] = []
  for key, _ in batch_cands {
    keys.push(key)
  }
  keys.sort_by(fn(a, b) {
    let sa = edge_utility(stats, unpack_src(a), unpack_dst(a))
    let sb = edge_utility(stats, unpack_src(b), unpack_dst(b))
    if sa > sb {
      -1
    } else if sa < sb {
      1
    } else {
      a.compare(b)
    }
  })

  for i = 0; i < keys.length(); i = i + 1 {
    let key = keys[i]
    let u = unpack_src(key)
    let x = unpack_dst(key)
    if self.has_any_edge(u, x) {
      continue
    }
    let deg = self.add_deg[u]
    let off = u * self.m_add
    if deg < self.m_add {
      self.add_edges[off + deg] = x
      self.add_batch[off + deg] = batch_num
      self.add_deg[u] = deg + 1
    } else {
      let mut min_idx = 0
      let mut min_score = edge_utility(stats, u, self.add_edges[off])
      let mut min_batch = self.add_batch[off]
      for j = 1; j < deg; j = j + 1 {
        let sc = edge_utility(stats, u, self.add_edges[off + j])
        let bt = self.add_batch[off + j]
        if sc < min_score || (sc == min_score && bt < min_batch) {
          min_score = sc
          min_batch = bt
          min_idx = j
        }
      }
      let cand_score = edge_utility(stats, u, x)
      if cand_score > min_score ||
        (cand_score == min_score && min_batch < batch_num) {
        self.add_edges[off + min_idx] = x
        self.add_batch[off + min_idx] = batch_num
      }
    }
  }
}

///|
/// Algorithm 2: Traversal-Guided Connectivity Enhancement + Utility-Based Edge Selection.
/// Replays historical queries in batches, bridges tractable (in final R) -> intractable neighbors,
/// and retains top-utility edges (s = p + g) per vertex under budget `m_add`.
/// Note: Base edges are scanned before added edges, so an unvisited NN discovered via an added edge
/// credits `g(u, v)` only if it was not already reached via base edges.
pub fn AugmentedGraph::augment_with_history(
  self : AugmentedGraph,
  hist_store : VectorStore,
  hist_gt : Array[Array[Int32]],
  config : TigerConfig,
) -> Unit raise PounceError {
  let clean_gt = validate_and_dedup_history(self.store, hist_store, hist_gt)
  let stats : Map[Int64, EdgeStats] = Map([])
  ignore(
    self.augment_with_clean_history(hist_store, clean_gt, config, stats, 1),
  )
}

///|
fn AugmentedGraph::augment_with_clean_history(
  self : AugmentedGraph,
  hist_store : VectorStore,
  hist_gt : Array[Array[Int32]],
  config : TigerConfig,
  stats : Map[Int64, EdgeStats],
  start_batch : Int32,
) -> Int32 {
  let num_hist = hist_store.len()
  if num_hist == 0 || self.store.len() == 0 || self.m_add <= 0 {
    return start_batch
  }
  let batch_sz = if config.batch_size > 0 {
    config.batch_size
  } else {
    num_hist
  }
  let scratch = SearchScratch::new(self.store.len())

  let mut batch_num = start_batch
  let mut start = 0
  while start < num_hist {
    let end = if start + batch_sz < num_hist {
      start + batch_sz
    } else {
      num_hist
    }
    let batch_cands : Map[Int64, Bool] = Map([])

    for h = start; h < end; h = h + 1 {
      let gt = hist_gt[h]
      if gt.length() == 0 {
        continue
      }
      let gt_set : Map[Int32, Bool] = Map([])
      for i = 0; i < gt.length(); i = i + 1 {
        gt_set[gt[i]] = true
      }
      let q_h = hist_store.copy_row_fixed(h)

      // Lines 4-8: Replay Algorithm 1 with ef_sim and track g(u, v) on added edges
      let eff = if config.ef_sim > 0 { config.ef_sim } else { 1 }
      scratch.reset()
      let ep = self.ep
      let ep_dist = self.store.dist_to_prepared(ep, q_h)
      scratch.mark_visited(ep)
      scratch.cand.push({ id: ep, dist: ep_dist, })
      scratch.res.push({ id: ep, dist: ep_dist, })

      while !scratch.cand.is_empty() {
        let u = scratch.cand.pop()
        if scratch.res.length() >= eff && u.dist > scratch.res.peek().dist {
          break
        }
        // Base edges E(u)
        let bdeg = self.base_deg[u.id]
        let boff = u.id * self.m_base
        for i = 0; i < bdeg; i = i + 1 {
          let v = self.base_edges[boff + i]
          if !scratch.is_visited(v) {
            scratch.mark_visited(v)
            let d = self.store.dist_to_prepared(v, q_h)
            if scratch.res.length() < eff || d < scratch.res.peek().dist {
              let node : ScoredNode = { id: v, dist: d, }
              scratch.cand.push(node)
              scratch.res.push(node)
              if scratch.res.length() > eff {
                ignore(scratch.res.pop())
              }
            }
          }
        }
        // Added edges E+(u): record traversal hit g(u, v) when v in NN_k(h)
        let adeg = self.add_deg[u.id]
        let aoff = u.id * self.m_add
        for i = 0; i < adeg; i = i + 1 {
          let v = self.add_edges[aoff + i]
          if !scratch.is_visited(v) {
            scratch.mark_visited(v)
            if gt_set.contains(v) {
              inc_g(stats, pack_edge(u.id, v))
            }
            let d = self.store.dist_to_prepared(v, q_h)
            if scratch.res.length() < eff || d < scratch.res.peek().dist {
              let node : ScoredNode = { id: v, dist: d, }
              scratch.cand.push(node)
              scratch.res.push(node)
              if scratch.res.length() > eff {
                ignore(scratch.res.pop())
              }
            }
          }
        }
      }

      // Lines 9-12: Partition NN_k(h) into tractable V_h (present in final R) and intractable U_h
      let in_final_r : Map[Int32, Bool] = Map([])
      for i = 0; i < scratch.res.items.length(); i = i + 1 {
        in_final_r[scratch.res.items[i].id] = true
      }
      let tractable : Array[Int32] = []
      let intractable : Array[ScoredNode] = []
      for i = 0; i < gt.length(); i = i + 1 {
        let vid = gt[i]
        if in_final_r.contains(vid) {
          tractable.push(vid)
        } else {
          intractable.push({
            id: vid,
            dist: self.store.dist_to_prepared(vid, q_h),
          })
        }
      }
      intractable.sort_by(cmp_scored_asc)

      let mut u_start = 0
      if tractable.length() == 0 && intractable.length() > 0 {
        tractable.push(intractable[0].id)
        u_start = 1
      }

      // Lines 13-18: Propose directed bridge edges in increasing order of dist(h, x)
      for i = u_start; i < intractable.length(); i = i + 1 {
        let x = intractable[i].id
        let mut best_u = tractable[0]
        let mut best_d = self.store.dist_between_unchecked(best_u, x)
        for j = 1; j < tractable.length(); j = j + 1 {
          let cand_u = tractable[j]
          let d_ux = self.store.dist_between_unchecked(cand_u, x)
          if d_ux < best_d {
            best_d = d_ux
            best_u = cand_u
          }
        }
        if best_u != x && !self.has_any_edge(best_u, x) {
          let key = pack_edge(best_u, x)
          batch_cands[key] = true
          inc_p(stats, key)
        }
        tractable.push(x)
      }
    }

    // Lines 20-28: Utility-based edge selection with earliest-batch tie-breaking
    self.apply_batch_candidates(batch_cands, stats, batch_num)

    batch_num = batch_num + 1
    start = end
  }
  batch_num
}

///|
/// Full TIGER index combining augmented base graph G+, auxiliary historical query graph G_H,
/// validated deduplicated historical ground-truth neighbor lists NN_k(h),
/// and persistent offline edge utility state (`p`/`g`, `next_batch_id`) for incremental ingestion.
pub struct TigerIndex {
  priv mut graph : AugmentedGraph
  priv mut hist_graph : AugmentedGraph
  priv hist_gt : Array[Array[Int32]]
  priv config : TigerConfig
  priv edge_stats : Map[Int64, EdgeStats]
  priv mut next_batch_id : Int32
}

///|
/// Build a complete TIGER index from base vectors, historical queries, and precomputed NN_k(h).
pub fn TigerIndex::build(
  base_store : VectorStore,
  hist_store : VectorStore,
  hist_gt : Array[Array[Int32]],
  m_base : Int32,
  m_add : Int32,
  ef_con : Int32,
  config : TigerConfig,
) -> TigerIndex raise PounceError {
  let clean_gt = validate_and_dedup_history(base_store, hist_store, hist_gt)
  let graph = AugmentedGraph::build_base(base_store, m_base, m_add, ef_con)
  let edge_stats : Map[Int64, EdgeStats] = Map([])
  let next_batch_id = graph.augment_with_clean_history(
    hist_store, clean_gt, config, edge_stats, 1,
  )
  let hist_graph = AugmentedGraph::build_base(
    hist_store,
    config.m_hist,
    0,
    config.ef_con_hist,
  )
  { graph, hist_graph, hist_gt: clean_gt, config, edge_stats, next_batch_id, }
}

///|
pub fn TigerIndex::graph(self : TigerIndex) -> AugmentedGraph {
  self.graph
}

///|
pub fn TigerIndex::hist_count(self : TigerIndex) -> Int32 {
  self.hist_graph.num_nodes()
}

///|
pub fn TigerIndex::next_batch_id(self : TigerIndex) -> Int32 {
  self.next_batch_id
}

///|
/// Incrementally insert new base vectors into G_0 while preserving existing base E and added E+ edges.
/// Note: Callers holding a `SearchScratch` should re-allocate via `new_scratches()` after growing the index.
pub fn TigerIndex::insert_base(
  self : TigerIndex,
  new_base : VectorStore,
  ef_con~ : Int32 = 64,
) -> Unit raise PounceError {
  if ef_con < 0 {
    raise InvalidParam("ef_con (\{ef_con}) must be >= 0")
  }
  if new_base.len() == 0 {
    return
  }
  if self.hist_graph.num_nodes() > 0 &&
    new_base.dim() != self.hist_graph.store.dim() {
    raise InvalidDimension(
      "new_base dim \{new_base.dim()} != hist_graph dim \{self.hist_graph.store.dim()}",
    )
  }
  self.graph = self.graph.insert_nodes(new_base, ef_con)
}

///|
/// Incrementally ingest a new batch of historical queries and their precomputed ground-truth IDs.
/// Preserves persistent `p`/`g` edge utility statistics and monotonic batch timestamps across calls,
/// and incrementally updates the auxiliary historical query graph G_H.
pub fn TigerIndex::ingest_history(
  self : TigerIndex,
  new_hist : VectorStore,
  new_hist_gt : Array[Array[Int32]],
) -> Unit raise PounceError {
  let clean_gt = validate_and_dedup_history(
    self.graph.store,
    new_hist,
    new_hist_gt,
  )
  if new_hist.len() == 0 {
    return
  }
  // Pre-check batch_id headroom before mutating graph or edge_stats (preserves error atomicity).
  if self.graph.num_nodes() > 0 && self.graph.m_add > 0 {
    let batch_sz = if self.config.batch_size > 0 {
      self.config.batch_size
    } else {
      new_hist.len()
    }
    let num_batches = (new_hist.len().to_int64() + batch_sz.to_int64() - 1L) /
      batch_sz.to_int64()
    if self.next_batch_id.to_int64() + num_batches > 2147483647L {
      raise InvalidParam(
        "ingesting \{num_batches} batches would overflow next_batch_id (\{self.next_batch_id})",
      )
    }
  }
  // Ensure hist_graph compatibility before mutating graph/edge_stats.
  let next_hist_graph = self.hist_graph.insert_nodes(
    new_hist,
    self.config.ef_con_hist,
  )
  self.next_batch_id = self.graph.augment_with_clean_history(
    new_hist,
    clean_gt,
    self.config,
    self.edge_stats,
    self.next_batch_id,
  )
  self.hist_graph = next_hist_graph
  for row in clean_gt {
    self.hist_gt.push(row)
  }
}

///|
/// Incrementally ingest new historical queries by computing exact `NN_k(h)` in parallel (pthreads + SIMD)
/// and running TIGER Algorithm 2 augmentation + G_H update.
pub fn TigerIndex::ingest_history_auto(
  self : TigerIndex,
  new_hist : VectorStore,
  k_gt : Int32,
  threads~ : Int32 = 0,
) -> Unit raise PounceError {
  if k_gt < 0 || threads < 0 {
    raise InvalidParam("k_gt (\{k_gt}) and threads (\{threads}) must be >= 0")
  }
  if new_hist.len() == 0 {
    return
  }
  let exact_rows = self.graph.store.exact_top_k_batch(new_hist, k_gt, threads~)
  let gt_ids : Array[Array[Int32]] = Array(capacity=exact_rows.length())
  for row in exact_rows {
    let ids : Array[Int32] = Array(capacity=row.length())
    for item in row {
      ids.push(item.id)
    }
    gt_ids.push(ids)
  }
  self.ingest_history(new_hist, gt_ids)
}

///|
/// Allocate a matched `(base_scratch, hist_scratch)` pair sized for this index.
pub fn TigerIndex::new_scratches(
  self : TigerIndex,
) -> (SearchScratch, SearchScratch) {
  (
    SearchScratch::new(self.graph.num_nodes()),
    SearchScratch::new(self.hist_graph.num_nodes()),
  )
}

///|
/// Helper: maintain `topk` max-heap of size <= k and return true if `node` enters Top-K.
fn try_improve_topk(topk : MaxHeap, node : ScoredNode, k : Int32) -> Bool {
  if topk.length() < k {
    topk.push(node)
    true
  } else if node.dist < topk.peek().dist {
    ignore(topk.pop())
    topk.push(node)
    true
  } else {
    false
  }
}

///|
/// Algorithm 3: TIGER Online Query-Adaptive Search.
/// Uses G_H for seed initialization, Eq. (2) seed sizing, Eq. (3) distance cutoff rho_q,
/// and progress-based early stopping window W = max(1, floor(eta * ef)) once |R| >= ef.
pub fn TigerIndex::search(
  self : TigerIndex,
  query : Array[Float],
  k : Int32,
  ef : Int32,
  base_scratch : SearchScratch,
  hist_scratch : SearchScratch,
) -> Array[ScoredNode] raise PounceError {
  let n = self.graph.num_nodes()
  if n == 0 || k <= 0 {
    return []
  }
  if base_scratch.capacity() < n {
    raise ScratchTooSmall(
      "base_scratch capacity \{base_scratch.capacity()} < base graph nodes \{n}",
    )
  }
  let n_hist = self.hist_graph.num_nodes()
  if hist_scratch.capacity() < n_hist {
    raise ScratchTooSmall(
      "hist_scratch capacity \{hist_scratch.capacity()} < hist graph nodes \{n_hist}",
    )
  }
  let eff = if ef < k { k } else { ef }
  let q = prepare_query(
    query,
    self.graph.store.dim(),
    self.graph.store.metric(),
  )

  // Fallback to standard beam search if no historical queries are indexed
  if n_hist == 0 {
    return self.graph.beam_search_prepared(q, k, eff, base_scratch, true)
  }

  // Line 1: Retrieve top-m closest historical queries S(q) using G_H
  let m = if self.config.top_m < n_hist { self.config.top_m } else { n_hist }
  let ef_h = if self.config.ef_hist < m { m } else { self.config.ef_hist }
  let s_q = self.hist_graph.beam_search_prepared(
    q, m, ef_h, hist_scratch, false,
  )

  // Lines 2-3: Merge & deduplicate P(q) = union NN_k(h), compute dist(q, x), mark visited
  base_scratch.reset()
  let pool : Array[ScoredNode] = []
  for i = 0; i < s_q.length(); i = i + 1 {
    let hid = s_q[i].id
    let gt = self.hist_gt[hid]
    for j = 0; j < gt.length(); j = j + 1 {
      let vid = gt[j]
      if !base_scratch.is_visited(vid) {
        base_scratch.mark_visited(vid)
        let d = self.graph.store.dist_to_prepared(vid, q)
        base_scratch.ndc = base_scratch.ndc + 1
        pool.push({ id: vid, dist: d, })
      }
    }
  }

  // Fallback if seed pool is empty
  if pool.length() == 0 {
    let ep = self.graph.ep
    base_scratch.mark_visited(ep)
    let d = self.graph.store.dist_to_prepared(ep, q)
    base_scratch.ndc = base_scratch.ndc + 1
    pool.push({ id: ep, dist: d, })
  }

  // Line 4: Compute ell via Eq. (2) and select closest ell seeds P_ell(q)
  pool.sort_by(cmp_scored_asc)
  let geom = (self.config.beta * (k.to_double() * eff.to_double()).sqrt()).to_int()
  let target_ell = if k > geom { k } else { geom }
  let ell = if pool.length() < target_ell { pool.length() } else { target_ell }

  // Line 5: Populate C, R, and Top-K tracker with P_ell(q)
  for i = 0; i < ell; i = i + 1 {
    let node = pool[i]
    base_scratch.cand.push(node)
    base_scratch.res.push(node)
    if base_scratch.res.length() > eff {
      ignore(base_scratch.res.pop())
    }
    ignore(try_improve_topk(base_scratch.topk, node, k))
  }

  // Line 6: Distance cutoff rho_q via Eq. (3)
  let use_cutoff = ell >= k
  let rho_q = if use_cutoff { pool[ell - 1].dist } else { 0.0 }

  // Line 7: Progress-based stopping window W = max(1, floor(eta * ef))
  let w_raw = (self.config.eta * eff.to_double()).to_int()
  let window = if w_raw > 1 { w_raw } else { 1 }
  let mut stagnant = 0

  // Lines 8-21: Adaptive Beam Search on G+
  while !base_scratch.cand.is_empty() {
    let u = base_scratch.cand.pop()
    if base_scratch.res.length() >= eff && u.dist > base_scratch.res.peek().dist {
      break
    }
    let mut progress = false

    // Base edges E(u)
    let bdeg = self.graph.base_deg[u.id]
    let boff = u.id * self.graph.m_base
    for i = 0; i < bdeg; i = i + 1 {
      let v = self.graph.base_edges[boff + i]
      if !base_scratch.is_visited(v) {
        base_scratch.mark_visited(v)
        let d = self.graph.store.dist_to_prepared(v, q)
        base_scratch.ndc = base_scratch.ndc + 1
        let pass_cutoff = !use_cutoff || d < rho_q
        if pass_cutoff &&
          (base_scratch.res.length() < eff || d < base_scratch.res.peek().dist) {
          let node : ScoredNode = { id: v, dist: d, }
          base_scratch.cand.push(node)
          base_scratch.res.push(node)
          if base_scratch.res.length() > eff {
            ignore(base_scratch.res.pop())
          }
          if try_improve_topk(base_scratch.topk, node, k) {
            progress = true
          }
          if d < u.dist {
            progress = true
          }
        }
      }
    }

    // Added edges E+(u)
    if self.graph.m_add > 0 {
      let adeg = self.graph.add_deg[u.id]
      let aoff = u.id * self.graph.m_add
      for i = 0; i < adeg; i = i + 1 {
        let v = self.graph.add_edges[aoff + i]
        if !base_scratch.is_visited(v) {
          base_scratch.mark_visited(v)
          let d = self.graph.store.dist_to_prepared(v, q)
          base_scratch.ndc = base_scratch.ndc + 1
          let pass_cutoff = !use_cutoff || d < rho_q
          if pass_cutoff &&
            (
              base_scratch.res.length() < eff ||
              d < base_scratch.res.peek().dist
            ) {
            let node : ScoredNode = { id: v, dist: d, }
            base_scratch.cand.push(node)
            base_scratch.res.push(node)
            if base_scratch.res.length() > eff {
              ignore(base_scratch.res.pop())
            }
            if try_improve_topk(base_scratch.topk, node, k) {
              progress = true
            }
            if d < u.dist {
              progress = true
            }
          }
        }
      }
    }

    // Count stagnation only once result set R reaches ef capacity (prevents premature stop at small ef)
    if base_scratch.res.length() >= eff {
      if progress {
        stagnant = 0
      } else {
        stagnant = stagnant + 1
      }
      if stagnant >= window {
        break
      }
    }
  }

  let sorted = base_scratch.res.into_sorted_asc()
  let take = if k < sorted.length() { k } else { sorted.length() }
  let out : Array[ScoredNode] = []
  for i = 0; i < take; i = i + 1 {
    out.push(sorted[i])
  }
  out
}
