///|
#derive(Eq, Debug)
pub(all) struct TigerConfig {
  ef_sim : Int32
  batch_size : Int32
  m_hist : Int32
  ef_con_hist : Int32
  top_m : Int32
  ef_hist : Int32
  beta : Double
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
/// Cap each counter below INT32_MAX / 2 so utility `p + g` never overflows signed Int32.
const MAX_EDGE_STAT : Int32 = 1073741823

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
fn validate_and_dedup_history(
  base_store : @dist.VectorStore,
  hist_store : @dist.VectorStore,
  hist_gt : Array[Array[Int32]],
) -> Array[Array[Int32]] raise @dist.PounceError {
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
  let clean : Array[Array[Int32]] = Array(capacity=n_hist)
  for h in 0..<n_hist {
    let row = hist_gt[h]
    let seen : Map[Int32, Bool] = Map([])
    let deduped : Array[Int32] = Array(capacity=row.length())
    for i in 0..<row.length() {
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
fn apply_batch_candidates(
  g : @graph.AugmentedGraph,
  batch_cands : Map[Int64, Bool],
  stats : Map[Int64, EdgeStats],
  batch_num : Int32,
) -> Unit {
  let m_add = g.m_add()
  if m_add <= 0 {
    return
  }
  // Sort by (utility desc, key asc) so eviction is independent of hash map iteration order.
  let cand_keys : Array[Int64] = Array(capacity=batch_cands.length())
  batch_cands.each(fn(k, _v) { cand_keys.push(k) })
  cand_keys.sort_by(fn(ka, kb) {
    let sa = edge_utility(stats, unpack_src(ka), unpack_dst(ka))
    let sb = edge_utility(stats, unpack_src(kb), unpack_dst(kb))
    if sa > sb {
      -1
    } else if sa < sb {
      1
    } else if ka < kb {
      -1
    } else if ka > kb {
      1
    } else {
      0
    }
  })

  for key in cand_keys {
    let u = unpack_src(key)
    let x = unpack_dst(key)
    if u == x || g.has_any_edge(u, x) {
      continue
    }
    let s_cand = edge_utility(stats, u, x)
    let deg = g.add_deg_of(u)
    if deg < m_add {
      g.append_added_edge(u, x, batch_num)
    } else {
      let mut min_idx = 0
      let mut min_s = edge_utility(stats, u, g.add_edge_at(u, 0))
      let mut min_b = g.add_batch_at(u, 0)
      for i in 1..<deg {
        let ei = g.add_edge_at(u, i)
        let si = edge_utility(stats, u, ei)
        let bi = g.add_batch_at(u, i)
        if si < min_s || (si == min_s && bi < min_b) {
          min_idx = i
          min_s = si
          min_b = bi
        }
      }
      if s_cand > min_s || (s_cand == min_s && min_b < batch_num) {
        g.replace_added_edge(u, min_idx, x, batch_num)
      }
    }
  }
}

///|
/// Algorithm 2: Traversal-guided shortcut augmentation with utility-based eviction (`s = p + g`).
/// Base edges are scanned before added edges so `g(u, v)` only credits shortcuts not already covered by E.
pub fn augment_with_history(
  g : @graph.AugmentedGraph,
  hist_store : @dist.VectorStore,
  hist_gt : Array[Array[Int32]],
  config : TigerConfig,
) -> Unit raise @dist.PounceError {
  let clean_gt = validate_and_dedup_history(g.store(), hist_store, hist_gt)
  let stats : Map[Int64, EdgeStats] = Map([])
  ignore(augment_with_clean_history(g, hist_store, clean_gt, config, stats, 1))
}

///|
fn augment_with_clean_history(
  g : @graph.AugmentedGraph,
  hist_store : @dist.VectorStore,
  hist_gt : Array[Array[Int32]],
  config : TigerConfig,
  stats : Map[Int64, EdgeStats],
  start_batch : Int32,
) -> Int32 {
  let store = g.store()
  let num_hist = hist_store.len()
  if num_hist == 0 || store.len() == 0 || g.m_add() <= 0 {
    return start_batch
  }
  let batch_sz = if config.batch_size > 0 {
    config.batch_size
  } else {
    num_hist
  }
  let scratch = @heap.SearchScratch::new(store.len())

  let mut batch_num = start_batch
  let mut start = 0
  while start < num_hist {
    let end = if start + batch_sz < num_hist {
      start + batch_sz
    } else {
      num_hist
    }
    let batch_cands : Map[Int64, Bool] = Map([])

    for h in start..<end {
      let gt = hist_gt[h]
      if gt.length() == 0 {
        continue
      }
      let gt_set : Map[Int32, Bool] = Map([])
      for vid in gt {
        gt_set[vid] = true
      }
      let q_h = hist_store.copy_row_fixed(h)
      let eff = if config.ef_sim > 0 { config.ef_sim } else { 1 }
      scratch.reset()
      let cand = scratch.cand()
      let res = scratch.res()
      let ep = g.entry_point()
      let ep_dist = store.dist_to_prepared(ep, q_h)
      scratch.mark_visited(ep)
      cand.push({ id: ep, dist: ep_dist, })
      res.push({ id: ep, dist: ep_dist, })

      while !cand.is_empty() {
        let u = cand.pop()
        if res.length() >= eff && u.dist > res.peek().dist {
          break
        }
        let bdeg = g.base_deg_of(u.id)
        for i in 0..<bdeg {
          let v = g.base_edge_at(u.id, i)
          if !scratch.is_visited(v) {
            scratch.mark_visited(v)
            let d = store.dist_to_prepared(v, q_h)
            if res.length() < eff || d < res.peek().dist {
              let node : @heap.ScoredNode = { id: v, dist: d, }
              cand.push(node)
              res.push(node)
              if res.length() > eff {
                ignore(res.pop())
              }
            }
          }
        }
        let adeg = g.add_deg_of(u.id)
        for i in 0..<adeg {
          let v = g.add_edge_at(u.id, i)
          if !scratch.is_visited(v) {
            scratch.mark_visited(v)
            if gt_set.contains(v) {
              inc_g(stats, pack_edge(u.id, v))
            }
            let d = store.dist_to_prepared(v, q_h)
            if res.length() < eff || d < res.peek().dist {
              let node : @heap.ScoredNode = { id: v, dist: d, }
              cand.push(node)
              res.push(node)
              if res.length() > eff {
                ignore(res.pop())
              }
            }
          }
        }
      }

      // Tractable V_h uses final R (not ever-admitted) so evicted nodes still receive shortcut bridges.
      let in_final_r : Map[Int32, Bool] = Map([])
      for item in res.raw_items() {
        in_final_r[item.id] = true
      }
      let tractable : Array[Int32] = []
      let intractable : Array[@heap.ScoredNode] = []
      for vid in gt {
        if in_final_r.contains(vid) {
          tractable.push(vid)
        } else {
          intractable.push({ id: vid, dist: store.dist_to_prepared(vid, q_h), })
        }
      }
      intractable.sort_by(@heap.cmp_scored_asc)

      let mut u_start = 0
      if tractable.length() == 0 && intractable.length() > 0 {
        tractable.push(intractable[0].id)
        u_start = 1
      }

      for i in u_start..<intractable.length() {
        let x = intractable[i].id
        let mut best_u = tractable[0]
        let mut best_d = store.dist_between_unchecked(best_u, x)
        for j in 1..<tractable.length() {
          let cand_u = tractable[j]
          let d_ux = store.dist_between_unchecked(cand_u, x)
          if d_ux < best_d {
            best_d = d_ux
            best_u = cand_u
          }
        }
        if best_u != x && !g.has_any_edge(best_u, x) {
          let key = pack_edge(best_u, x)
          batch_cands[key] = true
          inc_p(stats, key)
        }
        tractable.push(x)
      }
    }

    apply_batch_candidates(g, batch_cands, stats, batch_num)
    batch_num = batch_num + 1
    start = end
  }
  batch_num
}

///|
pub struct TigerIndex {
  priv mut graph : @graph.AugmentedGraph
  priv mut hist_graph : @graph.AugmentedGraph
  priv hist_gt : Array[Array[Int32]]
  priv config : TigerConfig
  priv edge_stats : Map[Int64, EdgeStats]
  priv mut next_batch_id : Int32
}

///|
pub fn TigerIndex::build(
  base_store : @dist.VectorStore,
  hist_store : @dist.VectorStore,
  hist_gt : Array[Array[Int32]],
  m_base : Int32,
  m_add : Int32,
  ef_con : Int32,
  config : TigerConfig,
) -> TigerIndex raise @dist.PounceError {
  let clean_gt = validate_and_dedup_history(base_store, hist_store, hist_gt)
  let graph = @graph.AugmentedGraph::build_base(
    base_store, m_base, m_add, ef_con,
  )
  let edge_stats : Map[Int64, EdgeStats] = Map([])
  let next_batch_id = augment_with_clean_history(
    graph, hist_store, clean_gt, config, edge_stats, 1,
  )
  let hist_graph = @graph.AugmentedGraph::build_base(
    hist_store,
    config.m_hist,
    0,
    config.ef_con_hist,
  )
  { graph, hist_graph, hist_gt: clean_gt, config, edge_stats, next_batch_id, }
}

///|
pub fn TigerIndex::graph(self : TigerIndex) -> @graph.AugmentedGraph {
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
/// Callers holding a `SearchScratch` must re-allocate via `new_scratches()` after growing the index.
pub fn TigerIndex::insert_base(
  self : TigerIndex,
  new_base : @dist.VectorStore,
  ef_con~ : Int32 = 64,
) -> Unit raise @dist.PounceError {
  if ef_con < 0 {
    raise InvalidParam("ef_con (\{ef_con}) must be >= 0")
  }
  if new_base.len() == 0 {
    return
  }
  if self.hist_graph.num_nodes() > 0 &&
    new_base.dim() != self.hist_graph.store().dim() {
    raise InvalidDimension(
      "new_base dim \{new_base.dim()} != hist_graph dim \{self.hist_graph.store().dim()}",
    )
  }
  self.graph = self.graph.insert_nodes(new_base, ef_con)
}

///|
pub fn TigerIndex::ingest_history(
  self : TigerIndex,
  new_hist : @dist.VectorStore,
  new_hist_gt : Array[Array[Int32]],
) -> Unit raise @dist.PounceError {
  let clean_gt = validate_and_dedup_history(
    self.graph.store(),
    new_hist,
    new_hist_gt,
  )
  if new_hist.len() == 0 {
    return
  }
  // Pre-check batch_id headroom and hist_graph compatibility before mutating state (error atomicity).
  if self.graph.num_nodes() > 0 && self.graph.m_add() > 0 {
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
  let next_hist_graph = self.hist_graph.insert_nodes(
    new_hist,
    self.config.ef_con_hist,
  )
  self.next_batch_id = augment_with_clean_history(
    self.graph,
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
pub fn TigerIndex::ingest_history_auto(
  self : TigerIndex,
  new_hist : @dist.VectorStore,
  k_gt : Int32,
  threads~ : Int32 = 0,
) -> Unit raise @dist.PounceError {
  if k_gt < 0 || threads < 0 {
    raise InvalidParam("k_gt (\{k_gt}) and threads (\{threads}) must be >= 0")
  }
  if new_hist.len() == 0 {
    return
  }
  let exact_rows = self.graph
    .store()
    .exact_top_k_batch(new_hist, k_gt, threads~)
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
pub fn TigerIndex::new_scratches(
  self : TigerIndex,
) -> (@heap.SearchScratch, @heap.SearchScratch) {
  (
    @heap.SearchScratch::new(self.graph.num_nodes()),
    @heap.SearchScratch::new(self.hist_graph.num_nodes()),
  )
}

///|
fn try_improve_topk(
  topk : @heap.MaxHeap,
  node : @heap.ScoredNode,
  k : Int32,
) -> Bool {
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
/// Algorithm 3: Query-adaptive search using G_H seeds (Eq. 2), cutoff rho_q (Eq. 3),
/// and progress-based early stopping once |R| >= ef.
pub fn TigerIndex::search(
  self : TigerIndex,
  query : Array[Float],
  k : Int32,
  ef : Int32,
  base_scratch : @heap.SearchScratch,
  hist_scratch : @heap.SearchScratch,
) -> Array[@heap.ScoredNode] raise @dist.PounceError {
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
  let store = self.graph.store()
  let eff = if ef < k { k } else { ef }
  let q = @dist.prepare_query(query, store.dim(), store.metric())

  if n_hist == 0 {
    return self.graph.beam_search_prepared(q, k, eff, base_scratch, true)
  }

  let m = if self.config.top_m < n_hist { self.config.top_m } else { n_hist }
  let ef_h = if self.config.ef_hist < m { m } else { self.config.ef_hist }
  let s_q = self.hist_graph.beam_search_prepared(
    q, m, ef_h, hist_scratch, false,
  )

  base_scratch.reset()
  let cand = base_scratch.cand()
  let res = base_scratch.res()
  let topk = base_scratch.topk()

  let pool : Array[@heap.ScoredNode] = []
  for item in s_q {
    let gt = self.hist_gt[item.id]
    for vid in gt {
      if !base_scratch.is_visited(vid) {
        base_scratch.mark_visited(vid)
        let d = store.dist_to_prepared(vid, q)
        base_scratch.add_ndc(1)
        pool.push({ id: vid, dist: d, })
      }
    }
  }

  if pool.length() == 0 {
    let ep = self.graph.entry_point()
    base_scratch.mark_visited(ep)
    let d = store.dist_to_prepared(ep, q)
    base_scratch.add_ndc(1)
    pool.push({ id: ep, dist: d, })
  }

  pool.sort_by(@heap.cmp_scored_asc)
  let geom = (self.config.beta * (k.to_double() * eff.to_double()).sqrt()).to_int()
  let target_ell = if k > geom { k } else { geom }
  let ell = if pool.length() < target_ell { pool.length() } else { target_ell }

  for i in 0..<ell {
    let node = pool[i]
    cand.push(node)
    res.push(node)
    if res.length() > eff {
      ignore(res.pop())
    }
    ignore(try_improve_topk(topk, node, k))
  }

  let use_cutoff = ell >= k
  let rho_q = if use_cutoff { pool[ell - 1].dist } else { 0.0 }
  let w_raw = (self.config.eta * eff.to_double()).to_int()
  let window = if w_raw > 1 { w_raw } else { 1 }
  let mut stagnant = 0

  while !cand.is_empty() {
    let u = cand.pop()
    if res.length() >= eff && u.dist > res.peek().dist {
      break
    }
    let mut progress = false

    let bdeg = self.graph.base_deg_of(u.id)
    for i in 0..<bdeg {
      let v = self.graph.base_edge_at(u.id, i)
      if !base_scratch.is_visited(v) {
        base_scratch.mark_visited(v)
        let d = store.dist_to_prepared(v, q)
        base_scratch.add_ndc(1)
        let pass_cutoff = !use_cutoff || d < rho_q
        if pass_cutoff && (res.length() < eff || d < res.peek().dist) {
          let node : @heap.ScoredNode = { id: v, dist: d, }
          cand.push(node)
          res.push(node)
          if res.length() > eff {
            ignore(res.pop())
          }
          if try_improve_topk(topk, node, k) || d < u.dist {
            progress = true
          }
        }
      }
    }

    if self.graph.m_add() > 0 {
      let adeg = self.graph.add_deg_of(u.id)
      for i in 0..<adeg {
        let v = self.graph.add_edge_at(u.id, i)
        if !base_scratch.is_visited(v) {
          base_scratch.mark_visited(v)
          let d = store.dist_to_prepared(v, q)
          base_scratch.add_ndc(1)
          let pass_cutoff = !use_cutoff || d < rho_q
          if pass_cutoff && (res.length() < eff || d < res.peek().dist) {
            let node : @heap.ScoredNode = { id: v, dist: d, }
            cand.push(node)
            res.push(node)
            if res.length() > eff {
              ignore(res.pop())
            }
            if try_improve_topk(topk, node, k) || d < u.dist {
              progress = true
            }
          }
        }
      }
    }

    // Gate stagnation on |R| >= ef so seeds filling Top-K do not trigger premature stopping.
    if res.length() >= eff {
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

  let sorted = res.into_sorted_asc()
  let take = if k < sorted.length() { k } else { sorted.length() }
  let out : Array[@heap.ScoredNode] = Array(capacity=take)
  for i in 0..<take {
    out.push(sorted[i])
  }
  out
}
