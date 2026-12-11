///|
/// Immutable base edges E (budget m_base) plus TIGER augmented edges E+ (budget m_add, with batch stamps).
pub struct AugmentedGraph {
  priv store : @dist.VectorStore
  priv m_base : Int32
  priv m_add : Int32
  priv base_edges : FixedArray[Int32]
  priv base_deg : FixedArray[Int32]
  priv add_edges : FixedArray[Int32]
  priv add_deg : FixedArray[Int32]
  priv add_batch : FixedArray[Int32]
  priv ep : Int32
}

///|
fn AugmentedGraph::new_empty(
  store : @dist.VectorStore,
  m_base : Int32,
  m_add : Int32,
) -> AugmentedGraph raise @dist.PounceError {
  if m_base < 0 || m_add < 0 {
    raise InvalidParam("m_base (\{m_base}) and m_add (\{m_add}) must be >= 0")
  }
  let n = store.len()
  let base_slots = @dist.checked_mul_i32(n, m_base, "base_edges")
  let add_slots = @dist.checked_mul_i32(n, m_add, "add_edges")
  {
    store,
    m_base,
    m_add,
    base_edges: FixedArray::make(base_slots, -1),
    base_deg: FixedArray::make(n, 0),
    add_edges: FixedArray::make(add_slots, -1),
    add_deg: FixedArray::make(n, 0),
    add_batch: FixedArray::make(add_slots, 0),
    ep: 0,
  }
}

///|
/// Construct from pre-validated flat arrays (used by binary deserialization).
pub fn AugmentedGraph::from_validated_parts(
  store : @dist.VectorStore,
  m_base : Int32,
  m_add : Int32,
  base_edges : FixedArray[Int32],
  base_deg : FixedArray[Int32],
  add_edges : FixedArray[Int32],
  add_deg : FixedArray[Int32],
  add_batch : FixedArray[Int32],
  ep : Int32,
) -> AugmentedGraph {
  {
    store,
    m_base,
    m_add,
    base_edges,
    base_deg,
    add_edges,
    add_deg,
    add_batch,
    ep,
  }
}

///|
pub fn AugmentedGraph::store(self : AugmentedGraph) -> @dist.VectorStore {
  self.store
}

///|
pub fn AugmentedGraph::m_base(self : AugmentedGraph) -> Int32 {
  self.m_base
}

///|
pub fn AugmentedGraph::m_add(self : AugmentedGraph) -> Int32 {
  self.m_add
}

///|
pub fn AugmentedGraph::num_nodes(self : AugmentedGraph) -> Int32 {
  self.store.len()
}

///|
pub fn AugmentedGraph::entry_point(self : AugmentedGraph) -> Int32 {
  self.ep
}

///|
pub fn AugmentedGraph::base_deg_of(self : AugmentedGraph, u : Int32) -> Int32 {
  self.base_deg[u]
}

///|
pub fn AugmentedGraph::base_edge_at(
  self : AugmentedGraph,
  u : Int32,
  idx : Int32,
) -> Int32 {
  self.base_edges[u * self.m_base + idx]
}

///|
pub fn AugmentedGraph::add_deg_of(self : AugmentedGraph, u : Int32) -> Int32 {
  self.add_deg[u]
}

///|
pub fn AugmentedGraph::add_edge_at(
  self : AugmentedGraph,
  u : Int32,
  idx : Int32,
) -> Int32 {
  self.add_edges[u * self.m_add + idx]
}

///|
pub fn AugmentedGraph::add_batch_at(
  self : AugmentedGraph,
  u : Int32,
  idx : Int32,
) -> Int32 {
  self.add_batch[u * self.m_add + idx]
}

///|
pub fn AugmentedGraph::append_added_edge(
  self : AugmentedGraph,
  u : Int32,
  dst : Int32,
  batch : Int32,
) -> Unit {
  let deg = self.add_deg[u]
  let off = u * self.m_add
  self.add_edges[off + deg] = dst
  self.add_batch[off + deg] = batch
  self.add_deg[u] = deg + 1
}

///|
pub fn AugmentedGraph::replace_added_edge(
  self : AugmentedGraph,
  u : Int32,
  slot : Int32,
  dst : Int32,
  batch : Int32,
) -> Unit {
  let off = u * self.m_add
  self.add_edges[off + slot] = dst
  self.add_batch[off + slot] = batch
}

///|
pub fn AugmentedGraph::total_base_edges(self : AugmentedGraph) -> Int32 {
  let mut sum = 0
  for d in self.base_deg {
    sum = sum + d
  }
  sum
}

///|
pub fn AugmentedGraph::total_added_edges(self : AugmentedGraph) -> Int32 {
  let mut sum = 0
  for d in self.add_deg {
    sum = sum + d
  }
  sum
}

///|
pub fn AugmentedGraph::has_base_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  let deg = self.base_deg[u]
  let off = u * self.m_base
  for i in 0..<deg {
    if self.base_edges[off + i] == v {
      return true
    }
  }
  false
}

///|
pub fn AugmentedGraph::has_added_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  let deg = self.add_deg[u]
  let off = u * self.m_add
  for i in 0..<deg {
    if self.add_edges[off + i] == v {
      return true
    }
  }
  false
}

///|
pub fn AugmentedGraph::has_any_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  self.has_base_edge(u, v) || self.has_added_edge(u, v)
}

///|
/// HNSW diversity pruning keeps spatially diverse neighbors first to prevent hub collapse on clustered data.
fn select_neighbors_heuristic(
  store : @dist.VectorStore,
  u : Int32,
  candidates : Array[@heap.ScoredNode],
  max_deg : Int32,
) -> Array[Int32] {
  if max_deg <= 0 {
    return []
  }
  candidates.sort_by(@heap.cmp_scored_asc)
  let selected : Array[Int32] = []
  let discarded : Array[Int32] = []
  for c in candidates {
    if c.id == u {
      continue
    }
    let mut dup = false
    for w in selected {
      if w == c.id {
        dup = true
        break
      }
    }
    if dup {
      continue
    }
    let mut occluded = false
    for w in selected {
      if store.dist_between_unchecked(c.id, w) < c.dist {
        occluded = true
        break
      }
    }
    if !occluded {
      selected.push(c.id)
      if selected.length() >= max_deg {
        return selected
      }
    } else {
      discarded.push(c.id)
    }
  }
  for id in discarded {
    if selected.length() >= max_deg {
      break
    }
    selected.push(id)
  }
  selected
}

///|
fn AugmentedGraph::set_base_neighbors(
  self : AugmentedGraph,
  u : Int32,
  neighbors : Array[Int32],
) -> Unit {
  let off = u * self.m_base
  let limit = if neighbors.length() < self.m_base {
    neighbors.length()
  } else {
    self.m_base
  }
  for i in 0..<limit {
    self.base_edges[off + i] = neighbors[i]
  }
  self.base_deg[u] = limit
}

///|
pub fn AugmentedGraph::build_base(
  store : @dist.VectorStore,
  m_base : Int32,
  m_add : Int32,
  ef_con : Int32,
) -> AugmentedGraph raise @dist.PounceError {
  let g = AugmentedGraph::new_empty(store, m_base, m_add)
  let n = store.len()
  if n <= 1 || m_base == 0 {
    return g
  }
  let eff_con = if ef_con < m_base { m_base } else { ef_con }
  g.link_node_range(1, n, eff_con)
  g
}

///|
fn AugmentedGraph::link_node_range(
  self : AugmentedGraph,
  start_id : Int32,
  end_id : Int32,
  eff_con : Int32,
) -> Unit raise @dist.PounceError {
  let n = self.store.len()
  if start_id >= end_id || self.m_base == 0 {
    return
  }
  let scratch = @heap.SearchScratch::new(n)
  let q_buf = FixedArray::make(self.store.dim(), Float::from_double(0.0))
  let m_base = self.m_base
  for u in start_id..<end_id {
    self.store.copy_row_into(u, q_buf)
    let cands = self.beam_search_prepared(
      q_buf, eff_con, eff_con, scratch, false,
    )
    let chosen = select_neighbors_heuristic(self.store, u, cands, m_base)
    self.set_base_neighbors(u, chosen)
    for v in chosen {
      if self.has_base_edge(v, u) {
        continue
      }
      let deg_v = self.base_deg[v]
      let off_v = v * m_base
      if deg_v < m_base {
        self.base_edges[off_v + deg_v] = u
        self.base_deg[v] = deg_v + 1
      } else {
        let pool : Array[@heap.ScoredNode] = Array(capacity=deg_v + 1)
        for j in 0..<deg_v {
          let nb = self.base_edges[off_v + j]
          pool.push({ id: nb, dist: self.store.dist_between_unchecked(v, nb), })
        }
        pool.push({ id: u, dist: self.store.dist_between_unchecked(v, u), })
        let pruned = select_neighbors_heuristic(self.store, v, pool, m_base)
        self.set_base_neighbors(v, pruned)
      }
    }
  }
}

///|
pub fn AugmentedGraph::insert_nodes(
  self : AugmentedGraph,
  new_vecs : @dist.VectorStore,
  ef_con : Int32,
) -> AugmentedGraph raise @dist.PounceError {
  if ef_con < 0 {
    raise InvalidParam("ef_con (\{ef_con}) must be >= 0")
  }
  if new_vecs.len() == 0 {
    return self
  }
  let old_n = self.store.len()
  if old_n == 0 {
    if new_vecs.metric() != self.store.metric() {
      raise MetricMismatch("new_vecs metric does not match graph metric")
    }
    if self.store.dim() > 0 && new_vecs.dim() != self.store.dim() {
      raise InvalidDimension(
        "new_vecs dim \{new_vecs.dim()} != graph dim \{self.store.dim()}",
      )
    }
    return AugmentedGraph::build_base(new_vecs, self.m_base, self.m_add, ef_con)
  }
  let merged = self.store.concat(new_vecs)
  let new_n = merged.len()
  let base_slots = @dist.checked_mul_i32(
    new_n,
    self.m_base,
    "insert_nodes base_edges",
  )
  let add_slots = @dist.checked_mul_i32(
    new_n,
    self.m_add,
    "insert_nodes add_edges",
  )
  let base_edges = FixedArray::make(base_slots, -1)
  let base_deg = FixedArray::make(new_n, 0)
  let add_edges = FixedArray::make(add_slots, -1)
  let add_deg = FixedArray::make(new_n, 0)
  let add_batch = FixedArray::make(add_slots, 0)

  let old_base_slots = old_n * self.m_base
  for i in 0..<old_base_slots {
    base_edges[i] = self.base_edges[i]
  }
  for i in 0..<old_n {
    base_deg[i] = self.base_deg[i]
  }
  let old_add_slots = old_n * self.m_add
  for i in 0..<old_add_slots {
    add_edges[i] = self.add_edges[i]
    add_batch[i] = self.add_batch[i]
  }
  for i in 0..<old_n {
    add_deg[i] = self.add_deg[i]
  }

  let grown : AugmentedGraph = {
    store: merged,
    m_base: self.m_base,
    m_add: self.m_add,
    base_edges,
    base_deg,
    add_edges,
    add_deg,
    add_batch,
    ep: self.ep,
  }
  let eff_con = if ef_con < self.m_base { self.m_base } else { ef_con }
  grown.link_node_range(old_n, new_n, eff_con)
  grown
}

///|
/// Algorithm 1: Beam search on G_0 (`use_added=false`) or G+ (`use_added=true`).
pub fn AugmentedGraph::beam_search_prepared(
  self : AugmentedGraph,
  query : FixedArray[Float],
  k : Int32,
  ef : Int32,
  scratch : @heap.SearchScratch,
  use_added : Bool,
) -> Array[@heap.ScoredNode] raise @dist.PounceError {
  let n = self.store.len()
  if n == 0 || k <= 0 {
    return []
  }
  if scratch.capacity() < n {
    raise ScratchTooSmall(
      "scratch capacity \{scratch.capacity()} < graph nodes \{n}",
    )
  }
  let eff = if ef < k { k } else { ef }
  scratch.reset()
  let cand = scratch.cand()
  let res = scratch.res()
  let ep = self.ep
  let ep_dist = self.store.dist_to_prepared(ep, query)
  scratch.add_ndc(1)
  scratch.mark_visited(ep)
  cand.push({ id: ep, dist: ep_dist, })
  res.push({ id: ep, dist: ep_dist, })

  let max_nb = self.m_base + (if use_added { self.m_add } else { 0 })
  let (nb_ids, nb_dists) = scratch.ensure_batch_cap(max_nb)

  while !cand.is_empty() {
    let u = cand.pop()
    if res.length() >= eff && u.dist > res.peek().dist {
      break
    }
    let mut cnt = 0
    let bdeg = self.base_deg[u.id]
    let boff = u.id * self.m_base
    for i in 0..<bdeg {
      let v = self.base_edges[boff + i]
      if !scratch.is_visited(v) {
        scratch.mark_visited(v)
        nb_ids[cnt] = v
        cnt = cnt + 1
      }
    }
    if use_added && self.m_add > 0 {
      let adeg = self.add_deg[u.id]
      let aoff = u.id * self.m_add
      for i in 0..<adeg {
        let v = self.add_edges[aoff + i]
        if !scratch.is_visited(v) {
          scratch.mark_visited(v)
          nb_ids[cnt] = v
          cnt = cnt + 1
        }
      }
    }
    if cnt > 0 {
      self.store.dist_batch_to_prepared(nb_ids, cnt, query, nb_dists)
      scratch.add_ndc(cnt)
      for i in 0..<cnt {
        let d = nb_dists[i]
        if res.length() < eff || d < res.peek().dist {
          let node : @heap.ScoredNode = { id: nb_ids[i], dist: d, }
          cand.push(node)
          res.push(node)
          if res.length() > eff {
            ignore(res.pop())
          }
        }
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

///|
pub fn AugmentedGraph::beam_search(
  self : AugmentedGraph,
  query : Array[Float],
  k : Int32,
  ef : Int32,
  scratch : @heap.SearchScratch,
  use_added~ : Bool = true,
) -> Array[@heap.ScoredNode] raise @dist.PounceError {
  if self.store.len() == 0 || k <= 0 {
    return []
  }
  let q = @dist.prepare_query(query, self.store.dim(), self.store.metric())
  self.beam_search_prepared(q, k, ef, scratch, use_added)
}
