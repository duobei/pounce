///|
/// Proximity graph storing immutable base edges E (budget m_base)
/// and TIGER augmented edges E+ (budget m_add, with batch timestamps).
pub struct AugmentedGraph {
  priv store : VectorStore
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
  store : VectorStore,
  m_base : Int32,
  m_add : Int32,
) -> AugmentedGraph raise PounceError {
  if m_base < 0 || m_add < 0 {
    raise InvalidParam("m_base (\{m_base}) and m_add (\{m_add}) must be >= 0")
  }
  let n = store.len()
  {
    store,
    m_base,
    m_add,
    base_edges: FixedArray::make(n * m_base, -1),
    base_deg: FixedArray::make(n, 0),
    add_edges: FixedArray::make(n * m_add, -1),
    add_deg: FixedArray::make(n, 0),
    add_batch: FixedArray::make(n * m_add, 0),
    ep: 0,
  }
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
pub fn AugmentedGraph::total_base_edges(self : AugmentedGraph) -> Int32 {
  let mut sum = 0
  for i = 0; i < self.base_deg.length(); i = i + 1 {
    sum = sum + self.base_deg[i]
  }
  sum
}

///|
pub fn AugmentedGraph::total_added_edges(self : AugmentedGraph) -> Int32 {
  let mut sum = 0
  for i = 0; i < self.add_deg.length(); i = i + 1 {
    sum = sum + self.add_deg[i]
  }
  sum
}

///|
fn AugmentedGraph::has_base_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  let deg = self.base_deg[u]
  let off = u * self.m_base
  for i = 0; i < deg; i = i + 1 {
    if self.base_edges[off + i] == v {
      return true
    }
  }
  false
}

///|
fn AugmentedGraph::has_added_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  let deg = self.add_deg[u]
  let off = u * self.m_add
  for i = 0; i < deg; i = i + 1 {
    if self.add_edges[off + i] == v {
      return true
    }
  }
  false
}

///|
fn AugmentedGraph::has_any_edge(
  self : AugmentedGraph,
  u : Int32,
  v : Int32,
) -> Bool {
  self.has_base_edge(u, v) || self.has_added_edge(u, v)
}

///|
/// HNSW diversity pruning heuristic: keep candidate `c` only if it is closer to `u`
/// than to any already-selected neighbor `w`, filling remaining slots with closest discarded.
fn select_neighbors_heuristic(
  store : VectorStore,
  u : Int32,
  candidates : Array[ScoredNode],
  max_deg : Int32,
) -> Array[Int32] {
  if max_deg <= 0 {
    return []
  }
  candidates.sort_by(cmp_scored_asc)
  let selected : Array[Int32] = []
  let discarded : Array[Int32] = []
  for i = 0; i < candidates.length(); i = i + 1 {
    let c = candidates[i]
    if c.id == u {
      continue
    }
    let mut dup = false
    for j = 0; j < selected.length(); j = j + 1 {
      if selected[j] == c.id {
        dup = true
        break
      }
    }
    if dup {
      continue
    }
    let mut occluded = false
    for j = 0; j < selected.length(); j = j + 1 {
      let w = selected[j]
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
  for i = 0; i < discarded.length() && selected.length() < max_deg; i = i + 1 {
    selected.push(discarded[i])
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
  for i = 0; i < limit; i = i + 1 {
    self.base_edges[off + i] = neighbors[i]
  }
  self.base_deg[u] = limit
}

///|
/// Build base proximity graph G_0 (HNSW bottom-layer style) incrementally over `store`.
pub fn AugmentedGraph::build_base(
  store : VectorStore,
  m_base : Int32,
  m_add : Int32,
  ef_con : Int32,
) -> AugmentedGraph raise PounceError {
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
/// Link newly appended nodes `[start_id, end_id)` into the base graph using HNSW diversity pruning.
fn AugmentedGraph::link_node_range(
  self : AugmentedGraph,
  start_id : Int32,
  end_id : Int32,
  eff_con : Int32,
) -> Unit raise PounceError {
  let n = self.store.len()
  if start_id >= end_id || self.m_base == 0 {
    return
  }
  let scratch = SearchScratch::new(n)
  let m_base = self.m_base
  for u in start_id..<end_id {
    let q_u = self.store.copy_row_fixed(u)
    let cands = self.beam_search_prepared(q_u, eff_con, eff_con, scratch, false)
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
        let pool : Array[ScoredNode] = Array(capacity=deg_v + 1)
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
/// Incrementally insert new vectors into this graph, preserving all existing base E and added E+ edges.
pub fn AugmentedGraph::insert_nodes(
  self : AugmentedGraph,
  new_vecs : VectorStore,
  ef_con : Int32,
) -> AugmentedGraph raise PounceError {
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
  let base_slots = checked_mul_i32(
    new_n,
    self.m_base,
    "insert_nodes base_edges",
  )
  let add_slots = checked_mul_i32(new_n, self.m_add, "insert_nodes add_edges")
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
/// Algorithm 1: Standard Beam Search on G_0 (use_added=false) or G+ (use_added=true).
fn AugmentedGraph::beam_search_prepared(
  self : AugmentedGraph,
  query : FixedArray[Float],
  k : Int32,
  ef : Int32,
  scratch : SearchScratch,
  use_added : Bool,
) -> Array[ScoredNode] raise PounceError {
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
  let ep = self.ep
  let ep_dist = self.store.dist_to_prepared(ep, query)
  scratch.ndc = scratch.ndc + 1
  scratch.mark_visited(ep)
  scratch.cand.push({ id: ep, dist: ep_dist, })
  scratch.res.push({ id: ep, dist: ep_dist, })

  while !scratch.cand.is_empty() {
    let u = scratch.cand.pop()
    if scratch.res.length() >= eff && u.dist > scratch.res.peek().dist {
      break
    }
    // Scan base out-neighbors E(u)
    let bdeg = self.base_deg[u.id]
    let boff = u.id * self.m_base
    for i = 0; i < bdeg; i = i + 1 {
      let v = self.base_edges[boff + i]
      if !scratch.is_visited(v) {
        scratch.mark_visited(v)
        let d = self.store.dist_to_prepared(v, query)
        scratch.ndc = scratch.ndc + 1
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
    // Scan added out-neighbors E+(u) when enabled
    if use_added && self.m_add > 0 {
      let adeg = self.add_deg[u.id]
      let aoff = u.id * self.m_add
      for i = 0; i < adeg; i = i + 1 {
        let v = self.add_edges[aoff + i]
        if !scratch.is_visited(v) {
          scratch.mark_visited(v)
          let d = self.store.dist_to_prepared(v, query)
          scratch.ndc = scratch.ndc + 1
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
  }

  let sorted = scratch.res.into_sorted_asc()
  let take = if k < sorted.length() { k } else { sorted.length() }
  let out : Array[ScoredNode] = []
  for i = 0; i < take; i = i + 1 {
    out.push(sorted[i])
  }
  out
}

///|
/// Public Beam Search entry accepting a raw query array.
pub fn AugmentedGraph::beam_search(
  self : AugmentedGraph,
  query : Array[Float],
  k : Int32,
  ef : Int32,
  scratch : SearchScratch,
  use_added~ : Bool = true,
) -> Array[ScoredNode] raise PounceError {
  if self.store.len() == 0 || k <= 0 {
    return []
  }
  let q = prepare_query(query, self.store.dim(), self.store.metric())
  self.beam_search_prepared(q, k, ef, scratch, use_added)
}
