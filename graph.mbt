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
  let scratch = SearchScratch::new(n)
  let eff_con = if ef_con < m_base { m_base } else { ef_con }
  for u = 1; u < n; u = u + 1 {
    let q_u = store.copy_row_fixed(u)
    let cands = g.beam_search_prepared(q_u, eff_con, eff_con, scratch, false)
    let chosen = select_neighbors_heuristic(store, u, cands, m_base)
    g.set_base_neighbors(u, chosen)
    for i = 0; i < chosen.length(); i = i + 1 {
      let v = chosen[i]
      if g.has_base_edge(v, u) {
        continue
      }
      let deg_v = g.base_deg[v]
      let off_v = v * m_base
      if deg_v < m_base {
        g.base_edges[off_v + deg_v] = u
        g.base_deg[v] = deg_v + 1
      } else {
        let pool : Array[ScoredNode] = []
        for j = 0; j < deg_v; j = j + 1 {
          let nb = g.base_edges[off_v + j]
          pool.push({ id: nb, dist: store.dist_between_unchecked(v, nb), })
        }
        pool.push({ id: u, dist: store.dist_between_unchecked(v, u), })
        let pruned = select_neighbors_heuristic(store, v, pool, m_base)
        g.set_base_neighbors(v, pruned)
      }
    }
  }
  g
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
