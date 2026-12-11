///|
#derive(Eq, Debug)
pub(all) struct ScoredNode {
  id : Int32
  dist : Double
}

///|
/// Tie-break equal distances by node ID to keep traversal deterministic across runs.
pub fn cmp_scored_asc(a : ScoredNode, b : ScoredNode) -> Int32 {
  if a.dist < b.dist {
    -1
  } else if a.dist > b.dist {
    1
  } else {
    a.id.compare(b.id)
  }
}

///|
fn node_lt(a : ScoredNode, b : ScoredNode) -> Bool {
  cmp_scored_asc(a, b) < 0
}

///|
fn node_gt(a : ScoredNode, b : ScoredNode) -> Bool {
  cmp_scored_asc(a, b) > 0
}

///|
pub struct MinHeap {
  priv items : Array[ScoredNode]
}

///|
pub fn MinHeap::new() -> MinHeap {
  { items: [], }
}

///|
pub fn MinHeap::clear(self : MinHeap) -> Unit {
  self.items.clear()
}

///|
pub fn MinHeap::is_empty(self : MinHeap) -> Bool {
  self.items.length() == 0
}

///|
pub fn MinHeap::push(self : MinHeap, node : ScoredNode) -> Unit {
  self.items.push(node)
  let mut idx = self.items.length() - 1
  while idx > 0 {
    let parent = (idx - 1) / 2
    if node_lt(self.items[idx], self.items[parent]) {
      let tmp = self.items[parent]
      self.items[parent] = self.items[idx]
      self.items[idx] = tmp
      idx = parent
    } else {
      break
    }
  }
}

///|
pub fn MinHeap::pop(self : MinHeap) -> ScoredNode {
  let top = self.items[0]
  let last_idx = self.items.length() - 1
  let last = self.items.unsafe_pop()
  if last_idx > 0 {
    self.items[0] = last
    let n = self.items.length()
    let mut idx = 0
    while true {
      let left = idx * 2 + 1
      let right = left + 1
      let mut smallest = idx
      if left < n && node_lt(self.items[left], self.items[smallest]) {
        smallest = left
      }
      if right < n && node_lt(self.items[right], self.items[smallest]) {
        smallest = right
      }
      if smallest != idx {
        let tmp = self.items[idx]
        self.items[idx] = self.items[smallest]
        self.items[smallest] = tmp
        idx = smallest
      } else {
        break
      }
    }
  }
  top
}

///|
pub struct MaxHeap {
  priv items : Array[ScoredNode]
}

///|
pub fn MaxHeap::new() -> MaxHeap {
  { items: [], }
}

///|
pub fn MaxHeap::clear(self : MaxHeap) -> Unit {
  self.items.clear()
}

///|
pub fn MaxHeap::length(self : MaxHeap) -> Int32 {
  self.items.length()
}

///|
pub fn MaxHeap::peek(self : MaxHeap) -> ScoredNode {
  self.items[0]
}

///|
pub fn MaxHeap::raw_items(self : MaxHeap) -> Array[ScoredNode] {
  self.items
}

///|
pub fn MaxHeap::push(self : MaxHeap, node : ScoredNode) -> Unit {
  self.items.push(node)
  let mut idx = self.items.length() - 1
  while idx > 0 {
    let parent = (idx - 1) / 2
    if node_gt(self.items[idx], self.items[parent]) {
      let tmp = self.items[parent]
      self.items[parent] = self.items[idx]
      self.items[idx] = tmp
      idx = parent
    } else {
      break
    }
  }
}

///|
pub fn MaxHeap::pop(self : MaxHeap) -> ScoredNode {
  let top = self.items[0]
  let last_idx = self.items.length() - 1
  let last = self.items.unsafe_pop()
  if last_idx > 0 {
    self.items[0] = last
    let n = self.items.length()
    let mut idx = 0
    while true {
      let left = idx * 2 + 1
      let right = left + 1
      let mut largest = idx
      if left < n && node_gt(self.items[left], self.items[largest]) {
        largest = left
      }
      if right < n && node_gt(self.items[right], self.items[largest]) {
        largest = right
      }
      if largest != idx {
        let tmp = self.items[idx]
        self.items[idx] = self.items[largest]
        self.items[largest] = tmp
        idx = largest
      } else {
        break
      }
    }
  }
  top
}

///|
pub fn MaxHeap::into_sorted_asc(self : MaxHeap) -> Array[ScoredNode] {
  let n = self.items.length()
  let out = Array::make(n, { id: -1, dist: 0.0, })
  for i = n - 1; i >= 0; i = i - 1 {
    out[i] = self.pop()
  }
  out
}

///|
/// Reusable per-query workspace; stamp counter avoids O(N) bitset clears between queries.
pub struct SearchScratch {
  priv visited_stamp : FixedArray[Int32]
  priv mut cur_stamp : Int32
  priv cand : MinHeap
  priv res : MaxHeap
  priv topk : MaxHeap
  priv mut nb_ids : FixedArray[Int32]
  priv mut nb_dists : FixedArray[Double]
  priv mut ndc : Int32
}

///|
pub fn SearchScratch::new(num_nodes : Int32) -> SearchScratch {
  let cap = if num_nodes > 0 { num_nodes } else { 0 }
  {
    visited_stamp: FixedArray::make(cap, 0),
    cur_stamp: 0,
    cand: MinHeap::new(),
    res: MaxHeap::new(),
    topk: MaxHeap::new(),
    nb_ids: FixedArray::make(64, 0),
    nb_dists: FixedArray::make(64, 0.0),
    ndc: 0,
  }
}

///|
pub fn SearchScratch::capacity(self : SearchScratch) -> Int32 {
  self.visited_stamp.length()
}

///|
pub fn SearchScratch::reset(self : SearchScratch) -> Unit {
  // Guard against signed Int32 wraparound so stale stamps never collide.
  if self.cur_stamp >= 2147483640 {
    for i in 0..<self.visited_stamp.length() {
      self.visited_stamp[i] = 0
    }
    self.cur_stamp = 1
  } else {
    self.cur_stamp = self.cur_stamp + 1
  }
  self.cand.clear()
  self.res.clear()
  self.topk.clear()
  self.ndc = 0
}

///|
pub fn SearchScratch::is_visited(self : SearchScratch, id : Int32) -> Bool {
  self.visited_stamp[id] == self.cur_stamp
}

///|
pub fn SearchScratch::mark_visited(self : SearchScratch, id : Int32) -> Unit {
  self.visited_stamp[id] = self.cur_stamp
}

///|
pub fn SearchScratch::cand(self : SearchScratch) -> MinHeap {
  self.cand
}

///|
pub fn SearchScratch::res(self : SearchScratch) -> MaxHeap {
  self.res
}

///|
pub fn SearchScratch::topk(self : SearchScratch) -> MaxHeap {
  self.topk
}

///|
pub fn SearchScratch::add_ndc(self : SearchScratch, delta : Int32) -> Unit {
  self.ndc = self.ndc + delta
}

///|
pub fn SearchScratch::ensure_batch_cap(
  self : SearchScratch,
  need : Int32,
) -> (FixedArray[Int32], FixedArray[Double]) {
  if need > self.nb_ids.length() {
    let mut cap = self.nb_ids.length()
    if cap < 64 {
      cap = 64
    }
    while cap < need {
      if cap > 1073741823 {
        cap = need
      } else {
        cap = cap * 2
      }
    }
    self.nb_ids = FixedArray::make(cap, 0)
    self.nb_dists = FixedArray::make(cap, 0.0)
  }
  (self.nb_ids, self.nb_dists)
}

///|
pub fn SearchScratch::last_ndc(self : SearchScratch) -> Int32 {
  self.ndc
}
