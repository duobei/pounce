///|
/// A vector identifier paired with its distance to a query.
#derive(Eq, Debug)
pub(all) struct ScoredNode {
  id : Int32
  dist : Double
}

///|
fn cmp_scored_asc(a : ScoredNode, b : ScoredNode) -> Int32 {
  if a.dist < b.dist {
    -1
  } else if a.dist > b.dist {
    1
  } else {
    a.id.compare(b.id)
  }
}

///|
/// Binary min-heap ordered by ascending `dist` (tie-broken by ascending `id`).
priv struct MinHeap {
  items : Array[ScoredNode]
}

///|
fn MinHeap::new() -> MinHeap {
  { items: [], }
}

///|
fn MinHeap::clear(self : MinHeap) -> Unit {
  self.items.clear()
}

///|
fn MinHeap::is_empty(self : MinHeap) -> Bool {
  self.items.length() == 0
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
fn MinHeap::push(self : MinHeap, node : ScoredNode) -> Unit {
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
fn MinHeap::pop(self : MinHeap) -> ScoredNode {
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
/// Binary max-heap ordered by descending `dist` (largest distance at root).
priv struct MaxHeap {
  items : Array[ScoredNode]
}

///|
fn MaxHeap::new() -> MaxHeap {
  { items: [], }
}

///|
fn MaxHeap::clear(self : MaxHeap) -> Unit {
  self.items.clear()
}

///|
fn MaxHeap::length(self : MaxHeap) -> Int32 {
  self.items.length()
}

///|
fn MaxHeap::peek(self : MaxHeap) -> ScoredNode {
  self.items[0]
}

///|
fn MaxHeap::push(self : MaxHeap, node : ScoredNode) -> Unit {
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
fn MaxHeap::pop(self : MaxHeap) -> ScoredNode {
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
/// Drain heap into an ascending-distance sorted array.
fn MaxHeap::into_sorted_asc(self : MaxHeap) -> Array[ScoredNode] {
  let n = self.items.length()
  let out = Array::make(n, { id: -1, dist: 0.0, })
  for i = n - 1; i >= 0; i = i - 1 {
    out[i] = self.pop()
  }
  out
}

///|
/// Reusable per-query scratch workspace avoiding O(N) bitset clears and heap reallocations.
pub struct SearchScratch {
  priv visited_stamp : FixedArray[Int32]
  priv mut cur_stamp : Int32
  priv cand : MinHeap
  priv res : MaxHeap
  priv topk : MaxHeap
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
    ndc: 0,
  }
}

///|
pub fn SearchScratch::capacity(self : SearchScratch) -> Int32 {
  self.visited_stamp.length()
}

///|
/// Reset scratch state for a new query in O(1) amortized time.
pub fn SearchScratch::reset(self : SearchScratch) -> Unit {
  if self.cur_stamp >= 2147483640 {
    for i = 0; i < self.visited_stamp.length(); i = i + 1 {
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
fn SearchScratch::is_visited(self : SearchScratch, id : Int32) -> Bool {
  self.visited_stamp[id] == self.cur_stamp
}

///|
fn SearchScratch::mark_visited(self : SearchScratch, id : Int32) -> Unit {
  self.visited_stamp[id] = self.cur_stamp
}

///|
/// Return the number of distance computations performed in the last query.
pub fn SearchScratch::last_ndc(self : SearchScratch) -> Int32 {
  self.ndc
}
