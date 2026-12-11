///|
test "min_heap and max_heap ordering invariants" {
  let min_h = MinHeap::new()
  min_h.push({ id: 3, dist: 5.0, })
  min_h.push({ id: 1, dist: 1.5, })
  min_h.push({ id: 2, dist: 3.0, })
  min_h.push({ id: 0, dist: 1.5, })
  assert_eq(min_h.pop(), { id: 0, dist: 1.5, })
  assert_eq(min_h.pop(), { id: 1, dist: 1.5, })
  assert_eq(min_h.pop(), { id: 2, dist: 3.0, })
  assert_eq(min_h.pop(), { id: 3, dist: 5.0, })
  assert_true(min_h.is_empty())

  let max_h = MaxHeap::new()
  max_h.push({ id: 0, dist: 2.0, })
  max_h.push({ id: 1, dist: 9.0, })
  max_h.push({ id: 2, dist: 4.5, })
  assert_eq(max_h.peek(), { id: 1, dist: 9.0, })
  let sorted = max_h.into_sorted_asc()
  assert_eq(sorted.length(), 3)
  assert_eq(sorted[0].id, 0)
  assert_eq(sorted[1].id, 2)
  assert_eq(sorted[2].id, 1)
}

///|
test "pack_edge and unpack roundtrip" {
  let k = pack_edge(12345, 67890)
  assert_eq(unpack_src(k), 12345)
  assert_eq(unpack_dst(k), 67890)
}

///|
test "edge utility accumulates p + g across batches" {
  let stats : Map[Int64, EdgeStats] = Map([])
  let e1 = pack_edge(1, 10)
  let e2 = pack_edge(1, 20)
  inc_p(stats, e1)
  inc_p(stats, e1)
  inc_g(stats, e1)
  inc_p(stats, e2)
  assert_eq(edge_utility(stats, 1, 10), 3)
  assert_eq(edge_utility(stats, 1, 20), 1)
  assert_eq(edge_utility(stats, 1, 99), 0)
}

///|
test "batch edge selection: earliest-batch tie-break, same-batch keep, p/g persistence" {
  let rows : Array[Array[Float]] = [
    [Float::from_double(0.0)],
    [Float::from_double(1.0)],
    [Float::from_double(2.0)],
    [Float::from_double(3.0)],
    [Float::from_double(4.0)],
  ]
  let store = VectorStore::from_rows(L2Sq, rows)
  let g = AugmentedGraph::new_empty(store, 0, 1)
  let stats : Map[Int64, EdgeStats] = Map([])

  // Batch 1: insert (0 -> 1) with score 1
  let b1 : Map[Int64, Bool] = Map([])
  let e01 = pack_edge(0, 1)
  inc_p(stats, e01)
  b1[e01] = true
  g.apply_batch_candidates(b1, stats, 1)
  assert_true(g.has_added_edge(0, 1))

  // Batch 2: (0 -> 2) also has score 1, earlier batch (1 < 2) must be replaced
  let b2 : Map[Int64, Bool] = Map([])
  let e02 = pack_edge(0, 2)
  inc_p(stats, e02)
  b2[e02] = true
  g.apply_batch_candidates(b2, stats, 2)
  assert_true(!g.has_added_edge(0, 1))
  assert_true(g.has_added_edge(0, 2))

  // Same batch (batch 2): (0 -> 3) tied at score 1 must NOT replace batch-2 edge (0 -> 2)
  let b2_same : Map[Int64, Bool] = Map([])
  let e03 = pack_edge(0, 3)
  inc_p(stats, e03)
  b2_same[e03] = true
  g.apply_batch_candidates(b2_same, stats, 2)
  assert_true(g.has_added_edge(0, 2))
  assert_true(!g.has_added_edge(0, 3))

  // Batch 3: previously evicted (0 -> 1) still retains p=1, one more proposal gives s=2 > 1
  let b3 : Map[Int64, Bool] = Map([])
  inc_p(stats, e01)
  b3[e01] = true
  g.apply_batch_candidates(b3, stats, 3)
  assert_eq(edge_utility(stats, 0, 1), 2)
  assert_true(g.has_added_edge(0, 1))
  assert_true(!g.has_added_edge(0, 2))
}

///|
test "search scratch stamp wraparound stays isolated across resets" {
  let scratch = SearchScratch::new(4)
  scratch.cur_stamp = 2147483639
  scratch.reset()
  scratch.mark_visited(2)
  assert_true(scratch.is_visited(2))
  assert_true(!scratch.is_visited(1))

  // Next reset triggers wraparound clear
  scratch.reset()
  assert_true(!scratch.is_visited(2))
  scratch.mark_visited(1)
  assert_true(scratch.is_visited(1))

  // Third reset increments cleanly from 1 -> 2
  scratch.reset()
  assert_true(!scratch.is_visited(1))
}
