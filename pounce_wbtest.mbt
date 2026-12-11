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

///|
fn ref_l2_sq(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut sum : Double = 0.0
  for i = 0; i < dim; i = i + 1 {
    let diff = a[off_a + i].to_double() - b[off_b + i].to_double()
    sum = sum + diff * diff
  }
  sum
}

///|
fn ref_dot(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut dot : Double = 0.0
  for i = 0; i < dim; i = i + 1 {
    dot = dot + a[off_a + i].to_double() * b[off_b + i].to_double()
  }
  dot
}

///|
test "simd l2_sq and dot match scalar reference across dims and offsets" {
  let rng = Rng::new(424242UL)
  let dims = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 64, 128, 131]
  for d_idx = 0; d_idx < dims.length(); d_idx = d_idx + 1 {
    let dim = dims[d_idx]
    let off_a = 3
    let off_b = 5
    let a = FixedArray::make(off_a + dim + 2, Float::from_double(0.0))
    let b = FixedArray::make(off_b + dim + 2, Float::from_double(0.0))
    for i = 0; i < a.length(); i = i + 1 {
      a[i] = rng.next_unit_float()
    }
    for i = 0; i < b.length(); i = i + 1 {
      b[i] = rng.next_unit_float()
    }
    let l2_simd = simd_l2_sq(a, off_a, b, off_b, dim)
    let l2_ref = ref_l2_sq(a, off_a, b, off_b, dim)
    let l2_tol = 1.0e-4 * (1.0 + l2_ref.abs())
    assert_true((l2_simd - l2_ref).abs() <= l2_tol)

    let dot_simd = simd_dot(a, off_a, b, off_b, dim)
    let dot_ref = ref_dot(a, off_a, b, off_b, dim)
    let dot_tol = 1.0e-4 * (1.0 + dot_ref.abs())
    assert_true((dot_simd - dot_ref).abs() <= dot_tol)
  }
}

///|
test "pnc1 rejects sparse-degree OOM DoS and non-unit cosine vectors" {
  // Craft a valid-checksum PNC1 blob with n=1, dim=1, m_base=1_000_000_000
  let w = BinWriter::new()
  w.buf.push(PNC_MAGIC_0)
  w.buf.push(PNC_MAGIC_1)
  w.buf.push(PNC_MAGIC_2)
  w.buf.push(PNC_MAGIC_3)
  w.write_u32_le(PNC_VERSION_V1)
  w.write_u32_le(0U)
  w.write_u32_le(0U)
  w.write_u64_le(0UL)
  // TigerConfig
  w.write_i32_le(16)
  w.write_i32_le(100)
  w.write_i32_le(8)
  w.write_i32_le(32)
  w.write_i32_le(4)
  w.write_i32_le(8)
  w.write_f64_le(0.6)
  w.write_f64_le(0.15)
  // Base graph: L2Sq, n=1, dim=1, data=[1.0], m_base=1_000_000_000, m_add=0, ep=0, base_deg=[0], add_deg=[0]
  w.write_i32_le(0)
  w.write_i32_le(1)
  w.write_i32_le(1)
  w.write_f32_le(Float::from_double(1.0))
  w.write_i32_le(1000000000)
  w.write_i32_le(0)
  w.write_i32_le(0)
  w.write_i32_le(0)
  w.write_i32_le(0)
  let total = w.buf.length()
  let payload_len = total - PNC_HEADER_LEN
  let checksum = fnv1a_64_array(w.buf, PNC_HEADER_LEN, total)
  w.patch_u32_le(12, payload_len.reinterpret_as_uint())
  w.patch_u64_le(16, checksum)
  let dos_blob = w.to_bytes()
  let res : TigerIndex? = Some(TigerIndex::from_bytes(dos_blob)) catch {
    _ => None
  }
  assert_true(res is None)

  // Craft a Cosine store with non-unit vector [2.0, 0.0] (norm_sq=4.0) -> must reject
  let cw = BinWriter::new()
  cw.write_i32_le(2) // Cosine
  cw.write_i32_le(1)
  cw.write_i32_le(2)
  cw.write_f32_le(Float::from_double(2.0))
  cw.write_f32_le(Float::from_double(0.0))
  let cr = BinReader::new(cw.to_bytes())
  let cres : VectorStore? = Some(read_store(cr)) catch { _ => None }
  assert_true(cres is None)
}

///|
test "native streaming load_fvecs and load_ivecs honor max_vecs on disk" {
  let store = VectorStore::from_rows(L2Sq, [
    [Float::from_double(1.0), Float::from_double(2.0)],
    [Float::from_double(3.0), Float::from_double(4.0)],
    [Float::from_double(5.0), Float::from_double(6.0)],
  ])
  let fpath = "/tmp/pounce_wb_stream.fvecs"
  native_write_bytes(fpath, encode_fvecs(store))
  let loaded_all = load_fvecs(fpath, L2Sq)
  assert_eq(loaded_all.len(), 3)
  let loaded_two = load_fvecs(fpath, L2Sq, max_vecs=2)
  assert_eq(loaded_two.len(), 2)
  assert_true(
    (loaded_two.dist_between(0, 1) - store.dist_between(0, 1)).abs() < 1.0e-5,
  )
  let loaded_zero = load_fvecs(fpath, L2Sq, max_vecs=0)
  assert_eq(loaded_zero.len(), 0)

  let gt : Array[Array[Int32]] = [[1, 2], [3, 4, 5], [6]]
  let ipath = "/tmp/pounce_wb_stream.ivecs"
  native_write_bytes(ipath, encode_ivecs(gt))
  let loaded_gt = load_ivecs(ipath, max_vecs=2)
  assert_eq(loaded_gt.length(), 2)
  assert_eq(loaded_gt[0], [1, 2])
  assert_eq(loaded_gt[1], [3, 4, 5])
}

///|
test "edge stats saturate safely without Int32 overflow and empty insert_nodes checks dim" {
  let stats : Map[Int64, EdgeStats] = Map([])
  let key = pack_edge(0, 1)
  stats[key] = { p: MAX_EDGE_STAT, g: MAX_EDGE_STAT, }
  inc_p(stats, key)
  inc_g(stats, key)
  assert_eq(edge_utility(stats, 0, 1), MAX_EDGE_STAT * 2)

  // Empty graph with dim=4 rejects inserting dim=2 vectors
  let empty4 = VectorStore::from_flat(0, 4, L2Sq, [])
  let g4 = AugmentedGraph::build_base(empty4, 4, 4, 8)
  let v2 = VectorStore::from_rows(L2Sq, [
    [Float::from_double(1.0), Float::from_double(2.0)],
  ])
  let res : AugmentedGraph? = Some(g4.insert_nodes(v2, 8)) catch { _ => None }
  assert_true(res is None)
}
