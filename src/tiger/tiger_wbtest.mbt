///|
test "tiger algorithm 2 bridges unreachable cluster and retains utility" {
  let rows : Array[Array[Float]] = [
    [Float::from_double(0.0), Float::from_double(0.0)],
    [Float::from_double(0.1), Float::from_double(0.0)],
    [Float::from_double(0.2), Float::from_double(0.0)],
    [Float::from_double(10.0), Float::from_double(0.0)],
    [Float::from_double(10.1), Float::from_double(0.0)],
  ]
  let store = @dist.VectorStore::from_rows(L2Sq, rows)
  let g = @graph.AugmentedGraph::build_base(store, 1, 4, 2)
  let hist = @dist.VectorStore::from_rows(L2Sq, [
    [Float::from_double(5.0), Float::from_double(0.0)],
  ])
  let hist_gt : Array[Array[Int32]] = [[0, 1, 3, 4]]
  let cfg : TigerConfig = {
    ef_sim: 2,
    batch_size: 1,
    m_hist: 2,
    ef_con_hist: 4,
    top_m: 1,
    ef_hist: 2,
    beta: 0.6,
    eta: 0.15,
  }
  augment_with_history(g, hist, hist_gt, cfg)
  assert_true(g.total_added_edges() > 0)

  let scratch = @heap.SearchScratch::new(store.len())
  let res = g.beam_search(
    [Float::from_double(10.05), Float::from_double(0.0)],
    2,
    4,
    scratch,
    use_added=true,
  )
  assert_true(res[0].id == 3 || res[0].id == 4)
}

///|
test "eviction breaks ties by earliest batch and preserves p/g after eviction" {
  let store = @dist.VectorStore::from_rows(L2Sq, [
    [Float::from_double(0.0)],
    [Float::from_double(1.0)],
    [Float::from_double(2.0)],
    [Float::from_double(3.0)],
  ])
  let g = @graph.AugmentedGraph::build_base(store, 0, 1, 1)
  let stats : Map[Int64, EdgeStats] = Map([])

  let b1 : Map[Int64, Bool] = Map([])
  let e01 = pack_edge(0, 1)
  inc_p(stats, e01)
  b1[e01] = true
  apply_batch_candidates(g, b1, stats, 1)
  assert_true(g.has_added_edge(0, 1))

  let b2 : Map[Int64, Bool] = Map([])
  let e02 = pack_edge(0, 2)
  inc_p(stats, e02)
  b2[e02] = true
  apply_batch_candidates(g, b2, stats, 2)
  assert_true(!g.has_added_edge(0, 1))
  assert_true(g.has_added_edge(0, 2))

  let b2_same : Map[Int64, Bool] = Map([])
  let e03 = pack_edge(0, 3)
  inc_p(stats, e03)
  b2_same[e03] = true
  apply_batch_candidates(g, b2_same, stats, 2)
  assert_true(g.has_added_edge(0, 2))
  assert_true(!g.has_added_edge(0, 3))

  let b3 : Map[Int64, Bool] = Map([])
  inc_p(stats, e01)
  b3[e01] = true
  apply_batch_candidates(g, b3, stats, 3)
  assert_eq(edge_utility(stats, 0, 1), 2)
  assert_true(g.has_added_edge(0, 1))
  assert_true(!g.has_added_edge(0, 2))
}

///|
test "pnc1 rejects sparse-degree OOM DoS and non-unit cosine vectors" {
  let w = BinWriter::new()
  w.buf.push(PNC_MAGIC_0)
  w.buf.push(PNC_MAGIC_1)
  w.buf.push(PNC_MAGIC_2)
  w.buf.push(PNC_MAGIC_3)
  w.write_u32_le(PNC_VERSION_V1)
  w.write_u32_le(0U)
  w.write_u32_le(0U)
  w.write_u64_le(0UL)
  w.write_i32_le(16)
  w.write_i32_le(100)
  w.write_i32_le(8)
  w.write_i32_le(32)
  w.write_i32_le(4)
  w.write_i32_le(8)
  w.write_f64_le(0.6)
  w.write_f64_le(0.15)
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
  let res : TigerIndex? = Some(TigerIndex::from_bytes(w.to_bytes())) catch {
    _ => None
  }
  assert_true(res is None)

  let cw = BinWriter::new()
  cw.write_i32_le(2)
  cw.write_i32_le(1)
  cw.write_i32_le(2)
  cw.write_f32_le(Float::from_double(2.0))
  cw.write_f32_le(Float::from_double(0.0))
  let cres : @dist.VectorStore? = Some(
    read_store(BinReader::new(cw.to_bytes())),
  ) catch {
    _ => None
  }
  assert_true(cres is None)
}

///|
test "edge stats saturate safely without Int32 overflow and empty insert_nodes checks dim" {
  let stats : Map[Int64, EdgeStats] = Map([])
  let key = pack_edge(0, 1)
  stats[key] = { p: MAX_EDGE_STAT, g: MAX_EDGE_STAT, }
  inc_p(stats, key)
  inc_g(stats, key)
  assert_eq(edge_utility(stats, 0, 1), MAX_EDGE_STAT * 2)

  let empty4 = @dist.VectorStore::from_flat(0, 4, L2Sq, [])
  let g4 = @graph.AugmentedGraph::build_base(empty4, 4, 4, 8)
  let v2 = @dist.VectorStore::from_rows(L2Sq, [
    [Float::from_double(1.0), Float::from_double(2.0)],
  ])
  let res : @graph.AugmentedGraph? = Some(g4.insert_nodes(v2, 8)) catch {
    _ => None
  }
  assert_true(res is None)
}
