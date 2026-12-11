///|
test "vector store distance metrics L2Sq Dot Cosine" {
  let rows : Array[Array[Float]] = [
    [Float::from_double(1.0), Float::from_double(0.0)],
    [Float::from_double(0.0), Float::from_double(2.0)],
    [Float::from_double(3.0), Float::from_double(4.0)],
  ]
  let l2 = @pounce.VectorStore::from_rows(L2Sq, rows)
  let q = [Float::from_double(1.0), Float::from_double(0.0)]
  let top_l2 = l2.exact_top_k(q, 2)
  assert_eq(top_l2[0].id, 0)
  assert_true(top_l2[0].dist < 0.0001)
  assert_eq(top_l2[1].id, 1)

  let cos = @pounce.VectorStore::from_rows(Cosine, rows)
  let top_cos = cos.exact_top_k(
    [Float::from_double(6.0), Float::from_double(8.0)],
    1,
  )
  assert_eq(top_cos[0].id, 2)
  assert_true(top_cos[0].dist < 0.0001)

  let dot = @pounce.VectorStore::from_rows(Dot, rows)
  let top_dot = dot.exact_top_k(
    [Float::from_double(1.0), Float::from_double(1.0)],
    1,
  )
  assert_eq(top_dot[0].id, 2)
}

///|
test "input validation rejects malformed stores, history, and scratches" {
  // Ragged rows
  let ragged = Some(
    @pounce.VectorStore::from_rows(L2Sq, [
      [Float::from_double(1.0), Float::from_double(2.0)],
      [Float::from_double(1.0)],
    ]),
  ) catch {
    _ => None
  }
  assert_true(ragged is None)

  // NaN value rejected
  let nan_val = Float::from_double(0.0 / 0.0)
  let nan_res = Some(@pounce.VectorStore::from_rows(L2Sq, [[nan_val]])) catch {
    _ => None
  }
  assert_true(nan_res is None)

  // Out-of-range hist_gt ID rejected
  let base = @pounce.VectorStore::from_rows(L2Sq, [
    [Float::from_double(0.0)],
    [Float::from_double(1.0)],
  ])
  let hist = @pounce.VectorStore::from_rows(L2Sq, [[Float::from_double(0.5)]])
  let bad_id = Some(
    @pounce.TigerIndex::build(base, hist, [[99]], m_base=4, m_add=4, ef_con=8),
  ) catch {
    _ => None
  }
  assert_true(bad_id is None)

  // Undersized scratch rejected
  let idx = @pounce.TigerIndex::build(
    base,
    hist,
    [[0, 0, 1]],
    m_base=4,
    m_add=4,
    ef_con=8,
  )
  let tiny = @pounce.SearchScratch::new(1)
  let (_, hs) = idx.new_scratches()
  let bad_scratch = Some(idx.search([Float::from_double(0.5)], 2, 4, tiny, hs)) catch {
    _ => None
  }
  assert_true(bad_scratch is None)
}

///|
test "edge cases: N=0, N=1, k>N, empty hist_store, empty hist_gt, duplicate approx in recall" {
  // N=0
  let empty = @pounce.VectorStore::from_rows(L2Sq, [])
  let idx0 = @pounce.TigerIndex::build(
    empty,
    empty,
    [],
    m_base=4,
    m_add=4,
    ef_con=8,
  )
  let (bs0, hs0) = idx0.new_scratches()
  assert_eq(idx0.search([], 5, 10, bs0, hs0).length(), 0)

  // N=1, empty hist_store, k > N
  let one = @pounce.VectorStore::from_rows(L2Sq, [[Float::from_double(3.0)]])
  let idx1 = @pounce.TigerIndex::build(
    one,
    empty,
    [],
    m_base=4,
    m_add=4,
    ef_con=8,
  )
  let (bs1, hs1) = idx1.new_scratches()
  let res1 = idx1.search([Float::from_double(3.0)], 10, 10, bs1, hs1)
  assert_eq(res1.length(), 1)
  assert_eq(res1[0].id, 0)

  // Empty hist_gt[h] falls back cleanly to entry point
  let hist1 = @pounce.VectorStore::from_rows(L2Sq, [[Float::from_double(2.0)]])
  let idx_empty_gt = @pounce.TigerIndex::build(
    one,
    hist1,
    [[]],
    m_base=4,
    m_add=4,
    ef_con=8,
  )
  let (bs2, hs2) = idx_empty_gt.new_scratches()
  let res2 = idx_empty_gt.search([Float::from_double(3.0)], 5, 5, bs2, hs2)
  assert_eq(res2.length(), 1)

  // recall_at_k deduplicates repeated approximate IDs
  let dup_approx : Array[@pounce.ScoredNode] = [
    { id: 0, dist: 0.1, },
    { id: 0, dist: 0.1, },
  ]
  let rec = @pounce.recall_at_k(dup_approx, [0, 1], 2)
  assert_true(rec > 0.49 && rec < 0.51)
}

///|
test "base graph beam search achieves high recall on ID queries" {
  let (base_store, _, _) = @pounce.generate_synthetic_ood(
    400, 10, 10, 16, 8, 42UL,
  )
  let g = @pounce.AugmentedGraph::build_base(base_store, 12, 0, 64)
  assert_true(g.total_base_edges() > 0)

  let scratch = @pounce.SearchScratch::new(base_store.len())
  let mut sum_recall = 0.0
  let num_q = 20
  for i = 0; i < num_q; i = i + 1 {
    let q = base_store.copy_row(i * 17 % base_store.len())
    let gt_nodes = base_store.exact_top_k(q, 10)
    let gt : Array[Int32] = []
    for j = 0; j < gt_nodes.length(); j = j + 1 {
      gt.push(gt_nodes[j].id)
    }
    let approx = g.beam_search(q, 10, 48, scratch, use_added=false)
    sum_recall = sum_recall + @pounce.recall_at_k(approx, gt, 10)
  }
  let avg_recall = sum_recall / num_q.to_double()
  assert_true(avg_recall >= 0.90)
}

///|
test "TIGER matches or beats base recall across ef and reduces NDC at high recall" {
  let (base_store, hist_store, test_queries) = @pounce.generate_synthetic_ood(
    500, 160, 30, 16, 12, 20261211UL,
  )
  let k_gt = 20
  let hist_gt : Array[Array[Int32]] = []
  for h = 0; h < hist_store.len(); h = h + 1 {
    let q = hist_store.copy_row(h)
    let exact = base_store.exact_top_k(q, k_gt)
    let ids : Array[Int32] = []
    for j = 0; j < exact.length(); j = j + 1 {
      ids.push(exact[j].id)
    }
    hist_gt.push(ids)
  }

  let cfg : @pounce.TigerConfig = {
    ef_sim: 16,
    batch_size: 40,
    m_hist: 12,
    ef_con_hist: 32,
    top_m: 5,
    ef_hist: 10,
    beta: 0.6,
    eta: 0.15,
  }
  let idx = @pounce.TigerIndex::build(
    base_store,
    hist_store,
    hist_gt,
    m_base=8,
    m_add=16,
    ef_con=48,
    config=cfg,
  )
  assert_true(idx.graph().total_added_edges() > 0)

  let (base_scratch, hist_scratch) = idx.new_scratches()

  // At ef=64, TIGER matches/exceeds base recall while doing fewer distance computations
  let mut base_recall = 0.0
  let mut tiger_recall = 0.0
  let mut base_ndc = 0
  let mut tiger_ndc = 0

  for i = 0; i < test_queries.length(); i = i + 1 {
    let q = test_queries[i]
    let exact = base_store.exact_top_k(q, 10)
    let gt : Array[Int32] = []
    for j = 0; j < exact.length(); j = j + 1 {
      gt.push(exact[j].id)
    }

    let r_base = idx
      .graph()
      .beam_search(q, 10, 64, base_scratch, use_added=false)
    base_recall = base_recall + @pounce.recall_at_k(r_base, gt, 10)
    base_ndc = base_ndc + base_scratch.last_ndc()

    let r_tiger = idx.search(q, 10, 64, base_scratch, hist_scratch)
    tiger_recall = tiger_recall + @pounce.recall_at_k(r_tiger, gt, 10)
    tiger_ndc = tiger_ndc + base_scratch.last_ndc() + hist_scratch.last_ndc()
  }

  let avg_base = base_recall / test_queries.length().to_double()
  let avg_tiger = tiger_recall / test_queries.length().to_double()
  assert_true(avg_tiger >= avg_base - 0.01)
  assert_true(avg_tiger >= 0.95)
  assert_true(tiger_ndc < base_ndc)
}

///|
test "tiger index binary persistence round-trip and disk save/load" {
  let (base_store, hist_store, test_queries) = @pounce.generate_synthetic_ood(
    180, 50, 12, 32, 6, 99123UL,
  )
  let hist_gt : Array[Array[Int32]] = []
  for h = 0; h < hist_store.len(); h = h + 1 {
    let exact = base_store.exact_top_k(hist_store.copy_row(h), 12)
    let ids : Array[Int32] = []
    for j = 0; j < exact.length(); j = j + 1 {
      ids.push(exact[j].id)
    }
    hist_gt.push(ids)
  }
  let cfg : @pounce.TigerConfig = {
    ef_sim: 12,
    batch_size: 25,
    m_hist: 8,
    ef_con_hist: 24,
    top_m: 4,
    ef_hist: 8,
    beta: 0.6,
    eta: 0.15,
  }
  let idx = @pounce.TigerIndex::build(
    base_store,
    hist_store,
    hist_gt,
    m_base=8,
    m_add=12,
    ef_con=32,
    config=cfg,
  )

  // In-memory bytes round-trip
  let blob = idx.to_bytes()
  let loaded = @pounce.TigerIndex::from_bytes(blob)
  assert_eq(loaded.graph().num_nodes(), idx.graph().num_nodes())
  assert_eq(loaded.graph().total_base_edges(), idx.graph().total_base_edges())
  assert_eq(loaded.graph().total_added_edges(), idx.graph().total_added_edges())

  let (sb1, sh1) = idx.new_scratches()
  let (sb2, sh2) = loaded.new_scratches()
  for i = 0; i < test_queries.length(); i = i + 1 {
    let r1 = idx.search(test_queries[i], 8, 32, sb1, sh1)
    let r2 = loaded.search(test_queries[i], 8, 32, sb2, sh2)
    assert_eq(r1.length(), r2.length())
    for j = 0; j < r1.length(); j = j + 1 {
      assert_eq(r1[j].id, r2[j].id)
      assert_true((r1[j].dist - r2[j].dist).abs() < 1.0e-9)
    }
  }

  // Native file save/load round-trip (uses _build/ so it works on Linux, macOS, and Windows)
  if @pounce.simd_backend_name() != "moonbit" {
    let path = "_build/pounce_test_persist.pnc2"
    idx.save(path)
    let from_disk = @pounce.TigerIndex::load(path)
    assert_eq(
      from_disk.graph().total_added_edges(),
      idx.graph().total_added_edges(),
    )
  }
}

///|
test "persistence rejects corrupted, truncated, and bad-magic blobs" {
  let empty_base = @pounce.VectorStore::from_flat(0, 0, L2Sq, [])
  let empty_hist = @pounce.VectorStore::from_flat(0, 0, L2Sq, [])
  let empty_idx = @pounce.TigerIndex::build(
    empty_base,
    empty_hist,
    [],
    m_base=4,
    m_add=4,
    ef_con=8,
  )
  let valid_blob = empty_idx.to_bytes()
  let roundtrip = @pounce.TigerIndex::from_bytes(valid_blob)
  assert_eq(roundtrip.graph().num_nodes(), 0)

  // Truncated blob
  let short_blob = Bytes::makei(10, fn(i) { valid_blob[i] })
  let r_short : @pounce.TigerIndex? = Some(
    @pounce.TigerIndex::from_bytes(short_blob),
  ) catch {
    _ => None
  }
  assert_true(r_short is None)

  // Bad magic
  let bad_magic = Bytes::makei(valid_blob.length(), fn(i) {
    if i == 0 {
      b'X'
    } else {
      valid_blob[i]
    }
  })
  let r_magic : @pounce.TigerIndex? = Some(
    @pounce.TigerIndex::from_bytes(bad_magic),
  ) catch {
    _ => None
  }
  assert_true(r_magic is None)

  // Corrupted payload byte (checksum mismatch)
  let corrupted = Bytes::makei(valid_blob.length(), fn(i) {
    if i == valid_blob.length() - 1 {
      (valid_blob[i].to_uint() ^ 0xFFU).to_byte()
    } else {
      valid_blob[i]
    }
  })
  let r_corrupt : @pounce.TigerIndex? = Some(
    @pounce.TigerIndex::from_bytes(corrupted),
  ) catch {
    _ => None
  }
  assert_true(r_corrupt is None)
}

///|
test "fvecs and ivecs encode/parse round-trip and validation" {
  let store = @pounce.VectorStore::from_rows(L2Sq, [
    [
      Float::from_double(1.5),
      Float::from_double(-2.25),
      Float::from_double(3.0),
    ],
    [Float::from_double(0.0), Float::from_double(4.5), Float::from_double(-1.0)],
    [Float::from_double(-3.0), Float::from_double(2.0), Float::from_double(0.5)],
  ])
  let fbytes = @pounce.encode_fvecs(store)
  let parsed_all = @pounce.parse_fvecs(fbytes, L2Sq)
  assert_eq(parsed_all.len(), 3)
  assert_eq(parsed_all.dim(), 3)
  assert_true(
    (parsed_all.dist_between(0, 1) - store.dist_between(0, 1)).abs() < 1.0e-5,
  )

  let parsed_cap = @pounce.parse_fvecs(fbytes, L2Sq, max_vecs=2)
  assert_eq(parsed_cap.len(), 2)

  // Truncated fvecs must fail
  let bad_fbytes = Bytes::makei(fbytes.length() - 2, fn(i) { fbytes[i] })
  let r_bad_f : @pounce.VectorStore? = Some(
    @pounce.parse_fvecs(bad_fbytes, L2Sq),
  ) catch {
    _ => None
  }
  assert_true(r_bad_f is None)

  // ivecs round-trip + max_vecs
  let gt : Array[Array[Int32]] = [[10, 2, 7], [0, 5], [9, 8, 7, 6]]
  let ibytes = @pounce.encode_ivecs(gt)
  let parsed_gt = @pounce.parse_ivecs(ibytes)
  assert_eq(parsed_gt.length(), 3)
  assert_eq(parsed_gt[0], [10, 2, 7])
  assert_eq(parsed_gt[1], [0, 5])
  assert_eq(parsed_gt[2], [9, 8, 7, 6])

  let parsed_gt_cap = @pounce.parse_ivecs(ibytes, max_vecs=2)
  assert_eq(parsed_gt_cap.length(), 2)
}

///|
test "simd backend name and monotonic clock work" {
  let backend = @pounce.simd_backend_name()
  assert_true(
    backend == "neon" ||
    backend == "avx2" ||
    backend == "scalar-c" ||
    backend == "moonbit",
  )
  let t0 = @pounce.monotonic_now_ns()
  let t1 = @pounce.monotonic_now_ns()
  assert_true(t1 >= t0)
}

///|
test "parallel exact_top_k_batch matches single-query exact_top_k across metrics" {
  let (base_l2, hist_l2, _) = @pounce.generate_synthetic_ood(
    200, 32, 4, 24, 5, 31415UL,
  )
  let b1 = base_l2.exact_top_k_batch(hist_l2, 10, threads=1)
  let b4 = base_l2.exact_top_k_batch(hist_l2, 10, threads=4)
  assert_eq(b1.length(), 32)
  assert_eq(b4.length(), 32)
  for q in 0..<hist_l2.len() {
    let single = base_l2.exact_top_k(hist_l2.copy_row(q), 10)
    assert_eq(b1[q].length(), single.length())
    assert_eq(b4[q].length(), single.length())
    for j in 0..<single.length() {
      assert_eq(b1[q][j].id, single[j].id)
      assert_eq(b4[q][j].id, single[j].id)
      assert_true((b4[q][j].dist - single[j].dist).abs() < 1.0e-6)
    }
  }

  // Cosine metric + k > n edge case
  let cos_base = @pounce.VectorStore::from_rows(Cosine, [
    [Float::from_double(1.0), Float::from_double(0.0), Float::from_double(0.0)],
    [Float::from_double(0.0), Float::from_double(1.0), Float::from_double(0.0)],
    [Float::from_double(1.0), Float::from_double(1.0), Float::from_double(0.0)],
  ])
  let cos_q = @pounce.VectorStore::from_rows(Cosine, [
    [Float::from_double(1.0), Float::from_double(0.1), Float::from_double(0.0)],
    [Float::from_double(0.0), Float::from_double(2.0), Float::from_double(0.0)],
  ])
  let cos_res = cos_base.exact_top_k_batch(cos_q, 10, threads=2)
  assert_eq(cos_res[0].length(), 3)
  assert_eq(cos_res[0][0].id, 0)
  assert_eq(cos_res[1][0].id, 1)
}

///|
test "incremental insert_base, ingest_history_auto, and PNC v2 state round-trip" {
  let (full_base, full_hist, test_queries) = @pounce.generate_synthetic_ood(
    240, 60, 12, 24, 6, 77777UL,
  )
  // Split base into 160 initial + 80 incremental
  let init_rows : Array[Array[Float]] = []
  for i in 0..<160 {
    init_rows.push(full_base.copy_row(i))
  }
  let extra_rows : Array[Array[Float]] = []
  for i in 160..<240 {
    extra_rows.push(full_base.copy_row(i))
  }
  let init_base = @pounce.VectorStore::from_rows(L2Sq, init_rows)
  let extra_base = @pounce.VectorStore::from_rows(L2Sq, extra_rows)

  // Split hist into 30 initial + 30 incremental
  let hist1_rows : Array[Array[Float]] = []
  for i in 0..<30 {
    hist1_rows.push(full_hist.copy_row(i))
  }
  let hist2_rows : Array[Array[Float]] = []
  for i in 30..<60 {
    hist2_rows.push(full_hist.copy_row(i))
  }
  let hist1 = @pounce.VectorStore::from_rows(L2Sq, hist1_rows)
  let hist2 = @pounce.VectorStore::from_rows(L2Sq, hist2_rows)

  let gt1_nodes = init_base.exact_top_k_batch(hist1, 12, threads=2)
  let gt1 : Array[Array[Int32]] = []
  for row in gt1_nodes {
    let ids : Array[Int32] = []
    for item in row {
      ids.push(item.id)
    }
    gt1.push(ids)
  }

  let cfg : @pounce.TigerConfig = {
    ef_sim: 12,
    batch_size: 15,
    m_hist: 8,
    ef_con_hist: 24,
    top_m: 4,
    ef_hist: 8,
    beta: 0.6,
    eta: 0.15,
  }
  let idx = @pounce.TigerIndex::build(
    init_base,
    hist1,
    gt1,
    m_base=8,
    m_add=12,
    ef_con=32,
    config=cfg,
  )
  assert_eq(idx.graph().num_nodes(), 160)
  assert_eq(idx.hist_count(), 30)
  assert_eq(idx.next_batch_id(), 3)

  // Save & reload PNC v2 before incremental updates
  let reloaded = @pounce.TigerIndex::from_bytes(idx.to_bytes())
  assert_eq(reloaded.next_batch_id(), 3)

  // Incrementally insert 80 new base vectors and ingest 30 new historical queries
  reloaded.insert_base(extra_base, ef_con=32)
  assert_eq(reloaded.graph().num_nodes(), 240)
  reloaded.ingest_history_auto(hist2, 12, threads=2)
  assert_eq(reloaded.hist_count(), 60)
  assert_eq(reloaded.next_batch_id(), 5)

  // Verify newly inserted vectors are directly retrievable as exact top-1 and overall recall is high
  let (sb, sh) = reloaded.new_scratches()
  let q_new = full_base.copy_row(200)
  let r_new = reloaded.graph().beam_search(q_new, 5, 64, sb)
  assert_eq(r_new[0].id, 200)
  assert_true(r_new[0].dist < 1.0e-6)

  let mut hits = 0.0
  for q in test_queries {
    let exact = full_base.exact_top_k(q, 8)
    let gt : Array[Int32] = []
    for item in exact {
      gt.push(item.id)
    }
    let res = reloaded.search(q, 8, 96, sb, sh)
    hits = hits + @pounce.recall_at_k(res, gt, 8)
  }
  assert_true(hits / test_queries.length().to_double() >= 0.85)
}
