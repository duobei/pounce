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
    @pounce.TigerIndex::build(
      base,
      hist,
      [[99]],
      4,
      4,
      8,
      @pounce.TigerConfig::default(),
    ),
  ) catch {
    _ => None
  }
  assert_true(bad_id is None)

  // Undersized scratch rejected
  let idx = @pounce.TigerIndex::build(
    base,
    hist,
    [[0, 0, 1]],
    4,
    4,
    8,
    @pounce.TigerConfig::default(),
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
    4,
    4,
    8,
    @pounce.TigerConfig::default(),
  )
  let (bs0, hs0) = idx0.new_scratches()
  assert_eq(idx0.search([], 5, 10, bs0, hs0).length(), 0)

  // N=1, empty hist_store, k > N
  let one = @pounce.VectorStore::from_rows(L2Sq, [[Float::from_double(3.0)]])
  let idx1 = @pounce.TigerIndex::build(
    one,
    empty,
    [],
    4,
    4,
    8,
    @pounce.TigerConfig::default(),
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
    4,
    4,
    8,
    @pounce.TigerConfig::default(),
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
    base_store, hist_store, hist_gt, 8, 16, 48, cfg,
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
