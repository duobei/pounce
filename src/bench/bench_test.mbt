///|
test "native streaming load_fvecs and load_ivecs honor max_vecs on disk" {
  if @dist.simd_backend_name() == "moonbit" {
    return
  }
  let store = @dist.VectorStore::from_rows(L2Sq, [
    [Float::from_double(1.0), Float::from_double(2.0)],
    [Float::from_double(3.0), Float::from_double(4.0)],
    [Float::from_double(5.0), Float::from_double(6.0)],
  ])
  let fpath = "_build/pounce_bench_stream.fvecs"
  @dist.native_write_bytes(fpath, @bench.encode_fvecs(store))
  let loaded_all = @bench.load_fvecs(fpath, L2Sq)
  assert_eq(loaded_all.len(), 3)
  let loaded_two = @bench.load_fvecs(fpath, L2Sq, max_vecs=2)
  assert_eq(loaded_two.len(), 2)
  assert_true(
    (loaded_two.dist_between(0, 1) - store.dist_between(0, 1)).abs() < 1.0e-5,
  )
  let loaded_zero = @bench.load_fvecs(fpath, L2Sq, max_vecs=0)
  assert_eq(loaded_zero.len(), 0)

  let gt : Array[Array[Int32]] = [[1, 2], [3, 4, 5], [6]]
  let ipath = "_build/pounce_bench_stream.ivecs"
  @dist.native_write_bytes(ipath, @bench.encode_ivecs(gt))
  let loaded_gt = @bench.load_ivecs(ipath, max_vecs=2)
  assert_eq(loaded_gt.length(), 2)
  assert_eq(loaded_gt[0], [1, 2])
  assert_eq(loaded_gt[1], [3, 4, 5])
}

///|
test "rderr_at_k returns 0 for exact match and positive error for worse distances" {
  let exact : Array[@heap.ScoredNode] = [
    { id: 0, dist: 1.0, },
    { id: 1, dist: 2.0, },
  ]
  assert_true(@bench.rderr_at_k(exact, exact, 2).abs() < 1.0e-9)

  let approx : Array[@heap.ScoredNode] = [
    { id: 0, dist: 1.5, },
    { id: 2, dist: 3.0, },
  ]
  // ((1.5 - 1.0) / 1.0 + (3.0 - 2.0) / 2.0) / 2 = 0.5
  assert_true((@bench.rderr_at_k(approx, exact, 2) - 0.5).abs() < 1.0e-9)

  // Empty approx must not report 0.0 error
  assert_true((@bench.rderr_at_k([], exact, 2) - 1.0).abs() < 1.0e-9)
}
