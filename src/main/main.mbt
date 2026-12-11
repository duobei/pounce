///|
fn run_bench() -> Unit raise @dist.PounceError {
  let n_base_init = 10000
  let n_base_inc = 2000
  let n_hist_init = 2000
  let n_hist_inc = 500
  let n_test = 200
  let dim = 128
  let n_clusters = 32
  let k = 10
  let k_gt = 25

  println("Pounce (虎迹) — TIGER 128d OOD Stress & Incremental Benchmark")
  println("SIMD Backend: \{@dist.simd_backend_name()}")
  println(
    "Scale: N_base=\{n_base_init}+\{n_base_inc}, N_hist=\{n_hist_init}+\{n_hist_inc}, N_test=\{n_test}, dim=\{dim}, clusters=\{n_clusters}",
  )

  let (full_base, full_hist, test_queries) = @bench.generate_synthetic_ood(
    n_base_init + n_base_inc,
    n_hist_init + n_hist_inc,
    n_test,
    dim,
    n_clusters,
    20261211UL,
  )

  let init_base_rows : Array[Array[Float]] = Array(capacity=n_base_init)
  for i in 0..<n_base_init {
    init_base_rows.push(full_base.copy_row(i))
  }
  let inc_base_rows : Array[Array[Float]] = Array(capacity=n_base_inc)
  for i in n_base_init..<(n_base_init + n_base_inc) {
    inc_base_rows.push(full_base.copy_row(i))
  }
  let init_base = @dist.VectorStore::from_rows(L2Sq, init_base_rows)
  let inc_base = @dist.VectorStore::from_rows(L2Sq, inc_base_rows)

  let init_hist_rows : Array[Array[Float]] = Array(capacity=n_hist_init)
  for i in 0..<n_hist_init {
    init_hist_rows.push(full_hist.copy_row(i))
  }
  let inc_hist_rows : Array[Array[Float]] = Array(capacity=n_hist_inc)
  for i in n_hist_init..<(n_hist_init + n_hist_inc) {
    inc_hist_rows.push(full_hist.copy_row(i))
  }
  let init_hist = @dist.VectorStore::from_rows(L2Sq, init_hist_rows)
  let inc_hist = @dist.VectorStore::from_rows(L2Sq, inc_hist_rows)

  let t_gt1_0 = @dist.monotonic_now_ns()
  ignore(init_base.exact_top_k_batch(init_hist, k_gt, threads=1))
  let t_gt1_1 = @dist.monotonic_now_ns()
  let t_gtp_0 = @dist.monotonic_now_ns()
  let hist_gt_nodes = init_base.exact_top_k_batch(init_hist, k_gt, threads=0)
  let t_gtp_1 = @dist.monotonic_now_ns()
  let gt_1t_ms = (t_gt1_1 - t_gt1_0).to_double() / 1000000.0
  let gt_mt_ms = (t_gtp_1 - t_gtp_0).to_double() / 1000000.0
  println(
    "Exact GT (\{n_hist_init}x\{n_base_init}x\{dim}d): 1T=\{gt_1t_ms} ms, multi-thread=\{gt_mt_ms} ms",
  )

  let hist_gt : Array[Array[Int32]] = Array(capacity=hist_gt_nodes.length())
  for row in hist_gt_nodes {
    let ids : Array[Int32] = Array(capacity=row.length())
    for item in row {
      ids.push(item.id)
    }
    hist_gt.push(ids)
  }

  let cfg : @tiger.TigerConfig = {
    ef_sim: 24,
    batch_size: 400,
    m_hist: 16,
    ef_con_hist: 50,
    top_m: 5,
    ef_hist: 10,
    beta: 0.6,
    eta: 0.15,
  }
  let t_build0 = @dist.monotonic_now_ns()
  let built_idx = @tiger.TigerIndex::build(
    init_base, init_hist, hist_gt, 12, 24, 64, cfg,
  )
  let t_build1 = @dist.monotonic_now_ns()
  let build_ms = (t_build1 - t_build0).to_double() / 1000000.0
  println(
    "Initial build (\{n_base_init} base, \{n_hist_init} hist): \{build_ms} ms | base_edges=\{built_idx.graph().total_base_edges()}, added_edges=\{built_idx.graph().total_added_edges()}",
  )

  // Save & reload PNC2 before incremental stress phase
  let bench_path = "/tmp/pounce_stress.pnc2"
  let t_ser0 = @dist.monotonic_now_ns()
  built_idx.save(bench_path)
  let t_ser1 = @dist.monotonic_now_ns()
  let idx = @tiger.TigerIndex::load(bench_path)
  let t_load1 = @dist.monotonic_now_ns()
  let kb = idx.to_bytes().length().to_double() / 1024.0
  println(
    "Persistence (PNC2): size=\{kb} KB, save=\{(t_ser1 - t_ser0).to_double() / 1000000.0} ms, disk_load=\{(t_load1 - t_ser1).to_double() / 1000000.0} ms",
  )

  // Incremental online growth: +2,000 base vectors + +500 OOD historical queries
  let t_inc0 = @dist.monotonic_now_ns()
  idx.insert_base(inc_base, ef_con=64)
  let t_inc1 = @dist.monotonic_now_ns()
  idx.ingest_history_auto(inc_hist, k_gt, threads=0)
  let t_inc2 = @dist.monotonic_now_ns()
  println(
    "Incremental update: insert_base(+\{n_base_inc})=\{(t_inc1 - t_inc0).to_double() / 1000000.0} ms, ingest_history_auto(+\{n_hist_inc})=\{(t_inc2 - t_inc1).to_double() / 1000000.0} ms | total_nodes=\{idx.graph().num_nodes()}, added_edges=\{idx.graph().total_added_edges()}",
  )

  // Compute exact test ground truth over the full 12,000-node store
  let test_store = @dist.VectorStore::from_rows(L2Sq, test_queries)
  let test_exact = full_base.exact_top_k_batch(test_store, k, threads=0)
  let test_gt : Array[Array[Int32]] = Array(capacity=test_exact.length())
  for row in test_exact {
    let ids : Array[Int32] = Array(capacity=row.length())
    for item in row {
      ids.push(item.id)
    }
    test_gt.push(ids)
  }

  let (base_scratch, hist_scratch) = idx.new_scratches()
  let nq = test_queries.length().to_double()
  let reps = 25 // 25 * 200 = 5,000 sustained queries per ef
  let efs = [32, 64, 128, 256]

  println("Sustained QPS Stress (\{reps * n_test} queries per ef):")
  for ef in efs {
    // Separate warmup & accuracy metrics from timed loops to keep QPS free of recall overhead.
    let mut base_rec = 0.0
    let mut base_rderr = 0.0
    let mut base_ndc : Int64 = 0L
    let mut tiger_rec = 0.0
    let mut tiger_rderr = 0.0
    let mut tiger_ndc : Int64 = 0L
    for i in 0..<test_queries.length() {
      let q = test_queries[i]
      let gt = test_gt[i]
      let ex = test_exact[i]
      let rb = idx.graph().beam_search(q, k, ef, base_scratch, use_added=false)
      base_rec = base_rec + @bench.recall_at_k(rb, gt, k)
      base_rderr = base_rderr + @bench.rderr_at_k(rb, ex, k)
      base_ndc = base_ndc + base_scratch.last_ndc().to_int64()

      let rt = idx.search(q, k, ef, base_scratch, hist_scratch)
      tiger_rec = tiger_rec + @bench.recall_at_k(rt, gt, k)
      tiger_rderr = tiger_rderr + @bench.rderr_at_k(rt, ex, k)
      tiger_ndc = tiger_ndc +
        base_scratch.last_ndc().to_int64() +
        hist_scratch.last_ndc().to_int64()
    }

    let t_b0 = @dist.monotonic_now_ns()
    for _rep in 0..<reps {
      for q in test_queries {
        ignore(idx.graph().beam_search(q, k, ef, base_scratch, use_added=false))
      }
    }
    let t_b1 = @dist.monotonic_now_ns()

    let t_t0 = @dist.monotonic_now_ns()
    for _rep in 0..<reps {
      for q in test_queries {
        ignore(idx.search(q, k, ef, base_scratch, hist_scratch))
      }
    }
    let t_t1 = @dist.monotonic_now_ns()

    let total_q = nq * reps.to_double()
    let base_ns = (t_b1 - t_b0).to_double()
    let tiger_ns = (t_t1 - t_t0).to_double()
    let base_qps = if base_ns > 0.0 {
      total_q * 1000000000.0 / base_ns
    } else {
      0.0
    }
    let tiger_qps = if tiger_ns > 0.0 {
      total_q * 1000000000.0 / tiger_ns
    } else {
      0.0
    }
    let base_us = base_ns / 1000.0 / total_q
    let tiger_us = tiger_ns / 1000.0 / total_q
    println(
      "ef=\{ef} | Base: R@\{k}=\{base_rec / nq}, rderr=\{base_rderr / nq}, NDC=\{base_ndc.to_double() / nq}, QPS=\{base_qps} (\{base_us} us/q) | TIGER: R@\{k}=\{tiger_rec / nq}, rderr=\{tiger_rderr / nq}, NDC=\{tiger_ndc.to_double() / nq}, QPS=\{tiger_qps} (\{tiger_us} us/q)",
    )
  }
}

///|
fn main {
  run_bench() catch {
    err => abort("Benchmark error: \{err}")
  }
}
