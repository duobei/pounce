///|
fn print_usage() -> Unit {
  println("Usage: pounce [options]")
  println(
    "  (no options)             Run built-in 12K x 128d OOD stress benchmark",
  )
  println("  --base <path.fvecs>      Base vectors file (.fvecs)")
  println("  --hist <path.fvecs>      Historical OOD query vectors (.fvecs)")
  println("  --query <path.fvecs>     Test query vectors (.fvecs)")
  println(
    "  --hist-gt <path.ivecs>   Optional NN_k(h) (.ivecs; computed via pthreads if omitted)",
  )
  println(
    "  --query-gt <path.ivecs>  Optional test GT (.ivecs; computed via pthreads if omitted)",
  )
  println("  --metric <l2|dot|cosine> Distance metric (default: l2)")
  println("  --max-base <N>           Cap base vectors read (default: -1 all)")
  println(
    "  --max-hist <N>           Cap historical queries read (default: -1 all)",
  )
  println("  --max-query <N>          Cap test queries read (default: -1 all)")
  println("  --k <K>                  Top-K recall target (default: 10)")
  println(
    "  --k-gt <K_GT>            Historical NN count when computing GT (default: 25)",
  )
  println("  --reps <R>               Timed repetitions per ef (default: 5)")
}

///|
fn parse_i32_arg(flag : String, s : String) -> Int32 raise @dist.PounceError {
  if s.length() == 0 {
    raise InvalidParam("empty integer for \{flag}")
  }
  let mut neg = false
  let mut start = 0
  if s[0] == '-' {
    neg = true
    start = 1
  } else if s[0] == '+' {
    start = 1
  }
  if start >= s.length() {
    raise InvalidParam("invalid integer for \{flag}: \{s}")
  }
  let mut acc : Int64 = 0L
  for i in start..<s.length() {
    let ch = s[i].to_int()
    if ch < 48 || ch > 57 {
      raise InvalidParam("invalid integer for \{flag}: \{s}")
    }
    acc = acc * 10L + (ch - 48).to_int64()
    if acc > 2147483648L {
      raise InvalidParam("integer overflow for \{flag}: \{s}")
    }
  }
  let signed = if neg { -acc } else { acc }
  if signed < -2147483648L || signed > 2147483647L {
    raise InvalidParam("integer out of Int32 range for \{flag}: \{s}")
  }
  signed.to_int()
}

///|
fn parse_metric_arg(s : String) -> @dist.Metric raise @dist.PounceError {
  match s {
    "l2" => L2Sq
    "dot" => Dot
    "cosine" => Cosine
    _ => raise InvalidParam("unknown --metric '\{s}' (expected l2|dot|cosine)")
  }
}

///|
fn run_eval_curve(
  idx : @tiger.TigerIndex,
  test_queries : Array[Array[Float]],
  test_gt : Array[Array[Int32]],
  k : Int32,
  reps : Int32,
  efs : Array[Int32],
) -> Unit raise @dist.PounceError {
  if test_queries.length() == 0 || k <= 0 {
    raise InvalidParam(
      "test_queries must be non-empty and k (\{k}) must be > 0",
    )
  }
  if test_gt.length() < test_queries.length() {
    raise InvalidLength(
      "test_gt length \{test_gt.length()} < test_queries length \{test_queries.length()}",
    )
  }
  let (base_scratch, hist_scratch) = idx.new_scratches()
  let nq = test_queries.length().to_double()
  let eff_reps = if reps > 0 { reps } else { 1 }
  println(
    "Sustained QPS Stress (\{eff_reps * test_queries.length()} queries per ef):",
  )
  for ef in efs {
    // Warmup & recall outside timer so QPS reflects pure search throughput.
    let mut base_rec = 0.0
    let mut base_ndc : Int64 = 0L
    let mut tiger_rec = 0.0
    let mut tiger_ndc : Int64 = 0L
    for i in 0..<test_queries.length() {
      let q = test_queries[i]
      let gt = test_gt[i]
      let rb = idx.graph().beam_search(q, k, ef, base_scratch, use_added=false)
      base_rec = base_rec + @bench.recall_at_k(rb, gt, k)
      base_ndc = base_ndc + base_scratch.last_ndc().to_int64()

      let rt = idx.search(q, k, ef, base_scratch, hist_scratch)
      tiger_rec = tiger_rec + @bench.recall_at_k(rt, gt, k)
      tiger_ndc = tiger_ndc +
        base_scratch.last_ndc().to_int64() +
        hist_scratch.last_ndc().to_int64()
    }

    let t_b0 = @dist.monotonic_now_ns()
    for _rep in 0..<eff_reps {
      for q in test_queries {
        ignore(idx.graph().beam_search(q, k, ef, base_scratch, use_added=false))
      }
    }
    let t_b1 = @dist.monotonic_now_ns()

    let t_t0 = @dist.monotonic_now_ns()
    for _rep in 0..<eff_reps {
      for q in test_queries {
        ignore(idx.search(q, k, ef, base_scratch, hist_scratch))
      }
    }
    let t_t1 = @dist.monotonic_now_ns()

    let total_q = nq * eff_reps.to_double()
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
      "ef=\{ef} | Base: R@\{k}=\{base_rec / nq}, NDC=\{base_ndc.to_double() / nq}, QPS=\{base_qps} (\{base_us} us/q) | TIGER: R@\{k}=\{tiger_rec / nq}, NDC=\{tiger_ndc.to_double() / nq}, QPS=\{tiger_qps} (\{tiger_us} us/q)",
    )
  }
}

///|
fn run_synthetic_stress() -> Unit raise @dist.PounceError {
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
  println(
    "Exact GT (\{n_hist_init}x\{n_base_init}x\{dim}d): 1T=\{(t_gt1_1 - t_gt1_0).to_double() / 1000000.0} ms, multi-thread=\{(t_gtp_1 - t_gtp_0).to_double() / 1000000.0} ms",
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
    init_base,
    init_hist,
    hist_gt,
    m_base=12,
    m_add=24,
    ef_con=64,
    config=cfg,
  )
  let t_build1 = @dist.monotonic_now_ns()
  println(
    "Initial build (\{n_base_init} base, \{n_hist_init} hist): \{(t_build1 - t_build0).to_double() / 1000000.0} ms | base_edges=\{built_idx.graph().total_base_edges()}, added_edges=\{built_idx.graph().total_added_edges()}",
  )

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

  let t_inc0 = @dist.monotonic_now_ns()
  idx.insert_base(inc_base, ef_con=64)
  let t_inc1 = @dist.monotonic_now_ns()
  idx.ingest_history_auto(inc_hist, k_gt, threads=0)
  let t_inc2 = @dist.monotonic_now_ns()
  println(
    "Incremental update: insert_base(+\{n_base_inc})=\{(t_inc1 - t_inc0).to_double() / 1000000.0} ms, ingest_history_auto(+\{n_hist_inc})=\{(t_inc2 - t_inc1).to_double() / 1000000.0} ms | total_nodes=\{idx.graph().num_nodes()}, added_edges=\{idx.graph().total_added_edges()}",
  )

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

  run_eval_curve(idx, test_queries, test_gt, k, 25, [32, 64, 128, 256])
}

///|
fn run_fvecs_cli(args : Array[String]) -> Unit raise @dist.PounceError {
  let mut base_path = ""
  let mut hist_path = ""
  let mut query_path = ""
  let mut hist_gt_path = ""
  let mut query_gt_path = ""
  let mut metric : @dist.Metric = L2Sq
  let mut max_base = -1
  let mut max_hist = -1
  let mut max_query = -1
  let mut k = 10
  let mut k_gt = 25
  let mut reps = 5

  let mut i = 1
  while i < args.length() {
    let flag = args[i]
    if flag == "--help" || flag == "-h" {
      print_usage()
      return
    }
    if i + 1 >= args.length() {
      raise InvalidParam("missing value for flag \{flag}")
    }
    let val = args[i + 1]
    match flag {
      "--base" => base_path = val
      "--hist" => hist_path = val
      "--query" => query_path = val
      "--hist-gt" => hist_gt_path = val
      "--query-gt" => query_gt_path = val
      "--metric" => metric = parse_metric_arg(val)
      "--max-base" => max_base = parse_i32_arg(flag, val)
      "--max-hist" => max_hist = parse_i32_arg(flag, val)
      "--max-query" => max_query = parse_i32_arg(flag, val)
      "--k" => k = parse_i32_arg(flag, val)
      "--k-gt" => k_gt = parse_i32_arg(flag, val)
      "--reps" => reps = parse_i32_arg(flag, val)
      _ => raise InvalidParam("unknown flag: \{flag}")
    }
    i = i + 2
  }

  if base_path == "" || hist_path == "" || query_path == "" {
    raise InvalidParam(
      "--base, --hist, and --query are all required in dataset mode",
    )
  }
  if k <= 0 || k_gt <= 0 {
    raise InvalidParam("--k (\{k}) and --k-gt (\{k_gt}) must be > 0")
  }

  println(
    "Pounce (虎迹) — Dataset Benchmark (SIMD: \{@dist.simd_backend_name()})",
  )
  let base_store = @bench.load_fvecs(base_path, metric, max_vecs=max_base)
  let hist_store = @bench.load_fvecs(hist_path, metric, max_vecs=max_hist)
  let query_store = @bench.load_fvecs(query_path, metric, max_vecs=max_query)
  println(
    "Loaded: N_base=\{base_store.len()}, N_hist=\{hist_store.len()}, N_query=\{query_store.len()}, dim=\{base_store.dim()}",
  )

  let hist_gt = if hist_gt_path != "" {
    @bench.load_ivecs(hist_gt_path, max_vecs=hist_store.len())
  } else {
    let nodes = base_store.exact_top_k_batch(hist_store, k_gt, threads=0)
    let out : Array[Array[Int32]] = Array(capacity=nodes.length())
    for row in nodes {
      let ids : Array[Int32] = Array(capacity=row.length())
      for item in row {
        ids.push(item.id)
      }
      out.push(ids)
    }
    out
  }

  let query_gt = if query_gt_path != "" {
    @bench.load_ivecs(query_gt_path, max_vecs=query_store.len())
  } else {
    let nodes = base_store.exact_top_k_batch(query_store, k, threads=0)
    let out : Array[Array[Int32]] = Array(capacity=nodes.length())
    for row in nodes {
      let ids : Array[Int32] = Array(capacity=row.length())
      for item in row {
        ids.push(item.id)
      }
      out.push(ids)
    }
    out
  }

  let test_queries : Array[Array[Float]] = Array(capacity=query_store.len())
  for q in 0..<query_store.len() {
    test_queries.push(query_store.copy_row(q))
  }

  let t0 = @dist.monotonic_now_ns()
  let idx = @tiger.TigerIndex::build(
    base_store,
    hist_store,
    hist_gt,
    m_base=16,
    m_add=48,
    ef_con=200,
  )
  let t1 = @dist.monotonic_now_ns()
  println(
    "Built in \{(t1 - t0).to_double() / 1000000.0} ms | base_edges=\{idx.graph().total_base_edges()}, added_edges=\{idx.graph().total_added_edges()}",
  )
  run_eval_curve(idx, test_queries, query_gt, k, reps, [32, 64, 128, 256])
}

///|
fn main {
  let args = @env.args()
  if args.length() <= 1 {
    run_synthetic_stress() catch {
      err => abort("Benchmark error: \{err}")
    }
  } else {
    run_fvecs_cli(args) catch {
      err => abort("CLI error: \{err}")
    }
  }
}
