///|
/// High-dimensional OOD ANNS benchmark comparing Base Graph (HNSW bottom-layer)
/// vs TIGER (虎迹 Pounce) with SIMD backend, disk PNC1 persistence round-trip, and pure QPS/latency metrics.
fn run_bench() -> Unit raise @pounce.PounceError {
  let n_base = 2400
  let n_hist = 600
  let n_test = 100
  let dim = 128
  let n_clusters = 20
  let k = 10
  let k_gt = 25

  println("Pounce (虎迹) — Phase 3 TIGER OOD Vector Search Benchmark")
  println("SIMD Backend: \{@pounce.simd_backend_name()}")
  println(
    "Dataset: N_base=\{n_base}, N_hist=\{n_hist}, N_test=\{n_test}, dim=\{dim}, clusters=\{n_clusters}",
  )

  let (base_store, hist_store, test_queries) = @pounce.generate_synthetic_ood(
    n_base, n_hist, n_test, dim, n_clusters, 20261211UL,
  )

  // Benchmark parallel exact_top_k_batch (1 thread vs auto pthreads + SIMD)
  let t_gt1_0 = @pounce.monotonic_now_ns()
  ignore(base_store.exact_top_k_batch(hist_store, k_gt, threads=1))
  let t_gt1_1 = @pounce.monotonic_now_ns()
  let t_gtp_0 = @pounce.monotonic_now_ns()
  let hist_gt_nodes = base_store.exact_top_k_batch(hist_store, k_gt, threads=0)
  let t_gtp_1 = @pounce.monotonic_now_ns()
  let gt_1t_ms = (t_gt1_1 - t_gt1_0).to_double() / 1000000.0
  let gt_mt_ms = (t_gtp_1 - t_gtp_0).to_double() / 1000000.0
  println(
    "Exact GT (\{n_hist}x\{n_base}x\{dim}d): 1T=\{gt_1t_ms} ms, multi-thread=\{gt_mt_ms} ms",
  )

  let hist_gt : Array[Array[Int32]] = Array(capacity=hist_gt_nodes.length())
  for row in hist_gt_nodes {
    let ids : Array[Int32] = Array(capacity=row.length())
    for item in row {
      ids.push(item.id)
    }
    hist_gt.push(ids)
  }

  let test_gt : Array[Array[Int32]] = Array(capacity=test_queries.length())
  for q in test_queries {
    let exact = base_store.exact_top_k(q, k)
    let ids : Array[Int32] = Array(capacity=exact.length())
    for item in exact {
      ids.push(item.id)
    }
    test_gt.push(ids)
  }

  let cfg : @pounce.TigerConfig = {
    ef_sim: 16,
    batch_size: 150,
    m_hist: 16,
    ef_con_hist: 50,
    top_m: 5,
    ef_hist: 10,
    beta: 0.6,
    eta: 0.15,
  }
  let t_build0 = @pounce.monotonic_now_ns()
  let built_idx = @pounce.TigerIndex::build(
    base_store, hist_store, hist_gt, 8, 16, 64, cfg,
  )
  let t_build1 = @pounce.monotonic_now_ns()
  let build_ms = (t_build1 - t_build0).to_double() / 1000000.0
  println(
    "Graph built in \{build_ms} ms: base_edges=\{built_idx.graph().total_base_edges()}, added_edges=\{built_idx.graph().total_added_edges()}",
  )

  // Verify binary persistence round-trip (in-memory + disk save/load)
  let t_ser0 = @pounce.monotonic_now_ns()
  let blob = built_idx.to_bytes()
  let t_ser1 = @pounce.monotonic_now_ns()
  let bench_path = "/tmp/pounce_phase2_bench.pnc1"
  built_idx.save(bench_path)
  let t_load0 = @pounce.monotonic_now_ns()
  let idx = @pounce.TigerIndex::load(bench_path)
  let t_load1 = @pounce.monotonic_now_ns()
  let ser_ms = (t_ser1 - t_ser0).to_double() / 1000000.0
  let load_ms = (t_load1 - t_load0).to_double() / 1000000.0
  let kb = blob.length().to_double() / 1024.0
  println(
    "Persistence (PNC2): size=\{kb} KB, serialize=\{ser_ms} ms, disk_load=\{load_ms} ms",
  )

  let (base_scratch, hist_scratch) = idx.new_scratches()
  let nq = test_queries.length().to_double()
  let reps = 5
  let efs = [16, 32, 64, 128, 256]

  for ef in efs {
    // Untimed warmup + Recall@K / NDC pass
    let mut base_rec = 0.0
    let mut base_ndc : Int64 = 0L
    let mut tiger_rec = 0.0
    let mut tiger_ndc : Int64 = 0L
    for i in 0..<test_queries.length() {
      let q = test_queries[i]
      let gt = test_gt[i]
      let rb = idx.graph().beam_search(q, k, ef, base_scratch, use_added=false)
      base_rec = base_rec + @pounce.recall_at_k(rb, gt, k)
      base_ndc = base_ndc + base_scratch.last_ndc().to_int64()

      let rt = idx.search(q, k, ef, base_scratch, hist_scratch)
      tiger_rec = tiger_rec + @pounce.recall_at_k(rt, gt, k)
      tiger_ndc = tiger_ndc +
        base_scratch.last_ndc().to_int64() +
        hist_scratch.last_ndc().to_int64()
    }

    // Pure timed search loops (no recall/GT overhead, warm caches)
    let t_b0 = @pounce.monotonic_now_ns()
    for _rep in 0..<reps {
      for q in test_queries {
        ignore(idx.graph().beam_search(q, k, ef, base_scratch, use_added=false))
      }
    }
    let t_b1 = @pounce.monotonic_now_ns()

    let t_t0 = @pounce.monotonic_now_ns()
    for _rep in 0..<reps {
      for q in test_queries {
        ignore(idx.search(q, k, ef, base_scratch, hist_scratch))
      }
    }
    let t_t1 = @pounce.monotonic_now_ns()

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
    let avg_br = base_rec / nq
    let avg_bn = base_ndc.to_double() / nq
    let avg_tr = tiger_rec / nq
    let avg_tn = tiger_ndc.to_double() / nq
    println(
      "ef=\{ef} | Base: R@\{k}=\{avg_br}, NDC=\{avg_bn}, QPS=\{base_qps} (\{base_us} us/q) | TIGER: R@\{k}=\{avg_tr}, NDC=\{avg_tn}, QPS=\{tiger_qps} (\{tiger_us} us/q)",
    )
  }
}

///|
fn main {
  run_bench() catch {
    err => abort("Benchmark error: \{err}")
  }
}
