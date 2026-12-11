///|
/// Synthetic OOD ANNS benchmark comparing Base Graph (HNSW bottom-layer) vs TIGER (虎迹 Pounce).
fn run_bench() -> Unit raise @pounce.PounceError {
  let n_base = 1200
  let n_hist = 400
  let n_test = 60
  let dim = 32
  let n_clusters = 20
  let k = 10
  let k_gt = 25

  println("Pounce (虎迹) — TIGER OOD Vector Search Benchmark")
  println(
    "Dataset: N_base=\{n_base}, N_hist=\{n_hist}, N_test=\{n_test}, dim=\{dim}, clusters=\{n_clusters}",
  )

  let (base_store, hist_store, test_queries) = @pounce.generate_synthetic_ood(
    n_base, n_hist, n_test, dim, n_clusters, 20261211UL,
  )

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

  let test_gt : Array[Array[Int32]] = []
  for i = 0; i < test_queries.length(); i = i + 1 {
    let exact = base_store.exact_top_k(test_queries[i], k)
    let ids : Array[Int32] = []
    for j = 0; j < exact.length(); j = j + 1 {
      ids.push(exact[j].id)
    }
    test_gt.push(ids)
  }

  let cfg : @pounce.TigerConfig = {
    ef_sim: 20,
    batch_size: 100,
    m_hist: 16,
    ef_con_hist: 50,
    top_m: 5,
    ef_hist: 10,
    beta: 0.6,
    eta: 0.15,
  }
  let idx = @pounce.TigerIndex::build(
    base_store, hist_store, hist_gt, 12, 24, 64, cfg,
  )
  println(
    "Graph built: base_edges=\{idx.graph().total_base_edges()}, added_edges=\{idx.graph().total_added_edges()}",
  )

  let (base_scratch, hist_scratch) = idx.new_scratches()
  let nq = test_queries.length().to_double()

  let efs = [16, 32, 64, 128]
  for e = 0; e < efs.length(); e = e + 1 {
    let ef = efs[e]
    let mut base_rec = 0.0
    let mut base_ndc = 0
    let mut tiger_rec = 0.0
    let mut tiger_ndc = 0
    for i = 0; i < test_queries.length(); i = i + 1 {
      let q = test_queries[i]
      let gt = test_gt[i]
      let rb = idx.graph().beam_search(q, k, ef, base_scratch, use_added=false)
      base_rec = base_rec + @pounce.recall_at_k(rb, gt, k)
      base_ndc = base_ndc + base_scratch.last_ndc()

      let rt = idx.search(q, k, ef, base_scratch, hist_scratch)
      tiger_rec = tiger_rec + @pounce.recall_at_k(rt, gt, k)
      tiger_ndc = tiger_ndc + base_scratch.last_ndc() + hist_scratch.last_ndc()
    }
    let avg_br = base_rec / nq
    let avg_bn = base_ndc.to_double() / nq
    let avg_tr = tiger_rec / nq
    let avg_tn = tiger_ndc.to_double() / nq
    println(
      "ef=\{ef} | Base: Recall@\{k}=\{avg_br}, NDC=\{avg_bn} | TIGER: Recall@\{k}=\{avg_tr}, NDC=\{avg_tn}",
    )
  }
}

///|
fn main {
  run_bench() catch {
    err => println("Benchmark error: \{err}")
  }
}
