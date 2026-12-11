///|
pub fn recall_at_k(
  approx : Array[@heap.ScoredNode],
  gt : Array[Int32],
  k : Int32,
) -> Double {
  if k <= 0 || gt.length() == 0 {
    return 1.0
  }
  let limit = if k < gt.length() { k } else { gt.length() }
  let gt_set : Map[Int32, Bool] = Map([])
  for i in 0..<limit {
    gt_set[gt[i]] = true
  }
  let counted : Map[Int32, Bool] = Map([])
  let mut hits = 0
  let approx_limit = if k < approx.length() { k } else { approx.length() }
  for i in 0..<approx_limit {
    let id = approx[i].id
    if gt_set.contains(id) && !counted.contains(id) {
      counted[id] = true
      hits = hits + 1
    }
  }
  hits.to_double() / limit.to_double()
}

///|
/// Mean relative distance error (rderr@K) against ascending-sorted exact top-K distances.
/// Missing slots (when `approx.length() < min(k, exact.length())`) incur a penalty of 1.0 each.
/// Note: compares distances in the index's native metric space (squared L2 for `L2Sq`).
pub fn rderr_at_k(
  approx : Array[@heap.ScoredNode],
  exact : Array[@heap.ScoredNode],
  k : Int32,
) -> Double {
  let limit = if k < exact.length() { k } else { exact.length() }
  if limit <= 0 {
    return 0.0
  }
  let mut sum = 0.0
  for i in 0..<limit {
    if i >= approx.length() {
      sum = sum + 1.0
      continue
    }
    let d_exact = exact[i].dist
    let d_approx = approx[i].dist
    let denom = if d_exact.abs() > 1.0e-12 { d_exact.abs() } else { 1.0e-12 }
    let diff = d_approx - d_exact
    if diff > 0.0 {
      sum = sum + diff / denom
    }
  }
  sum / limit.to_double()
}

///|
/// Deterministic xorshift64* PRNG for reproducible OOD benchmarks and tests.
pub struct Rng {
  priv mut state : UInt64
}

///|
pub fn Rng::new(seed : UInt64) -> Rng {
  let s = if seed == 0UL { 0x9E3779B97F4A7C15UL } else { seed }
  { state: s, }
}

///|
pub fn Rng::next_u64(self : Rng) -> UInt64 {
  let mut x = self.state
  x = x ^ (x >> 12)
  x = x ^ (x << 25)
  x = x ^ (x >> 27)
  self.state = x
  x * 0x2545F4914F6CDD1DUL
}

///|
pub fn Rng::next_unit_float(self : Rng) -> Float {
  let u = (self.next_u64() >> 40).to_double() / 16777216.0
  Float::from_double(u * 2.0 - 1.0)
}

///|
/// Generate a clustered base dataset plus cross-cluster shifted OOD historical & test queries.
pub fn generate_synthetic_ood(
  n_base : Int32,
  n_hist : Int32,
  n_test : Int32,
  dim : Int32,
  n_clusters : Int32,
  seed : UInt64,
) -> (@dist.VectorStore, @dist.VectorStore, Array[Array[Float]]) raise @dist.PounceError {
  if n_base < 0 || n_hist < 0 || n_test < 0 || n_clusters <= 0 || dim <= 0 {
    raise InvalidParam(
      "counts must be >= 0 and n_clusters (\{n_clusters}), dim (\{dim}) must be > 0",
    )
  }
  let rng = Rng::new(seed)
  let centers : Array[Array[Float]] = Array(capacity=n_clusters)
  for _c in 0..<n_clusters {
    let row : Array[Float] = Array(capacity=dim)
    for _d in 0..<dim {
      row.push(rng.next_unit_float())
    }
    centers.push(row)
  }

  let base_rows : Array[Array[Float]] = Array(capacity=n_base)
  for i in 0..<n_base {
    let center = centers[i % n_clusters]
    let row : Array[Float] = Array(capacity=dim)
    for d in 0..<dim {
      let noise = Float::from_double(rng.next_unit_float().to_double() * 0.28)
      row.push(center[d] + noise)
    }
    base_rows.push(row)
  }

  // Constant shift vector models cross-modal embedding gap (e.g. text-to-image OOD).
  let shift : Array[Float] = Array(capacity=dim)
  for _d in 0..<dim {
    shift.push(Float::from_double(rng.next_unit_float().to_double() * 1.15))
  }

  let hist_rows : Array[Array[Float]] = Array(capacity=n_hist)
  for i in 0..<n_hist {
    let c1 = centers[i % n_clusters]
    let c2 = centers[(i * 7 + 3) % n_clusters]
    let row : Array[Float] = Array(capacity=dim)
    for d in 0..<dim {
      let mix = (c1[d].to_double() + c2[d].to_double()) * 0.5 +
        shift[d].to_double() +
        rng.next_unit_float().to_double() * 0.22
      row.push(Float::from_double(mix))
    }
    hist_rows.push(row)
  }

  let test_rows : Array[Array[Float]] = Array(capacity=n_test)
  for i in 0..<n_test {
    let c1 = centers[(i * 3 + 1) % n_clusters]
    let c2 = centers[(i * 5 + 2) % n_clusters]
    let row : Array[Float] = Array(capacity=dim)
    for d in 0..<dim {
      let mix = (c1[d].to_double() + c2[d].to_double()) * 0.5 +
        shift[d].to_double() +
        rng.next_unit_float().to_double() * 0.22
      row.push(Float::from_double(mix))
    }
    test_rows.push(row)
  }

  let base_store = @dist.VectorStore::from_rows(L2Sq, base_rows)
  let hist_store = @dist.VectorStore::from_rows(L2Sq, hist_rows)
  (base_store, hist_store, test_rows)
}
