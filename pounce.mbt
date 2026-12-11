///|
/// Compute Recall@K between approximate results and exact ground-truth IDs (deduplicating approx IDs).
pub fn recall_at_k(
  approx : Array[ScoredNode],
  gt : Array[Int32],
  k : Int32,
) -> Double {
  if k <= 0 || gt.length() == 0 {
    return 1.0
  }
  let limit = if k < gt.length() { k } else { gt.length() }
  let gt_set : Map[Int32, Bool] = Map([])
  for i = 0; i < limit; i = i + 1 {
    gt_set[gt[i]] = true
  }
  let counted : Map[Int32, Bool] = Map([])
  let mut hits = 0
  let approx_limit = if k < approx.length() { k } else { approx.length() }
  for i = 0; i < approx_limit; i = i + 1 {
    let id = approx[i].id
    if gt_set.contains(id) && !counted.contains(id) {
      counted[id] = true
      hits = hits + 1
    }
  }
  hits.to_double() / limit.to_double()
}

///|
/// Deterministic xorshift64* PRNG for reproducible synthetic OOD benchmarks & tests.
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
/// Uniform float in [-1.0, 1.0).
pub fn Rng::next_unit_float(self : Rng) -> Float {
  let u = (self.next_u64() >> 40).to_double() / 16777216.0
  Float::from_double(u * 2.0 - 1.0)
}

///|
/// Generate a synthetic clustered base dataset + OOD query distribution with modality shift.
pub fn generate_synthetic_ood(
  n_base : Int32,
  n_hist : Int32,
  n_test : Int32,
  dim : Int32,
  n_clusters : Int32,
  seed : UInt64,
) -> (VectorStore, VectorStore, Array[Array[Float]]) raise PounceError {
  if n_clusters <= 0 || dim <= 0 {
    raise InvalidParam(
      "n_clusters (\{n_clusters}) and dim (\{dim}) must be > 0",
    )
  }
  let rng = Rng::new(seed)
  let centers : Array[Array[Float]] = []
  for _c = 0; _c < n_clusters; _c = _c + 1 {
    let row : Array[Float] = []
    for _d = 0; _d < dim; _d = _d + 1 {
      row.push(rng.next_unit_float())
    }
    centers.push(row)
  }

  // Base vectors clustered around centers
  let base_rows : Array[Array[Float]] = []
  for i = 0; i < n_base; i = i + 1 {
    let center = centers[i % n_clusters]
    let row : Array[Float] = []
    for d = 0; d < dim; d = d + 1 {
      let noise = Float::from_double(rng.next_unit_float().to_double() * 0.28)
      row.push(center[d] + noise)
    }
    base_rows.push(row)
  }

  // Modality gap shift vector applied to OOD queries
  let shift : Array[Float] = []
  for _d = 0; _d < dim; _d = _d + 1 {
    shift.push(Float::from_double(rng.next_unit_float().to_double() * 1.15))
  }

  // Historical OOD queries drawn from shifted cross-cluster mixtures
  let hist_rows : Array[Array[Float]] = []
  for i = 0; i < n_hist; i = i + 1 {
    let c1 = centers[i % n_clusters]
    let c2 = centers[(i * 7 + 3) % n_clusters]
    let row : Array[Float] = []
    for d = 0; d < dim; d = d + 1 {
      let mix = (c1[d].to_double() + c2[d].to_double()) * 0.5 +
        shift[d].to_double() +
        rng.next_unit_float().to_double() * 0.22
      row.push(Float::from_double(mix))
    }
    hist_rows.push(row)
  }

  // Test OOD queries from the same shifted distribution
  let test_rows : Array[Array[Float]] = []
  for i = 0; i < n_test; i = i + 1 {
    let c1 = centers[(i * 3 + 1) % n_clusters]
    let c2 = centers[(i * 5 + 2) % n_clusters]
    let row : Array[Float] = []
    for d = 0; d < dim; d = d + 1 {
      let mix = (c1[d].to_double() + c2[d].to_double()) * 0.5 +
        shift[d].to_double() +
        rng.next_unit_float().to_double() * 0.22
      row.push(Float::from_double(mix))
    }
    test_rows.push(row)
  }

  let base_store = VectorStore::from_rows(L2Sq, base_rows)
  let hist_store = VectorStore::from_rows(L2Sq, hist_rows)
  (base_store, hist_store, test_rows)
}
