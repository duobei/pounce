///|
/// Errors raised on invalid inputs or mismatched index/query parameters.
#derive(Eq, Debug)
pub suberror PounceError {
  InvalidDimension(String)
  InvalidLength(String)
  MetricMismatch(String)
  InvalidId(String)
  InvalidParam(String)
  NonFiniteValue(String)
  ScratchTooSmall(String)
  InvalidFormat(String)
  IoError(String)
}

///|
pub impl Show for PounceError with fn output(self, logger) {
  match self {
    InvalidDimension(msg) => logger.write_string("InvalidDimension: \{msg}")
    InvalidLength(msg) => logger.write_string("InvalidLength: \{msg}")
    MetricMismatch(msg) => logger.write_string("MetricMismatch: \{msg}")
    InvalidId(msg) => logger.write_string("InvalidId: \{msg}")
    InvalidParam(msg) => logger.write_string("InvalidParam: \{msg}")
    NonFiniteValue(msg) => logger.write_string("NonFiniteValue: \{msg}")
    ScratchTooSmall(msg) => logger.write_string("ScratchTooSmall: \{msg}")
    InvalidFormat(msg) => logger.write_string("InvalidFormat: \{msg}")
    IoError(msg) => logger.write_string("IoError: \{msg}")
  }
}

///|
/// Distance metric supported by Pounce vector stores.
/// Note: `L2Sq` and `Cosine` satisfy metric-space intuition for HNSW diversity pruning;
/// `Dot` (negative inner product) is supported but non-metric.
#derive(Eq, Debug)
pub(all) enum Metric {
  /// Squared Euclidean distance (order-equivalent to L2, avoids sqrt).
  L2Sq
  /// Negative inner product (-dot(a, b)), smaller means more similar.
  Dot
  /// Cosine distance (1 - dot(a, b) after L2 normalization at ingest/query).
  Cosine
}

///|
/// Flat contiguous Float32 vector store for cache-friendly ANNS traversal.
pub struct VectorStore {
  priv n : Int32
  priv dim : Int32
  priv metric : Metric
  priv data : FixedArray[Float]
}

///|
fn is_finite_double(v : Double) -> Bool {
  v == v && v - v == 0.0
}

///|
/// Normalize a float vector in-place to unit L2 norm (leaves zero vector unchanged).
fn normalize_slice_inplace(
  buf : FixedArray[Float],
  offset : Int32,
  dim : Int32,
) -> Unit {
  let mut norm_sq : Double = 0.0
  for i = 0; i < dim; i = i + 1 {
    let v = buf[offset + i].to_double()
    norm_sq = norm_sq + v * v
  }
  if norm_sq > 0.0 {
    let inv = 1.0 / norm_sq.sqrt()
    for i = 0; i < dim; i = i + 1 {
      buf[offset + i] = Float::from_double(buf[offset + i].to_double() * inv)
    }
  }
}

///|
/// Validate and return a prepared copy of `query` (normalized when metric is Cosine).
pub fn prepare_query(
  query : Array[Float],
  dim : Int32,
  metric : Metric,
) -> FixedArray[Float] raise PounceError {
  if query.length() != dim {
    raise InvalidDimension(
      "query length \{query.length()} does not match index dim \{dim}",
    )
  }
  let out = FixedArray::make(dim, Float::from_double(0.0))
  for i = 0; i < dim; i = i + 1 {
    let v = query[i]
    if !is_finite_double(v.to_double()) {
      raise NonFiniteValue("non-finite float in query at index \{i}")
    }
    out[i] = v
  }
  if metric == Cosine {
    normalize_slice_inplace(out, 0, dim)
  }
  out
}

///|
/// Construct a VectorStore from a flat array of `n * dim` Float32 values.
/// For Cosine metric, every row is L2-normalized on ingest.
pub fn VectorStore::from_flat(
  n : Int32,
  dim : Int32,
  metric : Metric,
  flat : Array[Float],
) -> VectorStore raise PounceError {
  if n < 0 {
    raise InvalidParam("vector count n=\{n} must be >= 0")
  }
  if dim < 0 || (n > 0 && dim == 0) {
    raise InvalidDimension("invalid dim=\{dim} for n=\{n}")
  }
  let total = n * dim
  if flat.length() != total {
    raise InvalidLength("flat length \{flat.length()} != n*dim (\{total})")
  }
  let data = FixedArray::make(total, Float::from_double(0.0))
  for i = 0; i < total; i = i + 1 {
    let v = flat[i]
    if !is_finite_double(v.to_double()) {
      raise NonFiniteValue("non-finite float in flat store at index \{i}")
    }
    data[i] = v
  }
  if metric == Cosine {
    for row = 0; row < n; row = row + 1 {
      normalize_slice_inplace(data, row * dim, dim)
    }
  }
  { n, dim, metric, data, }
}

///|
/// Construct a VectorStore from row-major `Array[Array[Float]]`.
pub fn VectorStore::from_rows(
  metric : Metric,
  rows : Array[Array[Float]],
) -> VectorStore raise PounceError {
  let n = rows.length()
  let dim = if n > 0 { rows[0].length() } else { 0 }
  if n > 0 && dim == 0 {
    raise InvalidDimension("rows must have non-zero dimension")
  }
  let total = n * dim
  let data = FixedArray::make(total, Float::from_double(0.0))
  for r = 0; r < n; r = r + 1 {
    let row = rows[r]
    if row.length() != dim {
      raise InvalidDimension(
        "ragged row \{r}: length \{row.length()} != expected dim \{dim}",
      )
    }
    let base = r * dim
    for c = 0; c < dim; c = c + 1 {
      let v = row[c]
      if !is_finite_double(v.to_double()) {
        raise NonFiniteValue("non-finite float at row \{r}, col \{c}")
      }
      data[base + c] = v
    }
    if metric == Cosine {
      normalize_slice_inplace(data, base, dim)
    }
  }
  { n, dim, metric, data, }
}

///|
pub fn VectorStore::len(self : VectorStore) -> Int32 {
  self.n
}

///|
pub fn VectorStore::dim(self : VectorStore) -> Int32 {
  self.dim
}

///|
pub fn VectorStore::metric(self : VectorStore) -> Metric {
  self.metric
}

///|
/// Compute distance between stored vector `id` and a prepared query buffer.
fn VectorStore::dist_to_prepared(
  self : VectorStore,
  id : Int32,
  query : FixedArray[Float],
) -> Double {
  let base = id * self.dim
  let d = self.dim
  match self.metric {
    L2Sq => simd_l2_sq(self.data, base, query, 0, d)
    Dot => -simd_dot(self.data, base, query, 0, d)
    Cosine => 1.0 - simd_dot(self.data, base, query, 0, d)
  }
}

///|
/// Compute distance between two stored vectors `a` and `b`.
pub fn VectorStore::dist_between(
  self : VectorStore,
  a : Int32,
  b : Int32,
) -> Double raise PounceError {
  if a < 0 || a >= self.n || b < 0 || b >= self.n {
    raise InvalidId("vector id out of range: a=\{a}, b=\{b}, n=\{self.n}")
  }
  self.dist_between_unchecked(a, b)
}

///|
fn VectorStore::dist_between_unchecked(
  self : VectorStore,
  a : Int32,
  b : Int32,
) -> Double {
  let base_a = a * self.dim
  let base_b = b * self.dim
  let d = self.dim
  match self.metric {
    L2Sq => simd_l2_sq(self.data, base_a, self.data, base_b, d)
    Dot => -simd_dot(self.data, base_a, self.data, base_b, d)
    Cosine => 1.0 - simd_dot(self.data, base_a, self.data, base_b, d)
  }
}

///|
/// Extract a copy of row `id` as `Array[Float]` (already normalized if Cosine).
pub fn VectorStore::copy_row(
  self : VectorStore,
  id : Int32,
) -> Array[Float] raise PounceError {
  if id < 0 || id >= self.n {
    raise InvalidId("row id \{id} out of range [0, \{self.n})")
  }
  let out : Array[Float] = []
  let base = id * self.dim
  for i = 0; i < self.dim; i = i + 1 {
    out.push(self.data[base + i])
  }
  out
}

///|
fn VectorStore::copy_row_fixed(
  self : VectorStore,
  id : Int32,
) -> FixedArray[Float] {
  let out = FixedArray::make(self.dim, Float::from_double(0.0))
  let base = id * self.dim
  for i = 0; i < self.dim; i = i + 1 {
    out[i] = self.data[base + i]
  }
  out
}

///|
/// Concatenate two compatible `VectorStore`s into a new contiguous store.
fn VectorStore::concat(
  self : VectorStore,
  other : VectorStore,
) -> VectorStore raise PounceError {
  if self.metric != other.metric {
    raise MetricMismatch(
      "cannot concatenate VectorStores with different metrics",
    )
  }
  if other.n == 0 {
    return self
  }
  if self.n == 0 {
    return other
  }
  if self.dim != other.dim {
    raise InvalidDimension(
      "cannot concatenate VectorStore dim \{other.dim} into dim \{self.dim}",
    )
  }
  let total_n64 = self.n.to_int64() + other.n.to_int64()
  if total_n64 > 0x7FFFFFFFL {
    raise InvalidLength("combined VectorStore length overflows Int32")
  }
  let total_n = total_n64.to_int()
  let total_floats = checked_mul_i32(total_n, self.dim, "VectorStore::concat")
  let data = FixedArray::make(total_floats, Float::from_double(0.0))
  let n1 = self.n * self.dim
  for i in 0..<n1 {
    data[i] = self.data[i]
  }
  let n2 = other.n * other.dim
  for i in 0..<n2 {
    data[n1 + i] = other.data[i]
  }
  { n: total_n, dim: self.dim, metric: self.metric, data, }
}

///|
/// Exact brute-force top-K search for ground-truth computation and testing.
pub fn VectorStore::exact_top_k(
  self : VectorStore,
  query : Array[Float],
  k : Int32,
) -> Array[ScoredNode] raise PounceError {
  if self.n == 0 || k <= 0 {
    return []
  }
  let q = prepare_query(query, self.dim, self.metric)
  let cap = if k < self.n { k } else { self.n }
  let heap = MaxHeap::new()
  for id = 0; id < self.n; id = id + 1 {
    let dist = self.dist_to_prepared(id, q)
    if heap.length() < cap {
      heap.push({ id, dist, })
    } else if dist < heap.peek().dist {
      ignore(heap.pop())
      heap.push({ id, dist, })
    }
  }
  heap.into_sorted_asc()
}

///|
/// Exact brute-force Top-K search for a batch of queries in `VectorStore` form.
/// Uses multithreaded POSIX pthreads + NEON/AVX2 SIMD on native targets (`threads <= 0` auto-detects cores).
pub fn VectorStore::exact_top_k_batch(
  self : VectorStore,
  queries : VectorStore,
  k : Int32,
  threads~ : Int32 = 0,
) -> Array[Array[ScoredNode]] raise PounceError {
  if k < 0 || threads < 0 {
    raise InvalidParam("k (\{k}) and threads (\{threads}) must be >= 0")
  }
  let nq = queries.len()
  if nq == 0 {
    return []
  }
  if self.n == 0 || k == 0 {
    let empty : Array[Array[ScoredNode]] = Array(capacity=nq)
    for _q in 0..<nq {
      empty.push([])
    }
    return empty
  }
  if queries.dim() != self.dim {
    raise InvalidDimension(
      "queries dim \{queries.dim()} != store dim \{self.dim}",
    )
  }
  if queries.metric() != self.metric {
    raise MetricMismatch("queries metric does not match store metric")
  }
  let cap = if k < self.n { k } else { self.n }
  let total_out = checked_mul_i32(nq, cap, "exact_top_k_batch output")
  let out_ids = FixedArray::make(total_out, 0)
  let out_dists = FixedArray::make(total_out, 0.0)
  let rc = simd_exact_top_k_batch(
    self.data,
    self.n,
    queries.data,
    nq,
    self.dim,
    self.metric,
    cap,
    threads,
    out_ids,
    out_dists,
  )
  if rc != 0 {
    raise InvalidParam("exact_top_k_batch native kernel failed (rc=\{rc})")
  }
  let results : Array[Array[ScoredNode]] = Array(capacity=nq)
  for q in 0..<nq {
    let row : Array[ScoredNode] = Array(capacity=cap)
    let off = q * cap
    for j in 0..<cap {
      row.push({ id: out_ids[off + j], dist: out_dists[off + j], })
    }
    results.push(row)
  }
  results
}
