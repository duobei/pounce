///|
pub fn simd_backend_name() -> String {
  "moonbit"
}

///|
pub fn monotonic_now_ns() -> Int64 {
  0L
}

///|
pub fn simd_l2_sq(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut sum : Double = 0.0
  for i in 0..<dim {
    let diff = a[off_a + i].to_double() - b[off_b + i].to_double()
    sum = sum + diff * diff
  }
  sum
}

///|
pub fn simd_dot(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut dot : Double = 0.0
  for i in 0..<dim {
    dot = dot + a[off_a + i].to_double() * b[off_b + i].to_double()
  }
  dot
}

///|
pub fn native_write_bytes(
  path : String,
  _data : Bytes,
) -> Unit raise PounceError {
  ignore(@utf8.encode(path))
  raise IoError("file I/O is only supported on native target: \{path}")
}

///|
pub fn native_read_bytes(path : String) -> Bytes raise PounceError {
  raise IoError("file I/O is only supported on native target: \{path}")
}

///|
pub fn native_read_vecs_bytes(
  path : String,
  _max_vecs : Int32,
) -> Bytes raise PounceError {
  raise IoError("file I/O is only supported on native target: \{path}")
}

///|
fn simd_dist_batch_ids(
  base : FixedArray[Float],
  n_base : Int32,
  query : FixedArray[Float],
  dim : Int32,
  metric : Metric,
  ids : FixedArray[Int32],
  count : Int32,
  out_dists : FixedArray[Double],
) -> Int32 {
  if count <= 0 {
    return 0
  }
  for i in 0..<count {
    let id = ids[i]
    if id < 0 || id >= n_base {
      return -1
    }
    let off = id * dim
    out_dists[i] = match metric {
      L2Sq => simd_l2_sq(base, off, query, 0, dim)
      Dot => -simd_dot(base, off, query, 0, dim)
      Cosine => 1.0 - simd_dot(base, off, query, 0, dim)
    }
  }
  0
}

///|
fn simd_exact_top_k_batch(
  base : FixedArray[Float],
  n_base : Int32,
  queries : FixedArray[Float],
  n_queries : Int32,
  dim : Int32,
  metric : Metric,
  k : Int32,
  _num_threads : Int32,
  out_ids : FixedArray[Int32],
  out_dists : FixedArray[Double],
) -> Int32 {
  if n_base == 0 || n_queries == 0 || k <= 0 {
    return 0
  }
  let cap = if k < n_base { k } else { n_base }
  for q in 0..<n_queries {
    let q_off = q * dim
    let heap = @heap.MaxHeap::new()
    for id in 0..<n_base {
      let b_off = id * dim
      let dist = match metric {
        L2Sq => simd_l2_sq(base, b_off, queries, q_off, dim)
        Dot => -simd_dot(base, b_off, queries, q_off, dim)
        Cosine => 1.0 - simd_dot(base, b_off, queries, q_off, dim)
      }
      if heap.length() < cap {
        heap.push({ id, dist, })
      } else if dist < heap.peek().dist {
        ignore(heap.pop())
        heap.push({ id, dist, })
      }
    }
    let sorted = heap.into_sorted_asc()
    let dst_off = q * cap
    for j in 0..<cap {
      out_ids[dst_off + j] = sorted[j].id
      out_dists[dst_off + j] = sorted[j].dist
    }
  }
  0
}
