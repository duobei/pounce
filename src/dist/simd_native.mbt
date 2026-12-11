///|
extern "c" fn pounce_simd_backend_id() -> Int32 = "pounce_simd_backend_id"

///|
#borrow(a, b)
extern "c" fn pounce_l2_sq_f32(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double = "pounce_l2_sq_f32"

///|
#borrow(a, b)
extern "c" fn pounce_dot_f32(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double = "pounce_dot_f32"

///|
extern "c" fn pounce_now_ns() -> Int64 = "pounce_now_ns"

///|
#borrow(path, data)
extern "c" fn pounce_write_file(
  path : Bytes,
  data : Bytes,
  len : Int32,
) -> Int32 = "pounce_write_file"

///|
#borrow(path, out_status)
extern "c" fn pounce_read_file(path : Bytes, out_status : Ref[Int32]) -> Bytes = "pounce_read_file"

///|
#borrow(path, out_status)
extern "c" fn pounce_read_vecs_file(
  path : Bytes,
  max_vecs : Int32,
  out_status : Ref[Int32],
) -> Bytes = "pounce_read_vecs_file"

///|
#borrow(base, queries, out_ids, out_dists)
extern "c" fn pounce_exact_top_k_batch_f32(
  base : FixedArray[Float],
  n_base : Int32,
  queries : FixedArray[Float],
  n_queries : Int32,
  dim : Int32,
  metric_tag : Int32,
  k : Int32,
  num_threads : Int32,
  out_ids : FixedArray[Int32],
  out_dists : FixedArray[Double],
) -> Int32 = "pounce_exact_top_k_batch_f32"

///|
#borrow(base, query, ids, out_dists)
extern "c" fn pounce_dist_batch_ids_f32(
  base : FixedArray[Float],
  n_base : Int32,
  query : FixedArray[Float],
  dim : Int32,
  metric_tag : Int32,
  ids : FixedArray[Int32],
  count : Int32,
  out_dists : FixedArray[Double],
) -> Int32 = "pounce_dist_batch_ids_f32"

///|
pub fn simd_backend_name() -> String {
  match pounce_simd_backend_id() {
    1 => "neon"
    2 => "avx2"
    _ => "scalar-c"
  }
}

///|
pub fn monotonic_now_ns() -> Int64 {
  pounce_now_ns()
}

///|
pub fn simd_l2_sq(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  pounce_l2_sq_f32(a, off_a, b, off_b, dim)
}

///|
pub fn simd_dot(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  pounce_dot_f32(a, off_a, b, off_b, dim)
}

///|
pub fn native_write_bytes(
  path : String,
  data : Bytes,
) -> Unit raise PounceError {
  let path_bytes = @utf8.encode(path)
  let rc = pounce_write_file(path_bytes, data, data.length())
  if rc != 0 {
    raise IoError("failed to write file: \{path}")
  }
}

///|
pub fn native_read_bytes(path : String) -> Bytes raise PounceError {
  let path_bytes = @utf8.encode(path)
  let status : Ref[Int32] = { val: -1, }
  let bytes = pounce_read_file(path_bytes, status)
  if status.val != 0 {
    raise IoError("failed to read file: \{path}")
  }
  bytes
}

///|
pub fn native_read_vecs_bytes(
  path : String,
  max_vecs : Int32,
) -> Bytes raise PounceError {
  let path_bytes = @utf8.encode(path)
  let status : Ref[Int32] = { val: -1, }
  let bytes = pounce_read_vecs_file(path_bytes, max_vecs, status)
  if status.val != 0 {
    raise IoError("failed to read vecs file: \{path}")
  }
  bytes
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
  num_threads : Int32,
  out_ids : FixedArray[Int32],
  out_dists : FixedArray[Double],
) -> Int32 {
  pounce_exact_top_k_batch_f32(
    base,
    n_base,
    queries,
    n_queries,
    dim,
    metric_to_tag(metric),
    k,
    num_threads,
    out_ids,
    out_dists,
  )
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
  pounce_dist_batch_ids_f32(
    base,
    n_base,
    query,
    dim,
    metric_to_tag(metric),
    ids,
    count,
    out_dists,
  )
}
