///|
/// Return the name of the active distance kernel backend (`"moonbit"` on non-native targets).
pub fn simd_backend_name() -> String {
  "moonbit"
}

///|
/// Monotonic clock placeholder on non-native targets.
pub fn monotonic_now_ns() -> Int64 {
  0L
}

///|
fn simd_l2_sq(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut sum : Double = 0.0
  for i = 0; i < dim; i = i + 1 {
    let diff = a[off_a + i].to_double() - b[off_b + i].to_double()
    sum = sum + diff * diff
  }
  sum
}

///|
fn simd_dot(
  a : FixedArray[Float],
  off_a : Int32,
  b : FixedArray[Float],
  off_b : Int32,
  dim : Int32,
) -> Double {
  let mut dot : Double = 0.0
  for i = 0; i < dim; i = i + 1 {
    dot = dot + a[off_a + i].to_double() * b[off_b + i].to_double()
  }
  dot
}

///|
fn native_write_bytes(path : String, _data : Bytes) -> Unit raise PounceError {
  raise IoError("file I/O is only supported on native target: \{path}")
}

///|
fn native_read_bytes(path : String) -> Bytes raise PounceError {
  raise IoError("file I/O is only supported on native target: \{path}")
}

///|
fn native_read_vecs_bytes(
  path : String,
  _max_vecs : Int32,
) -> Bytes raise PounceError {
  raise IoError("file I/O is only supported on native target: \{path}")
}
