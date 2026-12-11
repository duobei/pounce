///|
fn ref_l2_sq(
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
fn ref_dot(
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
test "simd l2_sq and dot match scalar reference across dims and offsets" {
  let mut state : UInt64 = 424242UL
  let next_f = fn() -> Float {
    state = state ^ (state >> 12)
    state = state ^ (state << 25)
    state = state ^ (state >> 27)
    let u = ((state * 0x2545F4914F6CDD1DUL) >> 40).to_double() / 16777216.0
    Float::from_double(u * 2.0 - 1.0)
  }
  let dims = [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 64, 128, 131]
  for dim in dims {
    let off_a = 3
    let off_b = 5
    let a = FixedArray::make(off_a + dim + 2, Float::from_double(0.0))
    let b = FixedArray::make(off_b + dim + 2, Float::from_double(0.0))
    for i in 0..<a.length() {
      a[i] = next_f()
    }
    for i in 0..<b.length() {
      b[i] = next_f()
    }
    let l2_simd = simd_l2_sq(a, off_a, b, off_b, dim)
    let l2_ref = ref_l2_sq(a, off_a, b, off_b, dim)
    assert_true((l2_simd - l2_ref).abs() <= 1.0e-4 * (1.0 + l2_ref.abs()))

    let dot_simd = simd_dot(a, off_a, b, off_b, dim)
    let dot_ref = ref_dot(a, off_a, b, off_b, dim)
    assert_true((dot_simd - dot_ref).abs() <= 1.0e-4 * (1.0 + dot_ref.abs()))
  }
}
