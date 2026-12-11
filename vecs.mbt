///|
/// Parse a standard TEXMEX / Big-ANN `.fvecs` binary buffer into a `VectorStore`.
/// Each record is `[int32_le dim][dim * float32_le]`.
/// Pass `max_vecs >= 0` to cap the number of vectors read (`-1` reads all records).
pub fn parse_fvecs(
  bytes : Bytes,
  metric : Metric,
  max_vecs~ : Int32 = -1,
) -> VectorStore raise PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  if bytes.length() == 0 {
    return VectorStore::from_flat(0, 0, metric, [])
  }
  let r = BinReader::new(bytes)
  let first_dim = r.read_i32_le()
  if first_dim <= 0 {
    raise InvalidFormat("fvecs record 0 has non-positive dim \{first_dim}")
  }
  let record_payload_bytes = checked_mul_i32(first_dim, 4, "fvecs record")
  let record_stride = record_payload_bytes.to_int64() + 4L
  if bytes.length().to_int64() % record_stride != 0L {
    raise InvalidFormat(
      "fvecs byte length \{bytes.length()} is not a multiple of record stride \{record_stride}",
    )
  }
  if max_vecs == 0 {
    return VectorStore::from_flat(0, 0, metric, [])
  }
  let total_records = (bytes.length().to_int64() / record_stride).to_int()
  let n = if max_vecs >= 0 && max_vecs < total_records {
    max_vecs
  } else {
    total_records
  }
  let total_floats = checked_mul_i32(n, first_dim, "fvecs store")
  let data = FixedArray::make(total_floats, Float::from_double(0.0))

  // Reset reader to start and read `n` records while verifying each dim header.
  r.pos = 0
  for row in 0..<n {
    let d = r.read_i32_le()
    if d != first_dim {
      raise InvalidFormat(
        "fvecs record \{row} dim \{d} != expected dim \{first_dim}",
      )
    }
    let base = row * first_dim
    for c in 0..<first_dim {
      let v = r.read_f32_le()
      if !is_finite_double(v.to_double()) {
        raise NonFiniteValue(
          "non-finite float in fvecs at row \{row}, col \{c}",
        )
      }
      data[base + c] = v
    }
    if metric == Cosine {
      normalize_slice_inplace(data, base, first_dim)
    }
  }
  { n, dim: first_dim, metric, data, }
}

///|
/// Load a `.fvecs` file from disk into a `VectorStore` (native target).
/// Streams only up to `max_vecs` records when `max_vecs >= 0`, avoiding full-file slurp.
pub fn load_fvecs(
  path : String,
  metric : Metric,
  max_vecs~ : Int32 = -1,
) -> VectorStore raise PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  let bytes = native_read_vecs_bytes(path, max_vecs)
  parse_fvecs(bytes, metric, max_vecs~)
}

///|
/// Encode a `VectorStore` into standard `.fvecs` binary format.
pub fn encode_fvecs(store : VectorStore) -> Bytes {
  let n = store.len()
  let dim = store.dim()
  let est = n.to_int64() * (4L + dim.to_int64() * 4L)
  let cap = if est > 0L && est <= 0x7FFFFFF0L { est.to_int() } else { 256 }
  let w = BinWriter::new(capacity=cap)
  for row in 0..<n {
    w.write_i32_le(dim)
    let base = row * dim
    for c in 0..<dim {
      w.write_f32_le(store.data[base + c])
    }
  }
  w.to_bytes()
}

///|
/// Parse a standard TEXMEX / Big-ANN `.ivecs` binary buffer into `Array[Array[Int32]]`.
/// Each record is `[int32_le dim][dim * int32_le]`.
pub fn parse_ivecs(
  bytes : Bytes,
  max_vecs~ : Int32 = -1,
) -> Array[Array[Int32]] raise PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  if bytes.length() == 0 {
    return []
  }
  let r = BinReader::new(bytes)
  if max_vecs == 0 {
    // Still validate the first record header on non-empty buffers.
    let d0 = r.read_i32_le()
    if d0 < 0 {
      raise InvalidFormat("ivecs record 0 has negative dim \{d0}")
    }
    r.ensure(checked_mul_i32(d0, 4, "ivecs record 0"))
    return []
  }
  let rows : Array[Array[Int32]] = []
  while r.remaining() > 0 {
    if max_vecs >= 0 && rows.length() >= max_vecs {
      break
    }
    let d = r.read_i32_le()
    if d < 0 {
      raise InvalidFormat("ivecs record \{rows.length()} has negative dim \{d}")
    }
    let byte_need = checked_mul_i32(d, 4, "ivecs record")
    r.ensure(byte_need)
    let row : Array[Int32] = Array(capacity=d)
    for _i in 0..<d {
      row.push(r.read_i32_le())
    }
    rows.push(row)
  }
  rows
}

///|
/// Load an `.ivecs` file from disk (native target).
/// Streams only up to `max_vecs` records when `max_vecs >= 0`, avoiding full-file slurp.
pub fn load_ivecs(
  path : String,
  max_vecs~ : Int32 = -1,
) -> Array[Array[Int32]] raise PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  let bytes = native_read_vecs_bytes(path, max_vecs)
  parse_ivecs(bytes, max_vecs~)
}

///|
/// Encode `Array[Array[Int32]]` into standard `.ivecs` binary format.
pub fn encode_ivecs(rows : Array[Array[Int32]]) -> Bytes {
  let w = BinWriter::new()
  for row in rows {
    w.write_i32_le(row.length())
    for v in row {
      w.write_i32_le(v)
    }
  }
  w.to_bytes()
}
