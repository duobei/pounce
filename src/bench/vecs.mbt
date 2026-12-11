///|
priv struct VecsReader {
  bytes : Bytes
  mut pos : Int32
}

///|
fn VecsReader::new(bytes : Bytes) -> VecsReader {
  { bytes, pos: 0, }
}

///|
fn VecsReader::remaining(self : VecsReader) -> Int32 {
  self.bytes.length() - self.pos
}

///|
fn VecsReader::ensure(
  self : VecsReader,
  need : Int32,
) -> Unit raise @dist.PounceError {
  if need < 0 || self.remaining() < need {
    raise InvalidFormat(
      "unexpected EOF at offset \{self.pos}: need \{need} bytes, remaining \{self.remaining()}",
    )
  }
}

///|
fn VecsReader::read_u32_le(self : VecsReader) -> UInt32 raise @dist.PounceError {
  self.ensure(4)
  let b0 = self.bytes[self.pos].to_uint()
  let b1 = self.bytes[self.pos + 1].to_uint()
  let b2 = self.bytes[self.pos + 2].to_uint()
  let b3 = self.bytes[self.pos + 3].to_uint()
  self.pos = self.pos + 4
  b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

///|
fn VecsReader::read_i32_le(self : VecsReader) -> Int32 raise @dist.PounceError {
  self.read_u32_le().reinterpret_as_int()
}

///|
fn VecsReader::read_f32_le(self : VecsReader) -> Float raise @dist.PounceError {
  Float::reinterpret_from_uint(self.read_u32_le())
}

///|
fn push_u32_le(buf : Array[Byte], v : UInt32) -> Unit {
  buf.push((v & 0xFFU).to_byte())
  buf.push(((v >> 8) & 0xFFU).to_byte())
  buf.push(((v >> 16) & 0xFFU).to_byte())
  buf.push(((v >> 24) & 0xFFU).to_byte())
}

///|
/// Parse standard TEXMEX / Big-ANN `.fvecs` (`[int32_le dim][dim * float32_le]`).
pub fn parse_fvecs(
  bytes : Bytes,
  metric : @dist.Metric,
  max_vecs~ : Int32 = -1,
) -> @dist.VectorStore raise @dist.PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  if bytes.length() == 0 {
    return @dist.VectorStore::from_flat(0, 0, metric, [])
  }
  let r = VecsReader::new(bytes)
  let first_dim = r.read_i32_le()
  if first_dim <= 0 {
    raise InvalidFormat("fvecs record 0 has non-positive dim \{first_dim}")
  }
  let record_payload_bytes = @dist.checked_mul_i32(first_dim, 4, "fvecs record")
  let record_stride = record_payload_bytes.to_int64() + 4L
  if bytes.length().to_int64() % record_stride != 0L {
    raise InvalidFormat(
      "fvecs byte length \{bytes.length()} is not a multiple of record stride \{record_stride}",
    )
  }
  if max_vecs == 0 {
    return @dist.VectorStore::from_flat(0, 0, metric, [])
  }
  let total_records = (bytes.length().to_int64() / record_stride).to_int()
  let n = if max_vecs >= 0 && max_vecs < total_records {
    max_vecs
  } else {
    total_records
  }
  let total_floats = @dist.checked_mul_i32(n, first_dim, "fvecs store")
  let data = FixedArray::make(total_floats, Float::from_double(0.0))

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
      if !@dist.is_finite_double(v.to_double()) {
        raise NonFiniteValue(
          "non-finite float in fvecs at row \{row}, col \{c}",
        )
      }
      data[base + c] = v
    }
    if metric == Cosine {
      @dist.normalize_slice_inplace(data, base, first_dim)
    }
  }
  @dist.VectorStore::from_validated_fixed(n, first_dim, metric, data)
}

///|
/// Stream up to `max_vecs` records from a `.fvecs` file without loading multi-GiB files in full.
pub fn load_fvecs(
  path : String,
  metric : @dist.Metric,
  max_vecs~ : Int32 = -1,
) -> @dist.VectorStore raise @dist.PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  let bytes = @dist.native_read_vecs_bytes(path, max_vecs)
  parse_fvecs(bytes, metric, max_vecs~)
}

///|
pub fn encode_fvecs(store : @dist.VectorStore) -> Bytes {
  let n = store.len()
  let dim = store.dim()
  let data = store.raw_data()
  let est = n.to_int64() * (4L + dim.to_int64() * 4L)
  let cap = if est > 0L && est <= 0x7FFFFFF0L { est.to_int() } else { 256 }
  let buf : Array[Byte] = Array(capacity=cap)
  for row in 0..<n {
    push_u32_le(buf, dim.reinterpret_as_uint())
    let base = row * dim
    for c in 0..<dim {
      push_u32_le(buf, data[base + c].reinterpret_as_uint())
    }
  }
  Bytes::makei(buf.length(), fn(i) { buf[i] })
}

///|
/// Parse standard TEXMEX / Big-ANN `.ivecs` (`[int32_le dim][dim * int32_le]`).
pub fn parse_ivecs(
  bytes : Bytes,
  max_vecs~ : Int32 = -1,
) -> Array[Array[Int32]] raise @dist.PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  if bytes.length() == 0 {
    return []
  }
  let r = VecsReader::new(bytes)
  if max_vecs == 0 {
    let d0 = r.read_i32_le()
    if d0 < 0 {
      raise InvalidFormat("ivecs record 0 has negative dim \{d0}")
    }
    r.ensure(@dist.checked_mul_i32(d0, 4, "ivecs record 0"))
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
    r.ensure(@dist.checked_mul_i32(d, 4, "ivecs record"))
    let row : Array[Int32] = Array(capacity=d)
    for _i in 0..<d {
      row.push(r.read_i32_le())
    }
    rows.push(row)
  }
  rows
}

///|
/// Stream up to `max_vecs` records from an `.ivecs` file without loading multi-GiB files in full.
pub fn load_ivecs(
  path : String,
  max_vecs~ : Int32 = -1,
) -> Array[Array[Int32]] raise @dist.PounceError {
  if max_vecs < -1 {
    raise InvalidParam("max_vecs (\{max_vecs}) must be >= -1")
  }
  let bytes = @dist.native_read_vecs_bytes(path, max_vecs)
  parse_ivecs(bytes, max_vecs~)
}

///|
pub fn encode_ivecs(rows : Array[Array[Int32]]) -> Bytes {
  let buf : Array[Byte] = Array(capacity=256)
  for row in rows {
    push_u32_le(buf, row.length().reinterpret_as_uint())
    for v in row {
      push_u32_le(buf, v.reinterpret_as_uint())
    }
  }
  Bytes::makei(buf.length(), fn(i) { buf[i] })
}
