///|
const PNC_MAGIC_0 : Byte = b'P'

///|
const PNC_MAGIC_1 : Byte = b'N'

///|
const PNC_MAGIC_2 : Byte = b'C'

///|
const PNC_MAGIC_3 : Byte = b'1'

///|
const PNC_VERSION_V1 : UInt32 = 1U

///|
const PNC_VERSION_V2 : UInt32 = 2U

///|
const PNC_HEADER_LEN : Int32 = 24

///|
/// Cap serialized degree budgets to prevent sparse-degree OOM amplification from tiny blobs.
const PNC_MAX_DEGREE : Int32 = 65536

///|
fn fnv1a_64_range(bytes : Bytes, start : Int32, end : Int32) -> UInt64 {
  let mut h : UInt64 = 0xcbf29ce484222325UL
  for i in start..<end {
    h = h ^ bytes[i].to_uint64()
    h = h * 0x100000001b3UL
  }
  h
}

///|
fn fnv1a_64_array(buf : Array[Byte], start : Int32, end : Int32) -> UInt64 {
  let mut h : UInt64 = 0xcbf29ce484222325UL
  for i in start..<end {
    h = h ^ buf[i].to_uint64()
    h = h * 0x100000001b3UL
  }
  h
}

///|
priv struct BinWriter {
  buf : Array[Byte]
}

///|
fn BinWriter::new(capacity~ : Int32 = 256) -> BinWriter {
  let cap = if capacity > 0 { capacity } else { 0 }
  { buf: Array(capacity=cap), }
}

///|
fn BinWriter::write_u32_le(self : BinWriter, v : UInt32) -> Unit {
  self.buf.push((v & 0xFFU).to_byte())
  self.buf.push(((v >> 8) & 0xFFU).to_byte())
  self.buf.push(((v >> 16) & 0xFFU).to_byte())
  self.buf.push(((v >> 24) & 0xFFU).to_byte())
}

///|
fn BinWriter::patch_u32_le(self : BinWriter, off : Int32, v : UInt32) -> Unit {
  self.buf[off] = (v & 0xFFU).to_byte()
  self.buf[off + 1] = ((v >> 8) & 0xFFU).to_byte()
  self.buf[off + 2] = ((v >> 16) & 0xFFU).to_byte()
  self.buf[off + 3] = ((v >> 24) & 0xFFU).to_byte()
}

///|
fn BinWriter::write_i32_le(self : BinWriter, v : Int32) -> Unit {
  self.write_u32_le(v.reinterpret_as_uint())
}

///|
fn BinWriter::write_u64_le(self : BinWriter, v : UInt64) -> Unit {
  self.write_u32_le((v & 0xFFFFFFFFUL).to_uint())
  self.write_u32_le(((v >> 32) & 0xFFFFFFFFUL).to_uint())
}

///|
fn BinWriter::patch_u64_le(self : BinWriter, off : Int32, v : UInt64) -> Unit {
  self.patch_u32_le(off, (v & 0xFFFFFFFFUL).to_uint())
  self.patch_u32_le(off + 4, ((v >> 32) & 0xFFFFFFFFUL).to_uint())
}

///|
fn BinWriter::write_f32_le(self : BinWriter, v : Float) -> Unit {
  self.write_u32_le(v.reinterpret_as_uint())
}

///|
fn BinWriter::write_f64_le(self : BinWriter, v : Double) -> Unit {
  self.write_u64_le(v.reinterpret_as_uint64())
}

///|
fn BinWriter::to_bytes(self : BinWriter) -> Bytes {
  Bytes::makei(self.buf.length(), fn(i) { self.buf[i] })
}

///|
priv struct BinReader {
  bytes : Bytes
  mut pos : Int32
}

///|
fn BinReader::new(bytes : Bytes) -> BinReader {
  { bytes, pos: 0, }
}

///|
fn BinReader::remaining(self : BinReader) -> Int32 {
  self.bytes.length() - self.pos
}

///|
fn BinReader::ensure(
  self : BinReader,
  need : Int32,
) -> Unit raise @dist.PounceError {
  if need < 0 || self.remaining() < need {
    raise InvalidFormat(
      "unexpected EOF at offset \{self.pos}: need \{need} bytes, remaining \{self.remaining()}",
    )
  }
}

///|
fn BinReader::read_u32_le(self : BinReader) -> UInt32 raise @dist.PounceError {
  self.ensure(4)
  let b0 = self.bytes[self.pos].to_uint()
  let b1 = self.bytes[self.pos + 1].to_uint()
  let b2 = self.bytes[self.pos + 2].to_uint()
  let b3 = self.bytes[self.pos + 3].to_uint()
  self.pos = self.pos + 4
  b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

///|
fn BinReader::read_i32_le(self : BinReader) -> Int32 raise @dist.PounceError {
  self.read_u32_le().reinterpret_as_int()
}

///|
fn BinReader::read_u64_le(self : BinReader) -> UInt64 raise @dist.PounceError {
  let lo = self.read_u32_le().to_uint64()
  let hi = self.read_u32_le().to_uint64()
  lo | (hi << 32)
}

///|
fn BinReader::read_f32_le(self : BinReader) -> Float raise @dist.PounceError {
  Float::reinterpret_from_uint(self.read_u32_le())
}

///|
fn BinReader::read_f64_le(self : BinReader) -> Double raise @dist.PounceError {
  self.read_u64_le().reinterpret_as_double()
}

///|
fn estimate_graph_bytes(g : @graph.AugmentedGraph) -> Int64 {
  let n = g.num_nodes().to_int64()
  let d = g.store().dim().to_int64()
  let vec_bytes = 12L + n * d * 4L
  let base_bytes = n * 4L + g.total_base_edges().to_int64() * 4L
  let add_bytes = n * 4L + g.total_added_edges().to_int64() * 8L
  vec_bytes + 12L + base_bytes + add_bytes
}

///|
fn write_store(w : BinWriter, store : @dist.VectorStore) -> Unit {
  w.write_i32_le(@dist.metric_to_tag(store.metric()))
  w.write_i32_le(store.len())
  w.write_i32_le(store.dim())
  let data = store.raw_data()
  let total = store.len() * store.dim()
  for i in 0..<total {
    w.write_f32_le(data[i])
  }
}

///|
fn read_store(r : BinReader) -> @dist.VectorStore raise @dist.PounceError {
  let metric = @dist.tag_to_metric(r.read_i32_le())
  let n = r.read_i32_le()
  let dim = r.read_i32_le()
  if n < 0 || dim < 0 || (n > 0 && dim == 0) {
    raise InvalidFormat("invalid vector store shape: n=\{n}, dim=\{dim}")
  }
  let total = @dist.checked_mul_i32(n, dim, "vector store")
  let byte_need = @dist.checked_mul_i32(total, 4, "vector store bytes")
  r.ensure(byte_need)
  let data = FixedArray::make(total, Float::from_double(0.0))
  for i in 0..<total {
    let v = r.read_f32_le()
    if !@dist.is_finite_double(v.to_double()) {
      raise NonFiniteValue("non-finite float in serialized store at index \{i}")
    }
    data[i] = v
  }
  if metric == Cosine {
    for row in 0..<n {
      let base = row * dim
      let mut norm_sq = 0.0
      for c in 0..<dim {
        let v = data[base + c].to_double()
        norm_sq = norm_sq + v * v
      }
      if norm_sq > 0.0 && (norm_sq - 1.0).abs() > 1.0e-3 {
        raise InvalidFormat(
          "serialized Cosine vector row \{row} is not unit-normalized (norm_sq=\{norm_sq})",
        )
      }
    }
  }
  @dist.VectorStore::from_validated_fixed(n, dim, metric, data)
}

///|
fn write_graph(w : BinWriter, g : @graph.AugmentedGraph) -> Unit {
  write_store(w, g.store())
  w.write_i32_le(g.m_base())
  w.write_i32_le(g.m_add())
  w.write_i32_le(g.entry_point())
  let n = g.num_nodes()
  for u in 0..<n {
    let deg = g.base_deg_of(u)
    w.write_i32_le(deg)
    for i in 0..<deg {
      w.write_i32_le(g.base_edge_at(u, i))
    }
  }
  for u in 0..<n {
    let deg = g.add_deg_of(u)
    w.write_i32_le(deg)
    for i in 0..<deg {
      w.write_i32_le(g.add_edge_at(u, i))
      w.write_i32_le(g.add_batch_at(u, i))
    }
  }
}

///|
fn read_graph(r : BinReader) -> @graph.AugmentedGraph raise @dist.PounceError {
  let store = read_store(r)
  let n = store.len()
  let m_base = r.read_i32_le()
  let m_add = r.read_i32_le()
  let ep = r.read_i32_le()
  if m_base < 0 ||
    m_add < 0 ||
    m_base > PNC_MAX_DEGREE ||
    m_add > PNC_MAX_DEGREE {
    raise InvalidFormat(
      "invalid graph degree budget: m_base=\{m_base}, m_add=\{m_add} (max \{PNC_MAX_DEGREE})",
    )
  }
  if (n > 0 && (ep < 0 || ep >= n)) || (n == 0 && ep != 0) {
    raise InvalidFormat("invalid entry point ep=\{ep} for n=\{n}")
  }
  // Ensure mandatory 2*n degree headers exist before allocating flat edge arrays.
  r.ensure(@dist.checked_mul_i32(n, 8, "graph degree headers"))
  let base_slots = @dist.checked_mul_i32(n, m_base, "base_edges")
  let add_slots = @dist.checked_mul_i32(n, m_add, "add_edges")
  let base_edges = FixedArray::make(base_slots, -1)
  let base_deg = FixedArray::make(n, 0)
  let add_edges = FixedArray::make(add_slots, -1)
  let add_deg = FixedArray::make(n, 0)
  let add_batch = FixedArray::make(add_slots, 0)

  for u in 0..<n {
    let deg = r.read_i32_le()
    if deg < 0 || deg > m_base {
      raise InvalidFormat("invalid base_deg[\{u}]=\{deg} (m_base=\{m_base})")
    }
    r.ensure(@dist.checked_mul_i32(deg, 4, "base edge list"))
    base_deg[u] = deg
    let off = u * m_base
    for i in 0..<deg {
      let dst = r.read_i32_le()
      if dst < 0 || dst >= n || dst == u {
        raise InvalidId(
          "invalid base edge target \{dst} from node \{u} (n=\{n})",
        )
      }
      for prev in 0..<i {
        if base_edges[off + prev] == dst {
          raise InvalidFormat("duplicate base edge (\{u} -> \{dst})")
        }
      }
      base_edges[off + i] = dst
    }
  }

  for u in 0..<n {
    let deg = r.read_i32_le()
    if deg < 0 || deg > m_add {
      raise InvalidFormat("invalid add_deg[\{u}]=\{deg} (m_add=\{m_add})")
    }
    r.ensure(@dist.checked_mul_i32(deg, 8, "added edge list"))
    add_deg[u] = deg
    let off = u * m_add
    for i in 0..<deg {
      let dst = r.read_i32_le()
      let batch = r.read_i32_le()
      if dst < 0 || dst >= n || dst == u {
        raise InvalidId(
          "invalid added edge target \{dst} from node \{u} (n=\{n})",
        )
      }
      if batch < 0 {
        raise InvalidFormat("negative added edge batch stamp \{batch}")
      }
      for prev in 0..<i {
        if add_edges[off + prev] == dst {
          raise InvalidFormat("duplicate added edge (\{u} -> \{dst})")
        }
      }
      add_edges[off + i] = dst
      add_batch[off + i] = batch
    }
  }

  @graph.AugmentedGraph::from_validated_parts(
    store, m_base, m_add, base_edges, base_deg, add_edges, add_deg, add_batch, ep,
  )
}

///|
/// Serialize as PNC v2 in a single buffer, patching payload length and FNV-1a checksum in place.
pub fn TigerIndex::to_bytes(self : TigerIndex) -> Bytes raise @dist.PounceError {
  let stats_keys : Array[Int64] = Array(capacity=self.edge_stats.length())
  self.edge_stats.each(fn(k, _v) { stats_keys.push(k) })
  stats_keys.sort_by(fn(a, b) { if a < b { -1 } else if a > b { 1 } else { 0 } })

  let mut est : Int64 = PNC_HEADER_LEN.to_int64() + 40L + 4L
  est = est + estimate_graph_bytes(self.graph)
  est = est + estimate_graph_bytes(self.hist_graph)
  for row in self.hist_gt {
    est = est + 4L + row.length().to_int64() * 4L
  }
  est = est + 8L + stats_keys.length().to_int64() * 16L
  if est > 0x7FFFFFF0L {
    raise InvalidLength("serialized TigerIndex exceeds 2 GiB limit (\{est} B)")
  }

  let out = BinWriter::new(capacity=est.to_int())
  out.buf.push(PNC_MAGIC_0)
  out.buf.push(PNC_MAGIC_1)
  out.buf.push(PNC_MAGIC_2)
  out.buf.push(PNC_MAGIC_3)
  out.write_u32_le(PNC_VERSION_V2)
  out.write_u32_le(0U)
  out.write_u32_le(0U)
  out.write_u64_le(0UL)

  out.write_i32_le(self.config.ef_sim)
  out.write_i32_le(self.config.batch_size)
  out.write_i32_le(self.config.m_hist)
  out.write_i32_le(self.config.ef_con_hist)
  out.write_i32_le(self.config.top_m)
  out.write_i32_le(self.config.ef_hist)
  out.write_f64_le(self.config.beta)
  out.write_f64_le(self.config.eta)

  write_graph(out, self.graph)
  write_graph(out, self.hist_graph)

  out.write_i32_le(self.hist_gt.length())
  for row in self.hist_gt {
    out.write_i32_le(row.length())
    for id in row {
      out.write_i32_le(id)
    }
  }

  out.write_i32_le(self.next_batch_id)
  out.write_i32_le(stats_keys.length())
  for key in stats_keys {
    let st = self.edge_stats.get(key).unwrap()
    out.write_i32_le(unpack_src(key))
    out.write_i32_le(unpack_dst(key))
    out.write_i32_le(st.p)
    out.write_i32_le(st.g)
  }

  let total_len = out.buf.length()
  let payload_len = total_len - PNC_HEADER_LEN
  let checksum = fnv1a_64_array(out.buf, PNC_HEADER_LEN, total_len)
  out.patch_u32_le(12, payload_len.reinterpret_as_uint())
  out.patch_u64_le(16, checksum)
  out.to_bytes()
}

///|
/// Deserialize and strictly validate a PNC v1 or v2 index blob.
pub fn TigerIndex::from_bytes(
  bytes : Bytes,
) -> TigerIndex raise @dist.PounceError {
  if bytes.length() < PNC_HEADER_LEN {
    raise InvalidFormat(
      "buffer too short for PNC1 header: \{bytes.length()} < \{PNC_HEADER_LEN}",
    )
  }
  if bytes[0] != PNC_MAGIC_0 ||
    bytes[1] != PNC_MAGIC_1 ||
    bytes[2] != PNC_MAGIC_2 ||
    bytes[3] != PNC_MAGIC_3 {
    raise InvalidFormat("invalid magic bytes (expected PNC1)")
  }
  let r = BinReader::new(bytes)
  r.pos = 4
  let version = r.read_u32_le()
  if version != PNC_VERSION_V1 && version != PNC_VERSION_V2 {
    raise InvalidFormat(
      "unsupported PNC version \{version} (expected \{PNC_VERSION_V1} or \{PNC_VERSION_V2})",
    )
  }
  let flags = r.read_u32_le()
  if flags != 0U {
    raise InvalidFormat("unsupported PNC flags \{flags}")
  }
  let payload_len = r.read_u32_le().reinterpret_as_int()
  let expected_checksum = r.read_u64_le()
  if payload_len < 0 || bytes.length() - PNC_HEADER_LEN != payload_len {
    raise InvalidFormat(
      "payload length mismatch: header=\{payload_len}, actual=\{bytes.length() - PNC_HEADER_LEN}",
    )
  }
  let actual_checksum = fnv1a_64_range(bytes, PNC_HEADER_LEN, bytes.length())
  if actual_checksum != expected_checksum {
    raise InvalidFormat("PNC1 checksum mismatch (corrupted index data)")
  }

  let ef_sim = r.read_i32_le()
  let batch_size = r.read_i32_le()
  let m_hist = r.read_i32_le()
  let ef_con_hist = r.read_i32_le()
  let top_m = r.read_i32_le()
  let ef_hist = r.read_i32_le()
  let beta = r.read_f64_le()
  let eta = r.read_f64_le()
  if ef_sim <= 0 ||
    batch_size <= 0 ||
    m_hist < 0 ||
    m_hist > PNC_MAX_DEGREE ||
    ef_con_hist <= 0 ||
    top_m <= 0 ||
    ef_hist <= 0 {
    raise InvalidParam(
      "invalid TigerConfig integer parameter in serialized index",
    )
  }
  if !@dist.is_finite_double(beta) ||
    beta < 0.0 ||
    !@dist.is_finite_double(eta) ||
    eta < 0.0 {
    raise InvalidParam("invalid TigerConfig beta/eta in serialized index")
  }
  let config : TigerConfig = {
    ef_sim,
    batch_size,
    m_hist,
    ef_con_hist,
    top_m,
    ef_hist,
    beta,
    eta,
  }

  let graph = read_graph(r)
  let hist_graph = read_graph(r)
  let n_base = graph.num_nodes()
  let n_hist = hist_graph.num_nodes()
  if hist_graph.store().metric() != graph.store().metric() {
    raise MetricMismatch("serialized hist_graph metric != base graph metric")
  }
  if n_base == 0 && n_hist > 0 {
    raise InvalidFormat(
      "serialized hist_graph non-empty while base graph is empty",
    )
  }
  if n_hist > 0 && n_base > 0 && hist_graph.store().dim() != graph.store().dim() {
    raise InvalidDimension(
      "serialized hist_graph dim \{hist_graph.store().dim()} != base graph dim \{graph.store().dim()}",
    )
  }
  if hist_graph.m_base() != config.m_hist || hist_graph.m_add() != 0 {
    raise InvalidFormat(
      "serialized hist_graph degree budgets (m_base=\{hist_graph.m_base()}, m_add=\{hist_graph.m_add()}) inconsistent with config.m_hist=\{config.m_hist}",
    )
  }

  let gt_len = r.read_i32_le()
  if gt_len != n_hist {
    raise InvalidLength(
      "serialized hist_gt length \{gt_len} != n_hist \{n_hist}",
    )
  }
  let hist_gt : Array[Array[Int32]] = Array(capacity=gt_len)
  for h in 0..<gt_len {
    let row_len = r.read_i32_le()
    if row_len < 0 {
      raise InvalidFormat("negative hist_gt row length \{row_len} at \{h}")
    }
    r.ensure(@dist.checked_mul_i32(row_len, 4, "hist_gt row"))
    let row : Array[Int32] = Array(capacity=row_len)
    let seen : Map[Int32, Bool] = Map([])
    for _i in 0..<row_len {
      let id = r.read_i32_le()
      if id < 0 || id >= n_base {
        raise InvalidId(
          "serialized hist_gt[\{h}] id \{id} out of range [0, \{n_base})",
        )
      }
      if seen.contains(id) {
        raise InvalidFormat("duplicate id \{id} in serialized hist_gt[\{h}]")
      }
      seen[id] = true
      row.push(id)
    }
    hist_gt.push(row)
  }

  let mut max_add_batch = 0
  for u in 0..<n_base {
    let adeg = graph.add_deg_of(u)
    for i in 0..<adeg {
      let b = graph.add_batch_at(u, i)
      if b > max_add_batch {
        max_add_batch = b
      }
    }
  }

  let edge_stats : Map[Int64, EdgeStats] = Map([])
  let mut next_batch_id = if max_add_batch >= 2147483647 {
    raise InvalidFormat("max added edge batch stamp overflows next_batch_id")
  } else {
    max_add_batch + 1
  }

  if version == PNC_VERSION_V2 {
    next_batch_id = r.read_i32_le()
    if next_batch_id < 1 || next_batch_id <= max_add_batch {
      raise InvalidFormat(
        "invalid next_batch_id \{next_batch_id} (max_add_batch=\{max_add_batch})",
      )
    }
    let stats_len = r.read_i32_le()
    if stats_len < 0 {
      raise InvalidFormat("negative edge_stats length \{stats_len}")
    }
    r.ensure(@dist.checked_mul_i32(stats_len, 16, "edge_stats"))
    for _i in 0..<stats_len {
      let u = r.read_i32_le()
      let x = r.read_i32_le()
      let p = r.read_i32_le()
      let g = r.read_i32_le()
      if u < 0 || u >= n_base || x < 0 || x >= n_base || u == x {
        raise InvalidId(
          "invalid edge_stats endpoints (\{u} -> \{x}) for n_base=\{n_base}",
        )
      }
      if p < 0 || g < 0 || p > MAX_EDGE_STAT || g > MAX_EDGE_STAT {
        raise InvalidFormat("invalid edge_stats utility (p=\{p}, g=\{g})")
      }
      let key = pack_edge(u, x)
      if edge_stats.contains(key) {
        raise InvalidFormat("duplicate edge_stats key (\{u} -> \{x})")
      }
      edge_stats[key] = { p, g, }
    }
  }

  if r.remaining() != 0 {
    raise InvalidFormat(
      "trailing \{r.remaining()} unconsumed bytes in PNC1 payload",
    )
  }

  { graph, hist_graph, hist_gt, config, edge_stats, next_batch_id, }
}

///|
pub fn TigerIndex::save(
  self : TigerIndex,
  path : String,
) -> Unit raise @dist.PounceError {
  @dist.native_write_bytes(path, self.to_bytes())
}

///|
pub fn TigerIndex::load(path : String) -> TigerIndex raise @dist.PounceError {
  TigerIndex::from_bytes(@dist.native_read_bytes(path))
}
