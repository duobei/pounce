#if !defined(_WIN32) && !defined(_WIN64)
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE
#endif
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include <moonbit.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define POUNCE_HAS_NEON 1
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA)
#define POUNCE_FMA_F32(acc, x, y) vfmaq_f32((acc), (x), (y))
#else
#define POUNCE_FMA_F32(acc, x, y) vmlaq_f32((acc), (x), (y))
#endif
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define POUNCE_HAS_AVX2 1
#endif

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

/*
 * FFI Contract (enforced in simd_native.mbt):
 * - All reference parameters (a, b, path, data, out_status) MUST be annotated `#borrow`.
 * - `a` and `b` MUST be `FixedArray[Float]` (Moonbit_array_length returns float element count).
 * - `out_status` MUST be `Ref[Int32]`.
 */

MOONBIT_FFI_EXPORT
int32_t pounce_simd_backend_id(void) {
#if defined(POUNCE_HAS_NEON)
  return 1;
#elif defined(POUNCE_HAS_AVX2)
  return 2;
#else
  return 0;
#endif
}

static inline int pounce_check_bounds(
    const float *a, int32_t off_a,
    const float *b, int32_t off_b,
    int32_t dim) {
  if (dim <= 0 || off_a < 0 || off_b < 0) {
    return 0;
  }
  int64_t len_a = (int64_t)Moonbit_array_length(a);
  int64_t len_b = (int64_t)Moonbit_array_length(b);
  if ((int64_t)off_a + (int64_t)dim > len_a) {
    return 0;
  }
  if ((int64_t)off_b + (int64_t)dim > len_b) {
    return 0;
  }
  return 1;
}

#if defined(POUNCE_HAS_NEON)
static inline float pounce_hsum_f32x4(float32x4_t v) {
#if defined(__aarch64__)
  return vaddvq_f32(v);
#else
  float32x2_t pair = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  pair = vpadd_f32(pair, pair);
  return vget_lane_f32(pair, 0);
#endif
}
#elif defined(POUNCE_HAS_AVX2)
static inline float pounce_hsum_m256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum);
  sum = _mm_add_ps(sum, shuf);
  shuf = _mm_movehl_ps(shuf, sum);
  sum = _mm_add_ss(sum, shuf);
  return _mm_cvtss_f32(sum);
}
#endif

static inline double pounce_l2_sq_raw(
    const float *pa,
    const float *pb,
    int32_t dim) {
  int32_t i = 0;

#if defined(POUNCE_HAS_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  for (; i <= dim - 16; i += 16) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(pa + i), vld1q_f32(pb + i));
    float32x4_t d1 = vsubq_f32(vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(pa + i + 8), vld1q_f32(pb + i + 8));
    float32x4_t d3 = vsubq_f32(vld1q_f32(pa + i + 12), vld1q_f32(pb + i + 12));
    acc0 = POUNCE_FMA_F32(acc0, d0, d0);
    acc1 = POUNCE_FMA_F32(acc1, d1, d1);
    acc2 = POUNCE_FMA_F32(acc2, d2, d2);
    acc3 = POUNCE_FMA_F32(acc3, d3, d3);
  }
  acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
  for (; i <= dim - 4; i += 4) {
    float32x4_t d0 = vsubq_f32(vld1q_f32(pa + i), vld1q_f32(pb + i));
    acc0 = POUNCE_FMA_F32(acc0, d0, d0);
  }
  double total = (double)pounce_hsum_f32x4(acc0);
#elif defined(POUNCE_HAS_AVX2)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (; i <= dim - 16; i += 16) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i));
    __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pa + i + 8), _mm256_loadu_ps(pb + i + 8));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
    acc1 = _mm256_fmadd_ps(d1, d1, acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i <= dim - 8; i += 8) {
    __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i));
    acc0 = _mm256_fmadd_ps(d0, d0, acc0);
  }
  double total = (double)pounce_hsum_m256(acc0);
#else
  double total = 0.0;
#endif

  for (; i < dim; ++i) {
    double diff = (double)pa[i] - (double)pb[i];
    total += diff * diff;
  }
  return total;
}

static inline double pounce_dot_raw(
    const float *pa,
    const float *pb,
    int32_t dim) {
  int32_t i = 0;

#if defined(POUNCE_HAS_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  for (; i <= dim - 16; i += 16) {
    acc0 = POUNCE_FMA_F32(acc0, vld1q_f32(pa + i), vld1q_f32(pb + i));
    acc1 = POUNCE_FMA_F32(acc1, vld1q_f32(pa + i + 4), vld1q_f32(pb + i + 4));
    acc2 = POUNCE_FMA_F32(acc2, vld1q_f32(pa + i + 8), vld1q_f32(pb + i + 8));
    acc3 = POUNCE_FMA_F32(acc3, vld1q_f32(pa + i + 12), vld1q_f32(pb + i + 12));
  }
  acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
  for (; i <= dim - 4; i += 4) {
    acc0 = POUNCE_FMA_F32(acc0, vld1q_f32(pa + i), vld1q_f32(pb + i));
  }
  double total = (double)pounce_hsum_f32x4(acc0);
#elif defined(POUNCE_HAS_AVX2)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (; i <= dim - 16; i += 16) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i), acc0);
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i + 8), _mm256_loadu_ps(pb + i + 8), acc1);
  }
  acc0 = _mm256_add_ps(acc0, acc1);
  for (; i <= dim - 8; i += 8) {
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa + i), _mm256_loadu_ps(pb + i), acc0);
  }
  double total = (double)pounce_hsum_m256(acc0);
#else
  double total = 0.0;
#endif

  for (; i < dim; ++i) {
    total += (double)pa[i] * (double)pb[i];
  }
  return total;
}

MOONBIT_FFI_EXPORT
double pounce_l2_sq_f32(
    const float *a, int32_t off_a,
    const float *b, int32_t off_b,
    int32_t dim) {
  if (!pounce_check_bounds(a, off_a, b, off_b, dim)) {
    return 0.0;
  }
  return pounce_l2_sq_raw(a + off_a, b + off_b, dim);
}

MOONBIT_FFI_EXPORT
double pounce_dot_f32(
    const float *a, int32_t off_a,
    const float *b, int32_t off_b,
    int32_t dim) {
  if (!pounce_check_bounds(a, off_a, b, off_b, dim)) {
    return 0.0;
  }
  return pounce_dot_raw(a + off_a, b + off_b, dim);
}

MOONBIT_FFI_EXPORT
int64_t pounce_now_ns(void) {
#if defined(_WIN32) || defined(_WIN64)
  LARGE_INTEGER freq, counter;
  if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) {
    return 0;
  }
  QueryPerformanceCounter(&counter);
  int64_t sec = counter.QuadPart / freq.QuadPart;
  int64_t rem = counter.QuadPart % freq.QuadPart;
  return sec * 1000000000LL + (rem * 1000000000LL) / freq.QuadPart;
#else
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0;
  }
  return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
#endif
}

/*
 * Copy a MoonBit UTF-8 Bytes path into a guaranteed NUL-terminated C string.
 * Rejects empty paths and embedded NUL bytes.
 * Returns pointer to `stack_buf` or heap-allocated buffer (caller frees if != stack_buf).
 */
static char *pounce_copy_c_path(
    moonbit_bytes_t path,
    char *stack_buf,
    size_t stack_cap) {
  int32_t plen = Moonbit_array_length(path);
  if (plen <= 0) {
    return NULL;
  }
  for (int32_t i = 0; i < plen; ++i) {
    if (path[i] == 0) {
      return NULL;
    }
  }
  size_t need = (size_t)plen + 1;
  char *out = (need <= stack_cap) ? stack_buf : (char *)malloc(need);
  if (!out) {
    return NULL;
  }
  memcpy(out, path, (size_t)plen);
  out[plen] = '\0';
  return out;
}

static FILE *pounce_open_regular_read(const char *cpath) {
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat st;
  if (stat(cpath, &st) != 0 || !S_ISREG(st.st_mode)) {
    return NULL;
  }
#endif
  return fopen(cpath, "rb");
}

MOONBIT_FFI_EXPORT
int32_t pounce_write_file(moonbit_bytes_t path, moonbit_bytes_t data, int32_t len) {
  int32_t data_len = Moonbit_array_length(data);
  if (len < 0 || len > data_len) {
    return -1;
  }
  char stack_path[4096];
  char *cpath = pounce_copy_c_path(path, stack_path, sizeof(stack_path));
  if (!cpath) {
    return -1;
  }
  FILE *fp = fopen(cpath, "wb");
  if (cpath != stack_path) {
    free(cpath);
  }
  if (!fp) {
    return -1;
  }
  int32_t status = 0;
  if (len > 0) {
    size_t written = fwrite(data, 1, (size_t)len, fp);
    if (written != (size_t)len) {
      status = -1;
    }
  }
  if (fclose(fp) != 0) {
    status = -1;
  }
  return status;
}

MOONBIT_FFI_EXPORT
moonbit_bytes_t pounce_read_file(moonbit_bytes_t path, int32_t *out_status) {
  *out_status = -1;
  char stack_path[4096];
  char *cpath = pounce_copy_c_path(path, stack_path, sizeof(stack_path));
  if (!cpath) {
    return moonbit_make_bytes(0, 0);
  }
  FILE *fp = pounce_open_regular_read(cpath);
  if (cpath != stack_path) {
    free(cpath);
  }
  if (!fp) {
    return moonbit_make_bytes(0, 0);
  }
  if (fseek(fp, 0, SEEK_END) != 0) {
    fclose(fp);
    return moonbit_make_bytes(0, 0);
  }
  long sz = ftell(fp);
  if (sz < 0 || sz > 0x7FFFFFF0L) {
    fclose(fp);
    return moonbit_make_bytes(0, 0);
  }
  if (fseek(fp, 0, SEEK_SET) != 0) {
    fclose(fp);
    return moonbit_make_bytes(0, 0);
  }
  int32_t n = (int32_t)sz;
  moonbit_bytes_t buf = moonbit_make_bytes_raw(n);
  if (n > 0) {
    size_t got = fread(buf, 1, (size_t)n, fp);
    if (got != (size_t)n) {
      moonbit_decref(buf);
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
  }
  fclose(fp);
  *out_status = 0;
  return buf;
}

/*
 * Read up to `max_vecs` records from a `.fvecs` or `.ivecs` file (each record is
 * `[int32_le d][d * 4 bytes]`) without slurping multi-GiB files into memory.
 * When `max_vecs < 0`, delegates to full-file read.
 */
MOONBIT_FFI_EXPORT
moonbit_bytes_t pounce_read_vecs_file(
    moonbit_bytes_t path,
    int32_t max_vecs,
    int32_t *out_status) {
  if (max_vecs < 0) {
    return pounce_read_file(path, out_status);
  }
  *out_status = -1;
  char stack_path[4096];
  char *cpath = pounce_copy_c_path(path, stack_path, sizeof(stack_path));
  if (!cpath) {
    return moonbit_make_bytes(0, 0);
  }
  FILE *fp = pounce_open_regular_read(cpath);
  if (cpath != stack_path) {
    free(cpath);
  }
  if (!fp) {
    return moonbit_make_bytes(0, 0);
  }
  if (max_vecs == 0) {
    fclose(fp);
    *out_status = 0;
    return moonbit_make_bytes(0, 0);
  }

  /* Measure prefix byte length by scanning up to `max_vecs` record headers. */
  int64_t prefix_bytes = 0;
  for (int32_t r = 0; r < max_vecs; ++r) {
    uint8_t hdr[4];
    size_t got = fread(hdr, 1, 4, fp);
    if (got == 0) {
      if (ferror(fp)) {
        fclose(fp);
        return moonbit_make_bytes(0, 0);
      }
      break;
    }
    if (got != 4) {
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
    uint32_t ud = (uint32_t)hdr[0] |
                  ((uint32_t)hdr[1] << 8) |
                  ((uint32_t)hdr[2] << 16) |
                  ((uint32_t)hdr[3] << 24);
    int32_t d = (int32_t)ud;
    if (d < 0) {
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
    int64_t payload = (int64_t)d * 4LL;
    if (prefix_bytes + 4LL + payload > 0x7FFFFFF0LL) {
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
    if (payload > 0 && fseek(fp, (long)payload, SEEK_CUR) != 0) {
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
    prefix_bytes += 4LL + payload;
  }

  if (fseek(fp, 0, SEEK_SET) != 0) {
    fclose(fp);
    return moonbit_make_bytes(0, 0);
  }
  int32_t n = (int32_t)prefix_bytes;
  moonbit_bytes_t buf = moonbit_make_bytes_raw(n);
  if (n > 0) {
    size_t got = fread(buf, 1, (size_t)n, fp);
    if (got != (size_t)n) {
      moonbit_decref(buf);
      fclose(fp);
      return moonbit_make_bytes(0, 0);
    }
  }
  fclose(fp);
  *out_status = 0;
  return buf;
}

typedef struct {
  const float *base;
  int32_t n_base;
  const float *queries;
  int32_t dim;
  int32_t metric_tag;
  int32_t cap;
  int32_t q_start;
  int32_t q_end;
  int32_t *out_ids;
  double *out_dists;
  int32_t err;
} PounceExactJob;

static inline int pounce_worse(double d_a, int32_t id_a, double d_b, int32_t id_b) {
  return (d_a > d_b) || (d_a == d_b && id_a > id_b);
}

static inline void pounce_maxheap_sift_up(
    int32_t *ids,
    double *dists,
    int32_t idx) {
  while (idx > 0) {
    int32_t parent = (idx - 1) >> 1;
    if (pounce_worse(dists[idx], ids[idx], dists[parent], ids[parent])) {
      double td = dists[parent];
      int32_t ti = ids[parent];
      dists[parent] = dists[idx];
      ids[parent] = ids[idx];
      dists[idx] = td;
      ids[idx] = ti;
      idx = parent;
    } else {
      break;
    }
  }
}

static inline void pounce_maxheap_sift_down(
    int32_t *ids,
    double *dists,
    int32_t size,
    int32_t idx) {
  int64_t cur = (int64_t)idx;
  int64_t sz = (int64_t)size;
  for (;;) {
    int64_t left = (cur << 1) + 1;
    if (left >= sz) {
      break;
    }
    int64_t right = left + 1;
    int64_t best = left;
    if (right < sz &&
        pounce_worse(dists[right], ids[right], dists[left], ids[left])) {
      best = right;
    }
    if (pounce_worse(dists[best], ids[best], dists[cur], ids[cur])) {
      double td = dists[cur];
      int32_t ti = ids[cur];
      dists[cur] = dists[best];
      ids[cur] = ids[best];
      dists[best] = td;
      ids[best] = ti;
      cur = best;
    } else {
      break;
    }
  }
}

static void pounce_run_exact_job(PounceExactJob *job) {
  int32_t cap = job->cap;
  int32_t *h_ids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
  double *h_dists = (double *)malloc((size_t)cap * sizeof(double));
  if (!h_ids || !h_dists) {
    free(h_ids);
    free(h_dists);
    job->err = -1;
    return;
  }

  int64_t dim64 = (int64_t)job->dim;
  int64_t cap64 = (int64_t)cap;
  for (int32_t q = job->q_start; q < job->q_end; ++q) {
    const float *pq = job->queries + (int64_t)q * dim64;
    int32_t h_size = 0;
    for (int32_t id = 0; id < job->n_base; ++id) {
      const float *pb = job->base + (int64_t)id * dim64;
      double dist;
      if (job->metric_tag == 0) {
        dist = pounce_l2_sq_raw(pb, pq, job->dim);
      } else if (job->metric_tag == 1) {
        dist = -pounce_dot_raw(pb, pq, job->dim);
      } else {
        dist = 1.0 - pounce_dot_raw(pb, pq, job->dim);
      }
      if (h_size < cap) {
        h_ids[h_size] = id;
        h_dists[h_size] = dist;
        pounce_maxheap_sift_up(h_ids, h_dists, h_size);
        h_size += 1;
      } else if (pounce_worse(h_dists[0], h_ids[0], dist, id)) {
        h_ids[0] = id;
        h_dists[0] = dist;
        pounce_maxheap_sift_down(h_ids, h_dists, cap, 0);
      }
    }
    /* Pop max-heap from back to front -> sorted ascending by (dist, id). */
    int32_t *dst_ids = job->out_ids + (int64_t)q * cap64;
    double *dst_dists = job->out_dists + (int64_t)q * cap64;
    for (int32_t pos = cap - 1; pos >= 0; --pos) {
      dst_ids[pos] = h_ids[0];
      dst_dists[pos] = h_dists[0];
      h_size -= 1;
      if (h_size > 0) {
        h_ids[0] = h_ids[h_size];
        h_dists[0] = h_dists[h_size];
        pounce_maxheap_sift_down(h_ids, h_dists, h_size, 0);
      }
    }
  }

  free(h_ids);
  free(h_dists);
}

#if !defined(_WIN32) && !defined(_WIN64)
static void *pounce_exact_worker(void *arg) {
  pounce_run_exact_job((PounceExactJob *)arg);
  return NULL;
}
#endif

MOONBIT_FFI_EXPORT
int32_t pounce_exact_top_k_batch_f32(
    const float *base,
    int32_t n_base,
    const float *queries,
    int32_t n_queries,
    int32_t dim,
    int32_t metric_tag,
    int32_t k,
    int32_t num_threads,
    int32_t *out_ids,
    double *out_dists) {
  if (n_base < 0 || n_queries < 0 || dim < 0 || k < 0 || num_threads < 0) {
    return -1;
  }
  if (metric_tag < 0 || metric_tag > 2) {
    return -1;
  }
  if (n_base == 0 || n_queries == 0 || k == 0) {
    return 0;
  }
  if (dim == 0) {
    return -1;
  }
  int32_t cap = (k < n_base) ? k : n_base;
  if ((int64_t)n_base * (int64_t)dim > (int64_t)Moonbit_array_length(base)) {
    return -1;
  }
  if ((int64_t)n_queries * (int64_t)dim > (int64_t)Moonbit_array_length(queries)) {
    return -1;
  }
  int64_t out_need = (int64_t)n_queries * (int64_t)cap;
  if (out_need > (int64_t)Moonbit_array_length(out_ids) ||
      out_need > (int64_t)Moonbit_array_length(out_dists)) {
    return -1;
  }

  int32_t nt = num_threads;
#if !defined(_WIN32) && !defined(_WIN64)
  if (nt <= 0) {
#ifdef _SC_NPROCESSORS_ONLN
    long procs = sysconf(_SC_NPROCESSORS_ONLN);
    nt = (procs > 1) ? (int32_t)procs : 1;
#else
    nt = 4;
#endif
  }
  if (nt > 64) {
    nt = 64;
  }
  if (nt > n_queries) {
    nt = n_queries;
  }
#else
  nt = 1;
#endif

  if (nt <= 1) {
    PounceExactJob job = {
      base, n_base, queries, dim, metric_tag, cap,
      0, n_queries, out_ids, out_dists, 0
    };
    pounce_run_exact_job(&job);
    return job.err;
  }

#if !defined(_WIN32) && !defined(_WIN64)
  pthread_t tids[64];
  PounceExactJob jobs[64];
  int spawned[64];
  int64_t chunk = ((int64_t)n_queries + (int64_t)nt - 1LL) / (int64_t)nt;
  int32_t active = 0;
  for (int32_t t = 0; t < nt; ++t) {
    int64_t qs64 = (int64_t)t * chunk;
    if (qs64 >= (int64_t)n_queries) {
      break;
    }
    int64_t qe64 = qs64 + chunk;
    if (qe64 > (int64_t)n_queries) {
      qe64 = (int64_t)n_queries;
    }
    int32_t qs = (int32_t)qs64;
    int32_t qe = (int32_t)qe64;
    jobs[active] = (PounceExactJob){
      base, n_base, queries, dim, metric_tag, cap,
      qs, qe, out_ids, out_dists, 0
    };
    spawned[active] = 0;
    if (active > 0) {
      if (pthread_create(&tids[active], NULL, pounce_exact_worker, &jobs[active]) == 0) {
        spawned[active] = 1;
      }
    }
    active += 1;
  }
  /* Run slice 0 (and any slice whose pthread_create failed) on the calling thread. */
  for (int32_t t = 0; t < active; ++t) {
    if (!spawned[t]) {
      pounce_run_exact_job(&jobs[t]);
    }
  }
  int32_t status = 0;
  for (int32_t t = 0; t < active; ++t) {
    if (spawned[t]) {
      pthread_join(tids[t], NULL);
    }
    if (jobs[t].err != 0) {
      status = -1;
    }
  }
  return status;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
#define POUNCE_PREFETCH(addr) __builtin_prefetch((addr), 0, 1)
#else
#define POUNCE_PREFETCH(addr) ((void)0)
#endif

MOONBIT_FFI_EXPORT
int32_t pounce_dist_batch_ids_f32(
    const float *base,
    int32_t n_base,
    const float *query,
    int32_t dim,
    int32_t metric_tag,
    const int32_t *ids,
    int32_t count,
    double *out_dists) {
  if (count <= 0) {
    return 0;
  }
  if (n_base <= 0 || dim <= 0 || metric_tag < 0 || metric_tag > 2) {
    return -1;
  }
  int64_t dim64 = (int64_t)dim;
  if ((int64_t)n_base * dim64 > (int64_t)Moonbit_array_length(base) ||
      dim64 > (int64_t)Moonbit_array_length(query) ||
      (int64_t)count > (int64_t)Moonbit_array_length(ids) ||
      (int64_t)count > (int64_t)Moonbit_array_length(out_dists)) {
    return -1;
  }
  for (int32_t i = 0; i < count; ++i) {
    int32_t id = ids[i];
    if (id < 0 || id >= n_base) {
      return -1;
    }
    if (i + 2 < count) {
      int32_t next_id = ids[i + 2];
      if (next_id >= 0 && next_id < n_base) {
        POUNCE_PREFETCH(base + (int64_t)next_id * dim64);
      }
    }
    const float *pb = base + (int64_t)id * dim64;
    if (metric_tag == 0) {
      out_dists[i] = pounce_l2_sq_raw(pb, query, dim);
    } else if (metric_tag == 1) {
      out_dists[i] = -pounce_dot_raw(pb, query, dim);
    } else {
      out_dists[i] = 1.0 - pounce_dot_raw(pb, query, dim);
    }
  }
  return 0;
}
