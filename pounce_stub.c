#if !defined(_WIN32) && !defined(_WIN64) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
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
#include <sys/stat.h>
#include <time.h>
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

MOONBIT_FFI_EXPORT
double pounce_l2_sq_f32(
    const float *a, int32_t off_a,
    const float *b, int32_t off_b,
    int32_t dim) {
  if (!pounce_check_bounds(a, off_a, b, off_b, dim)) {
    return 0.0;
  }
  const float *pa = a + off_a;
  const float *pb = b + off_b;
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

MOONBIT_FFI_EXPORT
double pounce_dot_f32(
    const float *a, int32_t off_a,
    const float *b, int32_t off_b,
    int32_t dim) {
  if (!pounce_check_bounds(a, off_a, b, off_b, dim)) {
    return 0.0;
  }
  const float *pa = a + off_a;
  const float *pb = b + off_b;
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
