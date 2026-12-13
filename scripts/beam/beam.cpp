// beam.cpp -- Part 1 of RIAYN: beam-search strategies on fixed proximity graphs.
//
// Two subcommands, each run as its own process:
//
//   beam build  --h5 F --offset O --n N --d D --graph hnsw|vamana --out G [params]
//       Builds a graph over the float16 rows stored contiguously in an HDF5 file (offset from h5py) and
//       writes it in a small binary format (layer 0 + upper layers for HNSW).
//       hnsw:   hnswlib (header-only, built from source) with a float16 inner-product space.
//       vamana: our own Vamana (DiskANN) implementation: random R-regular start, two passes (alpha 1, alpha).
//
//   beam search --h5 F --offset O --n N --d D --graph G --queries Q --out CSV --strat k=v,... [--strat ...]
//       Loads the vectors, builds int8 rotated codes and 1-bit sign sketches (as RIAYN does), loads the fixed
//       graph and runs every strategy at every beam width L. Appends one CSV row per (strategy, L).
//
// Metric: dot product (rows are unit-norm). All "similarities" below are dot products: larger is better.

#define _USE_MATH_DEFINES
#define _CRT_SECURE_NO_WARNINGS
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

#include "hnswlib/hnswlib.h"

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double peak_gb() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize / 1e9;
#endif
  return -1;
}

// ------------------------------------------------------------------------------------------------ kernels
static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  lo = _mm_hadd_ps(lo, lo);
  lo = _mm_hadd_ps(lo, lo);
  return _mm_cvtss_f32(lo);
}

// float16 x float16 (both stored rows); d multiple of 32
static inline float dot_hh(const u16* a, const u16* b, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i)));
    __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + i)));
    __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a + i + 8)));
    __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + i + 8)));
    s0 = _mm256_fmadd_ps(a0, b0, s0);
    s1 = _mm256_fmadd_ps(a1, b1, s1);
  }
  return hsum256(_mm256_add_ps(s0, s1));
}

// float32 query x float16 row
static inline float dot_fh(const float* q, const u16* b, size_t d) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + i)));
    __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b + i + 8)));
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), b0, s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), b1, s1);
  }
  return hsum256(_mm256_add_ps(s0, s1));
}

// int8 x int8 -> int32 (d multiple of 32)
static inline int dot_i8(const int8_t* a, const int8_t* b, size_t d) {
  __m256i acc = _mm256_setzero_si256();
  for (size_t i = 0; i < d; i += 32) {
    __m256i va = _mm256_loadu_si256((const __m256i*)(a + i));
    __m256i vb = _mm256_loadu_si256((const __m256i*)(b + i));
    __m256i a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va));
    __m256i a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1));
    __m256i b0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb));
    __m256i b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a0, b0));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a1, b1));
  }
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

static inline int hamming(const u64* a, const u64* b, size_t words) {
  int h = 0;
  for (size_t w = 0; w < words; ++w) h += (int)_mm_popcnt_u64(a[w] ^ b[w]);
  return h;
}

static inline float h2f(u16 h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

static inline void prefetch_lines(const void* p, int lines) {
  const char* c = (const char*)p;
  for (int i = 0; i < lines; ++i) _mm_prefetch(c + 64 * i, _MM_HINT_T0);
}

// ------------------------------------------------------------------------------------------------ args
struct Args {
  std::map<std::string, std::string> kv;
  std::vector<std::string> strats;
  std::string get(const std::string& k, const std::string& def = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
  long long geti(const std::string& k, long long def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : atoll(it->second.c_str());
  }
  double getf(const std::string& k, double def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : atof(it->second.c_str());
  }
};

static std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  size_t a = 0;
  while (a <= s.size()) {
    size_t b = s.find(c, a);
    if (b == std::string::npos) b = s.size();
    if (b > a) out.push_back(s.substr(a, b - a));
    a = b + 1;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ data
struct Data {
  size_t n = 0, d = 0;
  std::vector<u16> X;  // n x d float16
  const u16* row(size_t i) const { return X.data() + i * d; }
};

static void load_rows(const std::string& path, long long offset, size_t n, size_t d, Data& D) {
  D.n = n;
  D.d = d;
  D.X.resize(n * d);
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  _fseeki64(f, offset, SEEK_SET);
  size_t got = fread(D.X.data(), sizeof(u16), n * d, f);
  fclose(f);
  if (got != n * d) { fprintf(stderr, "short read %zu of %zu\n", got, n * d); exit(1); }
}

// ------------------------------------------------------------------------------------------------ graph format
// magic "BGR1", u32 n, u32 R0 (max layer-0 degree), u32 maxlevel, u32 entry,
// u32 deg[n], u32 adj[n*R0] (padded), then for l = 1..maxlevel: u32 m_l, then m_l records of
// (u32 node, u32 deg, u32 ids[deg]).
struct Graph {
  u32 n = 0, R0 = 0, maxlevel = 0, entry = 0;
  std::vector<u32> deg, adj;  // layer 0
  // upper layers: per level, map node -> list (only for nodes present)
  std::vector<std::vector<u32>> up_off;  // per level, size n+1 offsets (empty if level absent)
  std::vector<std::vector<u32>> up_ids;
  const u32* nb(u32 i) const { return adj.data() + (size_t)i * R0; }
};

static void save_graph(const std::string& path, const Graph& G) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
  fwrite("BGR1", 1, 4, f);
  fwrite(&G.n, 4, 1, f);
  fwrite(&G.R0, 4, 1, f);
  fwrite(&G.maxlevel, 4, 1, f);
  fwrite(&G.entry, 4, 1, f);
  fwrite(G.deg.data(), 4, G.n, f);
  fwrite(G.adj.data(), 4, (size_t)G.n * G.R0, f);
  for (u32 l = 1; l <= G.maxlevel; ++l) {
    const auto& off = G.up_off[l];
    const auto& ids = G.up_ids[l];
    std::vector<u32> present;
    for (u32 i = 0; i < G.n; ++i)
      if (off[i + 1] != off[i]) present.push_back(i);
    // nodes with zero neighbours at a level are rare; they are dropped (they cannot route anyway)
    u32 mp = (u32)present.size();
    fwrite(&mp, 4, 1, f);
    for (u32 i : present) {
      u32 dg = off[i + 1] - off[i];
      fwrite(&i, 4, 1, f);
      fwrite(&dg, 4, 1, f);
      fwrite(ids.data() + off[i], 4, dg, f);
    }
  }
  fclose(f);
}

static void load_graph(const std::string& path, Graph& G) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open graph %s\n", path.c_str()); exit(1); }
  char magic[4];
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "BGR1", 4)) { fprintf(stderr, "bad graph file\n"); exit(1); }
  fread(&G.n, 4, 1, f);
  fread(&G.R0, 4, 1, f);
  fread(&G.maxlevel, 4, 1, f);
  fread(&G.entry, 4, 1, f);
  G.deg.resize(G.n);
  G.adj.resize((size_t)G.n * G.R0);
  fread(G.deg.data(), 4, G.n, f);
  fread(G.adj.data(), 4, (size_t)G.n * G.R0, f);
  G.up_off.assign(G.maxlevel + 1, {});
  G.up_ids.assign(G.maxlevel + 1, {});
  for (u32 l = 1; l <= G.maxlevel; ++l) {
    u32 m;
    fread(&m, 4, 1, f);
    std::vector<u32> cnt(G.n, 0);
    std::vector<std::pair<u32, std::vector<u32>>> recs(m);
    for (u32 r = 0; r < m; ++r) {
      u32 i, dg;
      fread(&i, 4, 1, f);
      fread(&dg, 4, 1, f);
      recs[r].first = i;
      recs[r].second.resize(dg);
      fread(recs[r].second.data(), 4, dg, f);
      cnt[i] = dg;
    }
    auto& off = G.up_off[l];
    off.assign(G.n + 1, 0);
    for (u32 i = 0; i < G.n; ++i) off[i + 1] = off[i] + cnt[i];
    auto& ids = G.up_ids[l];
    ids.resize(off[G.n]);
    for (auto& r : recs) std::copy(r.second.begin(), r.second.end(), ids.begin() + off[r.first]);
  }
  fclose(f);
}

// ------------------------------------------------------------------------------------------------ hnswlib fp16 space
static float hnsw_fp16_ip(const void* a, const void* b, const void* dptr) {
  size_t d = *(const size_t*)dptr;
  return 1.0f - dot_hh((const u16*)a, (const u16*)b, d);
}
class Fp16IPSpace : public hnswlib::SpaceInterface<float> {
  size_t d_;
 public:
  explicit Fp16IPSpace(size_t d) : d_(d) {}
  size_t get_data_size() override { return d_ * sizeof(u16); }
  hnswlib::DISTFUNC<float> get_dist_func() override { return hnsw_fp16_ip; }
  void* get_dist_func_param() override { return &d_; }
};

// Streams the rows in chunks (hnswlib keeps its own copy, so the full matrix is never held twice).
static void build_hnsw(const Args& A, Graph& G) {
  size_t n = (size_t)A.geti("n", 0), d = (size_t)A.geti("d", 1024);
  size_t M = A.geti("M", 16), efc = A.geti("efc", 200);
  Fp16IPSpace space(d);
  hnswlib::HierarchicalNSW<float> idx(&space, n, M, efc, (size_t)A.geti("seed", 100));
  int T = (int)A.geti("threads", 8);
  FILE* f = fopen(A.get("h5").c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open h5\n"); exit(1); }
  _fseeki64(f, A.geti("offset", 0), SEEK_SET);
  const size_t chunk = 100000;
  std::vector<u16> buf;
  double t0 = now();
  for (size_t a = 0; a < n; a += chunk) {
    size_t m = std::min(chunk, n - a);
    buf.resize(m * d);
    if (fread(buf.data(), 2, m * d, f) != m * d) { fprintf(stderr, "short read\n"); exit(1); }
    size_t s0 = 0;
    if (a == 0) { idx.addPoint(buf.data(), 0); s0 = 1; }  // first point alone: it becomes the entry
#pragma omp parallel for schedule(dynamic, 256) num_threads(T)
    for (long long i = (long long)s0; i < (long long)m; ++i)
      idx.addPoint(buf.data() + i * d, (hnswlib::labeltype)(a + i));
  }
  fclose(f);
  std::vector<u16>().swap(buf);
  double tb = now() - t0;
  struct { size_t n, d; } D{n, d};
  fprintf(stderr, "hnsw build %.1f s (M=%zu efc=%zu)\n", tb, M, efc);
  // export; labels == external ids; internal ids differ, so map
  std::vector<u32> int2ext(D.n);
  for (size_t i = 0; i < D.n; ++i) int2ext[i] = (u32)idx.getExternalLabel((hnswlib::tableint)i);
  G.n = (u32)D.n;
  G.R0 = (u32)idx.maxM0_;
  G.maxlevel = (u32)idx.maxlevel_;
  G.entry = int2ext[idx.enterpoint_node_];
  G.deg.assign(G.n, 0);
  G.adj.assign((size_t)G.n * G.R0, 0);
  for (size_t ii = 0; ii < D.n; ++ii) {
    u32 e = int2ext[ii];
    unsigned int* ll = idx.get_linklist0((hnswlib::tableint)ii);
    u32 c = idx.getListCount(ll);
    hnswlib::tableint* ids = (hnswlib::tableint*)(ll + 1);
    G.deg[e] = c;
    for (u32 j = 0; j < c; ++j) G.adj[(size_t)e * G.R0 + j] = int2ext[ids[j]];
  }
  G.up_off.assign(G.maxlevel + 1, {});
  G.up_ids.assign(G.maxlevel + 1, {});
  for (u32 l = 1; l <= G.maxlevel; ++l) {
    std::vector<std::vector<u32>> lists(G.n);
    for (size_t ii = 0; ii < D.n; ++ii) {
      if (idx.element_levels_[ii] < (int)l) continue;
      unsigned int* ll = idx.get_linklist((hnswlib::tableint)ii, (int)l);
      u32 c = idx.getListCount(ll);
      hnswlib::tableint* ids = (hnswlib::tableint*)(ll + 1);
      auto& v = lists[int2ext[ii]];
      for (u32 j = 0; j < c; ++j) v.push_back(int2ext[ids[j]]);
    }
    auto& off = G.up_off[l];
    off.assign(G.n + 1, 0);
    for (u32 i = 0; i < G.n; ++i) off[i + 1] = off[i] + (u32)lists[i].size();
    auto& ids = G.up_ids[l];
    ids.reserve(off[G.n]);
    for (u32 i = 0; i < G.n; ++i) ids.insert(ids.end(), lists[i].begin(), lists[i].end());
  }
  fprintf(stderr, "build_seconds=%.2f peak_gb=%.2f\n", tb, peak_gb());
}

// ------------------------------------------------------------------------------------------------ beam core
struct Visited {
  std::vector<u16> tag;
  u16 cur = 0;
  void init(size_t n) { tag.assign(n, 0); cur = 0; }
  void next() {
    if (++cur == 0) { std::fill(tag.begin(), tag.end(), 0); cur = 1; }
  }
  bool test_set(u32 i) {
    if (tag[i] == cur) return true;
    tag[i] = cur;
    return false;
  }
};

struct Entry {
  float key;  // ordering key: the similarity, or similarity + Gumbel noise (stochastic retention)
  float s;    // similarity in the beam's own units
  u32 id;
  bool done;
};

// Sorted beam of capacity L (descending similarity), DiskANN-style cursor to the best unexpanded entry.
struct Beam {
  std::vector<Entry> e;
  size_t L = 0, sz = 0, cur = 0;
  void reset(size_t L_) { L = L_; sz = 0; cur = 0; if (e.size() < L + 1) e.resize(L + 1); }
  bool full() const { return sz >= L; }
  float worst() const { return sz ? e[sz - 1].key : -1e30f; }
  // returns insert position or SIZE_MAX if rejected
  size_t insert(float s, u32 id) { return insert_key(s, s, id); }
  size_t insert_key(float key, float s, u32 id) {
    if (sz >= L && key <= e[sz - 1].key) return SIZE_MAX;
    size_t p = sz < L ? sz : L - 1;
    while (p > 0 && e[p - 1].key < key) { e[p] = e[p - 1]; --p; }
    // (when full the last element is overwritten: shifting starts from L-1)
    e[p] = {key, s, id, false};
    if (sz < L) ++sz;
    if (p < cur) cur = p;
    return p;
  }
  bool next(size_t& pos) {
    while (cur < sz && e[cur].done) ++cur;
    if (cur >= sz) return false;
    pos = cur;
    e[cur].done = true;
    return true;
  }
  // stochastic selection: among unexpanded entries pick argmax(s + tau * Gumbel) (softmax over s / tau)
  template <class RNG>
  bool next_gumbel(size_t& pos, float tau, RNG& rng) {
    while (cur < sz && e[cur].done) ++cur;
    if (cur >= sz) return false;
    float best = -1e30f;
    size_t bi = cur;
    for (size_t i = cur; i < sz; ++i) {
      if (e[i].done) continue;
      float v = e[i].s + tau * gumbel(rng);
      if (v > best) { best = v; bi = i; }
    }
    pos = bi;
    e[bi].done = true;
    return true;
  }
  template <class RNG>
  static float gumbel(RNG& rng) {
    float u = ((rng() >> 8) + 0.5f) * (1.0f / 16777216.0f);
    return -std::log(-std::log(u));
  }
};

enum Mode { M_EXACT = 0, M_INT8 = 1, M_GATE = 2, M_BIT = 3, M_GATE8 = 4 };
// similarity used inside the beam for each mode (gate modes evaluate the gated candidates with it)
constexpr int beam_sim(int m) { return m == M_GATE ? M_EXACT : m == M_GATE8 ? M_INT8 : m; }
enum EntryMode { HIER = 0, MEDOID = 1, RANDOM = 2, PIVOT = 3 };

struct Strategy {
  std::string name;
  Mode mode = M_EXACT;
  EntryMode entry = HIER;
  int nentry = 1;        // RANDOM: number of random seeds; PIVOT: number of best pivots used as seeds
  int npivots = 1024;    // PIVOT: sample size ranked by Hamming
  int patience = 0;      // 0 = off; else stop after this many expansions with no change in the top-k
  int prefetch = 1;
  float z = 2.0f;        // M_GATE: residual sds of slack
  int rerank = 0;        // M_INT8/M_BIT/M_GATE8: number of beam entries re-ranked exactly (0 = all L)
  std::vector<size_t> Lfix;  // if set (L=a/b/c), run these beam widths instead of the global list
  // stochastic beam search (all in similarity units; 0 = off)
  float keep_tau = 0;    // retention by s + keep_tau * Gumbel (Kool et al. stochastic beam); exact top-L kept apart
  float sel_tau = 0;     // expansion order by argmax s + sel_tau * Gumbel among unexpanded entries
  float drop = 0;        // each out-edge is skipped with this probability at each expansion (edge subsampling)
};

static Strategy parse_strategy(const std::string& s) {
  Strategy S;
  for (auto& tok : split(s, ',')) {
    auto kv = split(tok, '=');
    if (kv.size() != 2) continue;
    const std::string &k = kv[0], &v = kv[1];
    if (k == "name") S.name = v;
    else if (k == "mode") S.mode = v == "exact" ? M_EXACT : v == "int8" ? M_INT8 : v == "gate" ? M_GATE : v == "gate8" ? M_GATE8 : M_BIT;
    else if (k == "entry") S.entry = v == "hier" ? HIER : v == "medoid" ? MEDOID : v == "random" ? RANDOM : PIVOT;
    else if (k == "nentry") S.nentry = atoi(v.c_str());
    else if (k == "npivots") S.npivots = atoi(v.c_str());
    else if (k == "patience") S.patience = atoi(v.c_str());
    else if (k == "prefetch") S.prefetch = atoi(v.c_str());
    else if (k == "z") S.z = (float)atof(v.c_str());
    else if (k == "rerank") S.rerank = atoi(v.c_str());
    else if (k == "keep_tau") S.keep_tau = (float)atof(v.c_str());
    else if (k == "sel_tau") S.sel_tau = (float)atof(v.c_str());
    else if (k == "drop") S.drop = (float)atof(v.c_str());
    else if (k == "L") for (auto& x : split(v, '/')) S.Lfix.push_back((size_t)atoll(x.c_str()));
  }
  if (S.name.empty()) S.name = s;
  return S;
}

struct Codes {
  size_t n = 0, d = 0, words = 0;
  std::vector<int8_t> C;  // n x d int8 (rotated)
  std::vector<u64> B;     // n x words sign bits (rotated)
  std::vector<float> signs;  // Hadamard random signs
  float qscale = 0;       // int = round(x * qscale)
  float inv_qs2 = 0;      // 1 / qscale^2: int8 dot -> similarity
  // gate model: sim ~ a + b * cos(pi h / D), residual sd
  float ga = 0, gb = 1, gsd = 0.05f;
  std::vector<float> lut;  // a + b cos(pi h/D) for h = 0..D
  const int8_t* code(size_t i) const { return C.data() + i * d; }
  const u64* bits(size_t i) const { return B.data() + i * words; }
};

static void fwht(float* x, size_t d) {
  for (size_t h = 1; h < d; h <<= 1)
    for (size_t i = 0; i < d; i += h << 1)
      for (size_t j = i; j < i + h; ++j) {
        float a = x[j], b = x[j + h];
        x[j] = a + b;
        x[j + h] = a - b;
      }
}

// rotate one float vector and produce int8 code and sign bits
static void encode_one(const Codes& K, const float* x, int8_t* code, u64* bits, std::vector<float>& tmp) {
  size_t d = K.d;
  tmp.resize(d);
  float nrm = 1.0f / std::sqrt((float)d);
  for (size_t j = 0; j < d; ++j) tmp[j] = x[j] * K.signs[j];
  fwht(tmp.data(), d);
  for (size_t w = 0; w < K.words; ++w) bits[w] = 0;
  for (size_t j = 0; j < d; ++j) {
    float v = tmp[j] * nrm;
    float q = std::round(v * K.qscale);
    q = std::max(-127.f, std::min(127.f, q));
    code[j] = (int8_t)q;
    if (v > 0) bits[j >> 6] |= (u64)1 << (j & 63);
  }
}

static void build_codes(const Data& D, Codes& K, int T) {
  K.n = D.n;
  K.d = D.d;
  K.words = D.d / 64;
  std::mt19937 rng(2026);
  K.signs.resize(D.d);
  for (auto& s : K.signs) s = (rng() & 1) ? 1.f : -1.f;
  K.qscale = 127.f / (4.f / std::sqrt((float)D.d));  // clip at +-4 sd of a unit vector's coordinate
  K.inv_qs2 = 1.f / (K.qscale * K.qscale);
  K.C.resize(D.n * D.d);
  K.B.resize(D.n * K.words);
#pragma omp parallel num_threads(T)
  {
    std::vector<float> x(D.d), tmp;
#pragma omp for schedule(static)
    for (long long i = 0; i < (long long)D.n; ++i) {
      const u16* r = D.row(i);
      for (size_t j = 0; j < D.d; j += 8)
        _mm256_storeu_ps(x.data() + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(r + j))));
      encode_one(K, x.data(), K.C.data() + i * D.d, K.B.data() + i * K.words, tmp);
    }
  }
}

// Fit sim ~ a + b cos(pi h / D) on pairs (i, graph neighbour of i) plus random pairs.
static void fit_gate(const Data& D, const Graph& G, Codes& K) {
  std::mt19937 rng(7);
  std::vector<double> xs, ys;
  size_t Dbits = K.d;
  for (int t = 0; t < 4000; ++t) {
    u32 i = rng() % D.n;
    u32 j = (t & 1) && G.deg[i] ? G.nb(i)[rng() % G.deg[i]] : rng() % D.n;
    int h = hamming(K.bits(i), K.bits(j), K.words);
    xs.push_back(std::cos(M_PI * h / Dbits));
    ys.push_back(dot_hh(D.row(i), D.row(j), D.d));
  }
  double mx = 0, my = 0;
  for (size_t t = 0; t < xs.size(); ++t) { mx += xs[t]; my += ys[t]; }
  mx /= xs.size();
  my /= ys.size();
  double sxy = 0, sxx = 0;
  for (size_t t = 0; t < xs.size(); ++t) { sxy += (xs[t] - mx) * (ys[t] - my); sxx += (xs[t] - mx) * (xs[t] - mx); }
  double b = sxy / sxx, a = my - b * mx, ss = 0;
  for (size_t t = 0; t < xs.size(); ++t) { double r = ys[t] - a - b * xs[t]; ss += r * r; }
  K.ga = (float)a;
  K.gb = (float)b;
  K.gsd = (float)std::sqrt(ss / (xs.size() - 2));
  K.lut.resize(Dbits + 1);
  for (size_t h = 0; h <= Dbits; ++h) K.lut[h] = (float)(a + b * std::cos(M_PI * h / Dbits));
  fprintf(stderr, "gate model: sim = %.4f + %.4f cos(pi h/D), sd %.4f\n", a, b, K.gsd);
}

struct Counters {
  u64 exact = 0, int8 = 0, ham = 0, hops = 0, skipped = 0;
};

struct Query {
  std::vector<float> qf;   // float32 query
  std::vector<int8_t> qc;  // int8 code
  std::vector<u64> qb;     // bits
  long long self = -1;
};

struct Searcher {
  const Data& D;
  const Graph& G;
  const Codes& K;
  u32 medoid;
  std::vector<u32> pivots;
  Searcher(const Data& D_, const Graph& G_, const Codes& K_) : D(D_), G(G_), K(K_), medoid(0) {}

  template <int MODE>
  inline float sim(const Query& q, u32 id, Counters& c) const {
    if (MODE == M_INT8) { ++c.int8; return (float)dot_i8(q.qc.data(), K.code(id), D.d); }
    if (MODE == M_BIT) { ++c.ham; return K.lut[hamming(q.qb.data(), K.bits(id), K.words)]; }
    ++c.exact;
    return dot_fh(q.qf.data(), D.row(id), D.d);
  }

  template <int MODE>
  inline void prefetch(u32 id) const {
    if (MODE == M_INT8) prefetch_lines(K.code(id), 2);
    else if (MODE == M_BIT) prefetch_lines(K.bits(id), 2);
    else if (MODE == M_GATE || MODE == M_GATE8) prefetch_lines(K.bits(id), 2);
    else prefetch_lines(D.row(id), 4);
  }

  // greedy descent through upper layers (HNSW), ef = 1 per layer
  template <int MODE>
  u32 descend(const Query& q, Counters& c) const {
    constexpr int M2 = beam_sim(MODE);
    u32 cur = G.entry;
    float cs = sim<M2>(q, cur, c);
    for (int l = (int)G.maxlevel; l >= 1; --l) {
      const auto& off = G.up_off[l];
      const auto& ids = G.up_ids[l];
      bool changed = true;
      while (changed) {
        changed = false;
        const u32 b = off[cur], e = off[cur + 1];  // neighbours of the node being expanded (fixed range)
        u32 nxt = cur;
        for (u32 t = b; t < e; ++t) {
          u32 j = ids[t];
          float s = sim<M2>(q, j, c);
          if (s > cs) { cs = s; nxt = j; changed = true; }
        }
        cur = nxt;
        ++c.hops;
      }
    }
    return cur;
  }

  void dispatch(Mode m, const Query& q, const Strategy& S, size_t L, size_t k, std::mt19937& rng, Visited& vis,
                Beam& beam, Beam& best, Counters& c, std::vector<u32>& out, const u32* seeds = nullptr,
                size_t nseeds = 0) const {
    switch (m) {
      case M_EXACT: search<M_EXACT>(q, S, L, k, rng, vis, beam, best, c, out, seeds, nseeds); break;
      case M_INT8: search<M_INT8>(q, S, L, k, rng, vis, beam, best, c, out, seeds, nseeds); break;
      case M_GATE: search<M_GATE>(q, S, L, k, rng, vis, beam, best, c, out, seeds, nseeds); break;
      case M_BIT: search<M_BIT>(q, S, L, k, rng, vis, beam, best, c, out, seeds, nseeds); break;
      case M_GATE8: search<M_GATE8>(q, S, L, k, rng, vis, beam, best, c, out, seeds, nseeds); break;
    }
  }

  template <int MODE>
  void search(const Query& q, const Strategy& S, size_t L, size_t k, std::mt19937& rng, Visited& vis, Beam& beam,
              Beam& best, Counters& c, std::vector<u32>& out, const u32* seeds = nullptr, size_t nseeds = 0) const {
    constexpr int SM = beam_sim(MODE);  // similarity used for the beam itself
    const float unit = SM == M_INT8 ? 1.0f / K.inv_qs2 : 1.0f;  // similarity -> beam units
    const bool keep = S.keep_tau > 0;
    const float ktau = S.keep_tau * unit, stau = S.sel_tau * unit;
    const u32 drop_thr = (u32)(S.drop * 4294967295.0);
    vis.next();
    beam.reset(L);
    if (keep) best.reset(L);
    size_t kk = std::min(k + (q.self >= 0 ? 1 : 0), L);
    // insert with deterministic or Gumbel-perturbed retention; returns true if the exact top-kk changed
    auto ins = [&](float s, u32 id) -> bool {
      if (!keep) return beam.insert(s, id) < kk;
      beam.insert_key(s + ktau * Beam::gumbel(rng), s, id);
      return best.insert(s, id) < kk;
    };
    // ---- entry points
    auto seed = [&](u32 id) {
      if (vis.test_set(id)) return;
      ins(sim<beam_sim(MODE)>(q, id, c), id);
    };
    if (q.self >= 0 && nseeds) vis.test_set((u32)q.self);  // construction: never return the point itself
    if (nseeds) for (size_t t = 0; t < nseeds; ++t) seed(seeds[t]);
    else if (S.entry == HIER) seed(G.maxlevel > 0 ? descend<MODE>(q, c) : G.entry);
    else if (S.entry == MEDOID) seed(medoid);
    else if (S.entry == RANDOM) for (int t = 0; t < S.nentry; ++t) seed(rng() % G.n);
    else {
      // rank the pivot sample by Hamming distance, seed with the best nentry
      std::vector<std::pair<int, u32>> hs(pivots.size());
      for (size_t t = 0; t < pivots.size(); ++t) hs[t] = {hamming(q.qb.data(), K.bits(pivots[t]), K.words), pivots[t]};
      c.ham += pivots.size();
      size_t b = std::min<size_t>(S.nentry, hs.size());
      std::partial_sort(hs.begin(), hs.begin() + b, hs.end());
      for (size_t t = 0; t < b; ++t) seed(hs[t].second);
    }
    // ---- best-first expansion (or Gumbel-softmax expansion order)
    int stale = 0;
    size_t pos;
    while (stau > 0 ? beam.next_gumbel(pos, stau, rng) : beam.next(pos)) {
      u32 u = beam.e[pos].id;
      ++c.hops;
      const u32* nb = G.nb(u);
      u32 dg = G.deg[u];
      if (S.prefetch) for (u32 t = 0; t < std::min<u32>(dg, 2); ++t) prefetch<MODE>(nb[t]);
      bool improved = false;
      for (u32 t = 0; t < dg; ++t) {
        u32 j = nb[t];
        if (S.prefetch && t + 2 < dg) prefetch<MODE>(nb[t + 2]);
        if (drop_thr && (u32)rng() < drop_thr) continue;  // edge subsampling: not marked visited
        if (vis.test_set(j)) continue;
        float s;
        if ((MODE == M_GATE || MODE == M_GATE8) && beam.full()) {
          ++c.ham;
          float est = K.lut[hamming(q.qb.data(), K.bits(j), K.words)];
          float w = MODE == M_GATE8 ? beam.worst() * K.inv_qs2 : beam.worst();  // int8 dot -> similarity
          if (est + S.z * K.gsd < w) { ++c.skipped; continue; }
          if (S.prefetch) {
            if (MODE == M_GATE8) prefetch_lines(K.code(j), 2);
            else prefetch_lines(D.row(j), 4);
          }
        }
        s = sim<SM>(q, j, c);
        if (ins(s, j)) improved = true;
      }
      if (S.patience) {
        stale = improved ? 0 : stale + 1;
        if (stale >= S.patience) break;
      }
    }
    // ---- re-rank (two-stage modes) and output
    const Beam& src = keep ? best : beam;
    std::vector<std::pair<float, u32>> res;
    res.reserve(src.sz);
    if (MODE == M_INT8 || MODE == M_BIT || MODE == M_GATE8) {
      size_t r = S.rerank ? std::min<size_t>(S.rerank, src.sz) : src.sz;
      for (size_t t = 0; t < r; ++t) {
        ++c.exact;
        res.push_back({dot_fh(q.qf.data(), D.row(src.e[t].id), D.d), src.e[t].id});
      }
      std::sort(res.begin(), res.end(), [](auto& a, auto& b) { return a.first > b.first; });
    } else {
      for (size_t t = 0; t < src.sz; ++t) res.push_back({src.e[t].s, src.e[t].id});
    }
    out.clear();
    for (auto& r : res) {
      if ((long long)r.second == q.self) continue;
      out.push_back(r.second);
      if (out.size() == k) break;
    }
  }
};

// ------------------------------------------------------------------------------------------------ Vamana
struct Stripes {
  std::vector<std::mutex> m;
  explicit Stripes(size_t s) : m(s) {}
  std::mutex& at(u32 i) { return m[i & (m.size() - 1)]; }
};

static void robust_prune(const Data& D, u32 p, std::vector<std::pair<float, u32>>& cand, float alpha, u32 R,
                         std::vector<u32>& outv) {
  // cand: (similarity to p, id); convert to squared L2 on unit vectors: 2 - 2 s
  std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.second < b.second; });
  cand.erase(std::unique(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.second == b.second; }), cand.end());
  std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
  outv.clear();
  std::vector<char> alive(cand.size(), 1);
  for (size_t i = 0; i < cand.size() && outv.size() < R; ++i) {
    if (!alive[i] || cand[i].second == p) continue;
    u32 ps = cand[i].second;
    outv.push_back(ps);
    for (size_t j = i + 1; j < cand.size(); ++j) {
      if (!alive[j]) continue;
      float dpp = 2.f - 2.f * cand[j].first;                                    // d(p, p')
      float dsp = 2.f - 2.f * dot_hh(D.row(ps), D.row(cand[j].second), D.d);     // d(p*, p')
      if (alpha * dsp <= dpp) alive[j] = 0;
    }
  }
}

static void build_vamana(const Data& D, const Args& A, Graph& G) {
  u32 R = (u32)A.geti("R", 32), Lb = (u32)A.geti("L", 64);
  float alpha = (float)A.getf("alpha", 1.2);
  int T = (int)A.geti("threads", 8);
  u32 n = (u32)D.n;
  G.n = n;
  G.R0 = R;
  G.maxlevel = 0;
  G.deg.assign(n, 0);
  G.adj.assign((size_t)n * R, 0);
  std::mt19937 rng((u32)A.geti("seed", 1));
  for (u32 i = 0; i < n; ++i) {
    for (u32 t = 0; t < R; ++t) {
      u32 j = rng() % n;
      if (j != i) G.adj[(size_t)i * R + G.deg[i]++] = j;
    }
  }
  // medoid: row with the largest dot to the mean
  std::vector<float> mean(D.d, 0.f);
  for (u32 i = 0; i < n; ++i)
    for (size_t j = 0; j < D.d; ++j) mean[j] += h2f(D.row(i)[j]);
  u32 med = 0;
  float best = -1e30f;
  for (u32 i = 0; i < n; ++i) {
    float s = dot_fh(mean.data(), D.row(i), D.d);
    if (s > best) { best = s; med = i; }
  }
  G.entry = med;
  Stripes locks(1 << 16);
  std::vector<u32> order(n);
  std::iota(order.begin(), order.end(), 0);
  double t0 = now();
  for (int pass = 0; pass < 2; ++pass) {
    float a = pass == 0 ? 1.0f : alpha;
    std::shuffle(order.begin(), order.end(), rng);
#pragma omp parallel num_threads(T)
    {
      Visited vis;
      vis.init(n);
      Beam beam;
      std::vector<std::pair<float, u32>> cand;
      std::vector<u32> nbrs, pruned, copy;
      std::vector<float> q(D.d);
#pragma omp for schedule(dynamic, 64)
      for (long long oi = 0; oi < (long long)n; ++oi) {
        u32 p = order[oi];
        const u16* pr = D.row(p);
        for (size_t j = 0; j < D.d; j += 8)
          _mm256_storeu_ps(q.data() + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(pr + j))));
        // greedy search from the medoid; collect expanded nodes
        vis.next();
        beam.reset(Lb);
        cand.clear();
        vis.test_set(med);
        beam.insert(dot_fh(q.data(), D.row(med), D.d), med);
        size_t pos;
        while (beam.next(pos)) {
          u32 u = beam.e[pos].id;
          cand.push_back({beam.e[pos].s, u});
          {
            std::lock_guard<std::mutex> lk(locks.at(u));
            copy.assign(G.adj.begin() + (size_t)u * R, G.adj.begin() + (size_t)u * R + G.deg[u]);
          }
          for (u32 j : copy) {
            if (vis.test_set(j)) continue;
            beam.insert(dot_fh(q.data(), D.row(j), D.d), j);
          }
        }
        {
          std::lock_guard<std::mutex> lk(locks.at(p));
          for (u32 t = 0; t < G.deg[p]; ++t) {
            u32 j = G.adj[(size_t)p * R + t];
            cand.push_back({dot_hh(pr, D.row(j), D.d), j});
          }
        }
        robust_prune(D, p, cand, a, R, pruned);
        {
          std::lock_guard<std::mutex> lk(locks.at(p));
          G.deg[p] = (u32)pruned.size();
          std::copy(pruned.begin(), pruned.end(), G.adj.begin() + (size_t)p * R);
        }
        // back edges
        for (u32 j : pruned) {
          std::lock_guard<std::mutex> lk(locks.at(j));
          u32* lj = G.adj.data() + (size_t)j * R;
          bool have = false;
          for (u32 t = 0; t < G.deg[j]; ++t) if (lj[t] == p) { have = true; break; }
          if (have) continue;
          if (G.deg[j] < R) { lj[G.deg[j]++] = p; continue; }
          cand.clear();
          const u16* jr = D.row(j);
          for (u32 t = 0; t < G.deg[j]; ++t) cand.push_back({dot_hh(jr, D.row(lj[t]), D.d), lj[t]});
          cand.push_back({dot_hh(jr, pr, D.d), p});
          robust_prune(D, j, cand, a, R, nbrs);
          G.deg[j] = (u32)nbrs.size();
          std::copy(nbrs.begin(), nbrs.end(), lj);
        }
      }
    }
    fprintf(stderr, "vamana pass %d done at %.1f s\n", pass, now() - t0);
  }
  double avg = 0;
  for (u32 i = 0; i < n; ++i) avg += G.deg[i];
  fprintf(stderr, "build_seconds=%.2f avg_degree=%.2f peak_gb=%.2f\n", now() - t0, avg / n, peak_gb());
}

// ------------------------------------------------------------------------------------------------ queries file
// raw file: u32 nq, u32 d, u32 k, then nq x d float16 queries, nq x i64 self ids (-1 = none), nq x k i32 gold
struct QuerySet {
  u32 nq = 0, d = 0, k = 0;
  std::vector<u16> Q;
  std::vector<long long> self;
  std::vector<int32_t> gold;
};

static void load_queries(const std::string& path, QuerySet& S) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  fread(&S.nq, 4, 1, f);
  fread(&S.d, 4, 1, f);
  fread(&S.k, 4, 1, f);
  S.Q.resize((size_t)S.nq * S.d);
  S.self.resize(S.nq);
  S.gold.resize((size_t)S.nq * S.k);
  fread(S.Q.data(), 2, S.Q.size(), f);
  fread(S.self.data(), 8, S.nq, f);
  fread(S.gold.data(), 4, S.gold.size(), f);
  fclose(f);
}

// in-place permutation of rows: new position of old row i is inv[i]
static void permute_rows(std::vector<u16>& X, size_t d, const std::vector<u32>& perm /* new -> old */) {
  size_t n = perm.size();
  std::vector<char> done(n, 0);
  std::vector<u16> tmp(d);
  for (size_t s = 0; s < n; ++s) {
    if (done[s]) continue;
    // cycle: position s takes old row perm[s], position perm[s] takes perm[perm[s]], ...
    memcpy(tmp.data(), X.data() + s * d, d * 2);
    size_t cur = s;
    while (true) {
      done[cur] = 1;
      size_t src = perm[cur];
      if (src == s) { memcpy(X.data() + cur * d, tmp.data(), d * 2); break; }
      memcpy(X.data() + cur * d, X.data() + src * d, d * 2);
      cur = src;
    }
  }
}

static void reorder_bfs(Data& D, Graph& G, std::vector<u32>& perm) {
  u32 n = G.n;
  perm.clear();
  perm.reserve(n);
  std::vector<char> seen(n, 0);
  std::vector<u32> inv(n);
  // BFS on layer 0 from the entry; then any unreached nodes in id order
  auto bfs = [&](u32 s) {
    size_t head = perm.size();
    perm.push_back(s);
    seen[s] = 1;
    while (head < perm.size()) {
      u32 u = perm[head++];
      for (u32 t = 0; t < G.deg[u]; ++t) {
        u32 j = G.nb(u)[t];
        if (!seen[j]) { seen[j] = 1; perm.push_back(j); }
      }
    }
  };
  bfs(G.entry);
  for (u32 i = 0; i < n; ++i) if (!seen[i]) bfs(i);
  for (u32 i = 0; i < n; ++i) inv[perm[i]] = i;
  permute_rows(D.X, D.d, perm);
  Graph H;
  H.n = n; H.R0 = G.R0; H.maxlevel = G.maxlevel; H.entry = inv[G.entry];
  H.deg.resize(n);
  H.adj.assign((size_t)n * G.R0, 0);
  for (u32 i = 0; i < n; ++i) {
    u32 o = perm[i];
    H.deg[i] = G.deg[o];
    for (u32 t = 0; t < G.deg[o]; ++t) H.adj[(size_t)i * G.R0 + t] = inv[G.nb(o)[t]];
  }
  H.up_off.assign(G.maxlevel + 1, {});
  H.up_ids.assign(G.maxlevel + 1, {});
  for (u32 l = 1; l <= G.maxlevel; ++l) {
    auto& off = H.up_off[l];
    off.assign(n + 1, 0);
    for (u32 i = 0; i < n; ++i) off[i + 1] = off[i] + (G.up_off[l][perm[i] + 1] - G.up_off[l][perm[i]]);
    H.up_ids[l].resize(off[n]);
    for (u32 i = 0; i < n; ++i) {
      u32 o = perm[i];
      for (u32 t = G.up_off[l][o], u = off[i]; t < G.up_off[l][o + 1]; ++t, ++u) H.up_ids[l][u] = inv[G.up_ids[l][t]];
    }
  }
  G = std::move(H);
}

// ------------------------------------------------------------------------------------------------ search driver
static int cmd_search(const Args& A) {
  Data D;
  double t0 = now();
  load_rows(A.get("h5"), A.geti("offset", 0), (size_t)A.geti("n", 0), (size_t)A.geti("d", 1024), D);
  Graph G;
  load_graph(A.get("graph"), G);
  if (G.n != D.n) { fprintf(stderr, "graph n %u != data n %zu\n", G.n, D.n); return 1; }
  QuerySet QS;
  load_queries(A.get("queries"), QS);
  int T = (int)A.geti("threads", 8);
  bool reorder = A.geti("reorder", 0) != 0;
  std::vector<u32> perm;  // new -> old
  if (reorder) {
    double tr = now();
    reorder_bfs(D, G, perm);
    fprintf(stderr, "reorder (BFS) %.1f s\n", now() - tr);
  }
  std::vector<u32> inv;
  if (reorder) { inv.resize(G.n); for (u32 i = 0; i < G.n; ++i) inv[perm[i]] = i; }
  Codes K;
  build_codes(D, K, T);
  fit_gate(D, G, K);
  Searcher S(D, G, K);
  {
    std::vector<float> mean(D.d, 0.f);
    for (size_t i = 0; i < D.n; ++i)
      for (size_t j = 0; j < D.d; ++j) mean[j] += h2f(D.row(i)[j]);
    float best = -1e30f;
    for (size_t i = 0; i < D.n; ++i) {
      float s = dot_fh(mean.data(), D.row(i), D.d);
      if (s > best) { best = s; S.medoid = (u32)i; }
    }
    std::mt19937 rng(11);
    S.pivots.resize((size_t)A.geti("npivots", 1024));
    for (auto& p : S.pivots) p = rng() % D.n;
  }
  // prepare queries
  std::vector<Query> Qs(QS.nq);
  {
    std::vector<float> tmp;
    for (u32 i = 0; i < QS.nq; ++i) {
      auto& q = Qs[i];
      q.qf.resize(QS.d);
      for (u32 j = 0; j < QS.d; ++j) q.qf[j] = h2f(QS.Q[(size_t)i * QS.d + j]);
      q.qc.resize(QS.d);
      q.qb.resize(K.words);
      encode_one(K, q.qf.data(), q.qc.data(), q.qb.data(), tmp);
      q.self = QS.self[i] >= 0 && reorder ? (long long)inv[QS.self[i]] : QS.self[i];
    }
  }
  double setup = now() - t0;
  fprintf(stderr, "setup %.1f s, peak %.2f GB, entry=%u maxlevel=%u R0=%u\n", setup, peak_gb(), G.entry, G.maxlevel, G.R0);

  std::vector<size_t> Ls;
  for (auto& s : split(A.get("L", "16,32,64,128"), ',')) Ls.push_back((size_t)atoll(s.c_str()));
  size_t k = 15;
  int reps = (int)A.geti("reps", 3);
  long long nq1 = std::min<long long>(A.geti("nq1", 2000), QS.nq);  // single-thread latency subset
  std::string outp = A.get("out");
  FILE* fo = fopen(outp.c_str(), "ab");
  if (!fo) { fprintf(stderr, "cannot open %s\n", outp.c_str()); return 1; }
  _fseeki64(fo, 0, SEEK_END);
  if (_ftelli64(fo) == 0)
    fprintf(fo, "dataset,graph,qset,strategy,mode,entry,nentry,patience,prefetch,z,rerank,reorder,L,threads,"
                "recall10,recall15,qps,qps_1t,lat_ms_1t,exact_per_q,int8_per_q,ham_per_q,skipped_per_q,hops_per_q,"
                "peak_gb,keep_tau,sel_tau,drop\n");
  std::string dataset = A.get("dataset"), gname = A.get("gname"), qset = A.get("qset");

  int maxT = std::max(T, 1);
  std::vector<Visited> vis(maxT);
  for (auto& v : vis) v.init(D.n);
  std::vector<Beam> beams(maxT), bests(maxT);

  for (auto& ss : A.strats) {
    Strategy st = parse_strategy(ss);
    if (st.entry == HIER && G.maxlevel == 0) {
      // flat graphs: the stored entry (medoid for Vamana) is the only fixed entry
    }
    std::vector<size_t> Lrun = st.Lfix.empty() ? Ls : st.Lfix;
    for (size_t L : Lrun) {
      std::vector<std::vector<u32>> res(QS.nq);
      auto run = [&](int threads, long long nq, std::vector<Counters>& cs) {
        cs.assign(threads, Counters());
        double ts = now();
#pragma omp parallel num_threads(threads)
        {
          int tid = omp_get_thread_num();
          std::mt19937 rng(1234 + tid);
#pragma omp for schedule(dynamic, 16)
          for (long long i = 0; i < nq; ++i) {
            S.dispatch(st.mode, Qs[i], st, L, k, rng, vis[tid], beams[tid], bests[tid], cs[tid], res[i]);
          }
        }
        return now() - ts;
      };
      std::vector<Counters> cs;
      std::vector<double> times;
      for (int r = 0; r < reps; ++r) times.push_back(run(T, QS.nq, cs));
      std::sort(times.begin(), times.end());
      double tmed = times[times.size() / 2];
      Counters tot;
      for (auto& c : cs) { tot.exact += c.exact; tot.int8 += c.int8; tot.ham += c.ham; tot.hops += c.hops; tot.skipped += c.skipped; }
      // recall
      double r10 = 0, r15 = 0;
      for (u32 i = 0; i < QS.nq; ++i) {
        std::vector<int32_t> got;
        for (u32 id : res[i]) got.push_back(reorder ? (int32_t)perm[id] : (int32_t)id);
        const int32_t* g = QS.gold.data() + (size_t)i * QS.k;
        int h10 = 0, h15 = 0;
        for (size_t a = 0; a < std::min<size_t>(15, QS.k); ++a)
          for (size_t b = 0; b < got.size() && b < 15; ++b)
            if (got[b] == g[a]) {
              ++h15;
              if (a < 10 && b < 10) ++h10;
              break;
            }
        r10 += h10 / 10.0;
        r15 += h15 / 15.0;
      }
      r10 /= QS.nq;
      r15 /= QS.nq;
      // single thread latency on a subset
      std::vector<Counters> c1;
      double t1 = 1e30;
      for (int r = 0; r < 2; ++r) t1 = std::min(t1, run(1, nq1, c1));
      double qps = QS.nq / tmed, qps1 = nq1 / t1;
      fprintf(fo, "%s,%s,%s,%s,%d,%d,%d,%d,%d,%.2f,%d,%d,%zu,%d,%.4f,%.4f,%.1f,%.1f,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f,%.3f,%.3f,%.2f\n",
              dataset.c_str(), gname.c_str(), qset.c_str(), st.name.c_str(), (int)st.mode, (int)st.entry, st.nentry,
              st.patience, st.prefetch, st.z, st.rerank, (int)reorder, L, T, r10, r15, qps, qps1, 1000.0 / qps1,
              (double)tot.exact / QS.nq, (double)tot.int8 / QS.nq, (double)tot.ham / QS.nq,
              (double)tot.skipped / QS.nq, (double)tot.hops / QS.nq, peak_gb(), st.keep_tau, st.sel_tau, st.drop);
      fflush(fo);
      fprintf(stderr, "%-22s L=%4zu r10=%.4f r15=%.4f qps=%8.0f qps1=%7.0f exact/q=%7.1f int8/q=%7.1f ham/q=%7.1f hops=%6.1f\n",
              st.name.c_str(), L, r10, r15, qps, qps1, (double)tot.exact / QS.nq, (double)tot.int8 / QS.nq,
              (double)tot.ham / QS.nq, (double)tot.hops / QS.nq);
    }
  }
  fclose(fo);
  return 0;
}

// ------------------------------------------------------------------------------------------------ construction
// kNN graph from a pool file (u32 n, u32 P, n*P int32 ids, -1 = empty): forward neighbours first, then reverse
// edges until R.
static void load_pool(const std::string& path, u32& n, u32& P, std::vector<int32_t>& ids) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open pool %s\n", path.c_str()); exit(1); }
  fread(&n, 4, 1, f);
  fread(&P, 4, 1, f);
  ids.resize((size_t)n * P);
  fread(ids.data(), 4, ids.size(), f);
  fclose(f);
}

static void knn_graph(u32 n, u32 P, const std::vector<int32_t>& ids, u32 R, Graph& G) {
  G.n = n; G.R0 = R; G.maxlevel = 0; G.entry = 0;
  G.deg.assign(n, 0);
  G.adj.assign((size_t)n * R, 0);
  G.up_off.assign(1, {}); G.up_ids.assign(1, {});
  for (u32 i = 0; i < n; ++i)
    for (u32 t = 0; t < P && G.deg[i] < R; ++t) {
      int32_t j = ids[(size_t)i * P + t];
      if (j >= 0 && (u32)j != i) G.adj[(size_t)i * R + G.deg[i]++] = (u32)j;
    }
  // reverse edges (in rank order, so a point's closest reverse neighbours go first)
  for (u32 t = 0; t < P; ++t)
    for (u32 i = 0; i < n; ++i) {
      int32_t j = ids[(size_t)i * P + t];
      if (j < 0 || (u32)j == i || G.deg[j] >= R) continue;
      u32* lj = G.adj.data() + (size_t)j * R;
      bool have = false;
      for (u32 u = 0; u < G.deg[j]; ++u) if (lj[u] == i) { have = true; break; }
      if (!have) lj[G.deg[j]++] = i;
    }
}

static int cmd_construct(const Args& A) {
  Data D;
  load_rows(A.get("h5"), A.geti("offset", 0), (size_t)A.geti("n", 0), (size_t)A.geti("d", 1024), D);
  QuerySet QS;
  load_queries(A.get("queries"), QS);
  int T = (int)A.geti("threads", 8);
  u32 R = (u32)A.geti("R", 40), kout = (u32)A.geti("kout", 20);
  int rounds = (int)A.geti("rounds", 1);
  bool self_seed = A.get("seed", "self") == "self";
  Graph G0;
  u32 P0 = 0;
  std::vector<int32_t> pool0;
  if (A.get("init_kind", "pool") == "pool") {
    u32 pn;
    load_pool(A.get("init"), pn, P0, pool0);
    if (pn != D.n) { fprintf(stderr, "pool n mismatch\n"); return 1; }
    knn_graph(pn, P0, pool0, R, G0);
  } else {
    load_graph(A.get("init"), G0);
  }
  Codes K;
  build_codes(D, K, T);
  fit_gate(D, G0, K);
  // recall of the initial pool (if any) on the query set
  auto recall_of = [&](const std::vector<int32_t>& ids, u32 P, double& r10, double& r15) {
    r10 = r15 = 0;
    for (u32 i = 0; i < QS.nq; ++i) {
      long long p = QS.self[i];
      const int32_t* g = QS.gold.data() + (size_t)i * QS.k;
      int h10 = 0, h15 = 0;
      for (u32 a = 0; a < 15; ++a)
        for (u32 b = 0; b < std::min<u32>(P, 15); ++b)
          if (ids[(size_t)p * P + b] == g[a]) { ++h15; if (a < 10 && b < 10) ++h10; break; }
      r10 += h10 / 10.0; r15 += h15 / 15.0;
    }
    r10 /= QS.nq; r15 /= QS.nq;
  };
  std::string outp = A.get("out");
  FILE* fo = fopen(outp.c_str(), "ab");
  _fseeki64(fo, 0, SEEK_END);
  if (_ftelli64(fo) == 0)
    fprintf(fo, "dataset,init,qset,strategy,mode,seed,keep_tau,sel_tau,drop,z,L,R,round,threads,round_s,cum_s,"
                "recall10,recall15,exact_per_pt,int8_per_pt,ham_per_pt,hops_per_pt,peak_gb\n");
  std::string ds = A.get("dataset"), gname = A.get("gname"), qset = A.get("qset");
  if (!pool0.empty()) {
    double r10, r15;
    recall_of(pool0, P0, r10, r15);
    fprintf(fo, "%s,%s,%s,init,,,,,,,0,%u,0,%d,0,0,%.4f,%.4f,0,0,0,0,%.2f\n", ds.c_str(), gname.c_str(), qset.c_str(), R, T,
            r10, r15, peak_gb());
    fprintf(stderr, "init pool: r10=%.4f r15=%.4f\n", r10, r15);
  }
  std::vector<size_t> Ls;
  for (auto& x : split(A.get("L", "16,32"), ',')) Ls.push_back((size_t)atoll(x.c_str()));
  std::vector<Visited> vis(T);
  for (auto& v : vis) v.init(D.n);
  std::vector<Beam> beams(T), bests(T);
  for (auto& ss : A.strats) {
    Strategy st = parse_strategy(ss);
    std::vector<size_t> Lrun = st.Lfix.empty() ? Ls : st.Lfix;
    for (size_t L : Lrun) {
      Graph G = G0;
      std::vector<int32_t> out((size_t)D.n * kout, -1);
      double cum = 0;
      for (int r = 1; r <= rounds; ++r) {
        double t0 = now();
        if (r > 1) knn_graph(G.n, kout, out, R, G);
        Searcher S(D, G, K);
        S.medoid = G.entry;
        std::vector<Counters> cs(T);
        std::vector<int32_t> nxt((size_t)D.n * kout, -1);
#pragma omp parallel num_threads(T)
        {
          int tid = omp_get_thread_num();
          std::mt19937 rng(977 + 31 * tid + 1000 * r);
          Query q;
          q.qf.resize(D.d); q.qc.resize(D.d); q.qb.resize(K.words);
          std::vector<u32> res;
#pragma omp for schedule(dynamic, 256)
          for (long long p = 0; p < (long long)D.n; ++p) {
            const u16* row = D.row(p);
            for (size_t j = 0; j < D.d; j += 8)
              _mm256_storeu_ps(q.qf.data() + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(row + j))));
            memcpy(q.qc.data(), K.code(p), D.d);
            memcpy(q.qb.data(), K.bits(p), K.words * 8);
            q.self = p;
            if (self_seed)
              S.dispatch(st.mode, q, st, L, kout, rng, vis[tid], beams[tid], bests[tid], cs[tid], res, G.nb((u32)p), G.deg[p]);
            else
              S.dispatch(st.mode, q, st, L, kout, rng, vis[tid], beams[tid], bests[tid], cs[tid], res);
            int32_t* o = nxt.data() + (size_t)p * kout;
            for (size_t t = 0; t < res.size() && t < kout; ++t) o[t] = (int32_t)res[t];
          }
        }
        out.swap(nxt);
        double dt = now() - t0;
        cum += dt;
        Counters tot;
        for (auto& c : cs) { tot.exact += c.exact; tot.int8 += c.int8; tot.ham += c.ham; tot.hops += c.hops; }
        double r10, r15;
        recall_of(out, kout, r10, r15);
        fprintf(fo, "%s,%s,%s,%s,%d,%s,%.3f,%.3f,%.2f,%.2f,%zu,%u,%d,%d,%.3f,%.3f,%.4f,%.4f,%.1f,%.1f,%.1f,%.1f,%.2f\n",
                ds.c_str(), gname.c_str(), qset.c_str(), st.name.c_str(), (int)st.mode, self_seed ? "self" : "entry",
                st.keep_tau, st.sel_tau, st.drop, st.z, L, R, r, T, dt, cum, r10, r15, (double)tot.exact / D.n,
                (double)tot.int8 / D.n, (double)tot.ham / D.n, (double)tot.hops / D.n, peak_gb());
        fflush(fo);
        fprintf(stderr, "%-20s L=%3zu round %d: %.2f s (cum %.2f) r10=%.4f r15=%.4f exact/pt=%.1f int8/pt=%.1f ham/pt=%.1f\n",
                st.name.c_str(), L, r, dt, cum, r10, r15, (double)tot.exact / D.n, (double)tot.int8 / D.n,
                (double)tot.ham / D.n);
      }
    }
  }
  fclose(fo);
  return 0;
}

static int cmd_build(const Args& A) {
  Graph G;
  std::string g = A.get("graph", "hnsw");
  if (g == "hnsw") build_hnsw(A, G);
  else {
    Data D;
    load_rows(A.get("h5"), A.geti("offset", 0), (size_t)A.geti("n", 0), (size_t)A.geti("d", 1024), D);
    build_vamana(D, A, G);
  }
  save_graph(A.get("out"), G);
  double avg = 0;
  for (u32 i = 0; i < G.n; ++i) avg += G.deg[i];
  printf("graph=%s n=%u R0=%u maxlevel=%u avg_deg0=%.2f peak_gb=%.2f\n", g.c_str(), G.n, G.R0, G.maxlevel, avg / G.n,
         peak_gb());
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: beam build|search --key value ... [--strat k=v,...]\n");
    return 1;
  }
  Args A;
  for (int i = 2; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0) k = k.substr(2);
    if (k == "strat") A.strats.push_back(argv[i + 1]);
    else A.kv[k] = argv[i + 1];
  }
  std::string cmd = argv[1];
  if (cmd == "build") return cmd_build(A);
  if (cmd == "search") return cmd_search(A);
  if (cmd == "construct") return cmd_construct(A);
  fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 1;
}
