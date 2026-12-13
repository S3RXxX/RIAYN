// legacy_bench.cpp -- run the beam search of the author's own SISAP 2026 Task 1 prototype (pipnn_dot.hpp, copied
// unchanged from github.com/S3RXxX/sisap26 commit d52e53e "send to tira") on the Part 1 data, to compare
// implementations ("personal improvement" plots, kept apart from the state-of-the-art comparison).
//
//   legacy_bench search --h5 F --offset O --n N --d D --graph G.bgr --queries Q --out CSV --L 16,32,...
//       The prototype's IndexDot::beam_search on a FIXED graph (our HNSW layer 0 / Vamana, written into the
//       prototype's own index format) with the prototype's 12 diverse entry points; float16 data as in its
//       build_f16 path. Same queries and recall code as beam.exe.
//   legacy_bench full --h5 F --offset O --n N --d D --queries Q --out CSV [--bw 32 --R 32 ...]
//       The prototype end to end as submitted (Dockerfile ENV defaults of that commit): int8 = round(127 v),
//       PiPNN build (HashPrune reservoirs, no final prune, no back edges), then a beam search for every point
//       with k+1 = 16 results. Times build and all-kNN query; recall on the query set's gold.
//
// Built with the same compiler (MSVC /O2 /arch:AVX2) as beam.exe; legacy_compat.h maps the GCC built-ins.

#include "legacy_compat.h"
#include "pipnn_dot.hpp"

#include <omp.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

using u16 = uint16_t;
using u32 = uint32_t;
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

struct QuerySet {
  u32 nq = 0, d = 0, k = 0;
  std::vector<u16> Q;
  std::vector<long long> self;
  std::vector<int32_t> gold;
};
static void load_queries(const std::string& path, QuerySet& S) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  fread(&S.nq, 4, 1, f); fread(&S.d, 4, 1, f); fread(&S.k, 4, 1, f);
  S.Q.resize((size_t)S.nq * S.d); S.self.resize(S.nq); S.gold.resize((size_t)S.nq * S.k);
  fread(S.Q.data(), 2, S.Q.size(), f); fread(S.self.data(), 8, S.nq, f); fread(S.gold.data(), 4, S.gold.size(), f);
  fclose(f);
}
static std::vector<u16> load_rows(const std::string& path, long long off, size_t n, size_t d) {
  std::vector<u16> X(n * d);
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  _fseeki64(f, off, SEEK_SET);
  if (fread(X.data(), 2, X.size(), f) != X.size()) { fprintf(stderr, "short read\n"); exit(1); }
  fclose(f);
  return X;
}

// recall of results (per query, up to k+1 ids, self possibly included) against gold, self removed
static void recall(const QuerySet& QS, const std::vector<pipnn::id_t>& ids, int kq, const std::vector<long long>& self,
                   double& r10, double& r15) {
  r10 = r15 = 0;
  for (u32 i = 0; i < QS.nq; ++i) {
    std::vector<int32_t> got;
    for (int t = 0; t < kq && got.size() < 15; ++t) {
      pipnn::id_t id = ids[(size_t)i * kq + t];
      if (id == pipnn::NO_ID || (long long)id == self[i]) continue;
      got.push_back((int32_t)id);
    }
    const int32_t* g = QS.gold.data() + (size_t)i * QS.k;
    int h10 = 0, h15 = 0;
    for (int a = 0; a < 15; ++a)
      for (size_t b = 0; b < got.size(); ++b)
        if (got[b] == g[a]) { ++h15; if (a < 10 && b < 10) ++h10; break; }
    r10 += h10 / 10.0; r15 += h15 / 15.0;
  }
  r10 /= QS.nq; r15 /= QS.nq;
}

struct Args {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& d = "") const { auto it = kv.find(k); return it == kv.end() ? d : it->second; }
  long long geti(const std::string& k, long long d) const { auto it = kv.find(k); return it == kv.end() ? d : atoll(it->second.c_str()); }
};

static void write_header(FILE* fo) {
  _fseeki64(fo, 0, SEEK_END);
  if (_ftelli64(fo) == 0)
    fprintf(fo, "dataset,graph,qset,impl,mode,L,threads,recall10,recall15,qps,qps_1t,build_s,query_s,total_s,peak_gb\n");
}

static int cmd_search(const Args& A) {
  size_t n = A.geti("n", 0), d = A.geti("d", 1024);
  int T = (int)A.geti("threads", 8);
  std::vector<u16> X = load_rows(A.get("h5"), A.geti("offset", 0), n, d);
  QuerySet QS;
  load_queries(A.get("queries"), QS);
  // read our graph (layer 0 only) and write it in the prototype's index format with its diverse entries
  FILE* f = fopen(A.get("graph").c_str(), "rb");
  char mg[4]; u32 gn, R0, ml, entry;
  fread(mg, 1, 4, f); fread(&gn, 4, 1, f); fread(&R0, 4, 1, f); fread(&ml, 4, 1, f); fread(&entry, 4, 1, f);
  std::vector<u32> deg(gn), adj((size_t)gn * R0);
  fread(deg.data(), 4, gn, f); fread(adj.data(), 4, adj.size(), f);
  fclose(f);
  pipnn::DataView dv(X.data(), (int)d);
  omp_set_num_threads(T);
  double te = now();
  std::vector<pipnn::id_t> entries = pipnn::diverse_entries(dv, (int)n, 12, 3000, 42);
  fprintf(stderr, "diverse entries %.1f s\n", now() - te);
  std::string tmp = A.get("tmp", "legacy_index.bin");
  {
    FILE* fp = fopen(tmp.c_str(), "wb");
    auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, fp); };
    w32(pipnn::IndexDot::MAGIC); w32(pipnn::IndexDot::VER); w32(gn); w32((u32)d); w32(R0);
    w32((u32)entries.size()); for (auto e : entries) w32(e);
    for (u32 i = 0; i < gn; ++i) { uint16_t dg = (uint16_t)deg[i]; fwrite(&dg, 2, 1, fp); fwrite(adj.data() + (size_t)i * R0, 4, dg, fp); }
    fclose(fp);
  }
  pipnn::Config cfg = pipnn::make_config((int)d, (int)n);
  cfg.max_degree = (int)R0;
  pipnn::IndexDot idx(cfg);
  if (!idx.load(tmp)) { fprintf(stderr, "load failed\n"); return 1; }
  idx.set_data_f16(X.data());
  std::vector<float> Qf((size_t)QS.nq * d);
  for (size_t i = 0; i < Qf.size(); ++i) Qf[i] = pipnn::f16_to_f32_scalar(QS.Q[i]);
  FILE* fo = fopen(A.get("out").c_str(), "ab");
  write_header(fo);
  int kq = 16;  // k + 1, the prototype's convention for all-kNN
  for (auto& s : std::vector<std::string>{}) (void)s;
  std::string Ls = A.get("L", "16,24,32,48,64,96,128");
  size_t a = 0;
  while (a < Ls.size()) {
    size_t b = Ls.find(',', a); if (b == std::string::npos) b = Ls.size();
    int L = atoi(Ls.substr(a, b - a).c_str()); a = b + 1;
    std::vector<pipnn::id_t> ids; std::vector<float> sc;
    std::vector<double> ts;
    omp_set_num_threads(T);
    for (int r = 0; r < 3; ++r) { double t0 = now(); idx.query(Qf.data(), (int)QS.nq, kq, ids, sc, L); ts.push_back(now() - t0); }
    std::sort(ts.begin(), ts.end());
    double r10, r15; recall(QS, ids, kq, QS.self, r10, r15);
    int nq1 = std::min<int>(2000, QS.nq); double t1 = 1e30;
    omp_set_num_threads(1);
    for (int r = 0; r < 2; ++r) { std::vector<pipnn::id_t> i1; std::vector<float> s1; double t0 = now(); idx.query(Qf.data(), nq1, kq, i1, s1, L); t1 = std::min(t1, now() - t0); }
    fprintf(fo, "%s,%s,%s,prototype,search,%d,%d,%.4f,%.4f,%.1f,%.1f,,,,%.2f\n", A.get("dataset").c_str(), A.get("gname").c_str(),
            A.get("qset").c_str(), L, T, r10, r15, QS.nq / ts[1], nq1 / t1, peak_gb());
    fflush(fo);
    fprintf(stderr, "prototype L=%4d r10=%.4f r15=%.4f qps=%8.0f qps1=%7.0f\n", L, r10, r15, QS.nq / ts[1], nq1 / t1);
  }
  fclose(fo);
  remove(tmp.c_str());
  return 0;
}

static int cmd_full(const Args& A) {
  size_t n = A.geti("n", 0), d = A.geti("d", 1024);
  int T = (int)A.geti("threads", 8);
  omp_set_num_threads(T);
  QuerySet QS;
  load_queries(A.get("queries"), QS);
  double t0 = now();
  std::vector<int8_t> train(n * d);
  {
    std::vector<u16> X = load_rows(A.get("h5"), A.geti("offset", 0), n, d);
    for (size_t i = 0; i < train.size(); ++i) {  // the prototype's quantize_i8
      float v = std::round(pipnn::f16_to_f32_scalar(X[i]) * 127.0f);
      v = std::max(-127.f, std::min(127.f, v));
      train[i] = (int8_t)v;
    }
  }
  double prepro = now() - t0;
  // Dockerfile ENV defaults of commit d52e53e
  pipnn::Config cfg = pipnn::make_config((int)d, (int)n);
  int BW = (int)A.geti("bw", 32);
  cfg.beam_width = BW;
  cfg.max_degree = (int)A.geti("R", 32);
  cfg.alpha = 1.2f;
  cfg.leaf_size = (int)A.geti("leaf", 512);
  cfg.min_leaf_size = 32;
  cfg.k_entry = 12;
  cfg.entry_sample = 3000;
  cfg.hash_bits = 12;
  cfg.reservoir_cap = (int)A.geti("res", 32);
  cfg.num_replicas = 1;
  cfg.final_prune = A.geti("final_prune", 0) != 0;
  cfg.back_edge = A.geti("back_edge", 0) != 0;
  cfg.num_threads = T;
  cfg.seed = 42;
  cfg.randomness = false;
  cfg.coocked = false;
  pipnn::IndexDot idx(cfg);
  double tb = now();
  idx.build_i8(train.data(), (int)n);
  double build_s = now() - tb;
  int kq = 16;
  std::vector<pipnn::id_t> ids; std::vector<float> sc;
  double tq = now();
  idx.query_i8(train.data(), (int)n, kq, ids, sc, BW);
  double query_s = now() - tq;
  // recall on the gold subset (query rows are base points)
  std::vector<pipnn::id_t> sub((size_t)QS.nq * kq);
  for (u32 i = 0; i < QS.nq; ++i)
    std::copy(ids.begin() + (size_t)QS.self[i] * kq, ids.begin() + (size_t)(QS.self[i] + 1) * kq, sub.begin() + (size_t)i * kq);
  double r10, r15; recall(QS, sub, kq, QS.self, r10, r15);
  FILE* fo = fopen(A.get("out").c_str(), "ab");
  write_header(fo);
  fprintf(fo, "%s,pipnn_proto,%s,prototype,full,%d,%d,%.4f,%.4f,,,%.2f,%.2f,%.2f,%.2f\n", A.get("dataset").c_str(),
          A.get("qset").c_str(), BW, T, r10, r15, build_s, query_s, prepro + build_s + query_s, peak_gb());
  fclose(fo);
  fprintf(stderr, "prototype full: prepro %.1f build %.1f query %.1f s, r15=%.4f r10=%.4f peak %.2f GB\n", prepro, build_s,
          query_s, r15, r10, peak_gb());
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: legacy_bench search|full --key value ...\n"); return 1; }
  Args A;
  for (int i = 2; i + 1 < argc; i += 2) { std::string k = argv[i]; if (k.rfind("--", 0) == 0) k = k.substr(2); A.kv[k] = argv[i + 1]; }
  std::string c = argv[1];
  if (c == "search") return cmd_search(A);
  if (c == "full") return cmd_full(A);
  return 1;
}
