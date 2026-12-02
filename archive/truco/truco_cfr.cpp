// Vector-form public-tree CFR+ for heads-up Truco (one hand, face-down cards off).
// Compiled port of solver.py (same game, same abstraction, same algorithm):
//   - a game is a vector copies[k] of strength classes (weakest first); a hand type is a
//     multiset of 3 classes; W[h0][h1] = raw deals giving (h0, h1), normalised to sum 1;
//   - terminal payoffs are public, so each decision node needs one W mat-vec for all of its
//     terminal children;
//   - regrets / average strategy are float32 in one flat array holding only the legal
//     (hand, action) pairs of each public decision node, in a fixed DFS order; a memoised pre-pass gives each
//     subtree's size so zero-reach subtrees can be skipped and subtrees run in parallel.
//
// Build:  g++ -O3 -march=native -fopenmp -std=c++17 -o truco_cfr truco_cfr.cpp      (cluster)
//         clang++ -O3 -std=c++17 -o truco_cfr truco_cfr.cpp                          (mac, 1 thread)
// Run:    ./truco_cfr --copies 3,4,4,2,4,4,4,3,4,4,1,1,1,1 --iters 1000 --eval 50 --out mineiro
//         (Mineiro full deck; add --dry to only build the index and print sizes)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using i64 = long long;
static const int STAKES[5] = {1, 3, 6, 9, 12};
static const int TOP = 4, TIE = -1, DRAW = 2, ANY = 2, MAXK = 16, HAND = 3, NONE = -9;
static int PAR_DEPTH = 3;  // spawn tasks above this recursion depth

static int K, N;
static std::vector<int> copies;
static std::vector<std::array<uint8_t, MAXK>> hands;
static std::vector<double> Wm, Wt;  // N*N, sums to 1

struct PS {
  uint8_t fu[2][MAXK];  // face-up cards played, per class
  int8_t tricks[3], nt, leader, first, stake, right, proposed, resp;
  bool raised;
};

struct Child {
  bool terminal;
  int label;  // 0..K-1 play class, K raise, K+1 accept, K+2 fold
  double payoff0;
  PS s;
};

static int actor(const PS& s) { return s.proposed >= 0 ? s.resp : (s.first < 0 ? s.leader : 1 - s.leader); }

static int hand_outcome(const int8_t* t, int n) {
  for (int p = 0; p < 2; ++p) {
    int c = 0;
    for (int j = 0; j < n; ++j) c += (t[j] == p);
    if (c >= 2) return p;
  }
  if (n == 2) {
    if (t[0] == TIE && t[1] != TIE) return t[1];
    if (t[0] != TIE && t[1] == TIE) return t[0];
    return NONE;
  }
  if (n == 3) {
    if (t[2] != TIE) return t[2];
    return t[0] != TIE ? t[0] : DRAW;
  }
  return NONE;
}

static void expand(const PS& s, std::vector<Child>& out) {
  out.clear();
  int p = actor(s), o = 1 - p;
  if (s.proposed >= 0) {  // answering a raise: accept, fold, re-raise (same order as solver.py)
    Child a{false, K + 1, 0.0, s};
    a.s.stake = s.proposed; a.s.right = p; a.s.proposed = -1; a.s.resp = -1; a.s.raised = true;
    out.push_back(a);
    double v = STAKES[(int)s.stake];
    out.push_back(Child{true, K + 2, (1 - p) == 0 ? v : -v, s});
    if (s.proposed < TOP) {
      Child r{false, K, 0.0, s};
      r.s.stake = s.proposed; r.s.proposed = s.proposed + 1; r.s.resp = o; r.s.raised = false;
      out.push_back(r);
    }
    return;
  }
  if (!s.raised && s.stake < TOP && (s.right == ANY || s.right == p)) {
    Child r{false, K, 0.0, s};
    r.s.proposed = s.stake + 1; r.s.resp = o; r.s.raised = false;
    out.push_back(r);
  }
  for (int k = 0; k < K; ++k) {
    if (s.fu[p][k] + s.fu[o][k] >= copies[k]) continue;
    Child c{false, k, 0.0, s};
    c.s.fu[p][k]++;
    c.s.raised = false;
    if (s.first < 0) {
      c.s.first = k;
    } else {
      int w = s.first > k ? s.leader : (k > s.first ? 1 - s.leader : TIE);
      c.s.tricks[(int)s.nt] = w; c.s.nt = s.nt + 1;
      int out_ = hand_outcome(c.s.tricks, c.s.nt);
      if (out_ != NONE) {
        double v = STAKES[(int)s.stake];
        c.terminal = true;
        c.payoff0 = out_ == DRAW ? 0.0 : (out_ == 0 ? v : -v);
      } else {
        c.s.leader = w == TIE ? s.leader : w;
        c.s.first = -1;
      }
    }
    out.push_back(c);
  }
}

// --- state keys and the memoised pre-pass -------------------------------------------------
struct Key {
  uint64_t a, b;
  bool operator==(const Key& o) const { return a == o.a && b == o.b; }
};
struct KeyHash {
  size_t operator()(const Key& k) const { return k.a * 0x9E3779B97F4A7C15ULL ^ (k.b + 0x632BE59BD9B4E019ULL + (k.a << 6)); }
};
static Key key_of(const PS& s) {
  uint64_t a = 0, b = 0;
  for (int k = 0; k < K; ++k) a = (a << 4) | (uint64_t)(s.fu[0][k] << 2 | s.fu[1][k]);
  for (int j = 0; j < 3; ++j) b = (b << 2) | (uint64_t)(j < s.nt ? s.tricks[j] + 1 : 3);
  b = (b << 2) | (uint64_t)s.nt;
  b = (b << 1) | (uint64_t)s.leader;
  b = (b << 5) | (uint64_t)(s.first + 1);
  b = (b << 3) | (uint64_t)s.stake;
  b = (b << 2) | (uint64_t)s.right;
  b = (b << 3) | (uint64_t)(s.proposed + 1);
  b = (b << 2) | (uint64_t)(s.resp + 1);
  b = (b << 1) | (uint64_t)s.raised;
  return Key{a, b};
}
static Key fu_key(const uint8_t* fp, const uint8_t* fo) {
  uint64_t a = 0;
  for (int k = 0; k < K; ++k) a = (a << 4) | (uint64_t)(fp[k] << 2 | fo[k]);
  return Key{a, 0};
}

struct ConsInfo { int rows; int has[MAXK]; };  // consistent hands; how many still hold class k
struct Sizes { i64 dense, infosets, ia, nodes; };
static std::unordered_map<Key, ConsInfo, KeyHash> cons_cache;
static std::unordered_map<Key, Sizes, KeyHash> memo;

static const ConsInfo& cons_info(const uint8_t* fp, const uint8_t* fo) {
  Key k = fu_key(fp, fo);
  auto it = cons_cache.find(k);
  if (it != cons_cache.end()) return it->second;
  ConsInfo ci{};
  for (int h = 0; h < N; ++h) {
    bool ok = true;
    for (int c = 0; c < K && ok; ++c) ok = hands[h][c] >= fp[c] && hands[h][c] + fo[c] <= copies[c];
    if (!ok) continue;
    ci.rows++;
    for (int c = 0; c < K; ++c) ci.has[c] += (hands[h][c] - fp[c] >= 1);
  }
  return cons_cache.emplace(k, ci).first->second;
}

static Sizes prepass(const PS& s) {
  Key k = key_of(s);
  auto it = memo.find(k);
  if (it != memo.end()) return it->second;
  std::vector<Child> kids;
  expand(s, kids);
  int p = actor(s);
  const ConsInfo& ci = cons_info(s.fu[p], s.fu[1 - p]);
  Sizes z{(i64)ci.rows * (i64)kids.size(), ci.rows, 0, 1};
  for (const Child& c : kids) {
    z.ia += c.label < K ? ci.has[c.label] : ci.rows;
    if (!c.terminal) {
      Sizes cz = prepass(c.s);
      z.dense += cz.dense; z.infosets += cz.infosets; z.ia += cz.ia; z.nodes += cz.nodes;
    }
  }
  memo.emplace(k, z);
  return z;
}

// --- CFR+ / best response traversal ------------------------------------------------------------
static float* gR = nullptr;  // regrets
static float* gS = nullptr;  // average-strategy numerators

struct Frame {  // scratch for one recursion level
  std::vector<double> vchild, rchild, vals, sigma, q, agg;
  std::vector<int> c0, c1;
  std::vector<uint8_t> legal;
  std::vector<i64> slot;  // (row, action) -> index into the node's block, -1 if illegal
  std::vector<Child> kids;
  Frame() : vchild(N), rchild(N), vals(N * (MAXK + 3)), sigma(N * (MAXK + 3)), q(N), agg(N),
            c0(N), c1(N), legal(N * (MAXK + 3)), slot(N * (MAXK + 3)) {}
};
static thread_local std::vector<Frame*> pool;
static Frame* frame_at(int depth) {
  while ((int)pool.size() <= depth) pool.push_back(new Frame());
  return pool[depth];
}

// Writes v_out[h] for every h in the traverser's consistent list. reach_o is the opponent's
// reach (only its consistent entries are read).
template <bool BR>
static void walk(const PS& s, i64 off, const int* cs0, int n0, const int* cs1, int n1, int i,
                 const double* reach_o, double* v_out, double w, int depth) {
  const int p = actor(s);
  const int* rows = p == 0 ? cs0 : cs1; const int nr = p == 0 ? n0 : n1;
  const int* ci = i == 0 ? cs0 : cs1; const int ni = i == 0 ? n0 : n1;
  const int* co = i == 0 ? cs1 : cs0; const int no = i == 0 ? n1 : n0;
  bool any = false;
  for (int j = 0; j < no && !any; ++j) any = reach_o[co[j]] != 0.0;
  if (!any) {
    for (int j = 0; j < ni; ++j) v_out[ci[j]] = 0.0;
    return;
  }
  const bool par = depth < PAR_DEPTH;
  Frame* F = par ? new Frame() : frame_at(depth);
  std::vector<Child>& kids = F->kids;
  expand(s, kids);
  const int A = (int)kids.size();
  const double* Wi = i == 0 ? Wm.data() : Wt.data();
  const double sign = i == 0 ? 1.0 : -1.0;
  float* R = gR + off;
  float* S = gS + off;
  uint8_t* L = F->legal.data();
  i64* SL = F->slot.data();
  double* sig = F->sigma.data();
  const float* SRC = (BR && p != i) ? S : R;
  i64 block = 0;  // size of this node's block = its legal (row, action) pairs
  for (int r = 0; r < nr; ++r) {
    const auto& h = hands[rows[r]];
    double tot = 0.0; int nl = 0;
    for (int a = 0; a < A; ++a) {
      int lab = kids[a].label;
      uint8_t ok = lab < K ? (h[lab] - s.fu[p][lab] >= 1) : 1;
      L[r * A + a] = ok;
      SL[r * A + a] = ok ? block++ : -1;
      nl += ok;
      if (ok) tot += std::max(0.0f, SRC[SL[r * A + a]]);
    }
    for (int a = 0; a < A; ++a) {
      double x = L[r * A + a] ? (tot > 0 ? std::max(0.0f, SRC[SL[r * A + a]]) / tot : 1.0 / nl) : 0.0;
      sig[r * A + a] = x;
    }
  }
  // child offsets in the flat arrays
  std::vector<i64> coff(A, -1);
  {
    i64 base = off + block;
    for (int a = 0; a < A; ++a)
      if (!kids[a].terminal) { coff[a] = base; base += memo.at(key_of(kids[a].s)).ia; }
  }
  // per-child consistent lists (card plays filter both players' lists)
  auto child_lists = [&](int a, int* d0, int& m0, int* d1, int& m1) {
    int lab = kids[a].label;
    if (lab >= K) {
      std::memcpy(d0, cs0, n0 * sizeof(int)); m0 = n0;
      std::memcpy(d1, cs1, n1 * sizeof(int)); m1 = n1;
      return;
    }
    const PS& cs = kids[a].s;
    int* dp = p == 0 ? d0 : d1; int& mp = p == 0 ? m0 : m1;
    int* dq = p == 0 ? d1 : d0; int& mq = p == 0 ? m1 : m0;
    const int* sp = p == 0 ? cs0 : cs1; int np_ = p == 0 ? n0 : n1;
    const int* sq = p == 0 ? cs1 : cs0; int nq = p == 0 ? n1 : n0;
    mp = 0;
    for (int j = 0; j < np_; ++j) if (hands[sp[j]][lab] >= cs.fu[p][lab]) dp[mp++] = sp[j];
    mq = 0;
    for (int j = 0; j < nq; ++j) if (hands[sq[j]][lab] + cs.fu[p][lab] <= copies[lab]) dq[mq++] = sq[j];
  };

  if (p == i || BR) {
    if (p == i) {
      double* vals = F->vals.data();
      bool anyterm = false;
      for (int a = 0; a < A; ++a) anyterm |= kids[a].terminal;
      if (anyterm) {
        for (int r = 0; r < nr; ++r) {
          const double* wr = Wi + (i64)rows[r] * N;
          double acc = 0.0;
          for (int j = 0; j < no; ++j) acc += wr[co[j]] * reach_o[co[j]];
          F->q[r] = acc;
        }
        for (int a = 0; a < A; ++a)
          if (kids[a].terminal)
            for (int r = 0; r < nr; ++r) vals[r * A + a] = sign * kids[a].payoff0 * F->q[r];
      }
      auto run = [&](int a, double* vc, int* d0, int* d1) {
        int m0, m1;
        child_lists(a, d0, m0, d1, m1);
        walk<BR>(kids[a].s, coff[a], d0, m0, d1, m1, i, reach_o, vc, w, depth + 1);
      };
      auto take = [&](int a, const double* vc) {
        for (int r = 0; r < nr; ++r) vals[r * A + a] = L[r * A + a] ? vc[rows[r]] : 0.0;
      };
      if (par) {
        std::vector<std::vector<double>> vcs(A);
        std::vector<std::vector<int>> d0s(A), d1s(A);
        for (int a = 0; a < A; ++a) {
          if (kids[a].terminal) continue;
          vcs[a].assign(N, 0.0); d0s[a].resize(N); d1s[a].resize(N);
#pragma omp task default(shared) firstprivate(a)
          run(a, vcs[a].data(), d0s[a].data(), d1s[a].data());
        }
#pragma omp taskwait
        for (int a = 0; a < A; ++a) if (!kids[a].terminal) take(a, vcs[a].data());
      } else {
        for (int a = 0; a < A; ++a) {
          if (kids[a].terminal) continue;
          run(a, F->vchild.data(), F->c0.data(), F->c1.data());
          take(a, F->vchild.data());
        }
      }
      for (int r = 0; r < nr; ++r) {
        double v = 0.0;
        if (BR) {
          v = -1e300;
          for (int a = 0; a < A; ++a) if (L[r * A + a]) v = std::max(v, vals[r * A + a]);
        } else {
          for (int a = 0; a < A; ++a) v += sig[r * A + a] * vals[r * A + a];
          for (int a = 0; a < A; ++a)
            if (L[r * A + a]) {
              float& x = R[SL[r * A + a]];
              x = (float)std::max(0.0, (double)x + vals[r * A + a] - v);
            }
        }
        v_out[rows[r]] = v;
      }
      if (par) delete F;
      return;
    }
  }
  // opponent node (p == o): accumulate the traverser's values over the opponent's actions
  if (!BR) {
    for (int r = 0; r < nr; ++r) {
      double x = w * reach_o[rows[r]];
      if (x == 0.0) continue;
      for (int a = 0; a < A; ++a)
        if (L[r * A + a]) S[SL[r * A + a]] += (float)(x * sig[r * A + a]);
    }
  }
  for (int j = 0; j < ni; ++j) v_out[ci[j]] = 0.0;
  {
    bool anyterm = false;
    for (int r = 0; r < nr; ++r) {
      double g = 0.0;
      for (int a = 0; a < A; ++a) if (kids[a].terminal) g += sign * kids[a].payoff0 * sig[r * A + a];
      F->agg[r] = g * reach_o[rows[r]];
      anyterm |= F->agg[r] != 0.0;
    }
    if (anyterm)
      for (int j = 0; j < ni; ++j) {
        const double* wr = Wi + (i64)ci[j] * N;
        double acc = 0.0;
        for (int r = 0; r < nr; ++r) acc += wr[rows[r]] * F->agg[r];
        v_out[ci[j]] += acc;
      }
  }
  auto run = [&](int a, double* vc, double* rc, int* d0, int* d1, int& m0, int& m1) -> bool {
    child_lists(a, d0, m0, d1, m1);
    const int* cco = i == 0 ? d1 : d0; int mo = i == 0 ? m1 : m0;
    // the child's opponent list is a filtered copy of rows, in the same order
    bool nz = false;
    int r = 0;
    for (int j = 0; j < mo; ++j) {
      while (rows[r] != cco[j]) ++r;
      double x = reach_o[cco[j]] * sig[r * A + a];
      rc[cco[j]] = x;
      nz |= x != 0.0;
    }
    if (!nz) return false;
    walk<BR>(kids[a].s, coff[a], d0, m0, d1, m1, i, rc, vc, w, depth + 1);
    return true;
  };
  auto take = [&](const double* vc, const int* d0, int m0, const int* d1, int m1) {
    const int* cci = i == 0 ? d0 : d1; int mi = i == 0 ? m0 : m1;
    for (int j = 0; j < mi; ++j) v_out[cci[j]] += vc[cci[j]];
  };
  if (par) {
    std::vector<std::vector<double>> vcs(A), rcs(A);
    std::vector<std::vector<int>> d0s(A), d1s(A);
    std::vector<int> m0s(A), m1s(A);
    std::vector<char> ran(A, 0);
    for (int a = 0; a < A; ++a) {
      if (kids[a].terminal) continue;
      vcs[a].assign(N, 0.0); rcs[a].assign(N, 0.0); d0s[a].resize(N); d1s[a].resize(N);
#pragma omp task default(shared) firstprivate(a)
      ran[a] = run(a, vcs[a].data(), rcs[a].data(), d0s[a].data(), d1s[a].data(), m0s[a], m1s[a]);
    }
#pragma omp taskwait
    for (int a = 0; a < A; ++a)
      if (ran[a]) take(vcs[a].data(), d0s[a].data(), m0s[a], d1s[a].data(), m1s[a]);
    delete F;
  } else {
    for (int a = 0; a < A; ++a) {
      if (kids[a].terminal) continue;
      int m0, m1;
      if (run(a, F->vchild.data(), F->rchild.data(), F->c0.data(), F->c1.data(), m0, m1))
        take(F->vchild.data(), F->c0.data(), m0, F->c1.data(), m1);
    }
  }
}

static PS root_state() {
  PS s;
  std::memset(&s, 0, sizeof(s));
  s.nt = 0; s.leader = 0; s.first = -1; s.stake = 0; s.right = ANY; s.proposed = -1; s.resp = -1; s.raised = false;
  return s;
}

static double run_pass(bool br, int i, double w) {
  PS s = root_state();
  std::vector<int> all(N);
  for (int h = 0; h < N; ++h) all[h] = h;
  std::vector<double> ones(N, 1.0), v(N, 0.0);
#pragma omp parallel
#pragma omp single
  {
    if (br) walk<true>(s, 0, all.data(), N, all.data(), N, i, ones.data(), v.data(), w, 0);
    else walk<false>(s, 0, all.data(), N, all.data(), N, i, ones.data(), v.data(), w, 0);
  }
  double tot = 0.0;
  for (int h = 0; h < N; ++h) tot += v[h];
  return tot;
}

static bool save(const std::string& path, int iter, i64 dense) {
  std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  std::fwrite(&K, sizeof(int), 1, f);
  std::fwrite(copies.data(), sizeof(int), K, f);
  std::fwrite(&iter, sizeof(int), 1, f);
  std::fwrite(&dense, sizeof(i64), 1, f);
  std::fwrite(gR, sizeof(float), dense, f);
  std::fwrite(gS, sizeof(float), dense, f);
  std::fclose(f);
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

static int load(const std::string& path, i64 dense) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return 0;
  int k, it; i64 d;
  std::vector<int> c;
  bool ok = std::fread(&k, sizeof(int), 1, f) == 1 && k == K;
  if (ok) { c.resize(K); ok = std::fread(c.data(), sizeof(int), K, f) == (size_t)K && c == copies; }
  ok = ok && std::fread(&it, sizeof(int), 1, f) == 1 && std::fread(&d, sizeof(i64), 1, f) == 1 && d == dense;
  ok = ok && std::fread(gR, sizeof(float), dense, f) == (size_t)dense && std::fread(gS, sizeof(float), dense, f) == (size_t)dense;
  std::fclose(f);
  if (!ok) { std::fprintf(stderr, "checkpoint %s does not match this game; starting fresh\n", path.c_str()); return 0; }
  return it;
}

int main(int argc, char** argv) {
  std::string copies_s = "3,4,4,2,4,4,4,3,4,4,1,1,1,1", out = "";
  int iters = 100, eval_every = 10;
  bool dry = false, resume = false;
  for (int a = 1; a < argc; ++a) {
    std::string x = argv[a];
    auto next = [&]() { return std::string(argv[++a]); };
    if (x == "--copies") copies_s = next();
    else if (x == "--iters") iters = std::stoi(next());
    else if (x == "--eval") eval_every = std::stoi(next());
    else if (x == "--out") out = next();
    else if (x == "--par_depth") PAR_DEPTH = std::stoi(next());
    else if (x == "--dry") dry = true;
    else if (x == "--resume") resume = true;
    else { std::fprintf(stderr, "unknown arg %s\n", x.c_str()); return 1; }
  }
  for (size_t pos = 0; pos < copies_s.size();) {
    size_t e = copies_s.find(',', pos);
    if (e == std::string::npos) e = copies_s.size();
    copies.push_back(std::stoi(copies_s.substr(pos, e - pos)));
    pos = e + 1;
  }
  K = (int)copies.size();
  if (K > MAXK) { std::fprintf(stderr, "too many classes\n"); return 1; }
  // hand types: multisets of HAND classes within copies
  {
    std::array<uint8_t, MAXK> h{};
    for (int a = 0; a < K; ++a)
      for (int b = a; b < K; ++b)
        for (int c = b; c < K; ++c) {
          h.fill(0); h[a]++; h[b]++; h[c]++;
          bool ok = true;
          for (int k = 0; k < K; ++k) ok &= h[k] <= copies[k];
          if (ok) hands.push_back(h);
        }
  }
  N = (int)hands.size();
  Wm.assign((size_t)N * N, 0.0);
  double Z = 0.0;
  auto comb = [](int n, int k) { double r = 1; for (int j = 0; j < k; ++j) r = r * (n - j) / (j + 1); return r; };
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b) {
      double w = 1.0;
      for (int k = 0; k < K && w > 0; ++k) {
        if (hands[a][k] + hands[b][k] > copies[k]) { w = 0; break; }
        w *= comb(copies[k], hands[a][k]) * comb(copies[k] - hands[a][k], hands[b][k]);
      }
      Wm[(size_t)a * N + b] = w; Z += w;
    }
  for (auto& x : Wm) x /= Z;
  Wt.assign((size_t)N * N, 0.0);
  for (int a = 0; a < N; ++a) for (int b = 0; b < N; ++b) Wt[(size_t)b * N + a] = Wm[(size_t)a * N + b];

  auto t0 = std::chrono::steady_clock::now();
  auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  Sizes z = prepass(root_state());
  int threads = 1;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
  std::printf("copies %s: %d hand types (%.0f raw deals), %lld public decision nodes, %lld infosets, "
              "%lld infoset-actions (%.2f GB for regrets + average), %zu memo states, "
              "%d threads [index %.1fs]\n",
              copies_s.c_str(), N, Z, z.nodes, z.infosets, z.ia, 8.0 * z.ia / 1e9, memo.size(),
              threads, secs());
  std::fflush(stdout);
  if (dry) return 0;
  gR = (float*)std::calloc(z.ia, sizeof(float));
  gS = (float*)std::calloc(z.ia, sizeof(float));
  if (!gR || !gS) { std::fprintf(stderr, "out of memory\n"); return 1; }
  std::string ckpt = out.empty() ? "" : out + ".ckpt";
  int it = (resume && !ckpt.empty()) ? load(ckpt, z.ia) : 0;
  if (it) std::printf("resumed from %s at iteration %d\n", ckpt.c_str(), it);
  auto evaluate = [&]() {
    double b0 = run_pass(true, 0, 0), b1 = run_pass(true, 1, 0);
    std::printf("iter %6d  BR %+.6f %+.6f  value in [%+.6f, %+.6f]  exploitability %.4e  [%.0fs]\n",
                it, b0, b1, -b1, b0, (b0 + b1) / 2, secs());
    std::fflush(stdout);
  };
  if (it == 0) evaluate();  // uniform strategy
  while (it < iters) {
    ++it;
    run_pass(false, 0, (double)it);
    run_pass(false, 1, (double)it);
    if (it % eval_every == 0 || it == iters) {
      evaluate();
      if (!ckpt.empty()) save(ckpt, it, z.ia);
    }
  }
  return 0;
}
