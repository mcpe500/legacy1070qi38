// FP32 CUDA ops of the Looped-Qwen3.8 adapter on the REAL adapter tensors (v3.1 and v3), seeded random activations.
//  1. op_loop_gemm against an FP64 reference (all shapes the adapter uses).
//  2. Batch invariance: every op gives bit-identical rows for T = 1, 3, 17 (and chunked), see loop_ops.cuh.
//  3. Argument validation (bad slots, alias, T = 0) and op_loop_cd with out aliasing m.
//  4. Dump of every case (inputs and GPU outputs) for tests/looped_oracle.py --tier A, which recomputes each case with the
//     real MLX classes WorkspaceEntry / CrossPassMixer / LoRALinear / _apply_loop_cd at the tolerances of the plan.
// usage: loop_ops_test [dump_dir]     (default /tmp/loop_ops_dump; the Python oracle reads <dir>/<adapter>/cases.txt)
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sys/stat.h>

#include "loop_adapter.hpp"
#include "loop_ops.cuh"

using namespace loopad;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

static std::mt19937_64 rng(12345);

// residual-stream like activations: N(0, 1) with a few large channels
static std::vector<float> rand_act(int T, float stdev = 1.0f, bool outliers = true) {
  std::normal_distribution<float> nd(0.f, stdev);
  std::vector<float> v(static_cast<size_t>(T) * kHidden);
  for (auto & x : v) x = nd(rng);
  if (outliers)
    for (int t = 0; t < T; ++t)
      for (int c : {17, 903, 2911, 4999}) v[static_cast<size_t>(t) * kHidden + c] *= 40.f;
  return v;
}
static std::vector<float> rand_vec(size_t n, float stdev) {
  std::normal_distribution<float> nd(0.f, stdev);
  std::vector<float> v(n);
  for (auto & x : v) x = nd(rng);
  return v;
}

struct Dev {   // device vector
  float * p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t n_) { alloc(n_); }
  Dev(const Dev &) = delete;
  Dev & operator=(const Dev &) = delete;
  ~Dev() { if (p) cudaFree(p); }
  void alloc(size_t n_) { if (p) cudaFree(p); n = n_; CU(cudaMalloc(&p, std::max<size_t>(n_, 1) * 4)); }
  void up(const float * h, size_t cnt) { CU(cudaMemcpy(p, h, cnt * 4, cudaMemcpyHostToDevice)); }
  void up(const std::vector<float> & h) { up(h.data(), h.size()); }
  std::vector<float> down(size_t cnt) const { std::vector<float> h(cnt); CU(cudaMemcpy(h.data(), p, cnt * 4, cudaMemcpyDeviceToHost)); return h; }
};

static const float * up_const(std::vector<Dev *> & keep, const float * host, size_t n) {
  if (!host) return nullptr;
  Dev * d = new Dev(n);
  d->up(host, n);
  keep.push_back(d);
  return d->p;
}

struct DevAdapter {   // the adapter tensors the ops need, on the device
  std::vector<Dev *> keep;
  LoopEntryDev entry{};
  LoopMixerDev mixer[kCoreLayers]{};
  struct L { const float * a = nullptr, * b = nullptr, * pass = nullptr, * rem = nullptr; int in = 0, out = 0; };
  L lora[kLayersWithLora][P_COUNT];
  explicit DevAdapter(const Adapter & a) {
    const Entry & e = a.entry();
    const size_t H = kHidden, S = static_cast<size_t>(kSlots) * kHidden;
    entry = {up_const(keep, e.norm_s, H), up_const(keep, e.norm_a, H), up_const(keep, e.entry_a, 128 * 2 * H), up_const(keep, e.entry_b, H * 128),
             up_const(keep, e.g_state_base, H), up_const(keep, e.g_state_pass, S), up_const(keep, e.g_state_rem, S),
             up_const(keep, e.g_mix_base, H), up_const(keep, e.g_mix_pass, S), up_const(keep, e.g_mix_rem, S)};
    for (int i = 0; i < kCoreLayers; ++i) {
      const Mixer & m = a.mixer(i);
      mixer[i] = {up_const(keep, m.norm_w, H), up_const(keep, m.mix_a, 128 * H), up_const(keep, m.mix_b, H * 128),
                  up_const(keep, m.gamma, H), up_const(keep, m.gamma_pass, S), up_const(keep, m.gamma_rem, S),
                  up_const(keep, m.delta_kappa, H), up_const(keep, m.dkappa_pass, S), up_const(keep, m.dkappa_rem, S)};
    }
    for (int layer = 24; layer < 52; ++layer)
      for (int p = 0; p < P_COUNT; ++p) {
        const Lora l = a.lora(layer, static_cast<Proj>(p));
        if (!l.a) continue;
        L & d = lora[layer - 24][p];
        d.in = l.in;
        d.out = l.out;
        d.a = up_const(keep, l.a, static_cast<size_t>(16) * l.in);
        d.b = up_const(keep, l.b, static_cast<size_t>(l.out) * 16);
        d.pass = up_const(keep, l.pass, 16 * kSlots);
        d.rem = up_const(keep, l.rem, 16 * kSlots);
      }
  }
  ~DevAdapter() { for (Dev * d : keep) delete d; }
};

static bool same_bits(const float * a, const float * b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

static void dump(const std::string & dir, const std::string & name, const std::string & field, const std::vector<float> & v) {
  const std::string path = dir + "/" + name + "." + field + ".f32";
  FILE * f = std::fopen(path.c_str(), "wb");
  if (!f) { std::printf("cannot write %s\n", path.c_str()); std::exit(2); }
  std::fwrite(v.data(), 4, v.size(), f);
  std::fclose(f);
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_gemm() {
  struct S { int K, N; } shapes[] = {{5120, 128}, {10240, 128}, {128, 5120}, {16, 33}, {6144, 16}, {17408, 16}, {5120, 7}, {1024, 9}, {1028, 5}};
  for (auto sh : shapes) {
    for (int T : {1, 3, 8, 9, 17}) {
      std::vector<float> x = rand_vec(static_cast<size_t>(T) * sh.K, 1.f), W = rand_vec(static_cast<size_t>(sh.N) * sh.K, 0.05f);
      Dev dx(x.size()), dW(W.size()), dy(static_cast<size_t>(T) * sh.N);
      dx.up(x); dW.up(W);
      CU(cudaMemset(dy.p, 0xff, dy.n * 4));
      CU(op_loop_gemm(dx.p, dW.p, dy.p, T, sh.K, sh.N, 0));
      CU(cudaDeviceSynchronize());
      std::vector<float> y = dy.down(dy.n);
      double worst = 0, ref_max = 0;
      for (int t = 0; t < T; ++t)
        for (int n = 0; n < sh.N; ++n) {
          double r = 0;
          for (int k = 0; k < sh.K; ++k) r += static_cast<double>(x[static_cast<size_t>(t) * sh.K + k]) * W[static_cast<size_t>(n) * sh.K + k];
          worst = std::max(worst, std::fabs(r - y[static_cast<size_t>(t) * sh.N + n]));
          ref_max = std::max(ref_max, std::fabs(r));
        }
      CHECK(worst <= 2e-5 * ref_max, "gemm K=%d N=%d T=%d: max|d| %.3e vs max|ref| %.3e", sh.K, sh.N, T, worst, ref_max);
    }
  }
  // batch invariance: row t of a T = 17 batch equals the T = 1 result bit for bit
  for (auto sh : shapes) {
    const int T = 17;
    std::vector<float> x = rand_vec(static_cast<size_t>(T) * sh.K, 1.f), W = rand_vec(static_cast<size_t>(sh.N) * sh.K, 0.05f);
    Dev dx(x.size()), dW(W.size()), dy(static_cast<size_t>(T) * sh.N), d1(sh.N);
    dx.up(x); dW.up(W);
    CU(op_loop_gemm(dx.p, dW.p, dy.p, T, sh.K, sh.N, 0));
    CU(cudaDeviceSynchronize());
    const std::vector<float> all = dy.down(dy.n);
    bool ok = true;
    for (int t : {0, 5, 8, 16}) {
      CU(op_loop_gemm(dx.p + static_cast<size_t>(t) * sh.K, dW.p, d1.p, 1, sh.K, sh.N, 0));
      CU(cudaDeviceSynchronize());
      ok = ok && same_bits(d1.down(sh.N).data(), all.data() + static_cast<size_t>(t) * sh.N, sh.N);
    }
    CHECK(ok, "gemm batch invariance K=%d N=%d", sh.K, sh.N);
  }
  std::printf("  gemm: FP64 reference and batch invariance done\n");
}

// ---------------------------------------------------------------------------------------------------------------------
struct Case { std::string line; };

static void run_adapter(const std::string & name, const std::string & root) {
  auto ad = Adapter::open(name);
  DevAdapter da(*ad);
  const std::string dir = root + "/" + name;
  mkdir(root.c_str(), 0755);
  mkdir(dir.c_str(), 0755);
  FILE * cases = std::fopen((dir + "/cases.txt").c_str(), "w");
  if (!cases) { std::printf("cannot write cases\n"); std::exit(2); }
  std::fprintf(cases, "# adapter %s t_max %d max_slot %d\n", name.c_str(), ad->t_max(), ad->max_trained_slot());
  int ncase = 0;

  Dev scratch(op_loop_entry_scratch_floats(32) + 64);
  Dev part(op_loop_lora_scratch_floats(32, 17408) + 64);

  // raw pass indices for a loop of Tp passes at pass p: p_idx = p - 1, rem_idx = Tp - 1 - p, clamped like the reference
  struct PR { int Tp, p; };
  std::vector<PR> combos;
  for (int Tp = 2; Tp <= 6; ++Tp) for (int p = 1; p < Tp; ++p) combos.push_back({Tp, p});

  // ---- entry
  for (PR c : combos) {
    const int praw = c.p - 1, rraw = c.Tp - 1 - c.p;
    for (int T : (c.Tp == 3 && c.p == 2) ? std::vector<int>{1, 3, 17} : std::vector<int>{3}) {
      auto anchor = rand_act(T), mprev = rand_act(T, 1.7f);
      Dev da_(anchor.size()), dm(mprev.size()), dout(anchor.size());
      da_.up(anchor); dm.up(mprev);
      CU(cudaMemset(dout.p, 0xff, dout.n * 4));
      CU(op_loop_entry(da_.p, dm.p, da.entry, ad->clamp_slot(praw), ad->clamp_slot(rraw), dout.p, scratch.p, T, 0));
      CU(cudaDeviceSynchronize());
      const auto out = dout.down(dout.n);
      for (float x : out) if (!std::isfinite(x)) { CHECK(false, "entry non-finite"); break; }
      // batch invariance: the first row alone
      if (T > 1) {
        Dev d1(kHidden);
        CU(op_loop_entry(da_.p, dm.p, da.entry, ad->clamp_slot(praw), ad->clamp_slot(rraw), d1.p, scratch.p, 1, 0));
        CU(cudaDeviceSynchronize());
        CHECK(same_bits(d1.down(kHidden).data(), out.data(), kHidden), "entry batch invariance T=%d Tp=%d p=%d", T, c.Tp, c.p);
      }
      char nm[96];
      std::snprintf(nm, sizeof nm, "entry_%d", ncase);
      dump(dir, nm, "anchor", anchor); dump(dir, nm, "mprev", mprev); dump(dir, nm, "out", out);
      std::fprintf(cases, "entry %s %d %d %d\n", nm, T, praw, rraw);
      ++ncase;
    }
  }
  // ---- mixer (core layers 0, 5, 15)
  for (int li : {0, 5, 15}) {
    for (PR c : combos) {
      if (li != 5 && !(c.Tp == 3 || c.Tp == 5)) continue;
      const int praw = c.p - 1, rraw = c.Tp - 1 - c.p;
      for (int T : (li == 5 && c.Tp == 3 && c.p == 1) ? std::vector<int>{1, 3, 17} : std::vector<int>{3}) {
        auto x = rand_act(T), mprev = rand_act(T, 1.3f);
        Dev dx(x.size()), dm(mprev.size());
        dx.up(x); dm.up(mprev);
        CU(op_loop_mixer(dx.p, dm.p, da.mixer[li], ad->clamp_slot(praw), ad->clamp_slot(rraw), scratch.p, T, 0));
        CU(cudaDeviceSynchronize());
        const auto out = dx.down(dx.n);
        if (T > 1) {
          Dev d1(kHidden);
          d1.up(x.data(), kHidden);
          CU(op_loop_mixer(d1.p, dm.p, da.mixer[li], ad->clamp_slot(praw), ad->clamp_slot(rraw), scratch.p, 1, 0));
          CU(cudaDeviceSynchronize());
          CHECK(same_bits(d1.down(kHidden).data(), out.data(), kHidden), "mixer batch invariance");
        }
        char nm[96];
        std::snprintf(nm, sizeof nm, "mixer_%d", ncase);
        dump(dir, nm, "x", x); dump(dir, nm, "mprev", mprev); dump(dir, nm, "out", out);
        std::fprintf(cases, "mixer %s %d %d %d %d\n", nm, T, li, praw, rraw);
        ++ncase;
      }
    }
  }
  // ---- LoRA: every projection of representative layers (core DeltaNet 24, core attention 27, core 38 DeltaNet MLP, coda DeltaNet 40, coda attention 43, 51)
  const std::vector<PR> lc = {{2, 1}, {3, 1}, {3, 2}, {5, 4}};
  for (int layer : {24, 27, 38, 39, 40, 43, 51}) {
    const bool core = layer < 40;
    for (int p = 0; p < P_COUNT; ++p) {
      const auto & L = da.lora[layer - 24][p];
      if (!L.a) continue;
      for (size_t ci = 0; ci < (core ? lc.size() : 1); ++ci) {
        const PR c = core ? lc[ci] : PR{1, 0};
        const int praw = c.p - 1, rraw = c.Tp - 1 - c.p;
        const int pi = ad->clamp_slot(praw), ri = ad->clamp_slot(rraw);
        for (int T : (ci == 0 && (layer == 24 || layer == 27 || layer == 43)) ? std::vector<int>{1, 3, 17} : std::vector<int>{3}) {
          auto x = rand_vec(static_cast<size_t>(T) * L.in, 1.f);
          auto y0 = rand_vec(static_cast<size_t>(T) * L.out, 2.f);
          for (int t = 0; t < T; ++t) x[static_cast<size_t>(t) * L.in + (t * 131) % L.in] *= 30.f;
          Dev dx(x.size()), dy(y0.size());
          dx.up(x); dy.up(y0);
          const int sp = op_loop_lora_splits(L.in);
          CU(op_loop_lora_a(dx.p, L.a, part.p, T, L.in, 0));
          CU(op_loop_lora_b_add(part.p, sp, core ? L.pass + pi * 16 : nullptr, core ? L.rem + ri * 16 : nullptr, L.b, dy.p, T, L.out, ad->lora_scale(), 0));
          CU(cudaDeviceSynchronize());
          const auto out = dy.down(dy.n);
          if (T > 1) {   // batch invariance of the row 0
            Dev d1(L.out);
            d1.up(y0.data(), L.out);
            CU(op_loop_lora_a(dx.p, L.a, part.p, 1, L.in, 0));
            CU(op_loop_lora_b_add(part.p, sp, core ? L.pass + pi * 16 : nullptr, core ? L.rem + ri * 16 : nullptr, L.b, d1.p, 1, L.out, ad->lora_scale(), 0));
            CU(cudaDeviceSynchronize());
            CHECK(same_bits(d1.down(L.out).data(), out.data(), L.out), "lora batch invariance layer %d proj %d", layer, p);
          }
          char nm[96];
          std::snprintf(nm, sizeof nm, "lora_%d", ncase);
          dump(dir, nm, "x", x); dump(dir, nm, "y0", y0); dump(dir, nm, "out", out);
          std::fprintf(cases, "lora %s %d %d %s %d %d\n", nm, T, layer, proj_name(static_cast<Proj>(p)), core ? praw : -1, core ? rraw : -1);
          ++ncase;
        }
      }
    }
  }
  // ---- LoopCD
  for (float omega : {0.15f, 0.25f, -0.3f, 1.0f}) {
    for (int T : {1, 3, 17}) {
      auto m = rand_act(T);
      auto ref = m;
      auto noise = rand_act(T, 0.6f, false);
      for (size_t i = 0; i < ref.size(); ++i) ref[i] = 0.8f * ref[i] + noise[i];
      Dev dm(m.size()), dr(ref.size()), dout(m.size());
      dm.up(m); dr.up(ref);
      CU(op_loop_cd(dm.p, dr.p, dout.p, T, omega, 0));
      CU(cudaDeviceSynchronize());
      const auto out = dout.down(dout.n);
      // aliasing out == m gives the same bits
      Dev dm2(m.size());
      dm2.up(m);
      CU(op_loop_cd(dm2.p, dr.p, dm2.p, T, omega, 0));
      CU(cudaDeviceSynchronize());
      CHECK(same_bits(dm2.down(dm2.n).data(), out.data(), out.size()), "cd alias");
      char nm[96];
      std::snprintf(nm, sizeof nm, "cd_%d", ncase);
      dump(dir, nm, "m", m); dump(dir, nm, "ref", ref); dump(dir, nm, "out", out);
      std::fprintf(cases, "cd %s %d %.9g\n", nm, T, omega);
      ++ncase;
    }
  }
  std::fclose(cases);
  std::printf("  adapter %s: %d cases dumped to %s\n", name.c_str(), ncase, dir.c_str());

  // ---- argument validation
  {
    Dev x(kHidden * 2), m(kHidden * 2), o(kHidden * 2);
    CHECK(op_loop_entry(x.p, m.p, da.entry, 7, 0, o.p, scratch.p, 1, 0) == cudaErrorInvalidValue, "entry pi=7");
    CHECK(op_loop_entry(x.p, m.p, da.entry, 0, -1, o.p, scratch.p, 1, 0) == cudaErrorInvalidValue, "entry ri=-1");
    CHECK(op_loop_entry(x.p, m.p, da.entry, 0, 0, x.p, scratch.p, 1, 0) == cudaErrorInvalidValue, "entry out aliases anchor");
    CHECK(op_loop_entry(x.p, m.p, da.entry, 0, 0, o.p, scratch.p, 0, 0) == cudaErrorInvalidValue, "entry T=0");
    CHECK(op_loop_mixer(x.p, x.p, da.mixer[0], 0, 0, scratch.p, 1, 0) == cudaErrorInvalidValue, "mixer x aliases m_prev");
    CHECK(op_loop_mixer(x.p, m.p, da.mixer[0], 0, 9, scratch.p, 1, 0) == cudaErrorInvalidValue, "mixer ri=9");
    CHECK(op_loop_lora_b_add(part.p, 1, x.p, nullptr, x.p, o.p, 1, 16, 2.f, 0) == cudaErrorInvalidValue, "lora pass without rem");
    CHECK(op_loop_lora_a(x.p, x.p, part.p, 1, 18, 0) == cudaErrorInvalidValue, "lora K not a multiple of 4");
    CHECK(op_loop_gemm(x.p + 1, m.p, o.p, 1, 16, 4, 0) == cudaErrorInvalidValue, "gemm misaligned x");
    CHECK(op_loop_cd(x.p, m.p, o.p, 0, 0.1f, 0) == cudaErrorInvalidValue, "cd T=0");
    CU(cudaDeviceSynchronize());
  }
}

int main(int argc, char ** argv) {
  const std::string root = argc > 1 ? argv[1] : "/tmp/loop_ops_dump";
  int dev = 0;
  CU(cudaGetDevice(&dev));
  cudaDeviceProp pr;
  CU(cudaGetDeviceProperties(&pr, dev));
  std::printf("device %s sm_%d%d\n", pr.name, pr.major, pr.minor);
  test_gemm();
  for (const char * n : {"v3.1", "v3"}) run_adapter(n, root);
  std::printf("loop_ops_test: %d checks, %d failed -> %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
