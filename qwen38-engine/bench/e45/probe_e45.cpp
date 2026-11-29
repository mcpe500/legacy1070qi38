// E45 probe (exp45 copy only, links the debug hooks of the exp45 gpu_layers.cu). Real Bonsai 2.5 27B decode at ~102K context, restored
// from a --state-save file, teacher-forced on the greedy ids of a baseline run. Per decode step it measures:
//   timing   : forward(T=1) wall time without CUDA graph, and forward(T=2..5) (verification batch cost) with the DeltaNet state
//              restored afterwards (save_state(0) / load_state(0))
//   area C   : post-SwiGLU activations of every layer (64 x 17408): |a| < 1e-2 / 1e-3 of max, neurons droppable keeping 99 % / 99.9 %
//              of the L2 energy, and the fraction of aligned 128- and 1024-neuron blocks that are droppable as a whole (the down_proj
//              activations are Hadamard-rotated in blocks of 1024 before the GEMV, so only whole 1024-blocks map to skippable bytes)
//   area D   : residual stream after every layer (tap): relative update ||x_l - x_{l-1}|| / ||x_{l-1}|| and cosine; then self-speculative
//              drafts with S layers skipped (S = 4, 8, 16, the layers with the smallest update): top-1 agreement with the full model
//              and the draft time
//   area A   : on a few steps, the q / K / V of every attention layer: exact softmax over all positions vs reading only the top f pages
//              (page 16 / 64 tokens, f = 5 / 10 / 20 %), chosen by the oracle (true page mass of the 6 heads of the KV group) and by the
//              Quest bound (per-page channel min/max), always keeping the first and the last 2 pages: captured mass and the relative
//              error of the attention output
// Usage: probe_e45 -m MODEL --state FILE --cont FILE --ref OUT.txt [--steps 64] [--attn-steps 4]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "engine.hpp"
#include "generator.hpp"
#include "iso3_ref.hpp"

extern uint64_t g_dbg_skip;
extern void (*g_dbg_ffn)(int il, const float * fg_dev, int n);
extern void (*g_dbg_attn)(int il, const float * q_dev, const uint8_t * k_dev, const uint8_t * v_dev, int n_pos);

namespace {
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }
constexpr int kFFN = 17408, kH = 5120, NH = 24, NKV = 4, HD = 256;

// ---------------------------------------------------------------- area C accumulators
struct CStat { double n = 0, lt2 = 0, lt3 = 0, drop99 = 0, drop999 = 0, b128_99 = 0, b128_999 = 0, b1024_99 = 0, b1024_999 = 0, cnt = 0; };
std::vector<CStat> g_c(64);
std::vector<float> g_fg(kFFN);
void ffn_hook(int il, const float * dev, int n) {
    if (n != kFFN) return;
    cudaMemcpy(g_fg.data(), dev, sizeof(float) * kFFN, cudaMemcpyDeviceToHost);
    CStat & c = g_c[il];
    float mx = 0; double e = 0;
    for (float v : g_fg) { mx = std::max(mx, std::fabs(v)); e += static_cast<double>(v) * v; }
    std::vector<float> a(kFFN);
    for (int i = 0; i < kFFN; ++i) a[i] = std::fabs(g_fg[i]);
    for (float v : a) { c.lt2 += v < 1e-2f * mx; c.lt3 += v < 1e-3f * mx; }
    std::vector<float> s = a;
    std::sort(s.begin(), s.end());   // ascending: drop the smallest first
    auto thr_for = [&](double keep) {   // largest |a| that can be dropped while keeping `keep` of the energy
        double dropped = 0; float t = -1; int k = 0;
        for (; k < kFFN; ++k) { const double v2 = static_cast<double>(s[k]) * s[k]; if (dropped + v2 > (1 - keep) * e) break; dropped += v2; t = s[k]; }
        return std::make_pair(t, k);
    };
    const auto t99 = thr_for(0.99), t999 = thr_for(0.999);
    c.drop99 += static_cast<double>(t99.second) / kFFN; c.drop999 += static_cast<double>(t999.second) / kFFN;
    auto blocks = [&](int B, float t) {
        int nb = 0, dead = 0;
        for (int b0 = 0; b0 + B <= kFFN; b0 += B, ++nb) { bool all = true; for (int i = b0; i < b0 + B && all; ++i) all = a[i] <= t; dead += all; }
        return static_cast<double>(dead) / nb;
    };
    c.b128_99 += blocks(128, t99.first); c.b128_999 += blocks(128, t999.first);
    c.b1024_99 += blocks(1024, t99.first); c.b1024_999 += blocks(1024, t999.first);
    c.n += kFFN; c.cnt += 1;
}

// ---------------------------------------------------------------- area A
bool g_attn_on = false;
struct AStat { double mass = 0, err = 0, err_max = 0, n = 0; };
// [page size idx][fraction idx][oracle 0 / quest 1]
AStat g_a[2][3][2];
const int kPages[2] = {16, 64};
const double kFrac[3] = {0.05, 0.10, 0.20};
std::vector<uint8_t> g_kb, g_vb;
std::vector<float> g_K, g_V;
void attn_hook(int il, const float * qd, const uint8_t * kd, const uint8_t * vd, int n) {
    if (!g_attn_on) return;
    std::vector<float> q(NH * HD);
    cudaMemcpy(q.data(), qd, sizeof(float) * NH * HD, cudaMemcpyDeviceToHost);
    g_kb.resize(static_cast<size_t>(n) * 400); g_vb.resize(g_kb.size());
    cudaMemcpy(g_kb.data(), kd, g_kb.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(g_vb.data(), vd, g_vb.size(), cudaMemcpyDeviceToHost);
    g_K.resize(static_cast<size_t>(n) * NKV * HD); g_V.resize(g_K.size());
    for (size_t b = 0; b < static_cast<size_t>(n) * 8; ++b) {
        iso3_dequantize_block_ref(g_kb.data() + b * 50, g_K.data() + b * 128);
        iso3_dequantize_block_ref(g_vb.data() + b * 50, g_V.data() + b * 128);
    }
    const double scale = 1.0 / 16.0;
    std::vector<double> sc(static_cast<size_t>(n) * 6), p(sc.size());
    for (int g = 0; g < NKV; ++g) {
        // exact softmax of the 6 heads of the group
        std::vector<double> o_ref(6 * HD, 0.0);
        for (int hh = 0; hh < 6; ++hh) {
            const float * qh = q.data() + (g * 6 + hh) * HD;
            double mx = -1e300;
            for (int j = 0; j < n; ++j) {
                const float * k = g_K.data() + (static_cast<size_t>(j) * NKV + g) * HD;
                double s = 0; for (int d = 0; d < HD; ++d) s += static_cast<double>(qh[d]) * k[d];
                sc[static_cast<size_t>(j) * 6 + hh] = s * scale; mx = std::max(mx, s * scale);
            }
            double sum = 0;
            for (int j = 0; j < n; ++j) { const double e = std::exp(sc[static_cast<size_t>(j) * 6 + hh] - mx); p[static_cast<size_t>(j) * 6 + hh] = e; sum += e; }
            for (int j = 0; j < n; ++j) p[static_cast<size_t>(j) * 6 + hh] /= sum;
            for (int j = 0; j < n; ++j) {
                const float * v = g_V.data() + (static_cast<size_t>(j) * NKV + g) * HD; const double w = p[static_cast<size_t>(j) * 6 + hh];
                for (int d = 0; d < HD; ++d) o_ref[hh * HD + d] += w * v[d];
            }
        }
        for (int pi = 0; pi < 2; ++pi) {
            const int P = kPages[pi], np = (n + P - 1) / P;
            std::vector<double> orc(np, 0.0), qub(np, -1e300);
            for (int j = 0; j < n; ++j) for (int hh = 0; hh < 6; ++hh) orc[j / P] += p[static_cast<size_t>(j) * 6 + hh];
            for (int pg = 0; pg < np; ++pg) {   // Quest bound: sum_d max(q_d min_d, q_d max_d), max over the 6 heads
                std::vector<float> mn(HD, 1e30f), mxv(HD, -1e30f);
                for (int j = pg * P; j < std::min(n, pg * P + P); ++j) {
                    const float * k = g_K.data() + (static_cast<size_t>(j) * NKV + g) * HD;
                    for (int d = 0; d < HD; ++d) { mn[d] = std::min(mn[d], k[d]); mxv[d] = std::max(mxv[d], k[d]); }
                }
                for (int hh = 0; hh < 6; ++hh) {
                    const float * qh = q.data() + (g * 6 + hh) * HD;
                    double u = 0; for (int d = 0; d < HD; ++d) u += std::max(static_cast<double>(qh[d]) * mn[d], static_cast<double>(qh[d]) * mxv[d]);
                    qub[pg] = std::max(qub[pg], u);
                }
            }
            for (int fi = 0; fi < 3; ++fi) {
                const int budget = std::max(3, static_cast<int>(std::ceil(kFrac[fi] * np)));
                for (int m = 0; m < 2; ++m) {
                    const std::vector<double> & key = m == 0 ? orc : qub;
                    std::vector<int> idx(np); std::iota(idx.begin(), idx.end(), 0);
                    std::vector<char> sel(np, 0);
                    sel[0] = 1; sel[np - 1] = 1; if (np > 1) sel[np - 2] = 1;
                    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return key[a] > key[b]; });
                    int have = std::count(sel.begin(), sel.end(), 1);
                    for (int t = 0; t < np && have < budget; ++t) if (!sel[idx[t]]) { sel[idx[t]] = 1; ++have; }
                    for (int hh = 0; hh < 6; ++hh) {
                        double ms = 0; std::vector<double> o(HD, 0.0);
                        for (int j = 0; j < n; ++j) if (sel[j / P]) {
                            const double w = p[static_cast<size_t>(j) * 6 + hh]; ms += w;
                            const float * v = g_V.data() + (static_cast<size_t>(j) * NKV + g) * HD;
                            for (int d = 0; d < HD; ++d) o[d] += w * v[d];
                        }
                        double en = 0, er = 0;
                        for (int d = 0; d < HD; ++d) { const double od = o[d] / ms; er += (od - o_ref[hh * HD + d]) * (od - o_ref[hh * HD + d]); en += o_ref[hh * HD + d] * o_ref[hh * HD + d]; }
                        const double rel = std::sqrt(er / std::max(en, 1e-300));
                        AStat & st = g_a[pi][fi][m];
                        st.mass += ms; st.err += rel; st.err_max = std::max(st.err_max, rel); st.n += 1;
                    }
                }
            }
        }
    }
    (void)il;
}

std::vector<int> read_ids(const std::string & path) {   // the "ids":[...] array of the engine JSON line
    std::ifstream f(path);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t a = s.rfind("\"ids\":[");
    std::vector<int> ids;
    if (a == std::string::npos) return ids;
    size_t i = a + 7;
    while (i < s.size() && s[i] != ']') { ids.push_back(std::atoi(s.c_str() + i)); while (i < s.size() && s[i] != ',' && s[i] != ']') ++i; if (s[i] == ',') ++i; }
    return ids;
}
int argmax(const float * v, int n) { int b = 0; for (int i = 1; i < n; ++i) if (v[i] > v[b]) b = i; return b; }
}  // namespace

int main(int argc, char ** argv) {
    std::string model, state, cont, ref;
    int M = 64, attn_steps = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "-m") model = next(); else if (a == "--state") state = next(); else if (a == "--cont") cont = next();
        else if (a == "--ref") ref = next(); else if (a == "--steps") M = std::atoi(next().c_str()); else if (a == "--attn-steps") attn_steps = std::atoi(next().c_str());
    }
    EngineConfig cfg;
    cfg.gguf = model; cfg.ctx_max = 102400; cfg.gpu_layers = -1; cfg.mtp_steps = 0; cfg.cuda_graph = false;
    Engine eng(cfg);
    Generator gen(eng);
    const size_t sb = gen.load_state(state);
    const std::vector<int32_t> cached = gen.cached();
    std::ifstream cf(cont, std::ios::binary);
    const std::string ctext((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    const std::vector<int32_t> ct = eng.tok.encode(ctext, true);
    const std::vector<int> rid = read_ids(ref);
    const int V = eng.n_vocab;
    std::printf("state %s: %zu tokens (%.1f MiB), continuation %zu tokens, reference ids %zu, vocab %d\n", state.c_str(), cached.size(),
                sb / 1048576.0, ct.size(), rid.size(), V);
    if (static_cast<int>(rid.size()) < M + 1) { std::fprintf(stderr, "need %d reference ids\n", M + 1); return 2; }
    std::vector<float> lg(V), lgd(V), lgv(static_cast<size_t>(5) * V);
    int pos = static_cast<int>(cached.size());
    eng.forward(ct.data(), static_cast<int>(ct.size()), pos, lg.data());
    pos += static_cast<int>(ct.size());
    const int first = argmax(lg.data(), V);
    std::printf("first token after the continuation: %d (reference %d) %s\n", first, rid[0], first == rid[0] ? "MATCH" : "DIFFER");

    std::vector<uint8_t> dn;   // DeltaNet state backup (save_state(0): conv + recurrent state of every DeltaNet layer)
    auto backup = [&] { dn.clear(); eng.save_state(0, [&](const void * p, size_t b) { const uint8_t * c = static_cast<const uint8_t *>(p); dn.insert(dn.end(), c, c + b); }); };
    auto restore = [&] { size_t off = 0; eng.load_state(0, [&](void * p, size_t b) { std::memcpy(p, dn.data() + off, b); off += b; }); };

    // area D accumulators
    std::vector<double> rel(64, 0), cosv(64, 0);
    std::vector<float> prev(kH), cur(kH);
    int taps = 0;
    eng.tap = [&](int il, const float * x, int T) {
        if (T != 1) return;
        std::memcpy(cur.data(), x, sizeof(float) * kH);
        if (il > 0) {
            double d = 0, n0 = 0, dot = 0, n1 = 0;
            for (int i = 0; i < kH; ++i) { const double a = prev[i], b = cur[i]; d += (b - a) * (b - a); n0 += a * a; dot += a * b; n1 += b * b; }
            rel[il] += std::sqrt(d / n0); cosv[il] += dot / std::sqrt(n0 * n1);
        }
        prev.swap(cur);
        if (il == 63) ++taps;
    };
    const int calib = 8;
    std::vector<uint64_t> masks; std::vector<int> mask_s = {4, 8, 16};
    std::vector<int> agree(3, 0), agree_ref(3, 0), nd(3, 0);
    std::vector<double> t_draft(3, 0);
    std::vector<int> dra(3, -1);
    double t_full = 0; int n_full = 0, full_match = 0;
    std::vector<double> t_ver(6, 0); std::vector<int> n_ver(6, 0);
    for (int s = 0; s < M; ++s) {
        const int32_t tok = rid[s];
        if (s == calib) {   // choose the skip masks from the measured per-layer updates (layers 1..62)
            std::vector<int> order; for (int il = 1; il < 63; ++il) order.push_back(il);
            std::sort(order.begin(), order.end(), [&](int a, int b) { return rel[a] < rel[b]; });
            for (int S : mask_s) { uint64_t mk = 0; for (int k = 0; k < S; ++k) mk |= 1ull << order[k]; masks.push_back(mk); }
            std::printf("skip masks (smallest relative update after %d steps):\n", calib);
            for (size_t m = 0; m < masks.size(); ++m) { std::printf("  S=%2d:", mask_s[m]); for (int il = 0; il < 64; ++il) if ((masks[m] >> il) & 1) std::printf(" %d", il); std::printf("\n"); }
        }
        if (s >= calib) {
            auto saved_tap = eng.tap; eng.tap = nullptr;
            for (size_t m = 0; m < masks.size(); ++m) {
                backup();
                g_dbg_skip = masks[m];
                cudaDeviceSynchronize();
                const auto t0 = Clock::now();
                eng.forward(&tok, 1, pos, lgd.data());
                cudaDeviceSynchronize();
                t_draft[m] += secs(t0, Clock::now());
                g_dbg_skip = 0;
                restore();
                const int a = argmax(lgd.data(), V);
                agree_ref[m] += a == rid[s + 1]; ++nd[m];
                dra[m] = a;   // compared with the full model's argmax after the full step
            }
            if (s % 8 == 0) {   // verification batch cost T = 2..5 (positions pos .. pos+T-1), state restored afterwards
                for (int T = 2; T <= 5; ++T) {
                    std::vector<int32_t> tt(rid.begin() + s, rid.begin() + s + T);
                    backup();
                    cudaDeviceSynchronize();
                    const auto t0 = Clock::now();
                    eng.forward(tt.data(), T, pos, lg.data());
                    cudaDeviceSynchronize();
                    t_ver[T] += secs(t0, Clock::now()); ++n_ver[T];
                    restore();
                }
            }
            eng.tap = saved_tap;
        }
        g_dbg_ffn = s < 16 ? ffn_hook : nullptr;
        g_attn_on = s < attn_steps; g_dbg_attn = g_attn_on ? attn_hook : nullptr;
        const bool timed = s >= 16 && s >= attn_steps;
        if (timed) { eng.tap = nullptr; }
        cudaDeviceSynchronize();
        const auto t0 = Clock::now();
        eng.forward(&tok, 1, pos, lg.data());
        cudaDeviceSynchronize();
        if (timed) { t_full += secs(t0, Clock::now()); ++n_full; }
        g_dbg_ffn = nullptr; g_dbg_attn = nullptr;
        const int a = argmax(lg.data(), V);
        full_match += a == rid[s + 1];
        if (s >= calib) for (size_t m = 0; m < masks.size(); ++m) agree[m] += dra[m] == a;
        ++pos;
        if (s == 15) eng.tap = nullptr;   // area D statistics from the first 16 steps
    }
    std::printf("\nteacher-forced steps %d (positions %d .. %d): full-model argmax == reference next id: %d/%d\n", M, pos - M, pos - 1, full_match, M);
    std::printf("timing: forward T=1 without CUDA graph %.2f ms (mean of %d steps)\n", 1e3 * t_full / std::max(1, n_full), n_full);
    for (int T = 2; T <= 5; ++T) if (n_ver[T]) std::printf("timing: forward T=%d (verification batch) %.2f ms\n", T, 1e3 * t_ver[T] / n_ver[T]);
    std::printf("\nAREA D (residual update per layer, mean of %d steps): layer rel_update cosine\n", std::min(M, 16));
    for (int il = 1; il < 64; ++il) std::printf("  L%02d %.4f %.6f%s", il, rel[il] / std::min(M, 16), cosv[il] / std::min(M, 16), il % 4 == 0 ? "\n" : "");
    std::printf("\n");
    for (size_t m = 0; m < masks.size(); ++m)
        std::printf("AREA D self-spec draft, %2d layers skipped: top-1 == full model %d/%d (%.1f %%), == reference %d/%d, draft forward %.2f ms\n", mask_s[m], agree[m], nd[m],
                    100.0 * agree[m] / std::max(1, nd[m]), agree_ref[m], nd[m], 1e3 * t_draft[m] / std::max(1, nd[m]));
    std::printf("\nAREA C (post-SwiGLU activations, mean over 16 steps): layer |a|<1e-2max |a|<1e-3max drop99 drop99.9 blk128@99 blk128@99.9 blk1024@99 blk1024@99.9\n");
    CStat all;
    for (int il = 0; il < 64; ++il) {
        const CStat & c = g_c[il]; if (!c.cnt) continue;
        all.lt2 += c.lt2 / c.n; all.lt3 += c.lt3 / c.n; all.drop99 += c.drop99 / c.cnt; all.drop999 += c.drop999 / c.cnt;
        all.b128_99 += c.b128_99 / c.cnt; all.b128_999 += c.b128_999 / c.cnt; all.b1024_99 += c.b1024_99 / c.cnt; all.b1024_999 += c.b1024_999 / c.cnt; all.cnt += 1;
        if (il % 8 == 0 || il == 63)
            std::printf("  L%02d %.3f %.3f %.3f %.3f %.4f %.4f %.4f %.4f\n", il, c.lt2 / c.n, c.lt3 / c.n, c.drop99 / c.cnt, c.drop999 / c.cnt, c.b128_99 / c.cnt,
                        c.b128_999 / c.cnt, c.b1024_99 / c.cnt, c.b1024_999 / c.cnt);
    }
    if (all.cnt) std::printf("  ALL %.3f %.3f %.3f %.3f %.4f %.4f %.4f %.4f\n", all.lt2 / all.cnt, all.lt3 / all.cnt, all.drop99 / all.cnt, all.drop999 / all.cnt,
                             all.b128_99 / all.cnt, all.b128_999 / all.cnt, all.b1024_99 / all.cnt, all.b1024_999 / all.cnt);
    std::printf("\nAREA A (%d steps x 16 attention layers x 24 heads, positions ~%d): page frac method mass_kept rel_err_mean rel_err_max\n", attn_steps, pos);
    for (int pi = 0; pi < 2; ++pi)
        for (int fi = 0; fi < 3; ++fi)
            for (int m = 0; m < 2; ++m) {
                const AStat & st = g_a[pi][fi][m]; if (!st.n) continue;
                std::printf("  P=%2d f=%.2f %-6s %.4f %.4e %.4e\n", kPages[pi], kFrac[fi], m ? "quest" : "oracle", st.mass / st.n, st.err / st.n, st.err_max);
            }
    return 0;
}
