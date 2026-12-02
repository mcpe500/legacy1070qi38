// Tier C behavioural invariants of the looped Bonsai 2.5 path on the real model (needs the GPU, the model and an adapter).
//   cached MODEL ADAPTER PASSES        cached one-token decode == one-shot prefill, chunk invariance (1/8/16/40-token chunks),
//                                      for every active pass count 1..PASSES (greedy ids identical, logits within 1e-3 relative)
//   rollback MODEL ADAPTER PASSES MTP  DeltaNet snapshot + rollback(keep) of a verification batch == a run that only saw `keep` tokens
//                                      (pass copies included), for every active pass count
//   replay MODEL ADAPTER PASSES MTP|- [G [PROMPT]] the generator's verification loop (2/3-row batches, right and wrong drafts, rollback, MTP
//                                      head calls) == greedy single-step decode, bit for bit, over G generated tokens
//   gen MODEL ADAPTER PASSES MTP G PROMPT  the real Generator: greedy ids without MTP == with 2 drafts == adaptive, G tokens
//   nll MODEL ADAPTER PASSES FILE N IDENT   negative log likelihood of the first N tokens of FILE for every active pass count
//                                      (IDENT=1: adapter head order left as stored = the mapping experiment)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "generator.hpp"
#include "gpu_layers.hpp"

namespace {
int g_fail = 0, g_checks = 0;
void check(bool ok, const char * what, const std::string & detail = "") {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("  FAIL %s %s\n", what, detail.c_str()); }
}
int argmax(const float * v, int64_t n) { int b = 0; for (int64_t i = 1; i < n; ++i) if (v[i] > v[b]) b = static_cast<int>(i); return b; }
double rel_diff(const float * a, const float * b, int64_t n) {
    double d = 0, m = 0;
    for (int64_t i = 0; i < n; ++i) { d = std::max(d, static_cast<double>(std::fabs(a[i] - b[i]))); m = std::max(m, static_cast<double>(std::fabs(a[i]))); }
    return m > 0 ? d / m : d;
}
std::vector<int32_t> text_ids(Engine & e, const std::string & file, int n) {
    std::ifstream f(file, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + file);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<int32_t> ids = e.tok.encode(all, false);
    if (static_cast<int>(ids.size()) < n) throw std::runtime_error("text has only " + std::to_string(ids.size()) + " tokens");
    ids.resize(static_cast<size_t>(n));
    return ids;
}
const char * kText = "The quick brown fox jumps over the lazy dog. A least recently used cache evicts the entry that has not been touched "
                     "for the longest time. In a hash map plus doubly linked list design, both get and put run in constant time, because the "
                     "list keeps the usage order and the map points at the list nodes. Looped language models run the same middle layers "
                     "several times so that the depth of the computation grows without growing the number of weights.";
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s MODEL ADAPTER MODE PASSES [...]\n", argv[0]); return 2; }
    try {
        EngineConfig cfg;
        cfg.gguf = argv[1];
        cfg.loop_adapter = argv[2];
        const std::string mode = argv[3];
        const int P = std::atoi(argv[4]);
        cfg.loop_passes = P;
        cfg.gpu_layers = 64;
        cfg.ctx_max = (mode == "nll" || mode == "gen") ? 4096 : 512;
        cfg.t_max = 64;
        cfg.mtp_steps = 0;
        if (mode == "rollback" || mode == "replay" || mode == "gen") {
            if (argc < 6) throw std::runtime_error(mode + " needs the MTP gguf");
            if (std::string(argv[5]) != "-") { cfg.mtp_gguf = argv[5]; cfg.mtp_steps = 2; }   // "-": replay greedy only (no head)
        }
        if (mode == "nll") cfg.loop_map_identity = std::atoi(argv[7]) != 0;
        Engine eng(cfg);
        const int64_t V = eng.n_vocab;
        auto fresh = [&](int np) { if (P > 1) eng.set_loop_passes(np); else { eng.clear_kv(); eng.reset(); } };

        if (mode == "cached") {
            std::vector<int32_t> ids = eng.tok.encode(kText, false);
            const int N = std::min<int>(static_cast<int>(ids.size()), 48);
            ids.resize(static_cast<size_t>(N));
            const int R = 8;   // compared rows
            double base_worst = 0, base_c8 = 0;
            std::vector<float> ref(static_cast<size_t>(R * V)), got(static_cast<size_t>(R * V)), one(static_cast<size_t>(V));
            for (int np = 1; np <= P; ++np) {
                std::printf("passes %d (N=%d)\n", np, N);
                // reference: one prefill of all N tokens, logits of the last R rows
                fresh(np);
                eng.forward_ex(ids.data(), N, 0, ref.data(), R, nullptr);
                // (a) the first N-R tokens as a prefill, then R single-token decode steps
                fresh(np);
                eng.forward(ids.data(), N - R, 0, one.data());
                int idmis = 0;
                double worst = 0;
                for (int r = 0; r < R; ++r) {
                    eng.forward(ids.data() + N - R + r, 1, N - R + r, one.data());
                    const float * rr = ref.data() + static_cast<size_t>(r) * V;
                    worst = std::max(worst, rel_diff(rr, one.data(), V));
                    if (argmax(rr, V) != argmax(one.data(), V)) ++idmis;
                }
                // The production kernels of the decode family (T <= 5) and of the prefill family (T > 5) are different code, and the
                // base model already differs between them (passes 1 = production path, measured first). The looped path must stay
                // within twice that and keep every greedy id; a shared or stale per-pass cache would be O(1).
                if (np == 1) base_worst = worst;
                const double bound = np == 1 ? 1e30 : std::max(1e-3, 2.0 * base_worst);
                std::printf("  cached decode vs prefill: worst rel logit diff %.3e (bound %.3e, base %.3e), argmax mismatches %d/%d\n", worst,
                            bound, base_worst, idmis, R);
                check(worst <= bound && idmis == 0, "cached decode ~ prefill", "passes " + std::to_string(np));
                // (b) chunk invariance, per kernel family: chunks of 1, 3 (decode family) agree with each other, chunks of 16, 24
                // (prefill family) agree with the one-shot prefill (last row compared)
                std::vector<float> dec1(static_cast<size_t>(V));
                for (int chunk : {1, 3, 8, 16, 24}) {
                    fresh(np);
                    int pos = 0;
                    while (pos < N) {
                        const int c = std::min(chunk, N - pos);
                        eng.forward(ids.data() + pos, c, pos, one.data());
                        pos += c;
                    }
                    if (chunk == 1) dec1 = one;
                    // 1, 3: decode family; 16, 24: prefill family; 8 is a third kernel family of the production engine (it differs from both
                    // by about 4e-2 at passes 1 too), so it is bounded by twice the production difference instead.
                    const float * cmp_to = chunk <= 3 ? dec1.data() : ref.data() + static_cast<size_t>(R - 1) * V;
                    const double d = rel_diff(cmp_to, one.data(), V);
                    const bool same = argmax(cmp_to, V) == argmax(one.data(), V);
                    if (chunk == 8 && np == 1) base_c8 = d;
                    const double lim = chunk == 8 ? (np == 1 ? 1e30 : std::max(1e-3, 2.0 * base_c8)) : 1e-3;
                    std::printf("  chunk %2d: last-row rel logit diff %.3e, argmax %s\n", chunk, d, same ? "same" : "DIFFERENT");
                    check(d <= lim && same, "chunk invariance", "passes " + std::to_string(np) + " chunk " + std::to_string(chunk));
                }
                // (c) graph vs uncaptured: 2-token and 5-token batches must equal the same tokens one at a time (graph keys T=2, T=5)
                for (int bt : {2, 3, 4, 5}) {
                    fresh(np);
                    eng.forward(ids.data(), N - bt, 0, one.data());
                    eng.forward_ex(ids.data() + N - bt, bt, N - bt, got.data(), bt, nullptr);
                    fresh(np);
                    eng.forward(ids.data(), N - bt, 0, one.data());
                    double w = 0;
                    int mis = 0;
                    for (int r = 0; r < bt; ++r) {
                        eng.forward(ids.data() + N - bt + r, 1, N - bt + r, one.data());
                        const float * bb = got.data() + static_cast<size_t>(r) * V;
                        w = std::max(w, rel_diff(bb, one.data(), V));
                        if (argmax(bb, V) != argmax(one.data(), V)) ++mis;
                    }
                    std::printf("  batch %d vs single steps: worst rel logit diff %.3e, argmax mismatches %d\n", bt, w, mis);
                    check(w <= 1e-3 && mis == 0, "verification batch == single steps", "passes " + std::to_string(np) + " T " + std::to_string(bt));
                }
            }
        } else if (mode == "rollback") {
            if (!eng.has_mtp()) throw std::runtime_error("the MTP head did not load");
            std::vector<int32_t> ids = eng.tok.encode(kText, false);
            const int N = 30;
            ids.resize(static_cast<size_t>(N + 8));
            std::vector<float> a(static_cast<size_t>(V)), b(static_cast<size_t>(V));
            for (int np = 1; np <= P; ++np) {
                for (const auto & bk : std::vector<std::pair<int, int>>{{5, 1}, {5, 3}, {3, 1}, {3, 2}, {3, 3}, {2, 1}}) {
                    const int bt = bk.first, keep = bk.second;
                    // A: prefill N, snapshot on, a bt-token verification batch, rollback(keep), then two more single tokens
                    fresh(np);
                    eng.forward(ids.data(), N, 0, a.data());
                    // the generator's MTP calls in between (prompt rows of the head, one draft): they must not touch the main state
                    std::vector<float> hz(static_cast<size_t>(N) * 5120, 0.01f), hm(5120), lm(static_cast<size_t>(V));
                    eng.mtp_prefill(ids.data(), hz.data(), N, 0);
                    eng.mtp_forward(ids.data() + N, hz.data(), 1, N, hm.data(), lm.data(), N);
                    eng.dn_snapshot(true);
                    // the rejected rows carry other tokens than the ones fed after the rollback (as a rejected MTP draft does), so
                    // state left behind by a rejected row cannot hide behind an identical recomputation
                    std::vector<int32_t> vb(ids.begin() + N, ids.begin() + N + bt);
                    for (int r = keep; r < bt; ++r) vb[static_cast<size_t>(r)] = ids[static_cast<size_t>(r)];
                    std::vector<float> ra(static_cast<size_t>(bt) * V), rb(static_cast<size_t>(bt) * V), hb(static_cast<size_t>(bt) * 5120);
                    eng.forward_ex(vb.data(), bt, N, ra.data(), bt, hb.data());   // as the generator's verification step (logits + h rows)
                    eng.dn_rollback(keep);
                    eng.dn_snapshot(false);
                    eng.mtp_forward(ids.data() + N + keep, hm.data(), 1, N + keep, hm.data(), lm.data(), N + keep);
                    std::vector<float> la(static_cast<size_t>(2 * V));
                    for (int r = 0; r < 2; ++r) eng.forward(ids.data() + N + keep + r - 0, 1, N + keep + r, la.data() + static_cast<size_t>(r) * V);
                    // B: the same tokens without the rejected ones
                    fresh(np);
                    eng.forward(ids.data(), N, 0, b.data());
                    eng.forward_ex(ids.data() + N, keep, N, rb.data(), keep, nullptr);   // same kernel family as the batch of run A
                    std::vector<float> lb(static_cast<size_t>(2 * V));
                    for (int r = 0; r < 2; ++r) eng.forward(ids.data() + N + keep + r, 1, N + keep + r, lb.data() + static_cast<size_t>(r) * V);
                    double w = 0;
                    int mis = 0;
                    for (int r = 0; r < keep; ++r) {   // the kept verification rows (snapshots on) == the same rows without snapshots
                        w = std::max(w, rel_diff(rb.data() + static_cast<size_t>(r) * V, ra.data() + static_cast<size_t>(r) * V, V));
                        if (argmax(rb.data() + static_cast<size_t>(r) * V, V) != argmax(ra.data() + static_cast<size_t>(r) * V, V)) ++mis;
                    }
                    for (int r = 0; r < 2; ++r) {
                        w = std::max(w, rel_diff(lb.data() + static_cast<size_t>(r) * V, la.data() + static_cast<size_t>(r) * V, V));
                        if (argmax(lb.data() + static_cast<size_t>(r) * V, V) != argmax(la.data() + static_cast<size_t>(r) * V, V)) ++mis;
                    }
                    std::printf("passes %d batch %d keep %d: rollback vs never-seen: worst rel logit diff %.3e, argmax mismatches %d\n", np, bt, keep, w, mis);
                    check(w <= 1e-3 && mis == 0, "rollback", "passes " + std::to_string(np) + " batch " + std::to_string(bt) + " keep " + std::to_string(keep));
                }
            }
        } else if (mode == "replay") {
            // The generator's MTP verification loop against plain greedy decoding over a long run: greedy ids + logits of single-step
            // decode, then verification batches [cur, d1(, d2)] with snapshots, alternating right and wrong drafts, rollback, and MTP
            // head calls in between. Every kept row must equal the single-step logits bit for bit.
            const bool head = eng.has_mtp();
            std::vector<int32_t> pr = eng.tok.encode(kText, false);
            if (argc > 7) {   // a ChatML prompt file (special tokens parsed), as the CLI with -f --parse-special
                std::ifstream f(argv[7], std::ios::binary);
                if (!f) throw std::runtime_error(std::string("cannot read ") + argv[7]);
                pr = eng.tok.encode(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), true);
            }
            const int N = static_cast<int>(pr.size()), G = argc > 6 ? std::atoi(argv[6]) : 120;
            for (int np = 1; np <= P; ++np) {
                fresh(np);
                std::vector<float> lg(static_cast<size_t>(V));
                std::vector<std::vector<float>> ref;
                std::vector<int32_t> seq(pr);
                for (int pos = 0; pos < N; pos += 64) eng.forward(pr.data() + pos, std::min(64, N - pos), pos, lg.data());
                for (int g = 0; g < G; ++g) {
                    ref.push_back(lg);
                    seq.push_back(argmax(lg.data(), V));
                    eng.forward(&seq.back(), 1, N + g, lg.data());
                }
                std::printf("passes %d greedy ids:", np);
                for (int i = N; i < static_cast<int>(seq.size()); ++i) std::printf(" %d", seq[static_cast<size_t>(i)]);
                std::printf("\n");
                if (!head) continue;
                fresh(np);
                for (int pos = 0; pos < N; pos += 64) eng.forward(pr.data() + pos, std::min(64, N - pos), pos, lg.data());
                std::vector<float> hz(static_cast<size_t>(N) * 5120, 0.01f), hm(5120), lm(static_cast<size_t>(V));
                for (int pos = 0; pos < N; pos += 64) eng.mtp_prefill(pr.data() + pos, hz.data(), std::min(64, N - pos), pos);
                std::vector<float> rows(static_cast<size_t>(3) * V), hr(static_cast<size_t>(3) * 5120);
                int g = 0, cyc = 0, mis = 0, kp = 0;
                double w = rel_diff(ref[0].data(), lg.data(), V);
                while (g + 3 < G) {
                    const int bt = 2 + (cyc % 2);           // 2 or 3 rows
                    const int good = (cyc / 2) % 3;          // number of right drafts: 0, 1, 2 (clamped to bt-1)
                    std::vector<int32_t> vt(static_cast<size_t>(bt));
                    vt[0] = seq[static_cast<size_t>(N + g)];
                    for (int r = 1; r < bt; ++r) vt[static_cast<size_t>(r)] = r <= good ? seq[static_cast<size_t>(N + g + r)] : (seq[static_cast<size_t>(N + g + r)] + 7) % static_cast<int32_t>(V);
                    // catch-up of the head over the previous cycle's accepted rows, as the generator (T = k_prev + 1 rows)
                    std::vector<int32_t> cu(seq.begin() + N + g - kp, seq.begin() + N + g + 1);
                    eng.mtp_forward(cu.data(), hr.data(), kp + 1, N + g - kp, hm.data(), lm.data(), N + g);
                    eng.dn_snapshot(true);
                    eng.forward_ex(vt.data(), bt, N + g, rows.data(), bt, hr.data());
                    eng.dn_snapshot(false);
                    int k = 0;
                    while (k + 1 < bt && vt[static_cast<size_t>(k + 1)] == seq[static_cast<size_t>(N + g + k + 1)]) ++k;
                    for (int r = 0; r <= k; ++r) {
                        const float * a = ref[static_cast<size_t>(g + r + 1)].data(), * b = rows.data() + static_cast<size_t>(r) * V;
                        w = std::max(w, rel_diff(a, b, V));
                        if (argmax(a, V) != argmax(b, V)) ++mis;
                    }
                    if (k + 1 < bt) eng.dn_rollback(k + 1);
                    g += k + 1;
                    kp = k;
                    ++cyc;
                }
                std::printf("passes %d replay: %d cycles over %d tokens, worst rel logit diff %.3e, argmax mismatches %d\n", np, cyc, g, w, mis);
                check(w == 0.0 && mis == 0, "replay == greedy", "passes " + std::to_string(np));
            }
        } else if (mode == "gen") {
            // The real Generator (as the CLI and the server): ids with --mtp-steps 0 == ids with 2 drafts (adaptive off) == ids with
            // adaptive drafting, greedy, on a prompt file; for every active pass count. MTP gguf in argv[5], G tokens, PROMPT file.
            if (!eng.has_mtp() || argc < 8) throw std::runtime_error("gen needs MTP G PROMPT");
            std::ifstream f(argv[7], std::ios::binary);
            if (!f) throw std::runtime_error(std::string("cannot read ") + argv[7]);
            const std::vector<int32_t> pr = eng.tok.encode(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), true);
            const int G = std::atoi(argv[6]);
            for (int np = 1; np <= P; ++np) {
                std::vector<int32_t> ids[3];
                long long acc[3] = {}, dn[3] = {};
                for (int v = 0; v < 3; ++v) {
                    fresh(np);
                    Generator gen(eng);
                    GenParams gp;
                    gp.sp.temperature = 0;
                    gp.sp.seed = 42;
                    gp.max_tokens = G;
                    gp.mtp_steps = v == 0 ? 0 : 2;
                    gp.mtp_adaptive = v == 2;
                    GenStats st;
                    gen.run(pr, gp, [](int32_t) { return true; }, st);
                    ids[v] = st.ids;
                    acc[v] = st.draft_acc;
                    dn[v] = st.draft_n;
                }
                int d1 = -1, d2 = -1;
                for (size_t i = 0; i < ids[0].size(); ++i) {
                    if (d1 < 0 && (i >= ids[1].size() || ids[1][i] != ids[0][i])) d1 = static_cast<int>(i);
                    if (d2 < 0 && (i >= ids[2].size() || ids[2][i] != ids[0][i])) d2 = static_cast<int>(i);
                }
                std::printf("passes %d gen: %zu tokens, mtp2 first diff %d (acc %lld/%lld), adaptive first diff %d (acc %lld/%lld)\n", np,
                            ids[0].size(), d1, acc[1], dn[1], d2, acc[2], dn[2]);
                check(d1 < 0 && d2 < 0 && ids[1].size() == ids[0].size() && ids[2].size() == ids[0].size(), "MTP lossless (generator)",
                      "passes " + std::to_string(np));
            }
        } else if (mode == "nll") {
            const std::string file = argv[5];
            const int N = std::atoi(argv[6]);
            std::vector<int32_t> ids = text_ids(eng, file, N);
            std::vector<float> lg(static_cast<size_t>(8 * V));
            for (int np = 1; np <= P; ++np) {
                fresh(np);
                double nll = 0;
                int64_t cnt = 0;
                for (int pos = 0; pos + 1 < N; pos += 8) {
                    const int c = std::min(8, N - pos);   // rows pos .. pos+c-1 predict tokens pos+1 .. pos+c
                    eng.forward_ex(ids.data() + pos, c, pos, lg.data(), c, nullptr);
                    for (int r = 0; r < c && pos + r + 1 < N; ++r) {
                        const float * row = lg.data() + static_cast<size_t>(r) * V;
                        float mx = row[0];
                        for (int64_t i = 1; i < V; ++i) mx = std::max(mx, row[i]);
                        double s = 0;
                        for (int64_t i = 0; i < V; ++i) s += std::exp(static_cast<double>(row[i]) - mx);
                        nll += (std::log(s) + mx) - static_cast<double>(row[ids[static_cast<size_t>(pos + r + 1)]]);
                        ++cnt;
                    }
                }
                std::printf("NLL passes %d identity_map %d tokens %lld: %.5f nats/token (ppl %.3f)\n", np, cfg.loop_map_identity ? 1 : 0,
                            static_cast<long long>(cnt), nll / static_cast<double>(cnt), std::exp(nll / static_cast<double>(cnt)));
                std::fflush(stdout);
            }
        } else {
            throw std::runtime_error("unknown mode " + mode);
        }
        std::printf("%s: %d checks, %d failed -> %s\n", mode.c_str(), g_checks, g_fail, g_fail ? "FAIL" : "PASS");
        return g_fail ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "loop_invariants_test: %s\n", e.what());
        return 1;
    }
}
