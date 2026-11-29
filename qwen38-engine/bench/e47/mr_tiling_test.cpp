// E47 CPU-only unit test: index / causality logic of the multi-row verify kernel (attn_i8_mr<TT>) against the per-row decode kernel
// (attn_i8<0>, which the T = 1 decode and the verify rows use today). The integer expressions are copied verbatim from the kernels.
// For every T = 2..5, slice count nsl and a dense set of pos0 values (all of 0..20000, then every position near the chunk
// boundaries up to 131072), it checks per (row, slice):
//   1. the tiles the row consumes in attn_i8_mr (union walk + membership + FULL / partial choice) are exactly the production list;
//   2. every position a row reads (K score positions j < je, V positions p < nv) was decoded into the shared tile (j < jeU);
//   3. causality: a row never consumes a position >= its own n = pos0 + t + 1;
//   4. the slices of a row cover [0, n) exactly once (no gap, no overlap);
//   5. the shared-norm index of a masked lane stays inside the tile (0 .. 15);
// and reports how often the rows of one block have different chunks (union larger than one row's range) and the decode overhead.
// Build: g++ -O2 -std=c++17 bench/e47/mr_tiling_test.cpp -o build_exp/mr_tiling_test      Exit 0 only if every check passes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

struct Tile { int j0; bool full; };

static void bounds(int n, int nsl, int sl, int & js, int & je) {   // attn_i8 / attn_i8_mr
    const int chunk = ((n + nsl - 1) / nsl + 15) / 16 * 16;
    js = std::min(n, sl * chunk);
    je = std::min(n, js + chunk);
}
static std::vector<Tile> prod_tiles(int js, int je) {   // attn_i8<0>: for (j0 = js; j0 + 16 <= je; ...) FULL; if (j0 < je) partial
    std::vector<Tile> v;
    int j0 = js;
    for (; j0 + 16 <= je; j0 += 16) v.push_back({j0, true});
    if (j0 < je) v.push_back({j0, false});
    return v;
}

int main() {
    long long checks = 0, fails = 0, blocks = 0, straddle = 0, dec_pos = 0, need_pos = 0;
    std::vector<int> pos_list;
    for (int p = 0; p <= 20000; ++p) pos_list.push_back(p);
    for (int nsl : {56, 48, 40, 100}) {
        for (int k = 1; k * 16 * nsl < 131072 + 64 * nsl; ++k) {   // n crosses 16 k * nsl: the chunk changes
            const int b = 16 * k * nsl;
            for (int d = -6; d <= 6; ++d) if (b + d >= 0 && b + d < 131072) pos_list.push_back(b + d);
        }
        for (int p = 20000; p < 131072 - 8; p += 997) pos_list.push_back(p);
    }
    std::sort(pos_list.begin(), pos_list.end());
    pos_list.erase(std::unique(pos_list.begin(), pos_list.end()), pos_list.end());
    for (int nsl : {56, 48, 40, 100}) {
        for (int TT = 2; TT <= 5; ++TT) {
            for (int pos0 : pos_list) {
                if (pos0 + TT > 131072) continue;
                std::vector<std::vector<std::pair<int, int>>> cover(TT);
                for (int sl = 0; sl < nsl; ++sl) {
                    ++blocks;
                    // block-uniform union (attn_i8_mr prologue)
                    int jsU = 0x7fffffff, jeU = 0;
                    for (int r = 0; r < TT; ++r) {
                        int a, b; bounds(pos0 + r + 1, nsl, sl, a, b);
                        if (a < b) { jsU = std::min(jsU, a); jeU = std::max(jeU, b); }
                    }
                    bool diff = false;
                    int ref_ch = -1;
                    for (int t = 0; t < TT; ++t) {
                        const int n = pos0 + t + 1;
                        const int ch = ((n + nsl - 1) / nsl + 15) / 16 * 16;
                        if (ref_ch < 0) ref_ch = ch; else if (ch != ref_ch) diff = true;
                        int js, je; bounds(n, nsl, sl, js, je);
                        if (js < je) cover[t].push_back({js, je});
                        const std::vector<Tile> want = prod_tiles(js, je);
                        std::vector<Tile> got;
                        for (int j0 = jsU; j0 < jeU; j0 += 16)                    // the block's tile walk
                            if (j0 >= js && j0 < je) got.push_back({j0, j0 + 16 <= je});
                        ++checks;
                        bool ok = got.size() == want.size();
                        for (size_t i = 0; ok && i < got.size(); ++i) ok = got[i].j0 == want[i].j0 && got[i].full == want[i].full;
                        if (!ok) { ++fails; if (fails < 10) std::printf("FAIL tiles: nsl %d T %d pos0 %d sl %d row %d\n", nsl, TT, pos0, sl, t); }
                        for (const Tile & tl : got) {
                            const int last = tl.full ? tl.j0 + 15 : je - 1;                   // highest position read (K: j < je, V: p < nv)
                            ++checks;
                            if (last >= jeU || tl.j0 < jsU) { ++fails; if (fails < 10) std::printf("FAIL decode coverage: nsl %d T %d pos0 %d sl %d row %d\n", nsl, TT, pos0, sl, t); }
                            ++checks;
                            if (last >= n) { ++fails; if (fails < 10) std::printf("FAIL causality: nsl %d T %d pos0 %d sl %d row %d reads %d >= n %d\n", nsl, TT, pos0, sl, t, last, n); }
                            if (!tl.full) {   // masked lanes read sKn[je - 1 - j0]
                                ++checks;
                                const int idx = je - 1 - tl.j0;
                                if (idx < 0 || idx > 15) { ++fails; if (fails < 10) std::printf("FAIL norm index %d\n", idx); }
                            }
                            need_pos += tl.full ? 16 : je - tl.j0;
                        }
                    }
                    if (diff) ++straddle;
                    if (jsU < jeU) dec_pos += jeU - jsU;
                }
                for (int t = 0; t < TT; ++t) {   // coverage of [0, n): sorted, contiguous, disjoint
                    const int n = pos0 + t + 1;
                    std::vector<std::pair<int, int>> & c = cover[t];
                    std::sort(c.begin(), c.end());
                    int at = 0; bool ok = true;
                    for (auto & r : c) { if (r.first != at) ok = false; at = r.second; }
                    ok = ok && at == n;
                    ++checks;
                    if (!ok) { ++fails; if (fails < 10) std::printf("FAIL cover: nsl %d T %d pos0 %d row %d\n", nsl, TT, pos0, t); }
                }
            }
        }
    }
    std::printf("mr_tiling_test: %zu pos0 values x nsl {56,48,40,100} x T 2..5: %lld checks, %lld failures\n", pos_list.size(), checks, fails);
    std::printf("blocks whose rows have different chunks: %lld of %lld (%.4f %%); positions decoded by the shared walk %lld vs consumed per row (sum over rows) %lld\n",
                straddle, blocks, 100.0 * straddle / blocks, dec_pos, need_pos);
    return fails ? 1 : 0;
}
