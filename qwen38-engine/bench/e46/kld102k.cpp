// E46: teacher-forced KLD of attention kernel variants at ~102K context (Bonsai 2.5 27B), from a --state-save file.
// Every mode: Generator::load_state (restores KV + DeltaNet state of the 101,957-token prefix), forward of the continuation, then
// M steps forward(1 token) with the greedy ids of the production baseline run, keeping the full log-softmax. Mode 0 is the
// reference. Modes: "fp32" (production decode v2), "fp32:N" (same kernel with N slices: the FP32 summation-order noise floor),
// "qres", "cb2" (int8 K variants, exp45 ops.cu). CUDA graphs off (the setters change the kernel between modes).
// Usage: kld102k -m MODEL --state FILE --cont FILE --ref BASE.txt [--steps 128] [--modes fp32,fp32:40,qres,cb2]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "engine.hpp"
#include "generator.hpp"

void op_attention_set_i8(int m);
void op_attention_set_nsl(int n);

static std::vector<int> read_ids(const std::string & path) {
    std::ifstream f(path);
    const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t a = s.rfind("\"ids\":[");
    std::vector<int> ids;
    size_t i = a + 7;
    while (a != std::string::npos && i < s.size() && s[i] != ']') { ids.push_back(std::atoi(s.c_str() + i)); while (i < s.size() && s[i] != ',' && s[i] != ']') ++i; if (s[i] == ',') ++i; }
    return ids;
}

int main(int argc, char ** argv) {
    std::string model, state, cont, ref, modes_s = "fp32,fp32:40,qres,cb2";
    int M = 128;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "-m") model = next(); else if (a == "--state") state = next(); else if (a == "--cont") cont = next();
        else if (a == "--ref") ref = next(); else if (a == "--steps") M = std::atoi(next().c_str()); else if (a == "--modes") modes_s = next();
    }
    EngineConfig cfg;
    cfg.gguf = model; cfg.ctx_max = 102400; cfg.gpu_layers = -1; cfg.mtp_steps = 0; cfg.cuda_graph = false;
    Engine eng(cfg);
    Generator gen(eng);
    std::ifstream cf(cont, std::ios::binary);
    const std::string ctext((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    const std::vector<int32_t> ct = eng.tok.encode(ctext, true);
    const std::vector<int> rid = read_ids(ref);
    const int V = eng.n_vocab;
    std::vector<std::string> modes;
    { std::stringstream ss(modes_s); std::string t; while (std::getline(ss, t, ',')) modes.push_back(t); }
    std::vector<std::vector<float>> lp(modes.size());
    std::vector<float> lg(V);
    int P0 = 0;
    for (size_t mi = 0; mi < modes.size(); ++mi) {
        const std::string & m = modes[mi];
        const size_t c = m.find(':');
        const std::string kind = m.substr(0, c);
        op_attention_set_nsl(c == std::string::npos ? 0 : std::atoi(m.c_str() + c + 1));
        op_attention_set_i8(kind == "qres" ? 1 : kind == "cb2" ? 2 : 0);
        gen.load_state(state);
        int pos = static_cast<int>(gen.cached().size());
        P0 = pos;
        eng.forward(ct.data(), static_cast<int>(ct.size()), pos, lg.data());
        pos += static_cast<int>(ct.size());
        lp[mi].resize(static_cast<size_t>(M) * V);
        for (int s = 0; s < M; ++s) {
            const int32_t tok = rid[s];
            eng.forward(&tok, 1, pos + s, lg.data());
            double mx = -1e300;
            for (int v = 0; v < V; ++v) mx = std::max(mx, static_cast<double>(lg[v]));
            double sum = 0;
            for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(lg[v]) - mx);
            const double lse = mx + std::log(sum);
            float * d = lp[mi].data() + static_cast<size_t>(s) * V;
            for (int v = 0; v < V; ++v) d[v] = static_cast<float>(lg[v] - lse);
        }
        std::fprintf(stderr, "mode %s done\n", m.c_str());
    }
    std::printf("state prefix %d tokens + continuation %zu + %d teacher-forced decode steps (greedy ids of the production run), reference mode %s\n",
                P0, ct.size(), M, modes[0].c_str());
    auto nll = [&](size_t mi, int s) { return -static_cast<double>(lp[mi][static_cast<size_t>(s) * V + rid[s + 1]]); };
    double r = 0; for (int s = 0; s < M; ++s) r += nll(0, s);
    std::printf("%-8s mean NLL %.5f PPL %.4f\n", modes[0].c_str(), r / M, std::exp(r / M));
    for (size_t mi = 1; mi < modes.size(); ++mi) {
        std::vector<double> kl(M); int top = 0; double n = 0, dm = 0, dv = 0; std::vector<double> dn(M);
        for (int s = 0; s < M; ++s) {
            const float * a = lp[0].data() + static_cast<size_t>(s) * V, * b = lp[mi].data() + static_cast<size_t>(s) * V;
            double k = 0; int ia = 0, ib = 0;
            for (int v = 0; v < V; ++v) { k += std::exp(static_cast<double>(a[v])) * (static_cast<double>(a[v]) - b[v]); if (a[v] > a[ia]) ia = v; if (b[v] > b[ib]) ib = v; }
            kl[s] = k; top += ia == ib; n += nll(mi, s); dn[s] = nll(mi, s) - nll(0, s); dm += dn[s];
        }
        dm /= M; for (double d : dn) dv += (d - dm) * (d - dm); dv /= std::max(1, M - 1);
        std::vector<double> ks = kl; std::sort(ks.begin(), ks.end());
        double mean = 0; for (double k : kl) mean += k; mean /= M;
        std::printf("%-8s vs %s: KLD mean %.3e median %.3e p95 %.3e max %.3e | top-1 %d/%d | PPL %.4f | dNLL %+.5f +- %.5f\n", modes[mi].c_str(), modes[0].c_str(), mean,
                    ks[M / 2], ks[std::min(M - 1, static_cast<int>(0.95 * M))], ks.back(), top, M, std::exp(n / M), dm, std::sqrt(dv / M));
    }
    return 0;
}
