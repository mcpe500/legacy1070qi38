// Tier B glue dump of the Looped-Bonsai-2.5 engine path: runs a real forward of T tokens on the real model with
// --loop-passes N and writes, through the GpuLayers loop tap, every tensor entering and leaving an adapter op
// (entry, mixer of all 16 core layers, every LoRA of the 16 core + 12 coda layers, LoopCD, coda input) as host copies.
// tests/looped_oracle.py --tier B recomputes each op from the engine's own inputs with the real reference classes.
// Usage: loop_glue_dump MODEL.gguf ADAPTER OUTDIR PASSES_MAX ACTIVE_LIST OMEGA REF [N_TOKENS=3]
//   e.g. loop_glue_dump model.gguf v3.1 /tmp/loop_glue/v3.1_first 3 2,3 0.15 first
// Output: OUTDIR/p<active>.bin = header {int32 magic, T, np, ref_first; float omega} then records
//   {char name[16]; int32 pass, layer, proj, n; float data[n]} until EOF.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "engine.hpp"
#include "gpu_layers.hpp"

int main(int argc, char ** argv) {
    if (argc < 8) { std::fprintf(stderr, "usage: %s MODEL ADAPTER OUTDIR PASSES_MAX ACTIVE_LIST OMEGA REF [N_TOKENS]\n", argv[0]); return 2; }
    try {
        EngineConfig cfg;
        cfg.gguf = argv[1];
        cfg.loop_adapter = argv[2];
        const std::string out = argv[3];
        cfg.loop_passes = std::atoi(argv[4]);
        const std::string active = argv[5];
        cfg.loop_cd_omega = static_cast<float>(std::atof(argv[6]));
        cfg.loop_cd_ref = argv[7];
        const int T = argc > 8 ? std::atoi(argv[8]) : 3;
        cfg.gpu_layers = 64;
        cfg.ctx_max = 256;
        cfg.t_max = 64;
        cfg.mtp_steps = 0;
        mkdir(out.c_str(), 0755);
        Engine eng(cfg);
        std::vector<int32_t> ids = eng.tok.encode("The quick brown fox jumps over the lazy dog and keeps running through the forest", false);
        if (static_cast<int>(ids.size()) < T) throw std::runtime_error("prompt shorter than N_TOKENS");
        ids.resize(static_cast<size_t>(T));
        std::vector<float> logits(static_cast<size_t>(eng.n_vocab));
        std::stringstream ss(active);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            const int np = std::atoi(tok.c_str());
            eng.set_loop_passes(np);
            const std::string path = out + "/p" + std::to_string(np) + ".bin";
            FILE * f = std::fopen(path.c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + path);
            const int32_t hdr[4] = {0x4C4F4F50, T, np, cfg.loop_cd_ref == "first" ? 1 : 0};
            std::fwrite(hdr, sizeof(hdr), 1, f);
            std::fwrite(&cfg.loop_cd_omega, sizeof(float), 1, f);
            size_t records = 0, floats = 0;
            GpuLayers::LoopTap tap = [&](const char * name, int pass, int layer, int proj, const float * d, size_t n) {
                char nm[16] = {};
                std::strncpy(nm, name, 15);
                const int32_t m[4] = {pass, layer, proj, static_cast<int32_t>(n)};
                std::fwrite(nm, 16, 1, f);
                std::fwrite(m, sizeof(m), 1, f);
                std::fwrite(d, sizeof(float), n, f);
                ++records;
                floats += n;
            };
            eng.gpu_layers()->set_loop_tap(&tap);
            eng.forward(ids.data(), T, 0, logits.data());
            eng.gpu_layers()->set_loop_tap(nullptr);
            std::fclose(f);
            int best = 0;
            for (int i = 1; i < static_cast<int>(logits.size()); ++i) if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
            std::printf("passes %d: %zu records, %.1f MiB -> %s (argmax of the last row: %d)\n", np, records, floats * 4.0 / 1048576.0, path.c_str(), best);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "loop_glue_dump: %s\n", e.what());
        return 1;
    }
}
