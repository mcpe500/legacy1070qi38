// C ABI over the production Engine, Tokenizer and Sampler for the Rust host prototype (tools/rust_host).
// Nothing here changes engine behaviour: qr_forward is exactly the call the C++ decode loop makes.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "engine.hpp"
#include "gguf_index.hpp"
#include "tokenizer.hpp"
#include "sampler.hpp"

namespace {
thread_local std::string g_err;
}

extern "C" {

const char * qr_last_error() { return g_err.c_str(); }

void * qr_open(const char * model, int ctx) {
    try {
        EngineConfig cfg;
        cfg.gguf = model;
        cfg.ctx_max = ctx;
        cfg.gpu_layers = -1;   // --gpu-layers auto
        return new Engine(cfg);
    } catch (const std::exception & e) { g_err = e.what(); return nullptr; }
}
void qr_close(void * h) { delete static_cast<Engine *>(h); }
int qr_n_vocab(void * h) { return static_cast<int>(static_cast<Engine *>(h)->n_vocab); }
int qr_eos(void * h) { return static_cast<Engine *>(h)->tok.eos_id; }
int qr_is_control(void * h, int32_t id) { return static_cast<Engine *>(h)->tok.is_control(id) ? 1 : 0; }
int qr_gpu_layers(void * h) { return static_cast<Engine *>(h)->config().gpu_layers; }

// Tokenizer: returns the token count (the ids are copied up to cap), -1 on error.
int qr_encode(void * h, const char * text, size_t len, int parse_special, int32_t * out, int cap) {
    try {
        const std::vector<int32_t> ids = static_cast<Engine *>(h)->tok.encode(std::string(text, len), parse_special != 0);
        for (size_t i = 0; i < ids.size() && static_cast<int>(i) < cap; ++i) out[i] = ids[i];
        return static_cast<int>(ids.size());
    } catch (const std::exception & e) { g_err = e.what(); return -1; }
}

// Tokenizer without an engine (no GPU, no weights): the same path as `--tokenize-file`.
struct TokHandle { GgufIndex ix; Tokenizer tk; };
void * qr_tok_open(const char * model) {
    try { auto * t = new TokHandle(); t->ix.open(model); t->tk.init(t->ix); return t; }
    catch (const std::exception & e) { g_err = e.what(); return nullptr; }
}
void qr_tok_close(void * h) { delete static_cast<TokHandle *>(h); }
int qr_tok_encode(void * h, const char * text, size_t len, int parse_special, int32_t * out, int cap) {
    try {
        const std::vector<int32_t> ids = static_cast<TokHandle *>(h)->tk.encode(std::string(text, len), parse_special != 0);
        for (size_t i = 0; i < ids.size() && static_cast<int>(i) < cap; ++i) out[i] = ids[i];
        return static_cast<int>(ids.size());
    } catch (const std::exception & e) { g_err = e.what(); return -1; }
}

void qr_clear(void * h) { Engine & e = *static_cast<Engine *>(h); e.reset(); e.clear_kv(); }

int qr_forward(void * h, const int32_t * toks, int T, int pos, float * logits) {
    try { static_cast<Engine *>(h)->forward(toks, T, pos, logits); return 0; }
    catch (const std::exception & e) { g_err = e.what(); return -1; }
}

// Reference sampler (src/engine/sampler.cpp) for the Rust sampler comparison.
void * qr_sampler_new(int64_t n_vocab) { return new Sampler(n_vocab); }
void qr_sampler_free(void * s) { delete static_cast<Sampler *>(s); }
void qr_sampler_reset(void * s, float temp, int top_k, float top_p, float min_p, float rep, float pres, int last_n, int64_t seed,
                      const int32_t * hist, size_t n) {
    SamplerParams p;
    p.temperature = temp; p.top_k = top_k; p.top_p = top_p; p.min_p = min_p;
    p.repeat_penalty = rep; p.presence_penalty = pres; p.repeat_last_n = last_n; p.seed = seed;
    static_cast<Sampler *>(s)->reset(p, hist, n);
}
void qr_sampler_accept(void * s, int32_t t) { static_cast<Sampler *>(s)->accept(t); }
int32_t qr_sampler_sample(void * s, float * logits) { return static_cast<Sampler *>(s)->sample(logits); }

}  // extern "C"
