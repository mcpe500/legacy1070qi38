#include "gpu_layers.hpp"

#include "ops.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "dp4a_gemv.cuh"
#include "head_topk.cuh"
#include "loop_adapter.hpp"
#include "loop_ops.cuh"
#include "ternary_f16.cuh"
#include "gemv.cuh"
#include "ops.cuh"
#include "q8_gemv.cuh"
#include "ternary_gemv.cuh"
#include "ternary_spec.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " + __FILE__ + ":" + std::to_string(__LINE__)); } while (0)

namespace {
double g_wait_s = 0, g_pread_s = 0, g_up_s = 0, g_comp_s = 0, g_fetch_s = 0;
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

constexpr int kHidden = 5120, kFFN = 17408, kNH = 24, kNKV = 4, kHD = 256, kRope = 64;
constexpr int kConvCh = 10240, kConvK = 4, kVH = 48, kDH = 128, kInner = 6144;
constexpr int kQFull = kNH * 2 * kHD;   // 12288
constexpr int kQW = kNH * kHD;          // 6144
constexpr int kKVW = kNKV * kHD;        // 1024

struct WMat {
    const uint8_t * p = nullptr;
    int type = 0;
    int64_t in = 0, out = 0;
    const GgufTensor * src = nullptr;  // streamed layer: the matrix is uploaded into the staging buffer right before its GEMV
};

struct LayerD {
    bool is_attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    WMat ffn_gate, ffn_up, ffn_down;
    WMat qkv, gate_z, alpha, beta, ssm_out;
    const float *ssm_norm = nullptr, *ssm_a = nullptr, *ssm_dt = nullptr, *conv_w = nullptr;
    WMat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    float *conv_state = nullptr, *ssm_state = nullptr;  // DeltaNet layers
    uint8_t *kcache = nullptr, *vcache = nullptr;        // attention layers
    // DeltaNet rollback buffers (cfg.roll_t > 0): state before the batch and the inputs of the recurrence.
    float *snap_conv = nullptr, *snap_ssm = nullptr, *sv_qkv = nullptr, *sv_gate = nullptr, *sv_beta = nullptr, *sv_z = nullptr;
};

// Two-pass planner: pass one only counts bytes, pass two (base != null) hands out pointers into the single allocation.
struct Planner {
    size_t off = 0;
    uint8_t * base = nullptr;
    template <class T> T * take(size_t n) {
        const size_t o = (off + 255) & ~static_cast<size_t>(255);
        off = o + n * sizeof(T);
        return base ? reinterpret_cast<T *>(base + o) : nullptr;
    }
};

}  // namespace

struct GpuLayers::Impl {
    const GgufIndex & ix;
    GpuConfig cfg;
    float eps;
    uint8_t * arena = nullptr;
    size_t arena_bytes = 0, weights = 0, kv = 0;
    Q8Scratch q8;
    ActQ8 act;  // Q8_1 activations of the current GEMV input
    const float * act_src = nullptr;  // buffer `act` was quantized from (rotated or plain)
    bool tmode = false;               // any weight of the GPU layers is ternary (PTQ1_0 / Q2_0)
    const float * sgn[3] = {nullptr, nullptr, nullptr};   // device sign vectors for widths 5120 / 6144 / 17408
    // sm_75+ FP16 Tensor Core backend (cfg.f16_gemm): rotated FP16 activations + dequant-on-the-fly GEMM.
    TernaryF16 * f16_ = nullptr;
    bool f16_rot = false;             // quant_rot / the grouped ssm_out path prepared `f16_->xf` for the next ternary gemv
    uint16_t * hd_w16 = nullptr;      // FP16-dequantized LM head cache (f16_ + head + VRAM budget), else per-call dequant
    int32_t * hd_tk = nullptr;        // head_topk staging: ids [8][256], vals [8][256], lse [8] (device)
    uint16_t * hd_tv = nullptr;
    uint16_t * hd_tl = nullptr;
    int sidx_of(int64_t in) const { return in == kHidden ? 0 : (in == kInner ? 1 : 2); }
    float * xr5120 = nullptr, *xr6144 = nullptr, *xr17408 = nullptr;  // rotated activations [t_max][width]
    float * xr_of(int sidx) const { return sidx == 0 ? xr5120 : (sidx == 1 ? xr6144 : xr17408); }
    float * h_stage = nullptr;  // pinned staging buffer
    // GPU LM head (cfg.head)
    WMat hd_w;
    const float * hd_norm = nullptr;
    float * hd_lg = nullptr;     // device logits [8][V]
    float * attn_part = nullptr; // split-K attention partials (ctx_max > 8192)
    // DFly2 shared-KV sparse drafter (issue #70 E-D2b, QWEN_MTP_SPARSE=1): sideband scores of the last attention
    // layer, the position lists the selector builds from them, and the borrow source's cache pointers
    bool sparse_on = false, sparse_active = false;
    size_t bmax_bytes = 0;
    float * bmax_dev = nullptr;
    int * lists_dev = nullptr, * counts_dev = nullptr;
    const uint8_t * sparse_kc = nullptr;
    const uint8_t * sparse_vc = nullptr;
    int * flags_dev = nullptr;
    // MTP block (cfg.mtp)
    LayerD mtpL;
    WMat eh_w;
    const float * mtp_hn = nullptr;
    float * h_lg = nullptr;      // pinned host logits [8][V]
    int32_t * h_ids = nullptr;   // pinned host ids [8] of head_argmax, then 8 floats: the winners' softmax probabilities
    int64_t hd_v = 0;
    size_t hd_bytes = 0;
    std::vector<LayerD> L;
    // ---- Looped Bonsai 2.5 (cfg.loop_passes > 1). LP[(p - 1) * 16 + i] = core layer 24 + i of pass p >= 1: the weights of L[24 + i]
    // with its own KV cache (attention layers) or DeltaNet state and rollback buffers (DeltaNet layers).
    struct LoraD { const float * a = nullptr, * b = nullptr, * pass = nullptr, * rem = nullptr; int in = 0, out = 0; };
    std::vector<LayerD> LP;
    LoopEntryDev entry_d{};
    LoopMixerDev mix_d[loopad::kCoreLayers] = {};
    LoraD lora_d[loopad::kLayersWithLora][loopad::P_COUNT] = {};
    float * lp_anchor = nullptr, * lp_prev = nullptr, * lp_first = nullptr, * lp_scr = nullptr;
    int lp_act = 1;                       // active passes (1 = production path)
    float lp_scale = 2.0f;
    int lp_max_slot = 6;                  // adapter.max_trained_slot()
    // LoRA context of the layer being run (set by run_stack around layer_step, off otherwise)
    bool lc_on = false, lc_coda = false;
    int lc_layer = 0, lc_pi = 0, lc_ri = 0, lc_p = 0;
    const GpuLayers::LoopTap * ltap = nullptr;
    // scratch
    float *x = nullptr, *xn = nullptr, *proj = nullptr, *bufA = nullptr, *bufB = nullptr, *conv = nullptr, *attn_o = nullptr;
    float *alpha = nullptr, *betar = nullptr, *gate = nullptr, *beta = nullptr, *fg = nullptr, *fu = nullptr;
    float *qbuf = nullptr, *kproj = nullptr, *kout = nullptr, *vproj = nullptr;
    float theta_scale = 0.0f;
    float * rope_cos = nullptr, * rope_sin = nullptr;   // [ctx_max][32] angle tables, generated once on the device
    // Prefill streaming: one staging buffer for the weights of the layer being run, plus one layer of state and FP32 KV.
    uint8_t * stage = nullptr;   // one matrix at a time
    uint8_t * stage2 = nullptr;  // second staging buffer: the next matrix uploads while the current one is multiplied
    // Overlapped streaming (needs the CPU-layer part of the mmap registered as pinned, read-only host memory): the copy stream `cp`
    // uploads matrix k+1 into the other staging buffer while `st` multiplies matrix k. seq is the order of the GEMV calls.
    cudaStream_t cp = nullptr;
    cudaEvent_t up_done[2] = {}, comp_done[2] = {};
    std::vector<const GgufTensor *> seq;
    size_t cur = 0, issued = 0;
    bool registered = false;
    void * reg_ptr = nullptr;
    uint8_t * svec = nullptr;    // the small vectors of one layer
    size_t stage_bytes = 0;
    float *s_conv = nullptr, *s_ssm = nullptr, *s_kc = nullptr, *s_vc = nullptr;
    bool saving = false;
    // Work stream (blocking, so it stays ordered with the legacy-stream cudaMemcpy calls) and CUDA graphs of the whole GPU layer stack
    // for decode and verification batches (T = 1..4, with and without snapshots). Replays read the position from pos_dev.
    cudaStream_t st = nullptr;
    int * pos_dev = nullptr;
    int * h_pos = nullptr;
    bool in_graph = false;
    cudaGraphExec_t gexec[10] = {};   // T=1..5 × (saving off/on) = 10 entries
    int n_graphs = 0;

    Impl(const GgufIndex & i, const GpuConfig & c, float e) : ix(i), cfg(c), eps(e) {}

    // Pinned double buffer: pread() from the page cache into pinned memory (no per-page mmap faults), then an async DMA copy.
    static constexpr size_t kChunk = 32u << 20;
    uint8_t * pin[2] = {nullptr, nullptr};
    cudaEvent_t pin_done[2] = {nullptr, nullptr};
    void pin_alloc() {
        for (int i = 0; i < 2; ++i) {
            CK(cudaHostAlloc(reinterpret_cast<void **>(&pin[i]), kChunk, cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&pin_done[i], cudaEventDisableTiming));
            CK(cudaEventRecord(pin_done[i], st));
        }
    }
    void pin_free() {
        for (int i = 0; i < 2; ++i) {
            if (pin_done[i]) cudaEventDestroy(pin_done[i]);
            if (pin[i]) cudaFreeHost(pin[i]);
            pin[i] = nullptr;
            pin_done[i] = nullptr;
        }
    }
    // Source index of mat()/vec()/upload_tensor(): the main GGUF, or the MTP sidecar while the blk.64 block is planned.
    const GgufIndex * cur_ix = nullptr;
    const GgufIndex & src() const { return cur_ix ? *cur_ix : ix; }
    unsigned long long * canon_cnt = nullptr;   // PTQ1_0 bytes rewritten by ternary_ptq1_canonicalize during the upload
    const GgufIndex & mtp_src() const { return cfg.mtp_ix ? *cfg.mtp_ix : ix; }
    void upload_tensor(void * dst, const GgufTensor & t) {
        const GgufIndex & ix = src();
        if (!pin[0]) { CK(cudaMemcpy(dst, ix.data(t), t.nbytes, cudaMemcpyHostToDevice)); return; }
        const off_t base = static_cast<off_t>(ix.data_start + t.offset);
        size_t done = 0;
        int b = 0;
        while (done < t.nbytes) {
            const size_t n = std::min(kChunk, static_cast<size_t>(t.nbytes) - done);
            const double w0 = now_s();
            CK(cudaEventSynchronize(pin_done[b]));   // the previous copy out of this buffer has finished
            const double w1 = now_s();
            g_wait_s += w1 - w0;
            size_t got = 0;
            while (got < n) {
                const ssize_t r = pread(ix.fd(), pin[b] + got, n - got, base + static_cast<off_t>(done + got));
                if (r <= 0) throw std::runtime_error("pread failed while uploading " + std::to_string(t.nbytes) + " bytes");
                got += static_cast<size_t>(r);
            }
            g_pread_s += now_s() - w1;
            CK(cudaMemcpyAsync(static_cast<uint8_t *>(dst) + done, pin[b], n, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(pin_done[b], st));
            done += n;
            b ^= 1;
        }
    }

    WMat mat(Planner & pl, const std::string & name, bool upload) {
        const GgufTensor & t = src().get(name);
        if (t.ne[2] != 1 || t.ne[3] != 1) throw std::runtime_error("not a matrix: " + name);
        const int type = static_cast<int>(t.type);
        if (ternary::is_ternary(type)) {  // PTQ1_0 / Q2_0: decoded by the ternary dp4a kernels, no ggml row size
            const size_t rb = type == ternary::kTypePtq1_0
                                  ? static_cast<size_t>(t.ne[0] / ternary::kPtqGroup) * ternary::kPtqGroupBytes
                                  : static_cast<size_t>(t.ne[0] / ternary::kQ2_0Block) * ternary::kQ2_0BlockBytes;
            if (static_cast<int64_t>(t.nbytes) != static_cast<int64_t>(rb) * t.ne[1]) throw std::runtime_error("byte size mismatch in " + name);
            if (lazy_plan) { lazy_max = std::max(lazy_max, static_cast<size_t>(t.nbytes)); return WMat{nullptr, type, t.ne[0], t.ne[1], &t}; }
            uint8_t * d = pl.take<uint8_t>(t.nbytes);
            if (upload) upload_tensor(d, t);
            // The v3 decode kernel reads the canonical form (no-op on released files: the count is reported after the load)
            if (upload && type == ternary::kTypePtq1_0 && canon_cnt)
                CK(ternary_ptq1_canonicalize(d, (t.ne[0] / ternary::kPtqGroup) * t.ne[1], canon_cnt, st));
            weights += t.nbytes;
            return WMat{d, type, t.ne[0], t.ne[1], nullptr};
        }
        if (!gemv_fp32_supported(type)) throw std::runtime_error("unsupported quantization in " + name + ": type " + std::to_string(type));
        if (static_cast<int64_t>(t.nbytes) != gemv_row_bytes(type, t.ne[0]) * t.ne[1]) throw std::runtime_error("byte size mismatch in " + name);
        if (lazy_plan) {
            lazy_max = std::max(lazy_max, static_cast<size_t>(t.nbytes));
            return WMat{nullptr, type, t.ne[0], t.ne[1], &t};
        }
        uint8_t * d = pl.take<uint8_t>(t.nbytes);
        if (upload) upload_tensor(d, t);
        weights += t.nbytes;
        return WMat{d, type, t.ne[0], t.ne[1], nullptr};
    }

    const float * vec(Planner & pl, const std::string & name, int64_t n, bool upload) {
        const GgufTensor & t = src().get(name);
        if (t.type != 0 || t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] != n) throw std::runtime_error("expected F32 vector of " + std::to_string(n) + ": " + name);
        float * d = pl.take<float>(static_cast<size_t>(n));
        if (upload) upload_tensor(d, t);
        if (!lazy_plan) weights += static_cast<size_t>(n) * 4;
        return d;
    }

    // Streamed layer: the small vectors are uploaded at once into the planner's region, the matrices stay lazy (see WMat::src).
    bool lazy_plan = false;
    size_t lazy_max = 0;
    void plan_stream_layer(int il, Planner & pl, LayerD & l, bool upload) {
        lazy_plan = true;
        const std::string b = "blk." + std::to_string(il) + ".";
        l.is_attn = (il % 4 == 3);
        l.attn_norm = vec(pl, b + "attn_norm.weight", kHidden, upload);
        l.post_norm = vec(pl, b + "post_attention_norm.weight", kHidden, upload);
        l.ffn_gate = mat(pl, b + "ffn_gate.weight", upload);
        l.ffn_up = mat(pl, b + "ffn_up.weight", upload);
        l.ffn_down = mat(pl, b + "ffn_down.weight", upload);
        if (l.is_attn) {
            l.wq = mat(pl, b + "attn_q.weight", upload);
            l.wk = mat(pl, b + "attn_k.weight", upload);
            l.wv = mat(pl, b + "attn_v.weight", upload);
            l.wo = mat(pl, b + "attn_output.weight", upload);
            l.q_norm = vec(pl, b + "attn_q_norm.weight", kHD, upload);
            l.k_norm = vec(pl, b + "attn_k_norm.weight", kHD, upload);
        } else {
            l.qkv = mat(pl, b + "attn_qkv.weight", upload);
            l.gate_z = mat(pl, b + "attn_gate.weight", upload);
            l.alpha = mat(pl, b + "ssm_alpha.weight", upload);
            l.beta = mat(pl, b + "ssm_beta.weight", upload);
            l.ssm_out = mat(pl, b + "ssm_out.weight", upload);
            l.ssm_norm = vec(pl, b + "ssm_norm.weight", kDH, upload);
            l.ssm_a = vec(pl, b + "ssm_a", kVH, upload);
            l.ssm_dt = vec(pl, b + "ssm_dt.bias", kVH, upload);
            l.conv_w = vec(pl, b + "ssm_conv1d.weight", static_cast<int64_t>(kConvCh) * kConvK, upload);
        }
        lazy_plan = false;
    }


    // ---- Looped path planning. Runs in the count pass (no adapter access) and the real pass (uploads the F32 adapter).
    static void lora_dims(bool attn, int proj, int & in, int & out) {
        
        in = kHidden;
        switch (proj) {
            case loopad::P_QKV: out = loopad::kQkvRows; break;
            case loopad::P_A: case loopad::P_B: out = loopad::kVHeads; break;
            case loopad::P_OUT: in = loopad::kSsmOutCols; out = kHidden; break;
            case loopad::P_Q: out = 2 * 256 * 24; break;
            case loopad::P_K: case loopad::P_V: out = 4 * 256; break;
            case loopad::P_O: in = 24 * 256; out = kHidden; break;
            case loopad::P_UP: out = kFFN; break;
            default: in = kFFN; out = kHidden; break;   // loopad::P_DOWN
        }
        (void)attn;
    }
    static bool lora_exists(bool attn, int proj) {
        
        if (proj == loopad::P_UP || proj == loopad::P_DOWN) return true;
        return attn ? (proj >= loopad::P_Q && proj <= loopad::P_O) : (proj <= loopad::P_OUT);
    }
    const float * lp_up(Planner & pl, const float * host, size_t n, bool upload) {
        float * d = pl.take<float>(n);
        if (upload) {
            if (!host) throw std::runtime_error("looped: adapter tensor missing");
            CK(cudaMemcpy(d, host, n * sizeof(float), cudaMemcpyHostToDevice));
        }
        weights += n * sizeof(float);
        return d;
    }
    void plan_loop(Planner & pl, bool upload) {
        
        LP.clear();
        lp_anchor = lp_prev = lp_first = lp_scr = nullptr;
        if (cfg.loop_passes <= 1 || cfg.n_layers != 64) return;   // (the constructor refuses loop_passes > 1 without 64 layers)
        if (cfg.loop_passes > 4) throw std::runtime_error("looped path supports at most 4 passes");
        if (upload && !cfg.loop) throw std::runtime_error("looped path needs the adapter");
        const loopad::Adapter * ad = upload ? cfg.loop : nullptr;
        if (ad) lp_max_slot = ad->max_trained_slot();
        const size_t H = kHidden, R = loopad::kLoraRank, M = loopad::kMixRank, S = loopad::kSlots;
        if (ad) {
            const loopad::Entry & e = ad->entry();
            entry_d.norm_s = lp_up(pl, e.norm_s, H, upload);
            entry_d.norm_a = lp_up(pl, e.norm_a, H, upload);
            entry_d.entry_a = lp_up(pl, e.entry_a, M * 2 * H, upload);
            entry_d.entry_b = lp_up(pl, e.entry_b, H * M, upload);
            entry_d.g_state_base = lp_up(pl, e.g_state_base, H, upload);
            entry_d.g_state_pass = lp_up(pl, e.g_state_pass, S * H, upload);
            entry_d.g_state_rem = lp_up(pl, e.g_state_rem, S * H, upload);
            entry_d.g_mix_base = lp_up(pl, e.g_mix_base, H, upload);
            entry_d.g_mix_pass = lp_up(pl, e.g_mix_pass, S * H, upload);
            entry_d.g_mix_rem = lp_up(pl, e.g_mix_rem, S * H, upload);
        } else {
            for (size_t n : {H, H, M * 2 * H, H * M, H, S * H, S * H, H, S * H, S * H}) lp_up(pl, nullptr, n, false);
        }
        for (int i = 0; i < loopad::kCoreLayers; ++i) {
            if (ad) {
                const loopad::Mixer & m = ad->mixer(i);
                LoopMixerDev & d = mix_d[i];
                d.norm_w = lp_up(pl, m.norm_w, H, upload);
                d.mix_a = lp_up(pl, m.mix_a, M * H, upload);
                d.mix_b = lp_up(pl, m.mix_b, H * M, upload);
                d.gamma = lp_up(pl, m.gamma, H, upload);
                d.gamma_pass = lp_up(pl, m.gamma_pass, S * H, upload);
                d.gamma_rem = lp_up(pl, m.gamma_rem, S * H, upload);
                d.delta_kappa = lp_up(pl, m.delta_kappa, H, upload);
                d.dkappa_pass = lp_up(pl, m.dkappa_pass, S * H, upload);
                d.dkappa_rem = lp_up(pl, m.dkappa_rem, S * H, upload);
            } else {
                for (size_t n : {H, M * H, H * M, H, S * H, S * H, H, S * H, S * H}) lp_up(pl, nullptr, n, false);
            }
        }
        for (int il = loopad::kCoreStart; il < loopad::kCoreStart + loopad::kCoreLayers + loopad::kCodaLayers; ++il) {
            const bool attn = il % 4 == 3, core = il < loopad::kCoreEnd;
            for (int pr = 0; pr < loopad::P_COUNT; ++pr) {
                if (!lora_exists(attn, pr)) continue;
                int in = 0, out = 0;
                lora_dims(attn, pr, in, out);
                LoraD & d = lora_d[il - loopad::kCoreStart][pr];
                const loopad::Lora lo = ad ? ad->lora(il, static_cast<loopad::Proj>(pr)) : loopad::Lora{};
                if (ad) {
                    if (!lo.a || !lo.b || lo.in != in || lo.out != out || (core && (!lo.pass || !lo.rem)) || (!core && (lo.pass || lo.rem)))
                        throw std::runtime_error("looped: adapter LoRA of layer " + std::to_string(il) + " " + proj_name(static_cast<loopad::Proj>(pr)) + " has the wrong shape");
                }
                d.in = in;
                d.out = out;
                d.a = lp_up(pl, lo.a, R * static_cast<size_t>(in), upload);
                d.b = lp_up(pl, lo.b, static_cast<size_t>(out) * R, upload);
                if (core) {
                    d.pass = lp_up(pl, lo.pass, S * R, upload);
                    d.rem = lp_up(pl, lo.rem, S * R, upload);
                }
            }
        }
        // per-pass caches: copies of the 16 core layers sharing the weights of L[24 + i]
        const size_t unit = cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
        LP.assign(static_cast<size_t>(cfg.loop_passes - 1) * loopad::kCoreLayers, LayerD{});
        for (int p = 1; p < cfg.loop_passes; ++p) {
            for (int i = 0; i < loopad::kCoreLayers; ++i) {
                LayerD & c = LP[static_cast<size_t>(p - 1) * loopad::kCoreLayers + static_cast<size_t>(i)];
                c = L[static_cast<size_t>(loopad::kCoreStart + i)];
                if (c.is_attn) {
                    c.kcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
                    c.vcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
                    kv += 2 * static_cast<size_t>(cfg.ctx_max) * unit;
                } else {
                    c.conv_state = pl.take<float>(static_cast<size_t>(kConvCh) * (kConvK - 1));
                    c.ssm_state = pl.take<float>(static_cast<size_t>(kVH) * kDH * kDH);
                    if (cfg.roll_t > 0) {
                        const size_t Rt = static_cast<size_t>(cfg.roll_t);
                        c.snap_conv = pl.take<float>(static_cast<size_t>(kConvCh) * (kConvK - 1));
                        c.snap_ssm = pl.take<float>(static_cast<size_t>(kVH) * kDH * kDH);
                        c.sv_qkv = pl.take<float>(Rt * kConvCh);
                        c.sv_gate = pl.take<float>(Rt * kVH);
                        c.sv_beta = pl.take<float>(Rt * kVH);
                        c.sv_z = pl.take<float>(Rt * kInner);
                    }
                }
            }
        }
        const size_t Tm = static_cast<size_t>(cfg.t_max);
        lp_anchor = pl.take<float>(Tm * H);
        lp_prev = pl.take<float>(Tm * H);
        if (cfg.loop_cd_omega != 0.0f && cfg.loop_cd_ref_first && cfg.loop_passes > 2) lp_first = pl.take<float>(Tm * H);
        size_t scr = std::max(op_loop_entry_scratch_floats(cfg.t_max), op_loop_mixer_scratch_floats(cfg.t_max));
        for (int K : {kHidden, kInner, kFFN}) scr = std::max(scr, op_loop_lora_scratch_floats(cfg.t_max, K));
        lp_scr = pl.take<float>(scr);
    }

    // Runs once with base == nullptr to size the arena, then again with the real base to assign pointers and upload.
    void plan(Planner & pl, bool upload) {
        weights = kv = 0;
        L.assign(static_cast<size_t>(cfg.n_layers), LayerD{});
        for (int il = 0; il < cfg.n_layers; ++il) {
            LayerD & l = L[static_cast<size_t>(il)];
            const std::string b = "blk." + std::to_string(il) + ".";
            l.is_attn = (il % 4 == 3);
            l.attn_norm = vec(pl, b + "attn_norm.weight", kHidden, upload);
            l.post_norm = vec(pl, b + "post_attention_norm.weight", kHidden, upload);
            l.ffn_gate = mat(pl, b + "ffn_gate.weight", upload);
            l.ffn_up = mat(pl, b + "ffn_up.weight", upload);
            l.ffn_down = mat(pl, b + "ffn_down.weight", upload);
            if (l.is_attn) {
                l.wq = mat(pl, b + "attn_q.weight", upload);
                l.wk = mat(pl, b + "attn_k.weight", upload);
                l.wv = mat(pl, b + "attn_v.weight", upload);
                l.wo = mat(pl, b + "attn_output.weight", upload);
                l.q_norm = vec(pl, b + "attn_q_norm.weight", kHD, upload);
                l.k_norm = vec(pl, b + "attn_k_norm.weight", kHD, upload);
                const size_t unit = cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;  // bytes per position and tensor
                l.kcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
                l.vcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
                kv += 2 * static_cast<size_t>(cfg.ctx_max) * unit;
            } else {
                l.qkv = mat(pl, b + "attn_qkv.weight", upload);
                l.gate_z = mat(pl, b + "attn_gate.weight", upload);
                l.alpha = mat(pl, b + "ssm_alpha.weight", upload);
                l.beta = mat(pl, b + "ssm_beta.weight", upload);
                l.ssm_out = mat(pl, b + "ssm_out.weight", upload);
                l.ssm_norm = vec(pl, b + "ssm_norm.weight", kDH, upload);
                l.ssm_a = vec(pl, b + "ssm_a", kVH, upload);
                l.ssm_dt = vec(pl, b + "ssm_dt.bias", kVH, upload);
                l.conv_w = vec(pl, b + "ssm_conv1d.weight", static_cast<int64_t>(kConvCh) * kConvK, upload);
                l.conv_state = pl.take<float>(static_cast<size_t>(kConvCh) * (kConvK - 1));
                l.ssm_state = pl.take<float>(static_cast<size_t>(kVH) * kDH * kDH);
                if (cfg.roll_t > 0) {
                    const size_t R = static_cast<size_t>(cfg.roll_t);
                    l.snap_conv = pl.take<float>(static_cast<size_t>(kConvCh) * (kConvK - 1));
                    l.snap_ssm = pl.take<float>(static_cast<size_t>(kVH) * kDH * kDH);
                    l.sv_qkv = pl.take<float>(R * kConvCh);
                    l.sv_gate = pl.take<float>(R * kVH);
                    l.sv_beta = pl.take<float>(R * kVH);
                    l.sv_z = pl.take<float>(R * kInner);
                }
            }
        }
        plan_loop(pl, upload);
        stage_bytes = 0;
        if (cfg.stream_prefill && cfg.n_layers < 64) {
            size_t vec_bytes = 0;
            lazy_max = 0;
            const size_t w0 = weights;
            for (int il = cfg.n_layers; il < 64; ++il) {
                Planner c;
                LayerD tmp;
                plan_stream_layer(il, c, tmp, false);
                vec_bytes = std::max(vec_bytes, c.off);
            }
            weights = w0;
            for (const auto & kv : src().tensors) {   // the MTP head (blk.64.*) uploads through the same staging buffer
                if (kv.first.rfind("blk.64.", 0) == 0) lazy_max = std::max(lazy_max, static_cast<size_t>(kv.second.nbytes));
            }
            stage_bytes = lazy_max;
            svec = pl.take<uint8_t>(vec_bytes);
            stage = pl.take<uint8_t>(stage_bytes);
            stage2 = pl.take<uint8_t>(stage_bytes);
            s_conv = pl.take<float>(static_cast<size_t>(kConvCh) * (kConvK - 1));
            s_ssm = pl.take<float>(static_cast<size_t>(kVH) * kDH * kDH);
            s_kc = pl.take<float>(static_cast<size_t>(cfg.ctx_max) * kKVW);
            s_vc = pl.take<float>(static_cast<size_t>(cfg.ctx_max) * kKVW);
        }
        const size_t Tm = static_cast<size_t>(cfg.t_max);
        x = pl.take<float>(Tm * kHidden);
        xn = pl.take<float>(Tm * kHidden);
        proj = pl.take<float>(Tm * kHidden);
        bufA = pl.take<float>(Tm * kQFull);
        bufB = pl.take<float>(Tm * kInner);
        conv = pl.take<float>(Tm * kConvCh);
        attn_o = pl.take<float>(Tm * kInner);
        alpha = pl.take<float>(Tm * kVH);
        betar = pl.take<float>(Tm * kVH);
        gate = pl.take<float>(Tm * kVH);
        beta = pl.take<float>(Tm * kVH);
        fg = pl.take<float>(Tm * kFFN);
        fu = pl.take<float>(Tm * kFFN);
        qbuf = pl.take<float>(Tm * kQW);
        kproj = pl.take<float>(Tm * kKVW);
        kout = pl.take<float>(Tm * kKVW);
        vproj = pl.take<float>(Tm * kKVW);
        if (cfg.signs_5120) {  // Ternary Bonsai mode: sign vectors plus one rotated activation buffer per width
            tmode = true;
            if (upload) ternary_ptq1_init();  // constant-memory upload, never inside a graph capture
            const size_t Tm2 = static_cast<size_t>(cfg.t_max);
            xr5120 = pl.take<float>(Tm2 * kHidden);
            xr6144 = pl.take<float>(Tm2 * kInner);
            xr17408 = pl.take<float>(Tm2 * kFFN);
            sgn[0] = pl.take<float>(kHidden);
            sgn[1] = pl.take<float>(kInner);
            sgn[2] = pl.take<float>(kFFN);
            if (upload) {
                CK(cudaMemcpy(const_cast<float *>(sgn[0]), cfg.signs_5120, sizeof(float) * kHidden, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(const_cast<float *>(sgn[1]), cfg.signs_6144, sizeof(float) * kInner, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(const_cast<float *>(sgn[2]), cfg.signs_17408, sizeof(float) * kFFN, cudaMemcpyHostToDevice));
                weights += (static_cast<size_t>(kHidden) + kInner + kFFN) * sizeof(float);
            }
        }
        if (cfg.mtp) {
            const std::string b = "blk.64.";
            cur_ix = &mtp_src();
            mtpL = LayerD{};
            mtpL.is_attn = true;
            mtpL.attn_norm = vec(pl, b + "attn_norm.weight", kHidden, upload);
            mtpL.post_norm = vec(pl, b + "post_attention_norm.weight", kHidden, upload);
            mtpL.ffn_gate = mat(pl, b + "ffn_gate.weight", upload);
            mtpL.ffn_up = mat(pl, b + "ffn_up.weight", upload);
            mtpL.ffn_down = mat(pl, b + "ffn_down.weight", upload);
            mtpL.wq = mat(pl, b + "attn_q.weight", upload);
            mtpL.wk = mat(pl, b + "attn_k.weight", upload);
            mtpL.wv = mat(pl, b + "attn_v.weight", upload);
            mtpL.wo = mat(pl, b + "attn_output.weight", upload);
            mtpL.q_norm = vec(pl, b + "attn_q_norm.weight", kHD, upload);
            mtpL.k_norm = vec(pl, b + "attn_k_norm.weight", kHD, upload);
            const size_t unit = cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
            mtpL.kcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
            mtpL.vcache = pl.take<uint8_t>(static_cast<size_t>(cfg.ctx_max) * unit);
            kv += 2 * static_cast<size_t>(cfg.ctx_max) * unit;
            eh_w = mat(pl, b + "nextn.eh_proj.weight", upload);
            mtp_hn = vec(pl, b + "nextn.shared_head_norm.weight", kHidden, upload);
            cur_ix = nullptr;
        }
        if (cfg.head) {
            const size_t w0 = weights;
            hd_norm = vec(pl, "output_norm.weight", kHidden, upload);
            hd_w = mat(pl, "output.weight", upload);
            hd_v = hd_w.out;
            hd_lg = pl.take<float>(static_cast<size_t>(8) * static_cast<size_t>(hd_v));
            hd_tk = pl.take<int32_t>(8 * 256);       // head_topk staging (K <= 256)
            hd_tv = pl.take<uint16_t>(8 * 256);
            hd_tl = pl.take<uint16_t>(8);
            hd_bytes = weights - w0;
        }
        // split-K decode attention: above 8192 positions, and at every context on the ternary path (where the shared-memory
        // kernel's serial value pass costs about 1.5 ms per layer at 4K positions)
        // set verify_t first: the buffer size depends on it (sizing with the previous plan's value under-allocated it)
        op_attention_set_verify_t(cfg.verify_t);
        attn_part = (cfg.ctx_max > 8192 || cfg.signs_5120) ? pl.take<float>(op_attention_part_floats()) : nullptr;
        if (sparse_on) {   // issue #70 E-D2b: sideband scores + the selector's position lists (about 37 KB at ctx 131072)
            const size_t bmax_floats = static_cast<size_t>((cfg.ctx_max + 63) / 64) * kNKV;
            bmax_bytes = bmax_floats * sizeof(float);
            bmax_dev = pl.take<float>(bmax_floats);
            lists_dev = pl.take<int>(static_cast<size_t>(dfly2::kStride) * kNKV);
            counts_dev = pl.take<int>(kNKV);
            flags_dev = pl.take<int>(static_cast<size_t>((cfg.ctx_max + 63) / 64) * kNKV);
        }
        rope_cos = pl.take<float>(static_cast<size_t>(cfg.ctx_max) * kRope / 2);
        rope_sin = pl.take<float>(static_cast<size_t>(cfg.ctx_max) * kRope / 2);
        pos_dev = pl.take<int>(64);
    }

    // Device argmax of the first n rows of hd_lg (E-M20). The key words and the ids live in the head_topk staging buffer hd_tk (8 x 256 int32),
    // which is never in use at the same time (head_topk and head_argmax are separate calls).
    unsigned long long * hd_keys() const { return reinterpret_cast<unsigned long long *>(hd_tk); }
    int32_t * hd_ids() const { return hd_tk + 32; }            // [8] ids, then [8] floats (top-1 probabilities): one 64-byte copy
    cudaError_t argmax_rows(int n, bool with_p = false) {
        return with_p ? head_argmax_p(hd_lg, hd_v, n, hd_keys(), hd_ids(), reinterpret_cast<float *>(hd_tk + 40), st)
                      : head_argmax(hd_lg, hd_v, n, hd_keys(), hd_ids(), st);
    }

    bool use_dp4a(const WMat & W) const { return W.type != GT_Q8_0 && gemv_dp4a_supported(W.type) && ((cfg.dp4a_mask >> W.type) & 1u); }

    // Quantizes `x` once for all the listed matrices that take the dp4a path (nothing happens when none does).
    void quant(const float * x, int64_t in, int T, std::initializer_list<const WMat *> mats) {
        f16_rot = false;   // plain-basis path: the next ternary gemv must not reuse a stale FP16 input
        for (const WMat * w : mats) {
            if (use_dp4a(*w)) { CK(actq8_quantize(x, in, T, act, st)); act_src = x; return; }
        }
    }

    // Ternary mode: rotate `x` into the Hadamard basis of width slot sidx (0/1/2 for 5120/6144/17408) and
    // quantize the rotated vector for the listed matrices. Unrotated plain-basis matrices keep using quant().
    void quant_rot(std::initializer_list<const WMat *> mats, const float * x, int64_t in, int T, int sidx) {
        bool any = false;
        for (const WMat * w : mats) if (ternary::is_ternary(w->type)) any = true;
        if (!any || !sgn[sidx]) { quant(x, in, T, mats); return; }
        if (f16_) {   // FP16 rotated activations instead of Q8: the f16 gemm consumes them directly
            CK(ternary_f16_rotate(f16_, x, sgn[sidx], in, T, st));
            f16_rot = true;
            return;
        }
        CK(ternary_rotate_q8(x, sgn[sidx], xr_of(sidx), static_cast<int>(in), T, act, st));   // rotate + Q8_1 in one launch
        act_src = xr_of(sidx);
    }

    // The caller must have run quant() for the same `in` buffer when use_dp4a(W) is true.
    void gemv(const WMat & W0, const float * in, int T, float * out) {
        WMat W = W0;
        // f16_rot stays set across several gemv calls that share one rotated input (ffn_gate + ffn_up);
        // the next quant()/quant_rot() decides what the following ternary gemv consumes.
        if (f16_ && f16_rot && &W0 == &hd_w && hd_w16) {
            CK(ternary_f16_gemm_pre(f16_, hd_w16, W0.in, W0.out, T, out, st));   // cached FP16 head, no dequant
            return;
        }
        if (f16_ && f16_rot && !W.src && W.type == ternary::kTypePtq1_0) {
            CK(ternary_f16_gemm(f16_, W.p, W.in, W.out, T, out, st));   // FP16 Tensor Core path, weights resident
            return;
        }
        int b = -1;
        if (W.src && registered) {   // overlapped: the matrix was (or is being) uploaded by the copy stream
            if (cur >= seq.size() || seq[cur] != W.src) throw std::runtime_error("streamed GEMV order differs from the upload order");
            b = static_cast<int>(cur & 1);
            CK(cudaStreamWaitEvent(st, up_done[b], 0));
            W.p = b ? stage2 : stage;
        } else if (W.src) {  // fallback: synchronous upload into the staging buffer
            upload_tensor(stage, *W.src);
            W.p = stage;
        }
        if (ternary::is_ternary(W.type)) {
            // The PTQ1_0 prefill kernel has an opt-in relaxed-order variant (fast = true, two independent FP32 group
        // accumulators, QWEN_PTQ1_FAST picks its tile). It is measured on this card and rejected: the paired A/B in
        // bench/quant_roofline_bench.cu --fast gives 0.95x-1.00x on the GEMV, the engine prefill of a 509-token
        // prompt goes 7.17 s -> 9.52 s, and the greedy tokens diverge at step 16. The default path is always used.
        if (W.type == ternary::kTypePtq1_0) CK(gemv_ptq1_0_dp4a(W.p, W.in, W.out, act, T, out, st));
            else CK(gemv_q2_0_dp4a(W.p, W.in, W.out, act, T, out, st));
        } else if (W.type == GT_Q8_0) CK(q8_0_gemv_dp4a(W.p, W.in, W.out, in, T, out, q8, st));
        else if (use_dp4a(W)) {
            if (act_src != in) {  // plain-basis matrix after a rotated quant (alpha/beta of a ternary layer)
                CK(actq8_quantize(in, W.in, T, act, st));
                act_src = in;
            }
            CK(gemv_dp4a(W.type, W.p, W.in, W.out, act, T, out, st));
        }
        else CK(gemv_fp32(W.type, W.p, W.in, W.out, in, T, out, st));
        if (b >= 0) {
            CK(cudaEventRecord(comp_done[b], st));
            ++cur;
            issue_uploads();
        }
    }

    // Several resident PTQ1_0 matrices that read the same quantized input: one launch (decode and MTP verify widths, T <= 5), bit-identical
    // rows (E-M14). Returns false (nothing launched) when the combination is not eligible; the caller then issues the single gemv calls.
    bool gemv_multi(std::initializer_list<const WMat *> ws, std::initializer_list<float *> outs, int T) {
        const int n = static_cast<int>(ws.size());
        if (n < 2 || n > 3 || (f16_ && f16_rot)) return false;
        const uint8_t * Wp[3];
        int64_t os[3];
        float * ys[3];
        int i = 0;
        for (const WMat * w : ws) {
            if (w->type != ternary::kTypePtq1_0 || w->src || w->in != (*ws.begin())->in) return false;
            Wp[i] = w->p; os[i] = w->out; ++i;
        }
        i = 0;
        for (float * y : outs) ys[i++] = y;
        if (!gemv_ptq1_0_dp4a_multi_ok(n, os, (*ws.begin())->in, T)) return false;
        CK(gemv_ptq1_0_dp4a_multi(n, Wp, os, ys, (*ws.begin())->in, act, T, st));
        return true;
    }

    // Keeps up to two uploads ahead of the multiplications. Upload k reuses buffer k & 1 once GEMV k - 2 has finished.
    void issue_uploads() {
        while (issued < seq.size() && issued < cur + 2) {
            const int b = static_cast<int>(issued & 1);
            CK(cudaStreamWaitEvent(cp, comp_done[b], 0));
            const GgufTensor & t = *seq[issued];
            CK(cudaMemcpyAsync(b ? stage2 : stage, ix.data(t), t.nbytes, cudaMemcpyHostToDevice, cp));
            CK(cudaEventRecord(up_done[b], cp));
            ++issued;
        }
    }

    void build_seq() {
        seq.clear();
        for (int il = cfg.n_layers; il < 64; ++il) {
            const std::string b = "blk." + std::to_string(il) + ".";
            const char * attn[] = {"attn_q", "attn_k", "attn_v", "attn_output"};
            const char * dn[] = {"attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"};
            if (il % 4 == 3) for (const char * n : attn) seq.push_back(&ix.get(b + n + ".weight"));
            else for (const char * n : dn) seq.push_back(&ix.get(b + n + ".weight"));
            for (const char * n : {"ffn_gate", "ffn_up", "ffn_down"}) seq.push_back(&ix.get(b + n + ".weight"));
        }
    }

    // Residual add fused into the next RMSNorm (E45/E46, default on; QWEN_FUSE_NORM=0 restores the separate kernels). Only the two
    // layer loops (run_layers, the uncaptured loop of forward) defer the add and flush it before x is read; every other caller of
    // attention() / deltanet() / ffn() (MTP head, prefill streaming) runs the plain add as before.
    bool defer_ = false;
    const float * pend_ = nullptr;
    static bool fuse_norm_on() { static const bool on = [] { const char * e = std::getenv("QWEN_FUSE_NORM"); return !e || std::atoi(e) != 0; }(); return on; }
    void add_resid(const float * pr, int T) {
        if (defer_) { flush_resid(T); pend_ = pr; return; }
        CK(op_add_inplace(x, pr, static_cast<int64_t>(T) * kHidden, st));
    }
    void norm(const float * w, int T) {
        if (pend_) { CK(op_add_rmsnorm_rows(x, pend_, w, xn, kHidden, T, eps, st)); pend_ = nullptr; return; }
        CK(op_rmsnorm_rows(x, w, xn, kHidden, T, eps, st));
    }
    void flush_resid(int T) {
        if (pend_) { CK(op_add_inplace(x, pend_, static_cast<int64_t>(T) * kHidden, st)); pend_ = nullptr; }
    }
    // ---- Looped path. lora_add: y += 2 * B (gate .* (A x)) of the current layer's projection `pr` (no-op outside a looped layer).
    void tap_dev(const char * name, int pass, int layer, int pr, const float * dev, size_t n) {
        if (!ltap) return;
        std::vector<float> h(n);
        CK(cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));   // st is a blocking stream: ordered
        (*ltap)(name, pass, layer, pr, h.data(), n);
    }
    void lora_add(int pr, const float * xin, float * y, int T) {
        if (!lc_on) return;
        const LoraD & d = lora_d[lc_layer - loopad::kCoreStart][pr];
        if (!d.a) return;
        if (ltap) {
            tap_dev("lora_x", lc_p, lc_layer, pr, xin, static_cast<size_t>(T) * d.in);
            tap_dev("lora_y0", lc_p, lc_layer, pr, y, static_cast<size_t>(T) * d.out);
        }
        CK(op_loop_lora_a(xin, d.a, lp_scr, T, d.in, st));
        CK(op_loop_lora_b_add(lp_scr, op_loop_lora_splits(d.in), lc_coda ? nullptr : d.pass + static_cast<size_t>(lc_pi) * loopad::kLoraRank,
                              lc_coda ? nullptr : d.rem + static_cast<size_t>(lc_ri) * loopad::kLoraRank, d.b, y, T, d.out, lp_scale, st));
        if (ltap) tap_dev("lora_y1", lc_p, lc_layer, pr, y, static_cast<size_t>(T) * d.out);
    }
    void layer_step(int il, int T, int pos0) { layer_step_ld(L[static_cast<size_t>(il)], T, pos0); }
    void layer_step_ld(const LayerD & l, int T, int pos0) {
        if (l.is_attn) attention(l, T, pos0, cfg.kv_iso3);
        else deltanet(l, T);
        ffn(l, T);
    }
    void dcopy(float * dst, const float * src, int T) {
        CK(cudaMemcpyAsync(dst, src, static_cast<size_t>(T) * kHidden * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
    // Passes 1 .. np-1 of the core (layers 24..39), then LoopCD. loopad::Entry: x = loopad::Entry(anchor, m_prev); per layer: mixer, then the layer
    // with the LoRA context (pass, layer). m_prev is the previous pass's output and stays fixed during a pass.
    void run_core_passes(int T, int pos0, int np) {
        
        const float * ref = (lp_first && np > 2) ? lp_first : lp_prev;   // with 2 passes pass 0 is the previous pass
        for (int p = 1; p < np; ++p) {
            const int pi = std::min(p - 1, lp_max_slot), ri = std::min(std::max(np - 1 - p, 0), lp_max_slot);
            if (ltap) {
                tap_dev("anchor", p, -1, -1, lp_anchor, static_cast<size_t>(T) * kHidden);
                tap_dev("m_prev", p, -1, -1, lp_prev, static_cast<size_t>(T) * kHidden);
            }
            CK(op_loop_entry(lp_anchor, lp_prev, entry_d, pi, ri, x, lp_scr, T, st));
            if (ltap) tap_dev("entry_out", p, -1, -1, x, static_cast<size_t>(T) * kHidden);
            for (int i = 0; i < loopad::kCoreLayers; ++i) {
                const int il = loopad::kCoreStart + i;
                flush_resid(T);
                if (ltap) tap_dev("mix_in", p, il, -1, x, static_cast<size_t>(T) * kHidden);
                CK(op_loop_mixer(x, lp_prev, mix_d[i], pi, ri, lp_scr, T, st));
                if (ltap) tap_dev("mix_out", p, il, -1, x, static_cast<size_t>(T) * kHidden);
                lc_on = true; lc_coda = false; lc_layer = il; lc_pi = pi; lc_ri = ri; lc_p = p;
                layer_step_ld(LP[static_cast<size_t>(p - 1) * loopad::kCoreLayers + static_cast<size_t>(i)], T, pos0);
                lc_on = false;
            }
            flush_resid(T);
            if (ltap) tap_dev("pass_out", p, -1, -1, x, static_cast<size_t>(T) * kHidden);
            if (p < np - 1) dcopy(lp_prev, x, T);   // the last pass keeps the previous output as the LoopCD reference
        }
        if (cfg.loop_cd_omega != 0.0f) {
            if (ltap) {
                tap_dev("cd_in", np - 1, -1, -1, x, static_cast<size_t>(T) * kHidden);
                tap_dev("cd_ref", np - 1, -1, -1, ref, static_cast<size_t>(T) * kHidden);
            }
            CK(op_loop_cd(x, ref, x, T, cfg.loop_cd_omega, st));
            if (ltap) tap_dev("cd_out", np - 1, -1, -1, x, static_cast<size_t>(T) * kHidden);
        }
        if (ltap) tap_dev("coda_in", np - 1, -1, -1, x, static_cast<size_t>(T) * kHidden);
    }
    // The whole GPU layer stack. With one active pass this is exactly the production sequence. `tap` (parity tests): host copy of
    // the stream after every layer of the production path.
    void run_stack(int T, int pos0, const std::function<void(int, const float *, int)> * tap) {
        
        defer_ = fuse_norm_on();
        const int np = lp_act;
        const bool cd_first = lp_first != nullptr && np > 2;
        const size_t xb = static_cast<size_t>(T) * kHidden * sizeof(float);
        for (int il = 0; il < cfg.n_layers; ++il) {
            const bool coda = np > 1 && il >= loopad::kCoreEnd && il < loopad::kCoreEnd + loopad::kCodaLayers;
            if (coda) { lc_on = true; lc_coda = true; lc_layer = il; lc_pi = lc_ri = 0; lc_p = np - 1; }
            layer_step(il, T, pos0);
            lc_on = false;
            if (tap) {
                flush_resid(T);
                CK(cudaMemcpy(h_stage, x, xb, cudaMemcpyDeviceToHost));
                (*tap)(il, h_stage, T);
            }
            if (np > 1 && il == loopad::kCoreStart - 1) {
                flush_resid(T);
                dcopy(lp_anchor, x, T);
            } else if (np > 1 && il == loopad::kCoreEnd - 1) {
                flush_resid(T);
                dcopy(lp_prev, x, T);
                if (cd_first) dcopy(lp_first, x, T);
                run_core_passes(T, pos0, np);
            }
        }
        flush_resid(T);
        defer_ = false;
    }
    void run_layers(int T, int pos0) { run_stack(T, pos0, nullptr); }

    void ffn(const LayerD & l, int T) {
        norm(l.post_norm, T);
        quant_rot({&l.ffn_gate, &l.ffn_up}, xn, kHidden, T, 0);
        if (!gemv_multi({&l.ffn_gate, &l.ffn_up}, {fg, fu}, T)) {
            gemv(l.ffn_gate, xn, T, fg);
            gemv(l.ffn_up, xn, T, fu);
        }
        lora_add(loopad::P_UP, xn, fu, T);
        CK(op_silu_mul(fg, fu, static_cast<int64_t>(T) * kFFN, st));
        quant_rot({&l.ffn_down}, fg, kFFN, T, 2);
        gemv(l.ffn_down, fg, T, proj);
        lora_add(loopad::P_DOWN, fg, proj, T);
        add_resid(proj, T);
    }

    void deltanet(const LayerD & l, int T) {
        if (saving) {
            CK(cudaMemcpyAsync(l.snap_conv, l.conv_state, sizeof(float) * kConvCh * (kConvK - 1), cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(l.snap_ssm, l.ssm_state, sizeof(float) * kVH * kDH * kDH, cudaMemcpyDeviceToDevice, st));
        }
        norm(l.attn_norm, T);
        quant_rot({&l.qkv, &l.gate_z}, xn, kHidden, T, 0);
        if (!gemv_multi({&l.qkv, &l.gate_z}, {bufA, bufB}, T)) {
            gemv(l.qkv, xn, T, bufA);
            gemv(l.gate_z, xn, T, bufB);
        }
        lora_add(loopad::P_QKV, xn, bufA, T);
        if ((l.alpha.type == GT_BF16 || l.alpha.type == GT_F32) && l.beta.type == l.alpha.type && l.alpha.out == l.beta.out && l.alpha.in == l.beta.in &&
            !l.alpha.src && !l.beta.src) {
            // plain basis (ssm_alpha/ssm_beta are not Hadamard-folded): both 48-row BF16 or F32 GEMVs in one launch
            CK(gemv_fp32_pair(l.alpha.type, l.alpha.p, l.beta.p, l.alpha.in, l.alpha.out, xn, T, alpha, betar, st));
        } else {
            gemv(l.alpha, xn, T, alpha);
            gemv(l.beta, xn, T, betar);
        }
        lora_add(loopad::P_A, xn, alpha, T);
        lora_add(loopad::P_B, xn, betar, T);
        CK(op_dn_prep(alpha, betar, l.ssm_dt, l.ssm_a, gate, beta, T, st));
        if (saving) {
            CK(cudaMemcpyAsync(l.sv_qkv, bufA, sizeof(float) * T * kConvCh, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(l.sv_gate, gate, sizeof(float) * T * kVH, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(l.sv_beta, beta, sizeof(float) * T * kVH, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(l.sv_z, bufB, sizeof(float) * T * kInner, cudaMemcpyDeviceToDevice, st));
        }
        CK(op_dn_conv(bufA, l.conv_w, l.conv_state, conv, T, st));
        CK(op_dn_rec(conv, gate, beta, bufB, l.ssm_norm, l.ssm_state, attn_o, T, eps, st));
        if (tmode && cfg.gdn_v_grouped) {  // ssm_out reads its value heads in grouped order (prism metadata)
            CK(op_gdn_v_permute(attn_o, xr6144, T, st));
            if (f16_) {
                CK(ternary_f16_rotate(f16_, xr6144, sgn[1], kInner, T, st));
                f16_rot = true;
            } else {
                CK(ternary_rotate_q8(xr6144, sgn[1], xr6144, kInner, T, act, st));
                act_src = xr6144;
            }
        } else {
            quant_rot({&l.ssm_out}, attn_o, kInner, T, 1);
        }
        gemv(l.ssm_out, attn_o, T, proj);
        lora_add(loopad::P_OUT, attn_o, proj, T);
        add_resid(proj, T);
    }

    void attention(const LayerD & l, int T, int pos0, bool iso3, const uint8_t * rk = nullptr, const uint8_t * rv = nullptr,
                   int pos_att = -1) {
        norm(l.attn_norm, T);
        if (rk) {   // shared-KV (issue #70 P0.d zero-shot): the head reads another layer's cache, so only q is projected
            quant_rot({&l.wq}, xn, kHidden, T, 0);
            gemv(l.wq, xn, T, bufA);
        } else {
            quant_rot({&l.wq, &l.wk, &l.wv}, xn, kHidden, T, 0);
            if (!gemv_multi({&l.wq, &l.wk, &l.wv}, {bufA, kproj, vproj}, T)) {
                gemv(l.wq, xn, T, bufA);
                gemv(l.wk, xn, T, kproj);
                gemv(l.wv, xn, T, vproj);
            }
            lora_add(loopad::P_Q, xn, bufA, T);
            lora_add(loopad::P_K, xn, kproj, T);
            lora_add(loopad::P_V, xn, vproj, T);
        }
        const int * pd = in_graph ? pos_dev : nullptr;
        CK(op_qk_prep(bufA, kproj, l.q_norm, l.k_norm, qbuf, kout, T, pos0, rope_cos, rope_sin, eps, st, pd));
        if (!rk) {   // in shared-KV mode the head's K/V are never read; writing them would poison the borrowed cache
            CK(op_kv_store(kout, l.kcache, T, pos0, iso3, st, pd));
            CK(op_kv_store(vproj, l.vcache, T, pos0, iso3, st, pd));
        }
        const bool sb = sparse_on && !rk && T == 1 && l.kcache == sparse_kc;   // sideband: target layer 63 decode only
        if (sb) {   // arm the sideband with stream ops, so a captured CUDA graph replays arm/disarm correctly
            CK(cudaMemsetAsync(bmax_dev, 0xFE, bmax_bytes, st));   // 0xFE bytes = a very negative float, never NaN
            op_attention_arm_blockmax(bmax_dev, st);
        }
        if (sparse_active && rk) {   // draft row over the borrowed cache, reading only the selector's positions
            CK(op_attention_sparse(qbuf, bufA, rk, rv, attn_o, T, pos_att < 0 ? pos0 : pos_att, iso3, cfg.ctx_max, st, pd,
                                   attn_part, tmode, lists_dev, counts_dev));
        } else {
            CK(op_attention(qbuf, bufA, rk ? rk : l.kcache, rv ? rv : l.vcache, attn_o, T, pos_att < 0 ? pos0 : pos_att,
                            iso3, cfg.ctx_max, st, pd, attn_part, tmode));
        }
        if (sb) op_attention_arm_blockmax(nullptr, st);
        quant_rot({&l.wo}, attn_o, kInner, T, 1);
        gemv(l.wo, attn_o, T, proj);
        lora_add(loopad::P_O, attn_o, proj, T);
        add_resid(proj, T);
    }
};

GpuLayers::GpuLayers(const GgufIndex & ix, const GpuConfig & cfg, float rms_eps) : p_(new Impl(ix, cfg, rms_eps)) {
    Impl & m = *p_;
    if (cfg.n_layers < 1 || cfg.n_layers > 64) throw std::runtime_error("n_layers out of range");
    if (cfg.loop_passes > 1 && cfg.n_layers != 64) throw std::runtime_error("looped path needs all 64 layers on the GPU");
    // Up to 8192 positions the attention kernel keeps its scores in dynamic shared memory (32 KiB, under the 48 KiB
    // sm_61 limit). Above that the tiled online-softmax kernel runs, so ctx_max can reach 131072 (Bonsai path).
    if (cfg.ctx_max > 131072) throw std::runtime_error("ctx_max above 131072 is not supported");
    m.theta_scale = std::pow(10000000.0f, -2.0f / static_cast<float>(kRope));

    CK(cudaStreamCreate(&m.st));
    CK(cudaHostAlloc(reinterpret_cast<void **>(&m.h_pos), sizeof(int), cudaHostAllocDefault));
    Planner count;
    m.sparse_on = cfg.mtp && [] { const char * e = std::getenv("QWEN_MTP_SPARSE"); return e && std::atoi(e) != 0; }();
    m.plan(count, false);
    m.arena_bytes = count.off;
    {
        // VRAM budget (process total, CUDA context included): refuse the plan before the big allocation.
        const double proj = projected_mib(ix, cfg);
        std::fprintf(stderr, "VRAM plan: arena %.1f MiB, projected process total %.1f MiB (budget %.0f)\n",
                     static_cast<double>(m.arena_bytes) / 1048576.0, proj, cfg.vram_budget_mib);
        if (proj > cfg.vram_budget_mib) {
            char msg[256];
            std::snprintf(msg, sizeof(msg), "GPU plan needs %.0f MiB of device memory (arena %.0f MiB, %d layers, ctx %d), budget %.0f MiB: "
                          "use fewer --gpu-layers, a smaller --ctx, or --gpu-layers auto",
                          proj, static_cast<double>(m.arena_bytes) / 1048576.0, cfg.n_layers, cfg.ctx_max, cfg.vram_budget_mib);
            cudaFreeHost(m.h_pos);
            cudaStreamDestroy(m.st);
            m.h_pos = nullptr;
            m.st = nullptr;
            throw std::runtime_error(msg);
        }
    }
    CK(cudaMalloc(&m.arena, m.arena_bytes));
    Planner real;
    real.base = m.arena;
    m.pin_alloc();
    CK(cudaMalloc(&m.canon_cnt, sizeof(unsigned long long)));
    CK(cudaMemset(m.canon_cnt, 0, sizeof(unsigned long long)));
    m.plan(real, true);
    m.lp_act = std::max(1, cfg.loop_passes);
    m.cfg.loop = nullptr;   // the adapter is only read while it is uploaded
    if (m.sparse_on) {   // borrow source = the target's last attention layer (63); its cache is what the draft reads
        for (int il = cfg.n_layers - 1; il >= 0; --il)
            if (m.L[static_cast<size_t>(il)].is_attn) { m.sparse_kc = m.L[static_cast<size_t>(il)].kcache; break; }
        if (!m.sparse_kc) {
            m.sparse_on = false;
            std::fprintf(stderr, "QWEN_MTP_SPARSE: no attention layer on the GPU, sparse shared-KV off\n");
        } else {
            std::fprintf(stderr, "QWEN_MTP_SPARSE: shared-KV sparse drafter on (top-%d blocks + window %d + sink, list stride %d)\n",
                         dfly2::kBlocks, dfly2::kWindow, dfly2::kStride);
        }
    }
    CK(cudaDeviceSynchronize());
    {
        unsigned long long n = 0;
        CK(cudaMemcpy(&n, m.canon_cnt, sizeof(n), cudaMemcpyDeviceToHost));
        CK(cudaFree(m.canon_cnt));
        m.canon_cnt = nullptr;
        if (n) std::fprintf(stderr, "ternary: %llu invalid PTQ1_0 payload bytes rewritten to their table value (byte 0)\n", n);
    }
    if (m.cfg.f16_gemm && m.sgn[0]) {
        // FP16 Tensor Core scratch: one 32768x5120 (or 17408x5120) FP16 weight chunk + t_max x 17408 activations.
        m.f16_ = ternary_f16_init(static_cast<int64_t>(32768) * kHidden * 2, static_cast<int64_t>(m.cfg.t_max) * kFFN * 2);
        if (!m.f16_) m.cfg.f16_gemm = false;   // unsupported device or OOM: the dp4a path keeps running
    }
    if (m.cfg.f16_gemm && m.f16_ && m.cfg.head) {
        // One-time FP16 cache of the LM head (2.44 GiB at 248320x5120): the dump path hits it 128 times per
        // sample with 8-row batches, and a per-call dequant of the whole head would dominate the step.
        const int64_t bytes = m.hd_w.out * m.hd_w.in * 2;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            static_cast<double>(total_b - free_b) + static_cast<double>(bytes) * 1.02 <=
                static_cast<double>(m.cfg.vram_budget_mib) * 1048576.0 &&
            cudaMalloc(reinterpret_cast<void **>(&m.hd_w16), static_cast<size_t>(bytes)) == cudaSuccess) {
            CK(ternary_f16_dequant(m.f16_, m.hd_w.p, m.hd_w.in, m.hd_w.out, m.hd_w16, m.st));
            CK(cudaStreamSynchronize(m.st));
            std::fprintf(stderr, "f16 gemm: LM head cached in FP16 (%.0f MiB), GEMMs read the cache\n",
                         static_cast<double>(bytes) / 1048576.0);
        } else {
            std::fprintf(stderr, "f16 gemm: LM head cache skipped (VRAM budget) - per-chunk dequant stays\n");
        }
    }
    if (!m.stage) m.pin_free();   // kept for the streamed prefill uploads otherwise
    if (m.stage) {
        CK(cudaStreamCreateWithFlags(&m.cp, cudaStreamNonBlocking));
        for (int i = 0; i < 2; ++i) {
            CK(cudaEventCreateWithFlags(&m.up_done[i], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&m.comp_done[i], cudaEventDisableTiming));
        }
        // Register the file pages of the streamed layers as pinned read-only host memory, so the DMA reads the page cache directly.
        uintptr_t lo = UINTPTR_MAX, hi = 0;
        for (const auto & kv : ix.tensors) {
            if (kv.first.compare(0, 4, "blk.") != 0) continue;
            const int il = std::atoi(kv.first.c_str() + 4);
            if (il < cfg.n_layers || il >= 64) continue;
            const uintptr_t a = reinterpret_cast<uintptr_t>(ix.data(kv.second));
            lo = std::min(lo, a);
            hi = std::max(hi, a + static_cast<uintptr_t>(kv.second.nbytes));
        }
        const uintptr_t pg = 4096;
        lo = lo / pg * pg;
        hi = (hi + pg - 1) / pg * pg;
        const bool want = cfg.pin_stream;
        if (want && hi > lo && cudaHostRegister(reinterpret_cast<void *>(lo), hi - lo, cudaHostRegisterReadOnly) == cudaSuccess) {
            m.registered = true;
            m.reg_ptr = reinterpret_cast<void *>(lo);
            std::fprintf(stderr, "stream: %.2f GiB of CPU-layer weights registered as pinned memory (overlapped uploads)\n",
                         static_cast<double>(hi - lo) / (1024.0 * 1024.0 * 1024.0));
        } else {
            if (want) std::fprintf(stderr, "stream: cudaHostRegister failed (%s), synchronous uploads\n", cudaGetErrorString(cudaGetLastError()));
            cudaGetLastError();
        }
    }
    // Q8_0 GEMVs quantize their own input: the scratch covers the widest Q8_0 input on the GPU. The main layers only have
    // 5120-wide Q8_0 inputs; an MTP block can add ffn_down (17408) or eh_proj (10240) in Q8_0 (r3 sidecars).
    int64_t q8_in = kHidden;
    if (cfg.mtp)
        for (const auto & kv : m.mtp_src().tensors)
            if (kv.first.compare(0, 7, "blk.64.") == 0 && kv.second.type == GT_Q8_0) q8_in = std::max<int64_t>(q8_in, kv.second.ne[0]);
    CK(q8_scratch_alloc(m.q8, cfg.t_max, q8_in));
    CK(actq8_alloc(m.act, cfg.t_max, kFFN));
    CK(op_rope_table(m.rope_cos, m.rope_sin, cfg.ctx_max, m.theta_scale, m.st));
    if (cfg.head) CK(cudaHostAlloc(reinterpret_cast<void **>(&m.h_ids), sizeof(int32_t) * 16, cudaHostAllocDefault));
    if (cfg.head) CK(cudaHostAlloc(reinterpret_cast<void **>(&m.h_lg), sizeof(float) * 8 * static_cast<size_t>(m.hd_v), cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void **>(&m.h_stage), std::max(static_cast<size_t>(cfg.t_max) * kHidden, static_cast<size_t>(kVH) * kDH * kDH) * sizeof(float), cudaHostAllocDefault));
    reset();
    CK(cudaDeviceSynchronize());
}

GpuLayers::~GpuLayers() {
    if (!p_) return;
    cudaFree(p_->hd_w16);
    ternary_f16_free(p_->f16_);
    p_->pin_free();
    for (cudaGraphExec_t g : p_->gexec) if (g) cudaGraphExecDestroy(g);
    if (p_->registered) cudaHostUnregister(p_->reg_ptr);
    for (int i = 0; i < 2; ++i) {
        if (p_->up_done[i]) cudaEventDestroy(p_->up_done[i]);
        if (p_->comp_done[i]) cudaEventDestroy(p_->comp_done[i]);
    }
    if (p_->cp) cudaStreamDestroy(p_->cp);
    if (p_->h_pos) cudaFreeHost(p_->h_pos);
    if (p_->st) cudaStreamDestroy(p_->st);
    q8_scratch_free(p_->q8);
    actq8_free(p_->act);
    if (p_->h_stage) cudaFreeHost(p_->h_stage);
    if (p_->h_lg) cudaFreeHost(p_->h_lg);
    if (p_->h_ids) cudaFreeHost(p_->h_ids);
    if (p_->arena) cudaFree(p_->arena);
}

void GpuLayers::reset() {
    for (LayerD & l : p_->L) {
        if (l.conv_state) CK(cudaMemset(l.conv_state, 0, sizeof(float) * kConvCh * (kConvK - 1)));
        if (l.ssm_state) CK(cudaMemset(l.ssm_state, 0, sizeof(float) * kVH * kDH * kDH));
    }
    for (LayerD & l : p_->LP) {
        if (l.conv_state) CK(cudaMemset(l.conv_state, 0, sizeof(float) * kConvCh * (kConvK - 1)));
        if (l.ssm_state) CK(cudaMemset(l.ssm_state, 0, sizeof(float) * kVH * kDH * kDH));
    }
}

void GpuLayers::set_loop_passes(int n) {
    Impl & m = *p_;
    if (n < 1 || n > std::max(1, m.cfg.loop_passes)) throw std::runtime_error("set_loop_passes: " + std::to_string(n) + " outside 1.." + std::to_string(std::max(1, m.cfg.loop_passes)));
    CK(cudaDeviceSynchronize());
    if (n == m.lp_act) return;
    for (cudaGraphExec_t & g : m.gexec) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    m.lp_act = n;
}
int GpuLayers::loop_passes() const { return p_->lp_act; }
void GpuLayers::set_loop_tap(const LoopTap * tap) { CK(cudaDeviceSynchronize()); p_->ltap = tap; }

void GpuLayers::forward(float * x_host, int T, int pos0, const std::function<void(int, const float *, int)> * tap) {
    Impl & m = *p_;
    if (T < 1 || T > m.cfg.t_max || pos0 < 0 || pos0 + T > m.cfg.ctx_max) throw std::runtime_error("GpuLayers::forward: T or position out of range");
    if (m.saving && T > m.cfg.roll_t) throw std::runtime_error("GpuLayers::forward: batch larger than roll_t with snapshots on");
    const size_t bytes = static_cast<size_t>(T) * kHidden * sizeof(float);
    CK(cudaMemcpy(m.x, x_host, bytes, cudaMemcpyHostToDevice));
    if (m.cfg.use_graph && !tap && !m.ltap && T <= 5) {
        // One CUDA graph per (T, snapshots on/off) holds every kernel launch of the layer stack; replaying it costs one launch.
        const int key = (T - 1) * 2 + (m.saving ? 1 : 0);
        *m.h_pos = pos0;
        CK(cudaMemcpyAsync(m.pos_dev, m.h_pos, sizeof(int), cudaMemcpyHostToDevice, m.st));
        if (!m.gexec[key]) {
            cudaGraph_t g = nullptr;
            CK(cudaStreamBeginCapture(m.st, cudaStreamCaptureModeThreadLocal));
            m.in_graph = true;
            try { m.run_layers(T, pos0); } catch (...) { m.in_graph = false; cudaGraph_t dead; cudaStreamEndCapture(m.st, &dead); throw; }
            m.in_graph = false;
            CK(cudaStreamEndCapture(m.st, &g));
            CK(cudaGraphInstantiate(&m.gexec[key], g, 0));
            CK(cudaGraphDestroy(g));
        }
        CK(cudaGraphLaunch(m.gexec[key], m.st));
        CK(cudaMemcpy(x_host, m.x, bytes, cudaMemcpyDeviceToHost));
        return;
    }
    m.run_stack(T, pos0, tap);
    CK(cudaMemcpy(x_host, m.x, bytes, cudaMemcpyDeviceToHost));
}

bool GpuLayers::has_head() const { return p_->cfg.head; }
bool GpuLayers::has_mtp() const { return p_->cfg.mtp; }

void GpuLayers::mtp_forward(const float * concat_host, int T, int pos0, float * h_out, float * logits, int pos_kv, int32_t * ids, float * top1p) {
    Impl & m = *p_;
    if (!m.cfg.mtp) throw std::runtime_error("GpuLayers::mtp_forward: no MTP block on the GPU");
    if (T < 1 || T > m.cfg.t_max || pos0 < 0 || pos0 + T > m.cfg.ctx_max) throw std::runtime_error("GpuLayers::mtp_forward: T or position out of range");
    CK(cudaMemcpy(m.conv, concat_host, static_cast<size_t>(T) * 2 * kHidden * sizeof(float), cudaMemcpyHostToDevice));
    m.quant(m.conv, 2 * kHidden, T, {&m.eh_w});
    m.gemv(m.eh_w, m.conv, T, m.x);
    static const bool shared_kv = [] { const char * e = std::getenv("QWEN_MTP_SHARED_KV"); return e && std::atoi(e) != 0; }();
    if (shared_kv) {   // issue #70 P0.d zero-shot: the draft attention reads the target's last attention layer (63) cache
        const LayerD * src = nullptr;
        for (int il = m.cfg.n_layers - 1; il >= 0; --il)
            if (m.L[static_cast<size_t>(il)].is_attn) { src = &m.L[static_cast<size_t>(il)]; break; }
        if (src) {
            const int pk = pos_kv < 0 ? pos0 : std::min(pos0, pos_kv);   // draft rows above pos_kv see no real keys
            if (m.sparse_on) {   // select from the sideband scores of the last decode step, then read only those positions
                const int pos_max = pk + T - 1;
                CK(op_blockmax_select(m.bmax_dev, (pos_max + 64) / 64, pos_max, m.lists_dev, m.counts_dev, m.flags_dev, m.st));
                m.sparse_active = true;
            }
            m.attention(m.mtpL, T, pos0, m.cfg.kv_iso3, src->kcache, src->vcache, pk);
            m.sparse_active = false;
        } else {
            m.attention(m.mtpL, T, pos0, m.cfg.kv_iso3);
        }
    } else {
        m.attention(m.mtpL, T, pos0, m.cfg.kv_iso3);
    }
    m.ffn(m.mtpL, T);
    if (!h_out && !logits && !ids) return;
    CK(op_rmsnorm_rows(m.x + static_cast<size_t>(T - 1) * kHidden, m.mtp_hn, m.xn, kHidden, 1, m.eps, m.st));
    if (h_out) CK(cudaMemcpy(h_out, m.xn, sizeof(float) * kHidden, cudaMemcpyDeviceToHost));
    if (logits || ids) {
        if (!m.cfg.head) throw std::runtime_error("GpuLayers::mtp_forward: logits need the GPU LM head");
        m.quant_rot({&m.hd_w}, m.xn, kHidden, 1, 0);
        m.gemv(m.hd_w, m.xn, 1, m.hd_lg);
        if (ids) {   // greedy draft: the id (and the winner's probability for adaptive drafting) instead of the 1 MB logits row
            CK(m.argmax_rows(1, top1p != nullptr));
            CK(cudaMemcpy(m.h_ids, m.hd_ids(), sizeof(int32_t) * 16, cudaMemcpyDeviceToHost));
            ids[0] = m.h_ids[0];
            if (top1p) *top1p = reinterpret_cast<const float *>(m.h_ids)[8];
        } else {
            const size_t nb = sizeof(float) * static_cast<size_t>(m.hd_v);
            CK(cudaMemcpy(m.h_lg, m.hd_lg, nb, cudaMemcpyDeviceToHost));
            std::memcpy(logits, m.h_lg, nb);
        }
    }
}
size_t GpuLayers::head_bytes() const { return p_->hd_bytes; }

void GpuLayers::get_layer_kv(int il, int64_t n, uint8_t * kd, uint8_t * vd) const {
    Impl & m = *p_;
    const LayerD & l = m.L.at(static_cast<size_t>(il));
    if (!l.is_attn || !l.kcache || !l.vcache) throw std::runtime_error("get_layer_kv: layer " + std::to_string(il) + " has no K/V cache on the GPU");
    const size_t unit = m.cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
    CK(cudaMemcpy(kd, l.kcache, n * unit, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vd, l.vcache, n * unit, cudaMemcpyDeviceToHost));
}

void GpuLayers::head(int T, int n_out, float * logits, float * h_rows) {
    Impl & m = *p_;
    if (!m.cfg.head) throw std::runtime_error("GpuLayers::head: no head on the GPU");
    if (T < 1 || T > m.cfg.t_max || n_out < 0 || n_out > 8 || n_out > T) throw std::runtime_error("GpuLayers::head: bad rows");
    CK(op_rmsnorm_rows(m.x, m.hd_norm, m.xn, kHidden, T, m.eps, m.st));
    if (h_rows) CK(cudaMemcpy(h_rows, m.xn, sizeof(float) * kHidden * static_cast<size_t>(T), cudaMemcpyDeviceToHost));
    if (n_out == 0) return;
    const float * src = m.xn + static_cast<size_t>(T - n_out) * kHidden;
    m.quant_rot({&m.hd_w}, src, kHidden, n_out, 0);
    m.gemv(m.hd_w, src, n_out, m.hd_lg);
    const size_t nb = sizeof(float) * static_cast<size_t>(n_out) * static_cast<size_t>(m.hd_v);
    CK(cudaMemcpy(m.h_lg, m.hd_lg, nb, cudaMemcpyDeviceToHost));   // pinned: no driver staging
    std::memcpy(logits, m.h_lg, nb);
}

void GpuLayers::head_ids(int T, int n_out, int32_t * ids, float * h_rows) {
    Impl & m = *p_;
    if (!m.cfg.head) throw std::runtime_error("GpuLayers::head_ids: no head on the GPU");
    if (T < 1 || T > m.cfg.t_max || n_out < 1 || n_out > 8 || n_out > T) throw std::runtime_error("GpuLayers::head_ids: bad rows");
    CK(op_rmsnorm_rows(m.x, m.hd_norm, m.xn, kHidden, T, m.eps, m.st));
    if (h_rows) CK(cudaMemcpy(h_rows, m.xn, sizeof(float) * kHidden * static_cast<size_t>(T), cudaMemcpyDeviceToHost));
    const float * src = m.xn + static_cast<size_t>(T - n_out) * kHidden;
    m.quant_rot({&m.hd_w}, src, kHidden, n_out, 0);
    m.gemv(m.hd_w, src, n_out, m.hd_lg);
    CK(m.argmax_rows(n_out));
    CK(cudaMemcpy(m.h_ids, m.hd_ids(), sizeof(int32_t) * static_cast<size_t>(n_out), cudaMemcpyDeviceToHost));
    for (int r = 0; r < n_out; ++r) ids[r] = m.h_ids[r];
}

void GpuLayers::head_host(const float * h_host, int n, float * logits) {
    Impl & m = *p_;
    if (!m.cfg.head) throw std::runtime_error("GpuLayers::head_host: no head on the GPU");
    if (n < 1 || n > 8 || n > m.cfg.t_max) throw std::runtime_error("GpuLayers::head_host: bad rows");
    CK(cudaMemcpyAsync(m.xn, h_host, sizeof(float) * kHidden * static_cast<size_t>(n), cudaMemcpyHostToDevice, m.st));
    m.quant_rot({&m.hd_w}, m.xn, kHidden, n, 0);
    m.gemv(m.hd_w, m.xn, n, m.hd_lg);
    const size_t nb = sizeof(float) * static_cast<size_t>(n) * static_cast<size_t>(m.hd_v);
    CK(cudaMemcpyAsync(m.h_lg, m.hd_lg, nb, cudaMemcpyDeviceToHost, m.st));
    CK(cudaStreamSynchronize(m.st));
    std::memcpy(logits, m.h_lg, nb);
}

// Full logits stay in VRAM: the head GEMM runs as usual, then head_topk reduces each row to the top-K
// ids/vals (FP16, descending) + FP16 logsumexp on the device and only K*6+2 bytes per row cross D2H.
void GpuLayers::head_topk(const float * h_host, int n, int K, int32_t * ids, uint16_t * vals, uint16_t * lse_out) {
    Impl & m = *p_;
    if (!m.cfg.head) throw std::runtime_error("GpuLayers::head_topk: no head on the GPU");
    if (n < 1 || n > 8 || K < 1 || K > 256 || K > m.hd_v || n > m.cfg.t_max)
        throw std::runtime_error("GpuLayers::head_topk: bad rows or K");
    CK(cudaMemcpyAsync(m.xn, h_host, sizeof(float) * kHidden * static_cast<size_t>(n), cudaMemcpyHostToDevice, m.st));
    m.quant_rot({&m.hd_w}, m.xn, kHidden, n, 0);
    m.gemv(m.hd_w, m.xn, n, m.hd_lg);
    CK(::head_topk(m.hd_lg, m.hd_v, n, K, m.hd_tk, m.hd_tv, m.hd_tl, m.st));
    const size_t nb_i = sizeof(int32_t) * static_cast<size_t>(n) * static_cast<size_t>(K);
    const size_t nb_v = sizeof(uint16_t) * static_cast<size_t>(n) * static_cast<size_t>(K);
    CK(cudaMemcpyAsync(ids, m.hd_tk, nb_i, cudaMemcpyDeviceToHost, m.st));
    CK(cudaMemcpyAsync(vals, m.hd_tv, nb_v, cudaMemcpyDeviceToHost, m.st));
    CK(cudaMemcpyAsync(lse_out, m.hd_tl, sizeof(uint16_t) * static_cast<size_t>(n), cudaMemcpyDeviceToHost, m.st));
    CK(cudaStreamSynchronize(m.st));
}

void GpuLayers::set_snapshot(bool on) {
    if (on && p_->cfg.roll_t <= 0) throw std::runtime_error("snapshots need cfg.roll_t > 0");
    p_->saving = on;
}

void GpuLayers::rollback(int keep) {
    Impl & m = *p_;
    if (m.cfg.roll_t <= 0 || keep < 1 || keep > m.cfg.roll_t) throw std::runtime_error("GpuLayers::rollback: bad keep or no snapshot buffers");
    auto roll = [&](const LayerD & l) {
        if (l.is_attn) return;
        CK(cudaMemcpyAsync(l.conv_state, l.snap_conv, sizeof(float) * kConvCh * (kConvK - 1), cudaMemcpyDeviceToDevice, m.st));
        CK(cudaMemcpyAsync(l.ssm_state, l.snap_ssm, sizeof(float) * kVH * kDH * kDH, cudaMemcpyDeviceToDevice, m.st));
        CK(op_dn_conv(l.sv_qkv, l.conv_w, l.conv_state, m.conv, keep, m.st));
        CK(op_dn_rec(m.conv, l.sv_gate, l.sv_beta, l.sv_z, l.ssm_norm, l.ssm_state, m.attn_o, keep, m.eps, m.st));
    };
    for (const LayerD & l : m.L) roll(l);
    for (int p = 0; p + 1 < m.lp_act; ++p)
        for (int i = 0; i < loopad::kCoreLayers; ++i) roll(m.LP[static_cast<size_t>(p) * loopad::kCoreLayers + static_cast<size_t>(i)]);
    CK(cudaDeviceSynchronize());
}

bool GpuLayers::stream_ready() const { return p_->stage != nullptr; }

void GpuLayers::stream_begin(const float * x_host, int T) {
    Impl & m = *p_;
    if (!m.stage) throw std::runtime_error("prefill streaming is not enabled");
    g_up_s = g_comp_s = g_fetch_s = g_pread_s = g_wait_s = 0;
    if (T < 1 || T > m.cfg.t_max) throw std::runtime_error("stream_begin: T out of range");
    CK(cudaMemcpy(m.x, x_host, static_cast<size_t>(T) * kHidden * sizeof(float), cudaMemcpyHostToDevice));
    if (m.registered) {
        m.build_seq();
        m.cur = m.issued = 0;
        for (int i = 0; i < 2; ++i) CK(cudaEventRecord(m.comp_done[i], m.st));
        m.issue_uploads();
    }
}

void GpuLayers::stream_layer(int il, int T, int pos0, float * conv_state_host, float * ssm_state_host, float * k_host, float * v_host) {
    Impl & m = *p_;
    if (!m.stage || il < m.cfg.n_layers || il >= 64) throw std::runtime_error("stream_layer: layer not streamable");
    const double t0 = now_s();
    LayerD l;
    {
        Planner pl;
        pl.base = m.svec;
        m.plan_stream_layer(il, pl, l, true);
    }
    if (pos0 < 0 || pos0 + T > m.cfg.ctx_max) throw std::runtime_error("stream_layer: position out of range");
    if (l.is_attn) {
        l.kcache = reinterpret_cast<uint8_t *>(m.s_kc);
        l.vcache = reinterpret_cast<uint8_t *>(m.s_vc);
        if (pos0 > 0) {  // earlier positions of this layer come from the host cache
            CK(cudaMemcpy(m.s_kc, k_host, static_cast<size_t>(pos0) * kKVW * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(m.s_vc, v_host, static_cast<size_t>(pos0) * kKVW * sizeof(float), cudaMemcpyHostToDevice));
        }
        m.attention(l, T, pos0, false);
    } else {
        l.conv_state = m.s_conv;
        l.ssm_state = m.s_ssm;
        if (pos0 == 0) {
            CK(cudaMemset(m.s_conv, 0, sizeof(float) * kConvCh * (kConvK - 1)));
            CK(cudaMemset(m.s_ssm, 0, sizeof(float) * kVH * kDH * kDH));
        } else {
            CK(cudaMemcpy(m.s_conv, conv_state_host, sizeof(float) * kConvCh * (kConvK - 1), cudaMemcpyHostToDevice));
            for (int h = 0; h < kVH; ++h) {  // host M[j][i] -> device Mt[i][j]
                const float * src = ssm_state_host + static_cast<size_t>(h) * kDH * kDH;
                float * dst = m.h_stage + static_cast<size_t>(h) * kDH * kDH;
                for (int j = 0; j < kDH; ++j)
                    for (int i = 0; i < kDH; ++i) dst[i * kDH + j] = src[j * kDH + i];
            }
            CK(cudaMemcpy(m.s_ssm, m.h_stage, sizeof(float) * kVH * kDH * kDH, cudaMemcpyHostToDevice));
        }
        m.deltanet(l, T);
    }
    m.ffn(l, T);
    CK(cudaStreamSynchronize(m.st));   // the copy stream keeps uploading the next layer's matrices meanwhile
    g_comp_s += now_s() - t0;
    if (l.is_attn) {
        CK(cudaMemcpy(k_host + static_cast<size_t>(pos0) * kKVW, m.s_kc + static_cast<size_t>(pos0) * kKVW,
                      static_cast<size_t>(T) * kKVW * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v_host + static_cast<size_t>(pos0) * kKVW, m.s_vc + static_cast<size_t>(pos0) * kKVW,
                      static_cast<size_t>(T) * kKVW * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        CK(cudaMemcpy(conv_state_host, m.s_conv, sizeof(float) * kConvCh * (kConvK - 1), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(m.h_stage, m.s_ssm, sizeof(float) * kVH * kDH * kDH, cudaMemcpyDeviceToHost));
        for (int h = 0; h < kVH; ++h) {  // device Mt[i][j] -> host M[j][i]
            const float * src = m.h_stage + static_cast<size_t>(h) * kDH * kDH;
            float * dst = ssm_state_host + static_cast<size_t>(h) * kDH * kDH;
            for (int i = 0; i < kDH; ++i)
                for (int j = 0; j < kDH; ++j) dst[j * kDH + i] = src[i * kDH + j];
        }
    }
}

void GpuLayers::mtp_kv(const float * concat_host, int T, int pos0, float * k_host, float * v_host) {
    Impl & m = *p_;
    if (!m.stage) throw std::runtime_error("mtp_kv needs prefill streaming buffers");
    if (T < 1 || T > m.cfg.t_max || pos0 < 0 || pos0 + T > m.cfg.ctx_max) throw std::runtime_error("mtp_kv: T or position out of range");
    LayerD l;
    WMat eh;
    struct SrcGuard { Impl & m; ~SrcGuard() { m.cur_ix = nullptr; } } guard{m};
    m.cur_ix = &m.mtp_src();
    {
        Planner pl;
        pl.base = m.svec;   // small vectors
        l.attn_norm = m.vec(pl, "blk.64.attn_norm.weight", kHidden, true);
        l.q_norm = m.vec(pl, "blk.64.attn_q_norm.weight", kHD, true);
        l.k_norm = m.vec(pl, "blk.64.attn_k_norm.weight", kHD, true);
    }
    auto load = [&](const char * name, uint8_t * dst) {
        const GgufTensor & t = m.src().get(name);
        if (static_cast<size_t>(t.nbytes) > m.stage_bytes) throw std::runtime_error(std::string("staging buffer too small for ") + name);
        m.upload_tensor(dst, t);   // legacy stream: ordered after the earlier work on the blocking stream st
        return WMat{dst, static_cast<int>(t.type), t.ne[0], t.ne[1], nullptr};
    };
    CK(cudaMemcpy(m.conv, concat_host, static_cast<size_t>(T) * 2 * kHidden * sizeof(float), cudaMemcpyHostToDevice));
    eh = load("blk.64.nextn.eh_proj.weight", m.stage);
    m.quant(m.conv, 2 * kHidden, T, {&eh});
    m.gemv(eh, m.conv, T, m.x);
    CK(op_rmsnorm_rows(m.x, l.attn_norm, m.xn, kHidden, T, m.eps, m.st));
    const WMat wk = load("blk.64.attn_k.weight", m.stage2);
    const WMat wv = load("blk.64.attn_v.weight", m.stage);   // after eh_proj finished (legacy-stream copy waits for st)
    m.quant(m.xn, kHidden, T, {&wk, &wv});
    m.gemv(wk, m.xn, T, m.kproj);
    m.gemv(wv, m.xn, T, m.vproj);
    // q is not needed; qk_prep also writes qbuf from bufA (unused here).
    CK(op_qk_prep(m.bufA, m.kproj, l.q_norm, l.k_norm, m.qbuf, m.kout, T, pos0, m.rope_cos, m.rope_sin, m.eps, m.st));
    CK(cudaStreamSynchronize(m.st));
    CK(cudaMemcpy(k_host + static_cast<size_t>(pos0) * kKVW, m.kout, static_cast<size_t>(T) * kKVW * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v_host + static_cast<size_t>(pos0) * kKVW, m.vproj, static_cast<size_t>(T) * kKVW * sizeof(float), cudaMemcpyDeviceToHost));
}

void GpuLayers::stream_peek(float * x_host, int T) {
    CK(cudaMemcpy(x_host, p_->x, static_cast<size_t>(T) * kHidden * sizeof(float), cudaMemcpyDeviceToHost));
}

void GpuLayers::stream_end(float * x_host, int T) {
    stream_peek(x_host, T);
    if (p_->registered) {
        if (p_->cur != p_->seq.size()) throw std::runtime_error("streamed prefill ended before every matrix was used");
        CK(cudaStreamSynchronize(p_->cp));
    }
    if (std::getenv("QWEN_STREAM_DEBUG")) std::fprintf(stderr, "stream: layers %.2f s (pread %.2f, dma wait %.2f)\n", g_comp_s, g_pread_s, g_wait_s);
    g_up_s = g_comp_s = g_fetch_s = g_pread_s = g_wait_s = 0;
}

namespace {
// Device bytes allocated after the arena (Q8 scratch, Q8_1 activations) plus what the driver adds lazily (module loads,
// CUDA graph instantiation), on top of the memory in use when the plan is checked (CUDA context, about 106 MiB).
// Calibrated on PTQ1_0, 64 layers + GPU head, ctx 131072, t_max 64: arena 7226.8 MiB, projection without margin 7333 MiB,
// nvidia-smi peak over the whole run 7349 MiB (+16). 32 MiB keeps 16 MiB of headroom over that.
constexpr double kScratchMarginMib = 32.0;
}  // namespace

size_t GpuLayers::plan_bytes(const GgufIndex & ix, const GpuConfig & cfg) {
    Impl m(ix, cfg, 0.0f);
    Planner count;
    m.plan(count, false);
    return count.off;
}

double GpuLayers::projected_mib(const GgufIndex & ix, const GpuConfig & cfg) {
    CK(cudaFree(nullptr));   // creates the context, so its memory is part of "in use"
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const double used = static_cast<double>(total_b - free_b) / 1048576.0;
    return used + static_cast<double>(plan_bytes(ix, cfg)) / 1048576.0 + kScratchMarginMib;
}

void GpuLayers::clear_kv() {
    const size_t unit = p_->cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
    for (LayerD & l : p_->L) {
        if (!l.is_attn) continue;
        CK(cudaMemset(l.kcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
        CK(cudaMemset(l.vcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
    }
    for (LayerD & l : p_->LP) {
        if (!l.is_attn) continue;
        CK(cudaMemset(l.kcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
        CK(cudaMemset(l.vcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
    }
    if (p_->cfg.mtp) {
        CK(cudaMemset(p_->mtpL.kcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
        CK(cudaMemset(p_->mtpL.vcache, 0, unit * static_cast<size_t>(p_->cfg.ctx_max)));
    }
    CK(cudaDeviceSynchronize());
}

size_t GpuLayers::state_bytes(int n_pos) const {
    const size_t unit = p_->cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
    size_t b = 0;
    for (const LayerD & l : p_->L) {
        if (l.is_attn) b += 2 * static_cast<size_t>(n_pos) * unit;
        else b += sizeof(float) * (static_cast<size_t>(kConvCh) * (kConvK - 1) + static_cast<size_t>(kVH) * kDH * kDH);
    }
    if (p_->cfg.mtp) b += 2 * static_cast<size_t>(n_pos) * unit;
    for (size_t k = 0; k < static_cast<size_t>(p_->lp_act - 1) * loopad::kCoreLayers; ++k) {
        const LayerD & l = p_->LP[k];
        if (l.is_attn) b += 2 * static_cast<size_t>(n_pos) * unit;
        else b += sizeof(float) * (static_cast<size_t>(kConvCh) * (kConvK - 1) + static_cast<size_t>(kVH) * kDH * kDH);
    }
    return b;
}

namespace {
// The state file I/O bounces through the pinned h_stage buffer (allocated at load, >= 3 MiB): no pageable cudaMemcpy of
// large blocks, which made the driver's own staging show up as transient device memory.
size_t stage_capacity(int t_max) {
    return std::max(static_cast<size_t>(t_max) * 5120, static_cast<size_t>(48) * 128 * 128) * sizeof(float);
}
}  // namespace

void GpuLayers::save_state(int n_pos, const std::function<void(const void *, size_t)> & io) const {
    if (n_pos < 0 || n_pos > p_->cfg.ctx_max) throw std::runtime_error("save_state: n_pos out of range");
    CK(cudaDeviceSynchronize());
    const size_t chunk = stage_capacity(p_->cfg.t_max);
    uint8_t * buf = reinterpret_cast<uint8_t *>(p_->h_stage);
    auto put = [&](const void * dev, size_t bytes) {
        for (size_t o = 0; o < bytes; o += chunk) {
            const size_t n = std::min(chunk, bytes - o);
            CK(cudaMemcpy(buf, static_cast<const uint8_t *>(dev) + o, n, cudaMemcpyDeviceToHost));
            io(buf, n);
        }
    };
    const size_t unit = p_->cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
    for (const LayerD & l : p_->L) {
        if (l.is_attn) {
            put(l.kcache, static_cast<size_t>(n_pos) * unit);
            put(l.vcache, static_cast<size_t>(n_pos) * unit);
        } else {
            put(l.conv_state, sizeof(float) * kConvCh * (kConvK - 1));
            put(l.ssm_state, sizeof(float) * kVH * kDH * kDH);
        }
    }
    if (p_->cfg.mtp) {
        put(p_->mtpL.kcache, static_cast<size_t>(n_pos) * unit);
        put(p_->mtpL.vcache, static_cast<size_t>(n_pos) * unit);
    }
    for (size_t k = 0; k < static_cast<size_t>(p_->lp_act - 1) * loopad::kCoreLayers; ++k) {
        const LayerD & l = p_->LP[k];
        if (l.is_attn) {
            put(l.kcache, static_cast<size_t>(n_pos) * unit);
            put(l.vcache, static_cast<size_t>(n_pos) * unit);
        } else {
            put(l.conv_state, sizeof(float) * kConvCh * (kConvK - 1));
            put(l.ssm_state, sizeof(float) * kVH * kDH * kDH);
        }
    }
}

void GpuLayers::load_state(int n_pos, const std::function<void(void *, size_t)> & io) {
    if (n_pos < 0 || n_pos > p_->cfg.ctx_max) throw std::runtime_error("load_state: n_pos out of range");
    CK(cudaDeviceSynchronize());
    const size_t chunk = stage_capacity(p_->cfg.t_max);
    uint8_t * buf = reinterpret_cast<uint8_t *>(p_->h_stage);
    auto get = [&](void * dev, size_t bytes) {
        for (size_t o = 0; o < bytes; o += chunk) {
            const size_t n = std::min(chunk, bytes - o);
            io(buf, n);
            CK(cudaMemcpy(static_cast<uint8_t *>(dev) + o, buf, n, cudaMemcpyHostToDevice));
        }
    };
    const size_t unit = p_->cfg.kv_iso3 ? 400 : static_cast<size_t>(kKVW) * 4;
    for (LayerD & l : p_->L) {
        if (l.is_attn) {
            get(l.kcache, static_cast<size_t>(n_pos) * unit);
            get(l.vcache, static_cast<size_t>(n_pos) * unit);
        } else {
            get(l.conv_state, sizeof(float) * kConvCh * (kConvK - 1));
            get(l.ssm_state, sizeof(float) * kVH * kDH * kDH);
        }
    }
    if (p_->cfg.mtp) {
        get(p_->mtpL.kcache, static_cast<size_t>(n_pos) * unit);
        get(p_->mtpL.vcache, static_cast<size_t>(n_pos) * unit);
    }
    for (size_t k = 0; k < static_cast<size_t>(p_->lp_act - 1) * loopad::kCoreLayers; ++k) {
        LayerD & l = p_->LP[k];
        if (l.is_attn) {
            get(l.kcache, static_cast<size_t>(n_pos) * unit);
            get(l.vcache, static_cast<size_t>(n_pos) * unit);
        } else {
            get(l.conv_state, sizeof(float) * kConvCh * (kConvK - 1));
            get(l.ssm_state, sizeof(float) * kVH * kDH * kDH);
        }
    }
    CK(cudaDeviceSynchronize());
}

size_t GpuLayers::vram_bytes() const {
    return p_->arena_bytes + static_cast<size_t>(p_->q8.T_max) * p_->q8.in_max +
           static_cast<size_t>(p_->q8.T_max) * (p_->q8.in_max / 32) * sizeof(float) +
           static_cast<size_t>(p_->act.T_max) * p_->act.in_max + 2 * static_cast<size_t>(p_->act.T_max) * (p_->act.in_max / 32) * sizeof(float);
}
size_t GpuLayers::weight_bytes() const { return p_->weights; }
size_t GpuLayers::kv_bytes() const { return p_->kv; }
int GpuLayers::n_layers() const { return p_->cfg.n_layers; }

uint32_t parse_dp4a_mask(const char * list) {
    const std::string s = list ? list : "";
    if (s.empty() || s == "none") return 0;
    struct Name { const char * n; int id; };
    static const Name names[] = {{"q4_0", 2}, {"q3_k", 11}, {"q4_k", 12}, {"q5_k", 13}, {"q6_k", 14}, {"iq4_nl", 20}, {"iq3_s", 21}, {"iq4_xs", 23}};
    uint32_t m = 0;
    if (s == "all") {
        for (const Name & n : names) m |= 1u << n.id;
        return m;
    }
    size_t b = 0;
    while (b <= s.size()) {
        size_t e = s.find(',', b);
        if (e == std::string::npos) e = s.size();
        const std::string tok = s.substr(b, e - b);
        bool found = false;
        for (const Name & n : names) {
            if (tok == n.n || tok == std::to_string(n.id)) { m |= 1u << n.id; found = true; }
        }
        if (!found && !tok.empty()) throw std::runtime_error("unknown dp4a type: " + tok);
        b = e + 1;
    }
    return m;
}
