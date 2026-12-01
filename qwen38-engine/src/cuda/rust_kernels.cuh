// Opt-in Rust (NVPTX) device kernels (tools/rust_kernels, max-tps FEAT-RK). Default OFF: nothing here runs unless QWEN_RUST != 0.
//   QWEN_RUST = bitmask: 1 = PTQ1_0 LPG decode GEMV (T = 1), 2 = iso3 decode attention (T <= 8), 4 = DeltaNet recurrence dn_rec (T <= 8)
//   QWEN_RUST_CUBIN = path of the cubin built by tools/rust_kernels/build.sh (default tools/rust_kernels/out/rk.cubin)
//   QWEN_RUST_CHECK = 1: shadow mode, the C++ kernel produces the output, the Rust kernel runs into a scratch buffer and a device
//                     compare counts bitwise mismatches (printed at exit as "RK_CHECK ...")
// A requested kernel that cannot be loaded aborts the process (no silent fallback, so measurements are never of the wrong code).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

void rk_init();        // eager module load (call before stream capture); no-op when QWEN_RUST is 0
int rk_mask();         // parsed once from QWEN_RUST
bool rk_check_mode();  // QWEN_RUST_CHECK
// PTQ1_0 LPG GEMV T = 1, SA = true: nm matrices (nm = 1..3). Launches the Rust kernel; with check mode the Rust output goes to scratch
// buffers and is compared with y[i] (written by the C++ kernel launched before).
cudaError_t rk_launch_lpg_t1(int nm, const uint8_t * const * W, float * const * y, const int * out, int in, const int8_t * qx, const float * dx,
                             unsigned grid, size_t smem, cudaStream_t s);
// Compare y[i] with the scratch outputs of the last rk_launch_lpg_t1 in check mode (called after both kernels were enqueued).
void rk_check_lpg(int nm, float * const * y, const int * out, cudaStream_t s);
// iso3 decode attention (dense, no sideband), grid (T * 4, nsl / 4), 128 threads, 512 B dynamic shared memory. In check mode the Rust output
// goes to a scratch partial buffer and rk_check_attn compares it with `part` (written by the C++ kernel launched before).
cudaError_t rk_launch_attn(const float * qbuf, const uint8_t * kc, const uint8_t * vc, float * part, int pos0, const int * pos_dev, int nsl,
                           dim3 grid, cudaStream_t s);
void rk_check_attn(const float * part, size_t floats, cudaStream_t s);
// DeltaNet gated delta rule, one launch (48 blocks x 128 threads, 1056 B shared). The kernel updates state_t in place, so check mode copies the state
// to a scratch first (rk_dn_check_begin), the caller then launches the C++ kernel on the real state, rk_launch_dn runs the Rust kernel on the scratch
// copy and rk_dn_check_end compares state and output. vol selects the DN_VOL variant.
void rk_dn_check_begin(const float * state_t, cudaStream_t s);
cudaError_t rk_launch_dn(const float * conv_out, const float * gate, const float * beta, const float * z, const float * ssm_norm, float * state_t,
                         float * attn_o, int T, float eps, bool vol, cudaStream_t s);
void rk_dn_check_end(const float * state_t, const float * attn_o, int T, cudaStream_t s);
