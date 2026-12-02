// Host loader of a Looped-Qwen3.8-27B adapter (sliderforthewin/Looped-Qwen3.8-27B: v3.1 ckpt_200, v3 ckpt_final).
// Strict: the file must be exactly the layout the engine implements (core layers 24..39, gated_workspace, LoRA rank 16,
// mixer/entry rank 128, coda LoRA on layers 40..51, targets routing_and_out, 682 FP32 tensors with the exact shapes).
// Anything else is refused with std::runtime_error. The tensors live in one aligned host buffer (251 MB) owned by the Adapter, plus owned copies of the
// head-order permuted LoRA matrices (see HeadMap).
//
// Head order: the adapter is trained in the HF Gated DeltaNet order, where the 48 value heads are grouped by key head
// (hf = 3 * (v % 16) + v / 16 for the engine's tiled order v = nk + 16 * rep). The engine keeps the value heads tiled.
// With HeadMap::Derived the loader permutes, per DeltaNet layer, the value rows of in_proj_qkv.lora_b (rows 4096..10239),
// the rows of in_proj_a/b.lora_b (48) and the columns of out_proj.lora_a (6144) into engine order. HeadMap::Identity
// leaves them untouched (used only by the mapping experiment).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace loopad {

constexpr int kHidden = 5120;
constexpr int kCoreStart = 24, kCoreEnd = 40, kCoreLayers = 16;
constexpr int kCodaLayers = 12;            // layers 40..51 carry LoRA
constexpr int kLayersWithLora = kCoreLayers + kCodaLayers;
constexpr int kLoraRank = 16, kMixRank = 128;
constexpr int kSlots = 7;                  // rows of every pass_delta / rem_delta / g_* / dkappa_* table
constexpr int kTensors = 682;
constexpr int kVHeads = 48, kKHeads = 16, kHeadDim = 128;
constexpr int kQkvRows = 10240, kVRow0 = 4096;   // in_proj_qkv: q 2048 | k 2048 | v 6144
constexpr int kSsmOutCols = 6144;

// Projections that carry a LoRA, in the order the model uses them.
enum Proj : int {
  P_QKV = 0, P_A, P_B, P_OUT,    // Gated DeltaNet in_proj_qkv, in_proj_a (ssm_alpha), in_proj_b (ssm_beta), out_proj (ssm_out)
  P_Q, P_K, P_V, P_O,            // Gated Attention q_proj (with gate), k_proj, v_proj, o_proj
  P_UP, P_DOWN,                  // MLP up_proj, down_proj
  P_COUNT
};
const char * proj_name(Proj p);

enum class HeadMap { Derived, Identity };

// engine value-head index (tiled) -> adapter (HF grouped) value-head index
inline int hf_head(int e) { return 3 * (e % kKHeads) + e / kKHeads; }

struct Lora {                     // y += scale * B (gate .* (A x)), gate = 1 + pass[pi] + rem[ri] (core layers only)
  const float * a = nullptr;      // [16][in]
  const float * b = nullptr;      // [out][16]
  const float * pass = nullptr;   // [7][16] or null (coda)
  const float * rem = nullptr;    // [7][16] or null (coda)
  int in = 0, out = 0;
};

struct Mixer {                    // CrossPassMixer of core layer i (layer index 24 + i)
  const float * norm_w = nullptr;                        // [5120], nn.RMSNorm eps 1e-5
  const float * mix_a = nullptr;                         // [128][5120]
  const float * mix_b = nullptr;                         // [5120][128]
  const float * gamma = nullptr, * gamma_pass = nullptr, * gamma_rem = nullptr;     // [5120], [7][5120], [7][5120]
  const float * delta_kappa = nullptr, * dkappa_pass = nullptr, * dkappa_rem = nullptr;
};

struct Entry {                    // WorkspaceEntry
  const float * norm_s = nullptr, * norm_a = nullptr;    // [5120]
  const float * entry_a = nullptr;                       // [128][10240] (columns: norm_s(m_prev) | norm_a(anchor))
  const float * entry_b = nullptr;                       // [5120][128]
  const float * g_state_base = nullptr, * g_state_pass = nullptr, * g_state_rem = nullptr;
  const float * g_mix_base = nullptr, * g_mix_pass = nullptr, * g_mix_rem = nullptr;
};

class Adapter {
 public:
  // `spec` is an alias ("v3.1", "v3", resolved under models_dir/looped-qwen38) or a path to a .safetensors file whose
  // .json sits next to it. Throws std::runtime_error on any mismatch.
  static std::unique_ptr<Adapter> open(const std::string & spec, HeadMap map = HeadMap::Derived);
  static std::string resolve(const std::string & spec);   // alias -> safetensors path
  ~Adapter();
  Adapter(const Adapter &) = delete;
  Adapter & operator=(const Adapter &) = delete;

  const std::string & path() const { return path_; }
  int version() const { return version_; }
  int t_max() const { return t_max_; }                   // 0 = absent in the json
  int max_passes() const { return max_passes_; }          // json loop_config.max_passes (8)
  int max_trained_slot() const { return max_slot_; }      // clamp cap for the pass / remaining indices (t_max-2, or 6)
  // slot actually used for pass index / remaining-pass index (>= 0): clamp(idx, 0, max_trained_slot)
  int clamp_slot(int idx) const { return idx < 0 ? 0 : (idx > max_slot_ ? max_slot_ : idx); }
  HeadMap head_map() const { return map_; }
  float lora_scale() const { return 2.0f; }               // alpha / rank = 32 / 16
  int64_t file_bytes() const { return file_bytes_; }
  int64_t tensor_bytes() const { return tensor_bytes_; }  // sum of all tensors (the VRAM the engine needs)
  uint64_t fingerprint() const { return fingerprint_; }   // FNV-1a over the json fields and every tensor name, shape and offset

  const Entry & entry() const { return entry_; }
  const Mixer & mixer(int core_i) const;                  // core_i = layer - 24, 0..15
  // LoRA of a layer 24..51 and projection; a == nullptr when the layer has no such projection
  Lora lora(int layer, Proj p) const;
  bool is_attention_layer(int layer) const { return layer % 4 == 3; }

 private:
  Adapter() = default;
  void parse(const std::string & st_path, HeadMap map);

  std::string path_;
  int version_ = 0, t_max_ = 0, max_passes_ = 0, max_slot_ = 6;
  HeadMap map_ = HeadMap::Derived;
  int64_t file_bytes_ = 0, tensor_bytes_ = 0;
  uint64_t fingerprint_ = 0;
  void * map_base_ = nullptr;
  void * buf_ = nullptr;      // aligned copy of the tensor data block
  size_t map_len_ = 0;
  Entry entry_;
  Mixer mixers_[kCoreLayers];
  Lora loras_[kLayersWithLora][P_COUNT];
  std::vector<float> owned_[kLayersWithLora][P_COUNT];
};

}  // namespace loopad
