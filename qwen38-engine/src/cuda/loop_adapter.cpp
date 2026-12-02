#include "loop_adapter.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace loopad {
namespace {

using json = nlohmann::json;

[[noreturn]] void fail(const std::string & why, const std::string & path) {
  throw std::runtime_error("loop adapter " + path + ": " + why);
}

struct Dims { int in, out; };

Dims proj_dims(Proj p) {
  switch (p) {
    case P_QKV: return {kHidden, kQkvRows};
    case P_A: case P_B: return {kHidden, kVHeads};
    case P_OUT: return {kSsmOutCols, kHidden};
    case P_Q: return {kHidden, 12288};
    case P_K: case P_V: return {kHidden, 1024};
    case P_O: return {kSsmOutCols, kHidden};
    case P_UP: return {kHidden, 17408};
    case P_DOWN: return {17408, kHidden};
    default: break;
  }
  return {0, 0};
}

const char * proj_key(Proj p) {   // module path inside a layer
  switch (p) {
    case P_QKV: return "linear_attn.in_proj_qkv";
    case P_A: return "linear_attn.in_proj_a";
    case P_B: return "linear_attn.in_proj_b";
    case P_OUT: return "linear_attn.out_proj";
    case P_Q: return "self_attn.q_proj";
    case P_K: return "self_attn.k_proj";
    case P_V: return "self_attn.v_proj";
    case P_O: return "self_attn.o_proj";
    case P_UP: return "mlp.up_proj";
    case P_DOWN: return "mlp.down_proj";
    default: break;
  }
  return "";
}

bool is_attn(int layer) { return layer % 4 == 3; }

// projections of one layer, in a fixed order
std::vector<Proj> layer_projs(int layer) {
  if (is_attn(layer)) return {P_Q, P_K, P_V, P_O, P_UP, P_DOWN};
  return {P_QKV, P_A, P_B, P_OUT, P_UP, P_DOWN};
}

std::string layer_prefix(int layer) {
  if (layer < kCoreEnd) return "core_steps." + std::to_string(layer - kCoreStart) + ".layer.";
  return "coda." + std::to_string(layer - kCoreEnd) + ".";
}

// The full expected tensor table: name -> shape. Exactly kTensors entries.
std::map<std::string, std::vector<int64_t>> expected_tensors() {
  std::map<std::string, std::vector<int64_t>> m;
  auto put = [&](const std::string & n, std::vector<int64_t> s) { m[n] = std::move(s); };
  for (int layer = kCoreStart; layer < kCoreEnd + kCodaLayers; ++layer) {
    const bool core = layer < kCoreEnd;
    for (Proj p : layer_projs(layer)) {
      const Dims d = proj_dims(p);
      const std::string base = layer_prefix(layer) + proj_key(p);
      put(base + ".lora_a", {kLoraRank, d.in});
      put(base + ".lora_b", {d.out, kLoraRank});
      if (core) {
        put(base + ".pass_delta", {kSlots, kLoraRank});
        put(base + ".rem_delta", {kSlots, kLoraRank});
      }
    }
  }
  for (int i = 0; i < kCoreLayers; ++i) {
    const std::string b = "core_steps." + std::to_string(i) + ".mixer.";
    put(b + "delta_kappa", {kHidden});
    put(b + "dkappa_pass", {kSlots, kHidden});
    put(b + "dkappa_rem", {kSlots, kHidden});
    put(b + "gamma", {kHidden});
    put(b + "gamma_pass", {kSlots, kHidden});
    put(b + "gamma_rem", {kSlots, kHidden});
    put(b + "mix_a", {kMixRank, kHidden});
    put(b + "mix_b", {kHidden, kMixRank});
    put(b + "norm.weight", {kHidden});
  }
  const std::string e = "workspace_entry.";
  put(e + "entry_a", {kMixRank, 2 * kHidden});
  put(e + "entry_b", {kHidden, kMixRank});
  put(e + "g_mix_base", {kHidden});
  put(e + "g_mix_pass", {kSlots, kHidden});
  put(e + "g_mix_rem", {kSlots, kHidden});
  put(e + "g_state_base", {kHidden});
  put(e + "g_state_pass", {kSlots, kHidden});
  put(e + "g_state_rem", {kSlots, kHidden});
  put(e + "norm_a.weight", {kHidden});
  put(e + "norm_s.weight", {kHidden});
  return m;
}

uint64_t fnv1a(uint64_t h, const void * data, size_t n) {
  const unsigned char * p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

std::string slurp(const std::string & path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open", path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

}  // namespace

const char * proj_name(Proj p) { return proj_key(p); }

std::string Adapter::resolve(const std::string & spec) {
  const char * m = std::getenv("MODELS");
  const std::string dir = (m && *m ? std::string(m) : std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/models") + "/looped-qwen38";
  if (spec == "v3.1") return dir + "/v3.1/ckpt_200.safetensors";
  if (spec == "v3") return dir + "/ckpt_final.safetensors";
  return spec;
}

std::unique_ptr<Adapter> Adapter::open(const std::string & spec, HeadMap map) {
  std::unique_ptr<Adapter> a(new Adapter());
  a->parse(resolve(spec), map);
  return a;
}

Adapter::~Adapter() {
  if (map_base_ && map_base_ != MAP_FAILED) munmap(map_base_, map_len_);
  std::free(buf_);
}

const Mixer & Adapter::mixer(int core_i) const {
  if (core_i < 0 || core_i >= kCoreLayers) throw std::out_of_range("loop adapter: core layer index");
  return mixers_[core_i];
}

Lora Adapter::lora(int layer, Proj p) const {
  if (layer < kCoreStart || layer >= kCoreEnd + kCodaLayers || p < 0 || p >= P_COUNT) return Lora{};
  return loras_[layer - kCoreStart][p];
}

void Adapter::parse(const std::string & st_path, HeadMap map) {
  path_ = st_path;
  map_ = map;
  // ---- json next to the safetensors
  const std::string json_path = st_path.substr(0, st_path.size() >= 12 && st_path.compare(st_path.size() - 12, 12, ".safetensors") == 0 ? st_path.size() - 12 : st_path.size()) + ".json";
  json meta;
  try { meta = json::parse(slurp(json_path)); } catch (const json::exception & e) { fail(std::string("bad json ") + json_path + ": " + e.what(), st_path); }
  if (!meta.is_object() || !meta.contains("loop_config") || !meta["loop_config"].is_object()) fail("json has no loop_config", st_path);
  version_ = meta.value("version", 1);
  if (version_ != 2) fail("json version " + std::to_string(version_) + " (only version 2 is implemented)", st_path);
  const json & lc = meta["loop_config"];
  auto need_int = [&](const char * k, int v) {
    if (!lc.contains(k) || !lc[k].is_number_integer() || lc[k].get<int>() != v) fail(std::string("loop_config.") + k + " must be " + std::to_string(v), st_path);
  };
  auto need_str = [&](const char * k, const char * v) {
    if (!lc.contains(k) || !lc[k].is_string() || lc[k].get<std::string>() != v) fail(std::string("loop_config.") + k + " must be " + v, st_path);
  };
  need_int("core_start", kCoreStart);
  need_int("core_end", kCoreEnd);
  need_int("mixer_rank", kMixRank);
  need_int("entry_rank", kMixRank);
  need_int("lora_rank", kLoraRank);
  need_int("coda_lora_rank", kLoraRank);
  need_int("coda_lora_layers", kCodaLayers);
  need_str("mode", "gated_workspace");
  need_str("lora_targets", "routing_and_out");
  if (!lc.contains("lora_alpha") || !lc["lora_alpha"].is_number() || lc["lora_alpha"].get<double>() != 32.0) fail("loop_config.lora_alpha must be 32", st_path);
  if (!lc.contains("per_pass_conditioning") || lc["per_pass_conditioning"] != true) fail("loop_config.per_pass_conditioning must be true", st_path);
  if (!lc.contains("max_passes") || !lc["max_passes"].is_number_integer()) fail("loop_config.max_passes missing", st_path);
  max_passes_ = lc["max_passes"].get<int>();
  if (max_passes_ - 1 != kSlots) fail("loop_config.max_passes must be " + std::to_string(kSlots + 1), st_path);
  t_max_ = 0;
  if (meta.contains("T_max")) {
    if (!meta["T_max"].is_number_integer()) fail("T_max is not an integer", st_path);
    t_max_ = meta["T_max"].get<int>();
  } else if (lc.contains("t_max") && lc["t_max"].is_number_integer()) {
    t_max_ = lc["t_max"].get<int>();
  }
  if (t_max_ < 0 || t_max_ > max_passes_) fail("T_max out of range", st_path);
  // LoopConfig.max_trained_slot: max(0, T_max - 2) when T_max >= 2, then min with (slots - 1)
  max_slot_ = (t_max_ >= 2) ? std::min(kSlots - 1, std::max(0, t_max_ - 2)) : kSlots - 1;

  // ---- mmap the safetensors
  int fd = ::open(st_path.c_str(), O_RDONLY);
  if (fd < 0) fail("cannot open", st_path);
  struct stat sb;
  if (fstat(fd, &sb) != 0) { ::close(fd); fail("cannot stat", st_path); }
  file_bytes_ = sb.st_size;
  if (file_bytes_ < 16) { ::close(fd); fail("file too small", st_path); }
  map_len_ = static_cast<size_t>(file_bytes_);
  map_base_ = mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_base_ == MAP_FAILED) fail("mmap failed", st_path);
  const unsigned char * base = static_cast<const unsigned char *>(map_base_);
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (hlen == 0 || hlen > (100u << 20) || 8 + hlen > static_cast<uint64_t>(file_bytes_)) fail("bad safetensors header length", st_path);
  const int64_t data0 = static_cast<int64_t>(8 + hlen);
  json hdr;
  try { hdr = json::parse(std::string(reinterpret_cast<const char *>(base + 8), hlen)); } catch (const json::exception & e) { fail(std::string("bad safetensors header: ") + e.what(), st_path); }
  if (!hdr.is_object()) fail("safetensors header is not an object", st_path);

  const auto want = expected_tensors();
  if (static_cast<int>(want.size()) != kTensors) fail("internal: expected table size", st_path);
  struct Found { int64_t b, e; };
  std::map<std::string, Found> found;
  uint64_t fp = 1469598103934665603ULL;
  fp = fnv1a(fp, &t_max_, sizeof t_max_);
  fp = fnv1a(fp, &version_, sizeof version_);
  int n_tensors = 0;
  for (auto it = hdr.begin(); it != hdr.end(); ++it) {
    const std::string & name = it.key();
    if (name == "__metadata__") continue;
    ++n_tensors;
    auto w = want.find(name);
    if (w == want.end()) fail("unexpected tensor " + name, st_path);
    const json & t = it.value();
    if (!t.is_object() || !t.contains("dtype") || t["dtype"] != "F32") fail("tensor " + name + " is not F32", st_path);
    if (!t.contains("shape") || !t["shape"].is_array()) fail("tensor " + name + " has no shape", st_path);
    std::vector<int64_t> shape;
    for (const auto & d : t["shape"]) {
      if (!d.is_number_integer()) fail("tensor " + name + " bad shape", st_path);
      shape.push_back(d.get<int64_t>());
    }
    if (shape != w->second) fail("tensor " + name + " has the wrong shape", st_path);
    if (!t.contains("data_offsets") || !t["data_offsets"].is_array() || t["data_offsets"].size() != 2) fail("tensor " + name + " has no offsets", st_path);
    const int64_t b = t["data_offsets"][0].get<int64_t>(), e = t["data_offsets"][1].get<int64_t>();
    int64_t n = 4;
    for (int64_t d : shape) n *= d;
    if (b < 0 || e - b != n) fail("tensor " + name + " offsets do not match its shape", st_path);
    if (data0 + e > file_bytes_) fail("tensor " + name + " lies beyond the end of the file (truncated?)", st_path);
    if (b % 4 != 0) fail("tensor " + name + " is not 4-byte aligned inside the data block", st_path);
    found[name] = {b, e};
    fp = fnv1a(fp, name.data(), name.size());
    fp = fnv1a(fp, &b, sizeof b);
    fp = fnv1a(fp, &e, sizeof e);
  }
  if (n_tensors != kTensors) fail("expected " + std::to_string(kTensors) + " tensors, found " + std::to_string(n_tensors), st_path);
  for (const auto & kv : want)
    if (!found.count(kv.first)) fail("missing tensor " + kv.first, st_path);
  // data must tile [0, total) with no gap and no overlap, and fill the file exactly
  std::vector<Found> spans;
  for (const auto & kv : found) spans.push_back(kv.second);
  std::sort(spans.begin(), spans.end(), [](const Found & x, const Found & y) { return x.b < y.b; });
  int64_t cur = 0;
  for (const Found & s : spans) {
    if (s.b != cur) fail("tensor data has a gap or overlap", st_path);
    cur = s.e;
  }
  tensor_bytes_ = cur;
  if (data0 + cur != file_bytes_) fail("file size does not match the tensor data (truncated or trailing bytes)", st_path);
  fp = fnv1a(fp, &file_bytes_, sizeof file_bytes_);
  fingerprint_ = fp;

  // The data block starts at 8 + header length, which is not 4-byte aligned in the published files (v3.1: 8 + 75350):
  // copy it into an aligned buffer owned by the adapter (251 MB; the engine frees the adapter after the device upload).
  buf_ = std::aligned_alloc(64, (static_cast<size_t>(cur) + 63) / 64 * 64);
  if (!buf_) fail("out of memory for the tensor data", st_path);
  std::memcpy(buf_, base + data0, static_cast<size_t>(cur));
  munmap(map_base_, map_len_);
  map_base_ = nullptr;
  const unsigned char * data = static_cast<const unsigned char *>(buf_);

  // ---- every value must be finite
  for (const auto & kv : found) {
    const float * f = reinterpret_cast<const float *>(data + kv.second.b);
    const int64_t n = (kv.second.e - kv.second.b) / 4;
    for (int64_t i = 0; i < n; ++i)
      if (!std::isfinite(f[i])) fail("tensor " + kv.first + " has a non-finite value", st_path);
  }

  auto T = [&](const std::string & name) -> const float * {
    return reinterpret_cast<const float *>(data + found.at(name).b);
  };

  // ---- entry, mixers
  entry_.norm_s = T("workspace_entry.norm_s.weight");
  entry_.norm_a = T("workspace_entry.norm_a.weight");
  entry_.entry_a = T("workspace_entry.entry_a");
  entry_.entry_b = T("workspace_entry.entry_b");
  entry_.g_state_base = T("workspace_entry.g_state_base");
  entry_.g_state_pass = T("workspace_entry.g_state_pass");
  entry_.g_state_rem = T("workspace_entry.g_state_rem");
  entry_.g_mix_base = T("workspace_entry.g_mix_base");
  entry_.g_mix_pass = T("workspace_entry.g_mix_pass");
  entry_.g_mix_rem = T("workspace_entry.g_mix_rem");
  for (int i = 0; i < kCoreLayers; ++i) {
    const std::string b = "core_steps." + std::to_string(i) + ".mixer.";
    Mixer & m = mixers_[i];
    m.norm_w = T(b + "norm.weight");
    m.mix_a = T(b + "mix_a");
    m.mix_b = T(b + "mix_b");
    m.gamma = T(b + "gamma");
    m.gamma_pass = T(b + "gamma_pass");
    m.gamma_rem = T(b + "gamma_rem");
    m.delta_kappa = T(b + "delta_kappa");
    m.dkappa_pass = T(b + "dkappa_pass");
    m.dkappa_rem = T(b + "dkappa_rem");
  }

  // ---- LoRAs, with the head-order permutation of the DeltaNet value heads
  for (int layer = kCoreStart; layer < kCoreEnd + kCodaLayers; ++layer) {
    const bool core = layer < kCoreEnd;
    for (Proj p : layer_projs(layer)) {
      const Dims d = proj_dims(p);
      const std::string b = layer_prefix(layer) + proj_key(p);
      Lora & l = loras_[layer - kCoreStart][p];
      std::vector<float> & own = owned_[layer - kCoreStart][p];
      l.in = d.in;
      l.out = d.out;
      l.a = T(b + ".lora_a");
      l.b = T(b + ".lora_b");
      if (core) { l.pass = T(b + ".pass_delta"); l.rem = T(b + ".rem_delta"); }
      if (map == HeadMap::Derived && !is_attn(layer)) {
        if (p == P_QKV || p == P_A || p == P_B) {
          // rows of lora_b ([out][16]): engine head e takes the adapter row block of hf_head(e)
          own.assign(l.b, l.b + static_cast<size_t>(d.out) * kLoraRank);
          const int row0 = (p == P_QKV) ? kVRow0 : 0;
          const int rows_per_head = (p == P_QKV) ? kHeadDim : 1;
          for (int e = 0; e < kVHeads; ++e)
            std::memcpy(own.data() + static_cast<size_t>(row0 + e * rows_per_head) * kLoraRank,
                        l.b + static_cast<size_t>(row0 + hf_head(e) * rows_per_head) * kLoraRank,
                        sizeof(float) * kLoraRank * rows_per_head);
          l.b = own.data();
        } else if (p == P_OUT) {
          // columns of lora_a ([16][6144]): engine head e (columns e*128..) reads the adapter columns of hf_head(e)
          own.resize(static_cast<size_t>(kLoraRank) * kSsmOutCols);
          for (int r = 0; r < kLoraRank; ++r)
            for (int e = 0; e < kVHeads; ++e)
              std::memcpy(own.data() + static_cast<size_t>(r) * kSsmOutCols + e * kHeadDim,
                          l.a + static_cast<size_t>(r) * kSsmOutCols + hf_head(e) * kHeadDim, sizeof(float) * kHeadDim);
          l.a = own.data();
        }
      }
    }
  }
}

}  // namespace loopad
