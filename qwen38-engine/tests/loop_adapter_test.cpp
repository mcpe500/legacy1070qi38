// Host loader of the Looped-Qwen3.8-27B adapter: strict validation, slot clamp, head-order permutation, and refusal of
// corrupted files. Needs ~/models/looped-qwen38/{v3.1/ckpt_200,ckpt_final}.{safetensors,json} (scripts/get_models.sh looped).
// Fixture: tests/fixtures/loop_adapter_fixture.txt, values written by numpy from the same files
// (python3 tests/looped_oracle.py --make-fixture), compared bit-exactly.
//   usage: loop_adapter_test [fixture]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "loop_adapter.hpp"

#ifndef LOOP_FIXTURE
#define LOOP_FIXTURE "tests/fixtures/loop_adapter_fixture.txt"
#endif

using namespace loopad;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static std::string slurp(const std::string & p) {
  std::ifstream f(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
static void spit(const std::string & p, const std::string & s) {
  std::ofstream f(p, std::ios::binary);
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

static bool refused(const std::string & path, std::string * why = nullptr) {
  try { auto a = Adapter::open(path); (void) a; } catch (const std::exception & e) { if (why) *why = e.what(); return true; }
  return false;
}

static const float * field(const Adapter & a, const std::string & kind, const std::string & f1, const std::string & f2, const std::string & f3) {
  if (kind == "entry") {
    const Entry & e = a.entry();
    if (f1 == "norm_s") return e.norm_s;
    if (f1 == "entry_a") return e.entry_a;
    if (f1 == "entry_b") return e.entry_b;
    if (f1 == "g_state_pass") return e.g_state_pass;
    if (f1 == "g_mix_rem") return e.g_mix_rem;
    return nullptr;
  }
  if (kind == "mixer") {
    const Mixer & m = a.mixer(std::atoi(f1.c_str()));
    if (f2 == "mix_a") return m.mix_a;
    if (f2 == "mix_b") return m.mix_b;
    if (f2 == "gamma_pass") return m.gamma_pass;
    if (f2 == "dkappa_rem") return m.dkappa_rem;
    if (f2 == "norm_w") return m.norm_w;
    return nullptr;
  }
  if (kind == "lora") {   // lora <layer> <proj> <a|b|pass|rem>
    const int layer = std::atoi(f1.c_str());
    for (int p = 0; p < P_COUNT; ++p) {
      if (f2 != proj_name(static_cast<Proj>(p))) continue;
      const Lora l = a.lora(layer, static_cast<Proj>(p));
      if (f3 == "a") return l.a;
      if (f3 == "b") return l.b;
      if (f3 == "pass") return l.pass;
      if (f3 == "rem") return l.rem;
    }
  }
  return nullptr;
}

static void test_fixture(const std::string & fixture, std::vector<std::unique_ptr<Adapter>> & ads, const std::vector<std::string> & names) {
  std::ifstream f(fixture);
  CHECK(f.good(), "cannot open fixture %s", fixture.c_str());
  std::string line;
  int n = 0, bad = 0;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::string ad, kind, f1, f2, f3, idx_s, val_s;
    ss >> ad >> kind;
    if (kind == "entry") ss >> f1;
    else if (kind == "mixer") ss >> f1 >> f2;
    else ss >> f1 >> f2 >> f3;
    ss >> idx_s >> val_s;
    size_t ai = 0;
    while (ai < names.size() && names[ai] != ad) ++ai;
    if (ai == names.size()) { ++bad; std::printf("fixture names unknown adapter %s\n", ad.c_str()); continue; }
    const float * p = field(*ads[ai], kind, f1, f2, f3);
    if (!p) { ++bad; std::printf("fixture line has no accessor: %s\n", line.c_str()); continue; }
    uint32_t want = static_cast<uint32_t>(std::stoul(val_s, nullptr, 16)), got;
    std::memcpy(&got, p + std::stoll(idx_s), 4);
    ++n;
    if (got != want) { ++bad; if (bad < 8) std::printf("fixture mismatch %s idx %s: got %08x want %08x\n", line.substr(0, 60).c_str(), idx_s.c_str(), got, want); }
  }
  CHECK(n > 400, "fixture has only %d values", n);
  CHECK(bad == 0, "%d fixture values differ", bad);
  std::printf("  fixture: %d values compared bit-exactly, %d bad\n", n, bad);
}

int main(int argc, char ** argv) {
  const std::string fixture = argc > 1 ? argv[1] : LOOP_FIXTURE;

  // ---- permutation: a bijection on 0..47, tiled -> grouped
  {
    std::set<int> seen;
    for (int e = 0; e < kVHeads; ++e) seen.insert(hf_head(e));
    CHECK(seen.size() == kVHeads && *seen.begin() == 0 && *seen.rbegin() == kVHeads - 1, "hf_head is not a bijection");
    CHECK(hf_head(0) == 0 && hf_head(1) == 3 && hf_head(16) == 1 && hf_head(17) == 4 && hf_head(32) == 2 && hf_head(47) == 47, "hf_head values");
  }

  const std::vector<std::string> names = {"v3.1", "v3"};
  std::vector<std::unique_ptr<Adapter>> ads;
  for (const auto & n : names) {
    std::unique_ptr<Adapter> a;
    try { a = Adapter::open(n); } catch (const std::exception & e) { std::printf("FAIL open %s: %s\n", n.c_str(), e.what()); return 1; }
    ads.push_back(std::move(a));
  }
  CHECK(Adapter::resolve("v3.1").find("v3.1/ckpt_200.safetensors") != std::string::npos, "alias v3.1");
  CHECK(Adapter::resolve("v3").find("/ckpt_final.safetensors") != std::string::npos, "alias v3");
  CHECK(Adapter::resolve("/some/path.safetensors") == "/some/path.safetensors", "path passthrough");

  // ---- metadata, per adapter
  CHECK(ads[0]->t_max() == 4 && ads[0]->max_trained_slot() == 2, "v3.1 t_max %d slot %d", ads[0]->t_max(), ads[0]->max_trained_slot());
  CHECK(ads[1]->t_max() == 0 && ads[1]->max_trained_slot() == 6, "v3 t_max %d slot %d", ads[1]->t_max(), ads[1]->max_trained_slot());
  for (auto & a : ads) {
    CHECK(a->version() == 2 && a->max_passes() == 8, "version/max_passes");
    CHECK(a->tensor_bytes() > 250000000 && a->tensor_bytes() < 252000000, "tensor bytes %lld", static_cast<long long>(a->tensor_bytes()));
    CHECK(a->tensor_bytes() % 4 == 0, "tensor bytes align");
    CHECK(a->clamp_slot(-1) == 0 && a->clamp_slot(0) == 0 && a->clamp_slot(a->max_trained_slot()) == a->max_trained_slot() &&
          a->clamp_slot(99) == a->max_trained_slot(), "clamp");
    CHECK(a->lora_scale() == 2.0f, "scale");
  }
  CHECK(ads[0]->fingerprint() != ads[1]->fingerprint(), "fingerprints differ");
  {
    auto again = Adapter::open("v3.1");
    CHECK(again->fingerprint() == ads[0]->fingerprint(), "fingerprint stable");
  }

  // ---- structure: which layer has which LoRA, with the right dims
  for (auto & a : ads) {
    int n_lora = 0, n_core_gated = 0;
    for (int layer = 24; layer < 52; ++layer) {
      const bool attn = (layer % 4) == 3;
      for (int p = 0; p < P_COUNT; ++p) {
        const Lora l = a->lora(layer, static_cast<Proj>(p));
        const bool should = attn ? (p >= P_Q) : (p <= P_OUT || p >= P_UP);
        CHECK((l.a != nullptr) == should && (l.b != nullptr) == should, "layer %d proj %d presence", layer, p);
        if (!l.a) continue;
        ++n_lora;
        CHECK(l.in > 0 && l.out > 0, "dims");
        CHECK((l.pass != nullptr) == (layer < 40) && (l.rem != nullptr) == (layer < 40), "pass/rem only on core layers (layer %d)", layer);
        if (l.pass) ++n_core_gated;
      }
    }
    CHECK(n_lora == 16 * 6 + 12 * 6, "lora count %d", n_lora);   // every layer: 4 attention/DeltaNet projections + up + down
    CHECK(n_core_gated == 16 * 6, "gated count %d", n_core_gated);
    CHECK(a->lora(23, P_UP).a == nullptr && a->lora(52, P_UP).a == nullptr, "outside range");
    const Lora q = a->lora(27, P_Q), qkv = a->lora(24, P_QKV), dn = a->lora(24, P_OUT), up = a->lora(30, P_UP), dw = a->lora(30, P_DOWN);
    CHECK(q.in == 5120 && q.out == 12288, "q dims");
    CHECK(qkv.in == 5120 && qkv.out == 10240, "qkv dims");
    CHECK(dn.in == 6144 && dn.out == 5120, "out dims");
    CHECK(up.in == 5120 && up.out == 17408 && dw.in == 17408 && dw.out == 5120, "mlp dims");
  }

  // ---- bit-exact fixture written by numpy
  test_fixture(fixture, ads, names);

  // ---- head-order mapping: Derived rows of head e == Identity rows of head hf(e); non-DeltaNet tensors untouched
  {
    auto id = Adapter::open("v3.1", HeadMap::Identity);
    auto de = Adapter::open("v3.1", HeadMap::Derived);
    CHECK(id->head_map() == HeadMap::Identity && de->head_map() == HeadMap::Derived, "head_map accessor");
    for (int layer : {24, 25, 26, 40, 41, 42}) {
      const Lora i1 = id->lora(layer, P_QKV), d1 = de->lora(layer, P_QKV);
      CHECK(std::memcmp(d1.b, i1.b, sizeof(float) * kVRow0 * kLoraRank) == 0, "q|k rows are not permuted (layer %d)", layer);
      bool ok = true;
      for (int e = 0; e < kVHeads; ++e)
        ok = ok && std::memcmp(d1.b + static_cast<size_t>(kVRow0 + e * kHeadDim) * kLoraRank,
                               i1.b + static_cast<size_t>(kVRow0 + hf_head(e) * kHeadDim) * kLoraRank, sizeof(float) * kHeadDim * kLoraRank) == 0;
      CHECK(ok, "qkv v-rows layer %d", layer);
      CHECK(std::memcmp(d1.b, i1.b, sizeof(float) * kQkvRows * kLoraRank) != 0, "permutation changes qkv lora_b (layer %d)", layer);
      CHECK(std::memcmp(d1.a, i1.a, sizeof(float) * kLoraRank * kHidden) == 0, "qkv lora_a unchanged");
      for (Proj p : {P_A, P_B}) {
        const Lora i2 = id->lora(layer, p), d2 = de->lora(layer, p);
        bool ok2 = true;
        for (int e = 0; e < kVHeads; ++e)
          ok2 = ok2 && std::memcmp(d2.b + static_cast<size_t>(e) * kLoraRank, i2.b + static_cast<size_t>(hf_head(e)) * kLoraRank, sizeof(float) * kLoraRank) == 0;
        CHECK(ok2, "alpha/beta rows layer %d", layer);
      }
      const Lora i3 = id->lora(layer, P_OUT), d3 = de->lora(layer, P_OUT);
      bool ok3 = true;
      for (int r = 0; r < kLoraRank; ++r)
        for (int e = 0; e < kVHeads; ++e)
          ok3 = ok3 && std::memcmp(d3.a + static_cast<size_t>(r) * kSsmOutCols + e * kHeadDim,
                                   i3.a + static_cast<size_t>(r) * kSsmOutCols + hf_head(e) * kHeadDim, sizeof(float) * kHeadDim) == 0;
      CHECK(ok3, "out_proj columns layer %d", layer);
      CHECK(std::memcmp(d3.b, i3.b, sizeof(float) * kHidden * kLoraRank) == 0 && (d1.pass == nullptr ? i1.pass == nullptr : std::memcmp(d1.pass, i1.pass, sizeof(float) * kSlots * kLoraRank) == 0), "out_proj lora_b / pass tables untouched");
    }
    for (int layer : {27, 31, 43, 51}) {   // attention layers: no permutation at all
      for (int p : {P_Q, P_K, P_V, P_O, P_UP, P_DOWN}) {
        const Lora i1 = id->lora(layer, static_cast<Proj>(p)), d1 = de->lora(layer, static_cast<Proj>(p));
        CHECK(std::memcmp(i1.a, d1.a, sizeof(float) * kLoraRank * i1.in) == 0 && std::memcmp(i1.b, d1.b, sizeof(float) * kLoraRank * i1.out) == 0,
              "layer %d proj %d must be identical in both maps", layer, p);
      }
    }
  }

  // ---- refusal of corrupted files
  {
    char tmpl[] = "/tmp/loop_adapter_test_XXXXXX";
    char * dir = mkdtemp(tmpl);
    CHECK(dir != nullptr, "mkdtemp");
    if (dir) {
      const std::string d = dir;
      const std::string src = Adapter::resolve("v3.1");
      const std::string good = slurp(src);
      const std::string good_json = slurp(src.substr(0, src.size() - 12) + ".json");
      uint64_t hlen;
      std::memcpy(&hlen, good.data(), 8);
      auto write_case = [&](const char * name, const std::string & st, const std::string & js) {
        spit(d + "/" + name + ".safetensors", st);
        if (!js.empty()) spit(d + "/" + name + ".json", js);
        return d + "/" + name + ".safetensors";
      };
      auto replace1 = [](std::string s, const std::string & from, const std::string & to) {
        const size_t pos = s.find(from);
        if (pos == std::string::npos) return std::string();
        s.replace(pos, from.size(), to);
        return s;
      };
      std::string why;
      // control: an intact copy opens
      CHECK(!refused(write_case("ok", good, good_json), &why), "intact copy refused: %s", why.c_str());
      CHECK(refused(write_case("trunc", good.substr(0, good.size() - 100), good_json), &why), "truncated file accepted");
      CHECK(refused(write_case("trail", good + std::string(8, '\0'), good_json), &why), "trailing bytes accepted");
      CHECK(refused(write_case("nojson", good, ""), &why), "missing json accepted");
      { std::string t = good; const float nan = std::numeric_limits<float>::quiet_NaN(); std::memcpy(&t[8 + hlen + 4096], &nan, 4);
        CHECK(refused(write_case("nan", t, good_json), &why) && why.find("non-finite") != std::string::npos, "NaN accepted (%s)", why.c_str()); }
      { std::string h = replace1(good, "\"F32\"", "\"F16\"");
        CHECK(!h.empty() && refused(write_case("f16", h, good_json), &why) && why.find("F32") != std::string::npos, "F16 dtype accepted (%s)", why.c_str()); }
      { std::string h = replace1(good, "\"shape\":[16,5120]", "\"shape\":[16,5121]");
        CHECK(!h.empty() && refused(write_case("shape", h, good_json), &why), "wrong shape accepted"); }
      { std::string h = replace1(good, "workspace_entry.entry_a", "workspace_entry.entry_x");
        CHECK(!h.empty() && refused(write_case("rename", h, good_json), &why), "renamed tensor accepted"); }
      { std::string h = good; h[0] = static_cast<char>(0xff); h[7] = static_cast<char>(0x7f);
        CHECK(refused(write_case("hlen", h, good_json), &why), "absurd header length accepted"); }
      CHECK(refused(write_case("core", good, replace1(good_json, "\"core_start\": 24", "\"core_start\": 20")), &why), "core_start 20 accepted");
      CHECK(refused(write_case("rank", good, replace1(good_json, "\"lora_rank\": 16", "\"lora_rank\": 8")), &why), "lora_rank 8 accepted");
      CHECK(refused(write_case("mode", good, replace1(good_json, "gated_workspace", "anchor_reset")), &why), "mode anchor_reset accepted");
      CHECK(refused(write_case("targets", good, replace1(good_json, "routing_and_out", "out_only")), &why), "out_only accepted");
      CHECK(refused(write_case("ver", good, replace1(good_json, "\"version\": 2", "\"version\": 1")), &why), "version 1 accepted");
      CHECK(refused(write_case("badjson", good, "{not json"), &why), "malformed json accepted");
      CHECK(refused(d + "/does_not_exist.safetensors", &why), "missing file accepted");
      // T_max from the json steers the slot clamp
      { auto a = Adapter::open(write_case("tmax3", good, replace1(good_json, "\"T_max\": 4", "\"T_max\": 3")));
        CHECK(a->t_max() == 3 && a->max_trained_slot() == 1, "T_max 3 -> slot 1 (%d)", a->max_trained_slot()); }
      { auto a = Adapter::open(write_case("tmax8", good, replace1(good_json, "\"T_max\": 4", "\"T_max\": 8")));
        CHECK(a->max_trained_slot() == 6, "T_max 8 -> slot 6 (%d)", a->max_trained_slot()); }
      std::string cmd = "rm -rf '" + d + "'";
      if (std::system(cmd.c_str()) != 0) std::printf("warning: could not remove %s\n", d.c_str());
    }
  }

  std::printf("loop_adapter_test: %d checks, %d failed -> %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
