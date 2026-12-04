#include "server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <thread>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "httplib.h"
#include "nlohmann/json.hpp"
#include "stop_filter.hpp"

extern const unsigned char kWebuiIndex[];
extern const size_t kWebuiIndexSize;
extern const unsigned char kAdminIndex[];
extern const size_t kAdminIndexSize;
extern const unsigned char kTemmlJs[];
extern const size_t kTemmlJsSize;

using json = nlohmann::json;

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr const char * kDefaultModelName = "qwen3.8-27b";
volatile std::sig_atomic_t g_stop_signal = 0;
void on_stop_signal(int sig) { g_stop_signal = sig; }

long long status_kb(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string line;
    const size_t kl = std::strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, kl, key) == 0) return std::atoll(line.c_str() + kl);
    }
    return -1;
}

std::string dump(const json & j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

std::string trim(const std::string & s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

// Length of the longest prefix of s that does not end inside a UTF-8 sequence.
size_t utf8_complete_prefix(const std::string & s) {
    size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) { --i; ++back; }
    if (i == 0) return n;               // only continuation bytes: let them through
    const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
    int need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (need == 1) return n;
    return (n - (i - 1)) >= static_cast<size_t>(need) ? n : i - 1;
}

// Generate a 64-hex-char random key from /dev/urandom (32 random bytes, 256 bit). Returns "" when the
// random bytes cannot be read, so the caller refuses to start instead of serving with a predictable key.
std::string gen_random_key() {
    uint8_t buf[32] = {};
    FILE * f = std::fopen("/dev/urandom", "rb");
    if (!f) return "";
    const size_t got = std::fread(buf, 1, sizeof(buf), f);
    std::fclose(f);
    if (got != sizeof(buf)) return "";
    char out[65]; out[64] = '\0';
    static const char h[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) { out[2 * i] = h[buf[i] >> 4]; out[2 * i + 1] = h[buf[i] & 0xf]; }
    return std::string(out);
}

// Constant-time string comparison to avoid timing side-channels on API key checks.
bool const_time_eq(const std::string & a, const std::string & b) {
    volatile unsigned char diff = a.size() != b.size() ? 1 : 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

// Collect non-loopback IPv4 addresses for LAN setup links in /admin.
std::vector<std::string> detect_lan_ips() {
    std::vector<std::string> ips;
    struct ifaddrs * ifa = nullptr;
    if (getifaddrs(&ifa) != 0 || !ifa) return ips;
    for (struct ifaddrs * p = ifa; p; p = p->ifa_next) {
        if (!p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue;
        char buf[INET_ADDRSTRLEN] = {};
        const auto * sin = reinterpret_cast<const struct sockaddr_in *>(p->ifa_addr);
        if (!inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf))) continue;
        std::string ip(buf);
        if (ip.rfind("127.", 0) == 0 || ip.rfind("169.254.", 0) == 0) continue;
        if (std::find(ips.begin(), ips.end(), ip) == ips.end()) ips.push_back(ip);
    }
    freeifaddrs(ifa);
    return ips;
}

// Returns true when the request is authorised. Always true when api_key is empty.
bool check_auth(const httplib::Request & req, const std::string & api_key) {
    if (api_key.empty()) return true;
    auto it = req.headers.find("Authorization");
    if (it == req.headers.end()) return false;
    const std::string & v = it->second;
    if (v.size() < 7 || v.substr(0, 7) != "Bearer ") return false;
    return const_time_eq(v.substr(7), api_key);
}

// True for the addresses of this machine: 127.0.0.0/8 and ::1 (issue #89).
bool is_loopback_addr(const std::string & ip) {
    if (ip == "::1" || ip == "0:0:0:0:0:0:0:1") return true;
    return ip.rfind("127.", 0) == 0;
}

// True when the request carries the admin key: the header "X-Admin-Key", or a bearer token equal to it.
bool check_admin(const httplib::Request & req, const std::string & admin_key) {
    if (admin_key.empty()) return false;
    auto h = req.headers.find("X-Admin-Key");
    if (h != req.headers.end() && const_time_eq(h->second, admin_key)) return true;
    auto b = req.headers.find("Authorization");
    if (b != req.headers.end() && b->second.size() > 7 && b->second.compare(0, 7, "Bearer ") == 0 &&
        const_time_eq(b->second.substr(7), admin_key)) return true;
    return false;
}

struct Msg { std::string role, content, reasoning; bool has_reasoning = false; };

std::string content_text(const json & c) {
    if (c.is_string()) return c.get<std::string>();
    std::string out;
    if (c.is_array()) {
        for (const auto & it : c) {
            if (it.is_object() && it.contains("text") && it["text"].is_string()) out += it["text"].get<std::string>();
            else if (it.is_string()) out += it.get<std::string>();
        }
    }
    return out;
}

// An assistant message from a client may carry the raw streamed text "<think>\nreasoning\n</think>\n\nanswer".
void split_think(Msg & m) {
    if (m.has_reasoning) return;
    const size_t e = m.content.find("</think>");
    if (e == std::string::npos) return;
    std::string r = m.content.substr(0, e);
    const size_t s = r.find("<think>");
    if (s != std::string::npos) r = r.substr(s + 7);
    m.reasoning = r;
    m.has_reasoning = true;
    m.content = m.content.substr(e + 8);
}

struct Piece { std::string text; bool special; std::vector<int32_t> ids{}; };

// Issue #100: the exact token ids of a reply this engine produced. The generated text is not always the canonical
// BPE segmentation of that text, so tokenizing it again can change the ids and break the KV prefix of the next turn
// (measured: cached id 47 against prompt id 198701 at the same position). Keeping the ids lets the next prompt
// repeat the reply token for token.
struct ReplyIds { bool thinking = false; std::vector<int32_t> ids; };
using ReplyMap = std::unordered_map<std::string, ReplyIds>;

// Qwen3.8 chat template (the jinja template of the GGUF, text-only, no tools). preserve_thinking is on (template default).
std::vector<Piece> build_pieces(const std::vector<Msg> & msgs, bool thinking, const std::string & effort_in,
                                 const ReplyMap * replies) {
    std::vector<Piece> out;
    size_t first = 0;
    std::string sys;
    while (first < msgs.size() && (msgs[first].role == "system" || msgs[first].role == "developer")) {
        const std::string t = trim(msgs[first].content);
        if (!t.empty()) sys += (sys.empty() ? "" : "\n") + t;
        ++first;
    }
    std::string ri;
    if (thinking) {
        std::string eff = effort_in.empty() ? "xhigh" : effort_in;
        if (eff == "high") eff = "xhigh";
        if (eff == "xhigh")
            ri = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, "
                 "and prioritize correctness, consistency, and clarity in the final answer.";
        else if (eff == "low")
            ri = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
        else if (eff != "medium") throw std::runtime_error("Unexpected reasoning effort " + eff + ". Supported types are xhigh (default), medium, and low.");
    }
    if (!sys.empty()) {
        out.push_back({"<|im_start|>system\n", true});
        out.push_back({(ri.empty() ? "" : ri + "\n\n") + sys, false});
        out.push_back({"<|im_end|>\n", true});
    } else if (!ri.empty()) {
        out.push_back({"<|im_start|>system\n", true});
        out.push_back({ri, false});
        out.push_back({"<|im_end|>\n", true});
    }
    for (size_t i = first; i < msgs.size(); ++i) {
        Msg m = msgs[i];
        if (m.role == "user") {
            out.push_back({"<|im_start|>user\n", true});
            out.push_back({trim(m.content), false});
            out.push_back({"<|im_end|>\n", true});
        } else if (m.role == "assistant") {
            // A reply this engine produced: repeat its tokens instead of its text (issue #100). The ids are the
            // exact tokens the model generated, so this turn continues the token stream of the last turn and the KV
            // of the whole conversation stays reusable. A reply from another client (or another engine run) falls
            // through to the text rendering below.
            if (replies) {
                const auto it = replies->find(m.content);
                if (it != replies->end() && it->second.thinking == thinking) {
                    out.push_back({thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n", true});
                    out.push_back({"", false, it->second.ids});
                    out.push_back({"<|im_end|>\n", true});
                    continue;
                }
            }
            const size_t te = m.content.find("<think>");
            const size_t tc = m.content.find("</think>");
            if (te != std::string::npos && tc != std::string::npos && te < tc) {
                // The raw streamed text of the reply. It is rendered verbatim, so the history tokenizes exactly like the reply
                // the model produced and the next turn reuses the KV of the whole conversation instead of prefilling it again
                // (issue #100). The newline right after the opening tag belongs to the generation prefix, not to the reply.
                std::string r = m.content.substr(te + 7, tc - te - 7);
                if (!r.empty() && r[0] == '\n') r.erase(0, 1);
                const std::string a = m.content.substr(tc + 8);   // the newlines the model wrote after the closing tag
                out.push_back({"<|im_start|>assistant\n<think>\n", true});
                out.push_back({r, false});
                out.push_back({"</think>", true});
                out.push_back({a, false});
                out.push_back({"<|im_end|>\n", true});
            } else {
                split_think(m);
                out.push_back({"<|im_start|>assistant\n<think>\n", true});
                out.push_back({trim(m.reasoning), false});
                out.push_back({"\n</think>\n\n", true});
                out.push_back({trim(m.content), false});
                out.push_back({"<|im_end|>\n", true});
            }
        } else {
            throw std::runtime_error("Unexpected message role: " + m.role);
        }
    }
    out.push_back({thinking ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n", true});
    return out;
}

json error_body(const std::string & msg, const std::string & type) { return json{{"error", {{"message", msg}, {"type", type}}}}; }

}  // namespace

int run_server(Engine & eng, Generator & gen, const EngineConfig & cfg, const ServerOptions & opt_in) {
    // Resolve "auto" key before anything else.
    ServerOptions opt = opt_in;
    if (opt.api_key == "auto") {
        opt.api_key = gen_random_key();
        if (opt.api_key.empty()) {
            std::fprintf(stderr, "server: cannot read 32 bytes from /dev/urandom for --api-key auto; pass an explicit --api-key\n");
            return 1;
        }
        std::fprintf(stderr, "api key: %s\n", opt.api_key.c_str());
    } else if (!opt.api_key.empty()) {
        std::fprintf(stderr, "api key: (set)\n");
    }
    // The admin key is the second secret, for the endpoints that change the state (issue #89).
    if (opt.admin_key == "auto") {
        opt.admin_key = gen_random_key();
        if (opt.admin_key.empty()) {
            std::fprintf(stderr, "server: cannot read 32 bytes from /dev/urandom for --admin-key auto; pass an explicit --admin-key\n");
            return 1;
        }
        std::fprintf(stderr, "admin key: %s\n", opt.admin_key.c_str());
    } else if (!opt.admin_key.empty()) {
        std::fprintf(stderr, "admin key: (set)\n");
    }
    if (opt.api_key.empty() && opt.host == "0.0.0.0") {
        std::fprintf(stderr, "warning: --host 0.0.0.0 without --api-key exposes the server without authentication\n");
    }

    httplib::Server svr;
    std::mutex gen_mtx;
    // Issue #100: the replies this engine produced, with their exact token ids. The next prompt repeats those ids
    // instead of tokenizing the text again, so the KV prefix of the conversation survives every turn.
    std::mutex reply_mtx;
    ReplyMap replies;
    std::deque<std::string> reply_order;
    auto remember_reply = [&](const std::string & key, bool thinking, const std::vector<int32_t> & ids) {
        std::lock_guard<std::mutex> lk(reply_mtx);
        if (!replies.count(key)) reply_order.push_back(key);
        replies[key] = ReplyIds{thinking, ids};
        while (reply_order.size() > 8) {   // a handful of recent replies is enough for a conversation
            replies.erase(reply_order.front());
            reply_order.pop_front();
        }
    };
    // Issue #101: the state file keeps the replies, so a resumed engine repeats the same tokens. The map of the
    // server and the copy of the generator are the same list in two shapes.
    auto replies_to_records = [&]() {
        std::vector<ReplyRecord> out;
        std::lock_guard<std::mutex> lk(reply_mtx);
        out.reserve(replies.size());
        for (const auto & kv : replies) out.push_back(ReplyRecord{kv.second.thinking, kv.first, kv.second.ids});
        return out;
    };
    auto restore_replies = [&]() {
        std::lock_guard<std::mutex> lk(reply_mtx);
        replies.clear();
        reply_order.clear();
        for (const ReplyRecord & r : gen.replies()) {
            if (!replies.count(r.text)) reply_order.push_back(r.text);
            replies[r.text] = ReplyIds{r.thinking, r.ids};
        }
    };
    restore_replies();   // a state loaded at startup (--state-load) brings its replies with it
    // The ids of a reply and the text they decode to. When a stop string cut the reply, the text is not the text of
    // those ids: the reply is then not remembered, and the next turn renders it as text again.
    auto reply_tokens = [&](const GenStats & st, bool closed) {
        std::vector<int32_t> ids = st.ids;
        std::string text;
        for (int32_t t : st.ids) text += eng.tok.piece(t, true);
        if (closed) {
            const std::string tag = ThinkTracker::close_tag();
            const std::vector<int32_t> tail = eng.tok.encode(tag, true);
            ids.insert(ids.end(), tail.begin(), tail.end());
            text += tag;
        }
        return std::make_pair(ids, text);
    };
    std::atomic<bool> busy{false};
    std::atomic<int> n_waiting{0};   // requests past auth that hold or wait for gen_mtx (issue #89)

    // Network limits (issue #89): a huge body or a hung socket must not pin the single-GPU server.
    svr.set_payload_max_length(static_cast<size_t>(opt.max_body_mib) << 20);
    svr.set_read_timeout(static_cast<time_t>(opt.net_timeout_s), 0);
    svr.set_write_timeout(static_cast<time_t>(opt.net_timeout_s), 0);
    std::atomic<long long> n_requests{0};
    std::atomic<double> last_tg_tok_s{-1.0};
    const auto t_boot = Clock::now();
    // The API id stays the stable default (clients and the WebUI send it); the GGUF's general.name is reported in /v1/stats.
    const std::string kModelName = kDefaultModelName;

    // One place for the auth check (issue #89): a wrong key costs its IP a growing delay after the
    // 4th failure (2 s cap), and every 401 is logged with the IP and the endpoint — never the key.
    std::mutex auth_fails_mtx;
    std::unordered_map<std::string, int> auth_fails;
    auto auth_gate = [&](const httplib::Request & req, httplib::Response & res, const char * ep) {
        if (check_auth(req, opt.api_key)) {
            std::lock_guard<std::mutex> lk(auth_fails_mtx);
            auth_fails.erase(req.remote_addr);   // a correct key resets the IP's count
            return true;
        }
        int fails = 0;
        {
            std::lock_guard<std::mutex> lk(auth_fails_mtx);
            fails = ++auth_fails[req.remote_addr];
        }
        if (fails > 4) {
            const int ms = std::min(2000, 100 * (fails - 4));
            std::fprintf(stderr, "[auth] throttling %s after %d invalid API keys (%d ms)\n", req.remote_addr.c_str(), fails, ms);
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
        std::fprintf(stderr, "[auth] 401 %s %s (failed attempt %d)\n", req.remote_addr.c_str(), ep, fails);
        res.status = 401;
        res.set_content(dump(error_body("invalid or missing API key", "unauthorized")), "application/json");
        return false;
    };

    // The gate for the endpoints that change the server state (issue #89): they need more than the API
    // key. With --admin-key set, the request must carry that key (header X-Admin-Key, or a bearer token
    // equal to it) — the admin key alone is enough, so a client can hold it without the API key.
    // Without --admin-key, only a client on this machine (loopback) may change the state.
    auto state_gate = [&](const httplib::Request & req, httplib::Response & res, const char * ep) {
        if (check_admin(req, opt.admin_key)) return true;   // the stronger credential
        if (!auth_gate(req, res, ep)) return false;         // the normal API key check (401 + throttle)
        if (opt.admin_key.empty() && is_loopback_addr(req.remote_addr)) return true;
        const char * why = opt.admin_key.empty() ? "state-changing endpoints are localhost-only; start the engine with --admin-key to open them to the network"
                                                 : "this endpoint needs the admin key (header X-Admin-Key)";
        std::fprintf(stderr, "[admin] 403 %s %s (%s)\n", req.remote_addr.c_str(), ep,
                     opt.admin_key.empty() ? "not loopback" : "wrong or missing admin key");
        res.status = 403;
        res.set_content(dump(error_body(why, "forbidden")), "application/json");
        return false;
    };

    auto stats_json = [&]() {
        json j = {{"vram_mib", eng.vram_used_mib()},
                  {"rss_mib", static_cast<double>(status_kb("VmRSS:")) / 1024.0},
                  {"rss_peak_mib", static_cast<double>(status_kb("VmHWM:")) / 1024.0},
                  {"rss_anon_mib", static_cast<double>(status_kb("RssAnon:")) / 1024.0},
                  {"busy", busy.load()},
                  {"cached_tokens", gen.cached_tokens()},
                  {"ctx", cfg.ctx_max},
                  {"gpu_layers", cfg.gpu_layers},
                  {"kv", cfg.kv_iso3 ? "iso3" : "f32"},
                  {"mtp_available", eng.has_mtp()},
                  {"mtp_steps_default", cfg.mtp_steps},
                  {"mtp_adaptive_default", true},
                  {"uptime_s", secs(t_boot, Clock::now())},
                  {"model_name", opt.model_name},
                  {"model_file", opt.model_file},
                  {"checkpoint_tokens", gen.checkpoint_tokens(1)},
                  {"pinned_tokens", gen.checkpoint_tokens(0)},
                  {"state_save", !opt.state_save.empty()},
                  {"state_load", !opt.state_load.empty() || !opt.state_save.empty()},
                  {"api_key_set", !opt.api_key.empty()},
                  {"admin_key_set", !opt.admin_key.empty()},
                  {"lan_ips", detect_lan_ips()},
                  {"requests", n_requests.load()}};
        const double tgs = last_tg_tok_s.load();
        if (tgs >= 0.0) j["tg_tok_s"] = tgs;
        return j;
    };

    auto stats_of = [](const GenStats & st, double live_tg) {
        const int fresh = st.prompt_tokens - st.reused_tokens;
        return json{{"prompt_tokens", st.prompt_tokens}, {"reused_tokens", st.reused_tokens}, {"reuse", st.reuse},
                    {"completion_tokens", st.generated},
                    {"pp_tok_s", st.prefill_s > 0 ? fresh / st.prefill_s : 0.0}, {"prefill_s", st.prefill_s},
                    {"tg_tok_s", live_tg}, {"ttft_ms", st.ttft_s * 1000.0}, {"mtp_steps", st.mtp_steps},
                    {"draft_n", st.draft_n}, {"draft_accepted", st.draft_acc},
                    {"accept_pct", st.draft_n > 0 ? 100.0 * st.draft_acc / st.draft_n : 0.0},
                    {"pld_hits", st.pld_hits}, {"pld_candidates", st.pld_candidates}, {"mtp_fills", st.mtp_fills}, {"cycles", st.cycles}};
    };

    svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(reinterpret_cast<const char *>(kWebuiIndex), kWebuiIndexSize, "text/html; charset=utf-8");
    });
    svr.Get("/assets/temml.js", [](const httplib::Request &, httplib::Response & res) {
        res.set_header("Cache-Control", "public, max-age=86400");
        res.set_content(reinterpret_cast<const char *>(kTemmlJs), kTemmlJsSize, "application/javascript; charset=utf-8");
    });
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        res.set_content(dump(json{{"status", "ok"}, {"busy", busy.load()}}), "application/json");
    });
    svr.Get("/v1/models", [&](const httplib::Request & req, httplib::Response & res) {
        if (!auth_gate(req, res, "GET /v1/models")) return;   // Matches what the client's doctor command expects (#81, #89).
        res.set_content(dump(json{{"object", "list"},
                                  {"data", json::array({json{{"id", kModelName}, {"object", "model"}, {"owned_by", "qwen38-engine"},
                                                             {"created", 0}, {"meta", {{"n_ctx", cfg.ctx_max}, {"n_vocab", eng.n_vocab}}}}})}}),
                        "application/json");
    });
    svr.Get("/v1/stats", [&](const httplib::Request & req, httplib::Response & res) {
        if (!auth_gate(req, res, "GET /v1/stats")) return;
        res.set_content(dump(stats_json()), "application/json");
    });
    // GET /admin — open to anyone on the network; key is injected only when authenticated via Bearer header or ?k=.
    svr.Get("/admin", [&](const httplib::Request & req, httplib::Response & res) {
        std::string html(reinterpret_cast<const char *>(kAdminIndex), kAdminIndexSize);
        const std::string ph = "__API_KEY_PLACEHOLDER__";
        const bool q_ok = !opt.api_key.empty() && req.has_param("k") && const_time_eq(req.get_param_value("k"), opt.api_key);
        const bool authed = check_auth(req, opt.api_key) || q_ok;
        const std::string injected_key = authed ? opt.api_key : "";
        const size_t pos = html.find(ph);
        if (pos != std::string::npos) html.replace(pos, ph.size(), injected_key);
        // The admin key rides along with the API key: the page needs it for the state buttons (issue #89).
        const std::string aph = "__ADMIN_KEY_PLACEHOLDER__";
        const std::string injected_admin = authed ? opt.admin_key : "";
        const size_t apos = html.find(aph);
        if (apos != std::string::npos) html.replace(apos, aph.size(), injected_admin);
        res.set_content(html, "text/html; charset=utf-8");
    });
    // Writes the model state (cached tokens + KV + recurrent state) to the --state-save path given at startup.
    auto save_now = [&]() -> json {
        const auto t0 = Clock::now();
        gen.set_replies(replies_to_records());   // the replies travel with the state (issue #101)
        const size_t b = gen.save_state(opt.state_save);
        const double s = secs(t0, Clock::now());
        std::fprintf(stderr, "state-save: %zu tokens, %.1f MiB in %.2f s to %s\n", gen.cached_tokens(), static_cast<double>(b) / 1048576.0, s,
                     opt.state_save.c_str());
        return json{{"status", "ok"}, {"tokens", gen.cached_tokens()}, {"bytes", b}, {"seconds", s}, {"path", opt.state_save}};
    };
    svr.Post("/v1/state/save", [&](const httplib::Request & req, httplib::Response & res) {
        if (!state_gate(req, res, "POST /v1/state/save")) return;
        if (opt.state_save.empty()) {
            res.status = 400;
            res.set_content(dump(error_body("the server was started without --state-save", "invalid_request_error")), "application/json");
            return;
        }
        std::lock_guard<std::mutex> lk(gen_mtx);
        try {
            res.set_content(dump(save_now()), "application/json");
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(dump(error_body(e.what(), "server_error")), "application/json");
        }
    });
    svr.Post("/v1/state/load", [&](const httplib::Request & req, httplib::Response & res) {
        if (!state_gate(req, res, "POST /v1/state/load")) return;
        const std::string & path = !opt.state_load.empty() ? opt.state_load : opt.state_save;
        if (path.empty()) {
            res.status = 400;
            res.set_content(dump(error_body("the server was started without --state-load or --state-save", "invalid_request_error")),
                            "application/json");
            return;
        }
        std::lock_guard<std::mutex> lk(gen_mtx);
        try {
            const auto t0 = Clock::now();
            const size_t b = gen.load_state(path);
            restore_replies();   // the state brings the replies of the session with it (issue #101)
            const double s = secs(t0, Clock::now());
            std::fprintf(stderr, "state-load: %zu tokens, %.1f MiB in %.2f s from %s\n", gen.cached_tokens(),
                         static_cast<double>(b) / 1048576.0, s, path.c_str());
            res.set_content(dump(json{{"status", "ok"}, {"tokens", gen.cached_tokens()}, {"bytes", b}, {"seconds", s}, {"path", path}}),
                            "application/json");
        } catch (const std::exception & e) {
            res.status = 500;
            res.set_content(dump(error_body(e.what(), "server_error")), "application/json");
        }
    });
    svr.Post("/v1/cache/clear", [&](const httplib::Request & req, httplib::Response & res) {
        if (!state_gate(req, res, "POST /v1/cache/clear")) return;
        std::lock_guard<std::mutex> lk(gen_mtx);
        gen.reset_cache();
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    // OPTIONS preflight — always passes, no auth check.
    svr.Options(R"(/v1/.*)", [](const httplib::Request &, httplib::Response & res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        res.status = 204;
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        auto fail = [&](int code, const std::string & msg, const char * type = "invalid_request_error") {
            res.status = code;
            res.set_content(dump(error_body(msg, type)), "application/json");
        };
        if (!auth_gate(req, res, "POST /v1/chat/completions")) return;
        // One generating, one waiting: anything past that gets 429 + Retry-After instead of hanging
        // silently in the mutex queue (issue #89). The guard decrements on every exit path.
        ++n_waiting;
        struct WaitingGuard { std::atomic<int>& n; ~WaitingGuard() { --n; } } wguard{n_waiting};
        if (n_waiting.load() > 2) {
            res.set_header("Retry-After", "3");
            fail(429, "the engine already has one request running and one queued; retry shortly", "overloaded");
            return;
        }
        json body;
        try { body = json::parse(req.body); } catch (const std::exception & e) { fail(400, std::string("invalid JSON: ") + e.what()); return; }
        if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            fail(400, "messages must be a non-empty array");
            return;
        }
        std::vector<Msg> msgs;
        for (const auto & m : body["messages"]) {
            if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) { fail(400, "each message needs a role"); return; }
            Msg x;
            x.role = m["role"].get<std::string>();
            if (m.contains("content") && !m["content"].is_null()) x.content = content_text(m["content"]);
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) { x.reasoning = m["reasoning_content"].get<std::string>(); x.has_reasoning = true; }
            msgs.push_back(std::move(x));
        }
        if (msgs.back().role == "assistant") { fail(400, "the last message must be from the user"); return; }

        auto num = [&](const char * k, double d) { return body.contains(k) && body[k].is_number() ? body[k].get<double>() : d; };
        GenParams gp;
        gp.checkpoint = true;   // multi-turn: reuse the previous prompt even when the reply does not round-trip token for token
        gp.sp.temperature = static_cast<float>(num("temperature", 0.7));
        gp.sp.top_k = static_cast<int>(num("top_k", 20));
        gp.sp.top_p = static_cast<float>(num("top_p", 0.95));
        gp.sp.min_p = static_cast<float>(num("min_p", 0.0));
        gp.sp.repeat_penalty = static_cast<float>(num("repeat_penalty", 1.0));
        gp.sp.presence_penalty = static_cast<float>(num("presence_penalty", 0.0));
        gp.sp.repeat_last_n = static_cast<int>(num("repeat_last_n", 64));
        gp.sp.seed = body.contains("seed") && body["seed"].is_number_integer() ? body["seed"].get<long long>() : -1;
        gp.max_tokens = static_cast<int>(num("max_tokens", num("max_completion_tokens", 512)));
        if (opt.max_tokens_cap > 0 && gp.max_tokens > opt.max_tokens_cap) {
            std::fprintf(stderr, "[limits] max_tokens %d exceeds server limit, clamped to %d\n", gp.max_tokens, opt.max_tokens_cap);
            gp.max_tokens = opt.max_tokens_cap;
        }
        gp.mtp_steps = static_cast<int>(num("mtp_steps", cfg.mtp_steps));
        auto flag = [&](const char * k, bool d) { return body.contains(k) && body[k].is_boolean() ? body[k].get<bool>() : d; };
        gp.mtp_adaptive = flag("mtp_adaptive", true);    // default on; "mtp_adaptive": false restores the fixed mtp_steps
        // prompt lookup decoding (n-gram drafts), off by default; it runs on the MTP verify path (rollback buffers), so without a
        // draft head it is off and x_stats.pld reports false
        gp.pld_enabled = flag("pld", false) && eng.has_mtp();
        // Up to kPldMax (16) drafts per cycle: the verification batch is 17 rows (issue #57 M2/M3), and the batch the
        // generator builds is capped by Engine::roll_t(), so a smaller VRAM plan degrades it, never overflows.
        gp.pld_max = static_cast<int>(num("pld_max", 4));
        if (gp.pld_max < 1 || gp.pld_max > kPldMax) { fail(400, "pld_max out of range 1..16"); return; }
        // OpenAI `stop`: a string or an array of up to 4 non-empty strings of at most 128 bytes each.
        std::vector<std::string> stops;
        if (body.contains("stop") && !body["stop"].is_null()) {
            const json & sj = body["stop"];
            if (sj.is_string()) stops.push_back(sj.get<std::string>());
            else if (sj.is_array()) {
                for (const auto & e : sj) {
                    if (!e.is_string()) { fail(400, "stop must be a string or an array of strings"); return; }
                    stops.push_back(e.get<std::string>());
                }
            } else { fail(400, "stop must be a string or an array of strings"); return; }
            if (stops.size() > 4) { fail(400, "at most 4 stop strings"); return; }
            for (const std::string & s : stops)
                if (s.empty() || s.size() > 128) { fail(400, "each stop string must have 1..128 bytes"); return; }
        }
        gp.reuse = !(body.contains("cache_prompt") && body["cache_prompt"].is_boolean() && !body["cache_prompt"].get<bool>());
        if (gp.sp.temperature < 0 || gp.sp.top_k < 0 || gp.sp.top_p <= 0 || gp.sp.top_p > 1 || gp.sp.min_p < 0 || gp.sp.min_p > 1 ||
            gp.sp.repeat_penalty <= 0 || gp.max_tokens < 1 || gp.mtp_steps < 0 || gp.mtp_steps > 3) {
            fail(400, "a sampler parameter is out of range (temperature >= 0, top_k >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repeat_penalty > 0, max_tokens >= 1, mtp_steps 0..3)");
            return;
        }
        const bool thinking = !(body.contains("enable_thinking") && body["enable_thinking"].is_boolean() && !body["enable_thinking"].get<bool>());
        const std::string effort = body.contains("reasoning_effort") && body["reasoning_effort"].is_string() ? body["reasoning_effort"].get<std::string>() : "";
        const bool stream = body.contains("stream") && body["stream"].is_boolean() && body["stream"].get<bool>();

        std::vector<int32_t> ids;
        try {
            // Markup pieces are tokenized with special tokens enabled, client text without (it can never become <|im_end|> etc.).
            // Empty client text is dropped and neighbouring markup is merged first, so "<think>\n" + "" + "\n</think>" tokenizes like the
            // text the model generated ("\n\n" is one token), which keeps the cached prefix of the previous turn valid.
            ReplyMap snapshot;
            {
                std::lock_guard<std::mutex> lk(reply_mtx);
                snapshot = replies;
            }
            std::vector<Piece> merged;
            for (const Piece & p : build_pieces(msgs, thinking, effort, &snapshot)) {
                if (p.text.empty() && p.ids.empty()) continue;
                if (p.special && !merged.empty() && merged.back().special) merged.back().text += p.text;
                else merged.push_back(p);
            }
            for (const Piece & p : merged) {
                if (!p.ids.empty()) {   // the exact tokens of a reply of this engine (issue #100)
                    ids.insert(ids.end(), p.ids.begin(), p.ids.end());
                    continue;
                }
                const std::vector<int32_t> t = eng.tok.encode(p.text, p.special);
                ids.insert(ids.end(), t.begin(), t.end());
            }
        } catch (const std::exception & e) { fail(400, e.what()); return; }
        if (static_cast<int>(ids.size()) + 1 >= cfg.ctx_max) {
            fail(400, "the prompt has " + std::to_string(ids.size()) + " tokens, the context is " + std::to_string(cfg.ctx_max), "context_length_exceeded");
            return;
        }
        const std::string id = "chatcmpl-" + std::to_string(++n_requests);
        const long long created = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();

        // Shared by both modes: runs the generation with the engine lock held and calls `emit_text` with UTF-8-safe pieces.
        if (!stream) {
            std::lock_guard<std::mutex> lk(gen_mtx);
            busy = true;
            GenStats st;
            std::string text, pending;
            StopFilter sf(stops, thinking);
            ThinkTracker tt(thinking);
            try {
                gen.run(ids, gp, [&](int32_t t) {
                    pending += eng.tok.piece(t, true);
                    const size_t n = utf8_complete_prefix(pending);
                    const std::string piece = pending.substr(0, n);
                    tt.feed(piece);
                    text += sf.push(piece);
                    pending.erase(0, n);
                    return !sf.hit();
                }, st);
            } catch (const std::exception & e) { busy = false; fail(500, e.what(), "server_error"); return; }
            busy = false;
            if (!sf.hit()) {
                tt.feed(pending);
                text += sf.push(pending) + sf.flush();
            }
            // The reply was cut inside the think block (max_tokens reached, client gone): close the block, so the history of the
            // next turn is the same conversation the model saw and the KV of the reply stays reusable (issue #100).
            const bool cut_think = tt.open();
            if (cut_think) text += ThinkTracker::close_tag();
            std::string full = thinking ? "<think>\n" + text : text;
            json msg = {{"role", "assistant"}};
            const size_t e = full.find("</think>");
            if (thinking && e != std::string::npos && !cut_think) {
                msg["reasoning_content"] = trim(full.substr(8, e - 8));
                msg["content"] = trim(full.substr(e + 8));
            } else {
                msg["content"] = full;
            }
            // Remember the reply when the client got the whole raw text: the next prompt can then repeat its tokens
            // instead of tokenizing the text again (issue #100). With reasoning_content the client holds only the
            // answer, so there is nothing to remember.
            if (!thinking || cut_think) {
                const auto rt = reply_tokens(st, cut_think);
                const std::string body = thinking ? full.substr(8) : full;
                if (rt.second == body) remember_reply(full, thinking, rt.first);
            }
            const double final_tg = st.decode_s > 0 ? st.generated / st.decode_s : 0.0;
            last_tg_tok_s = final_tg;
            json x = stats_of(st, final_tg);
            x.update(stats_json());
            x["stop_matched"] = sf.hit() ? json(sf.matched()) : json(nullptr);
            x["mtp_adaptive"] = gp.mtp_adaptive;
            x["pld"] = gp.pld_enabled;
            res.set_content(dump(json{{"id", id}, {"object", "chat.completion"}, {"created", created}, {"model", kModelName},
                                      {"choices", json::array({json{{"index", 0}, {"message", msg}, {"finish_reason", (st.finish == "stop" || sf.hit()) ? "stop" : "length"}}})},
                                      {"usage", {{"prompt_tokens", st.prompt_tokens}, {"completion_tokens", st.generated}, {"total_tokens", st.prompt_tokens + st.generated}}},
                                      {"x_stats", x}}),
                            "application/json");
            return;
        }

        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_chunked_content_provider("text/event-stream", [&, ids, gp, id, created, thinking, stops](size_t, httplib::DataSink & sink) {
            std::lock_guard<std::mutex> lk(gen_mtx);
            busy = true;
            bool open = true;
            auto send = [&](const json & j) {
                if (!open) return false;
                const std::string s = "data: " + dump(j) + "\n\n";
                if (!sink.write(s.data(), s.size())) open = false;
                return open;
            };
            auto chunk = [&](const json & delta, const json & finish, const json * extra) {
                json j = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", kModelName},
                          {"choices", json::array({json{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}};
                if (extra) j["x_stats"] = *extra;
                return send(j);
            };
            chunk(json{{"role", "assistant"}, {"content", ""}}, nullptr, nullptr);
            std::string sent;   // exactly what the client received as content (issue #100: the reply is remembered by this text)
            if (thinking) { sent += "<think>\n"; chunk(json{{"content", "<think>\n"}}, nullptr, nullptr); }   // the template already put it into the prompt
            GenStats st;
            std::string pending;
            StopFilter sf(stops, thinking);
            ThinkTracker tt(thinking);
            const auto t0 = Clock::now();
            auto t_last = t0;
            Clock::time_point t_first = t0;
            bool got_first = false;
            int n_tok = 0;
            try {
                gen.run(ids, gp, [&](int32_t t) {
                    if (!got_first) { got_first = true; t_first = Clock::now(); }
                    ++n_tok;
                    pending += eng.tok.piece(t, true);
                    const size_t n = utf8_complete_prefix(pending);
                    if (n == 0) return open;
                    json extra;
                    const json * ex = nullptr;
                    const auto now = Clock::now();
                    if (secs(t_last, now) > 0.25) {   // live telemetry about four times a second
                        t_last = now;
                        GenStats live;
                        live.prompt_tokens = static_cast<int>(ids.size());
                        live.generated = n_tok;
                        live.ttft_s = secs(t0, t_first);
                        const double live_tg = secs(t_first, now) > 0 ? (n_tok - 1) / secs(t_first, now) : 0.0;
                        last_tg_tok_s = live_tg;
                        extra = {{"phase", "decode"}, {"completion_tokens", n_tok},
                                 {"tg_tok_s", live_tg},
                                 {"ttft_ms", live.ttft_s * 1000.0}};
                        extra.update(json{{"vram_mib", eng.vram_used_mib()}, {"rss_mib", static_cast<double>(status_kb("VmRSS:")) / 1024.0},
                                          {"draft_n", st.draft_n}, {"draft_accepted", st.draft_acc},
                                          {"accept_pct", st.draft_n > 0 ? 100.0 * st.draft_acc / st.draft_n : 0.0},
                                          {"pld_hits", st.pld_hits}, {"mtp_fills", st.mtp_fills}, {"cycles", st.cycles}});
                        ex = &extra;
                    }
                    const std::string piece = pending.substr(0, n);
                    tt.feed(piece);
                    const std::string out = sf.push(piece);
                    pending.erase(0, n);
                    bool ok = open;
                    if (!out.empty()) sent += out;
                    if (!out.empty() || ex) ok = chunk(out.empty() ? json::object() : json{{"content", out}}, nullptr, ex);
                    return ok && !sf.hit();
                }, st, [&](int done, int total) {
                    json p = {{"phase", "prefill"}, {"prefill_done", done}, {"prefill_total", total}};
                    chunk(json::object(), nullptr, &p);
                });
            } catch (const std::exception & e) {
                send(error_body(e.what(), "server_error"));
            }
            if (!sf.hit()) {
                tt.feed(pending);
                const std::string rest = sf.push(pending) + sf.flush();
                if (!rest.empty()) { sent += rest; chunk(json{{"content", rest}}, nullptr, nullptr); }
            }
            // The reply was cut inside the think block (max_tokens reached, client gone): close the block, so the history of the
            // next turn is the same conversation the model saw and the KV of the reply stays reusable (issue #100).
            const bool cut_think = tt.open();
            if (cut_think) { sent += ThinkTracker::close_tag(); chunk(json{{"content", ThinkTracker::close_tag()}}, nullptr, nullptr); }
            // Remember the reply when the client received exactly the text of these tokens: the next prompt repeats the
            // tokens, so the KV prefix of the conversation survives the turn (issue #100).
            if (open) {
                const auto rt = reply_tokens(st, cut_think);
                const std::string prefix = thinking ? "<think>\n" : "";
                if (sent.size() >= prefix.size() && sent.compare(0, prefix.size(), prefix) == 0 &&
                    rt.second == sent.substr(prefix.size()))
                    remember_reply(sent, thinking, rt.first);
            }
            busy = false;
            const double final_tg = st.decode_s > 0 ? st.generated / st.decode_s : 0.0;
            last_tg_tok_s = final_tg;
            json x = stats_of(st, final_tg);
            x.update(stats_json());
            x["phase"] = "done";
            x["stop_matched"] = sf.hit() ? json(sf.matched()) : json(nullptr);
            x["mtp_adaptive"] = gp.mtp_adaptive;
            x["pld"] = gp.pld_enabled;
            json last = {{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", kModelName},
                         {"choices", json::array({json{{"index", 0}, {"delta", json::object()}, {"finish_reason", (st.finish == "stop" || sf.hit()) ? "stop" : "length"}}})},
                         {"usage", {{"prompt_tokens", st.prompt_tokens}, {"completion_tokens", st.generated}, {"total_tokens", st.prompt_tokens + st.generated}}},
                         {"x_stats", x}};
            send(last);
            if (open) sink.write("data: [DONE]\n\n", 14);
            busy = false;
            sink.done();
            return true;
        });
    });

    std::fprintf(stderr, "server: http://%s:%d  (GET /, /health, /v1/models, /v1/stats; POST /v1/chat/completions)\n", opt.host.c_str(), opt.port);
    // SIGINT / SIGTERM: stop accepting, let a running generation finish (the generation lock), then save the state when
    // --state-save is set. The handler only sets a flag; a watcher thread does the work outside signal context.
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);
    std::atomic<bool> done{false};
    std::thread watcher([&] {
        while (!done.load()) {
            if (g_stop_signal) { svr.stop(); break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });
    const bool ok = svr.listen(opt.host.c_str(), opt.port);
    done = true;
    watcher.join();
    if (!ok && !g_stop_signal) {
        std::fprintf(stderr, "server: cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    if (g_stop_signal) std::fprintf(stderr, "server: signal %d, shutting down\n", static_cast<int>(g_stop_signal));
    if (!opt.state_save.empty()) {
        std::lock_guard<std::mutex> lk(gen_mtx);
        try { save_now(); } catch (const std::exception & e) { std::fprintf(stderr, "state-save failed: %s\n", e.what()); return 1; }
    }
    return 0;
}
