// Embedded HTTP/SSE server (cpp-httplib): OpenAI-compatible POST /v1/chat/completions (stream and non-stream), GET /v1/models,
// GET /health, GET /v1/stats, and GET / with the single-file WebUI compiled into the binary. One generation at a time.
#pragma once
#include <string>

#include "engine.hpp"
#include "generator.hpp"

struct ServerOptions {
    std::string host = "127.0.0.1";   // loopback by default; --host 0.0.0.0 exposes it on the network
    int port = 8080;
    // --state-save with --server: POST /v1/state/save writes the current model state there (the path is fixed at startup,
    // clients cannot choose it), and so does a clean shutdown (SIGINT / SIGTERM).
    std::string state_save;
    std::string state_load;   // --state-load path (or falls back to state_save for POST /v1/state/load)
    std::string model_name;   // general.name of the GGUF, reported by /v1/stats (the API model id stays qwen3.8-27b)
    std::string model_file;   // basename of the GGUF (and of the --mtp-gguf sidecar), reported by /v1/stats
    // --api-key <key>|auto : when set, all /v1/* endpoints (except /health) require "Authorization: Bearer <key>".
    // "auto" generates a random 64-hex-char key (32 random bytes) at startup and prints it to stderr.
    std::string api_key;
    // --admin-key <key>|auto : the second secret, for the endpoints that change the server state
    // (POST /v1/cache/clear, /v1/state/save, /v1/state/load). The request may send it in the header
    // "X-Admin-Key" or as "Authorization: Bearer <admin-key>". Without --admin-key those endpoints
    // answer only to clients on this machine (loopback); with it, to whoever holds the admin key.
    std::string admin_key;
    // ---- network exposure limits (issue #89): the defaults are the safe ones -------------------
    bool insecure_no_auth = false;   // --insecure-no-auth: run a non-loopback bind without a key, explicitly
    int max_body_mib = 32;           // --max-body-mib N: request body cap; bigger requests get 413
    int net_timeout_s = 900;         // --net-timeout-s N: read/write timeout of the HTTP server
    int max_tokens_cap = 0;          // --max-tokens-cap N: server-side clamp on max_tokens (0 = unlimited)
};

int run_server(Engine & eng, Generator & gen, const EngineConfig & cfg, const ServerOptions & opt);
