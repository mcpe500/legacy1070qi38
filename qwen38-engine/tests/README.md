# tests

Parity numerik, kernel CUDA, rollback, state round-trip, server API, dan logika WebUI.

| Tes | Cakupan |
|---|---|
| `layer01_parity` | parity layer CPU terhadap dump referensi |
| `foundation_test` | konversi FP16 dan iso3 byte-identik |
| `mt_dot_test` | kernel multi-token W4A8 |
| `stop_filter_test` | stop string yang terpotong antar-token/chunk |
| `gemv_parity`, `q8_gemv_parity` | dequantisasi dan GEMV vs libggml |
| `gpu_layers_parity` | parity layer CUDA |
| `iso3_gpu_test` | bytes iso3 GPU vs referensi host |
| `ternary_test`, `ternary_real_test` | kernel ternary sintetis dan bobot Bonsai nyata |
| `attn_long_test` | fast vs tiled dan tiled vs double reference sampai 131072 posisi |
| `loop_adapter_test`, `loop_ops_test` | loader adapter Looped-Qwen3.8 (1360 cek) dan operator CUDA FP32 (450 cek) |
| `loop_glue_dump` + `looped_oracle.py --tier B` | tap pada forward nyata, tiap operator adapter dihitung ulang dengan kelas referensi MLX (1610 cek) |
| `loop_invariants_test`, `looped_invariants.sh` | invarian jalur loop pada model nyata: cache per-pass, chunk, rollback (token tolakan berbeda, panggilan MTP di antaranya), replay loop verifikasi == decode greedy (bit-identik), `Generator` MTP lossless dalam satu engine (`gen`), state, server (multi-turn, `--state-load` lalu giliran berikutnya memakai ulang semua token tersimpan), planner, penolakan opsi loop yang salah, NLL pemetaan head |
| `server_test.py`, `curl_check.sh` | endpoint, SSE, error, cache, dan multi-turn |
| `webui_test.py` | parser `<think>`/SSE dan wiring DOM di QuickJS |
| `net_hardening.py` | paparan jaringan (issue #89): tolak bind tanpa key, 401/throttle, 413, cap `max_tokens`, 429 + `Retry-After`, admin key untuk endpoint state, loopback-only tanpa admin key |
| `tls_proxy.py` (+ `sniff.py`) | bukti TLS (issue #89): key tidak ada di capture leg TLS, ada di kontrol `http://` polos, dan tidak ada di jalur veth dari network namespace kedua; butuh Caddy dan user namespace |

Status: **sudah terisi dan dipakai**. Ikuti `.agents/skills/webui-and-parity-bench/SKILL.md`.
