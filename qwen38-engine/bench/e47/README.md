# E47 evidence (not in production)

Multi-row verify kernel (`attn_i8_mr<T>`, QRES K, shared iso3 decode) and the PLD-only verify path, built and measured in the
isolated copy `~/kiro-tmp/exp45/qwen38-engine` (base `bb09b16` + E45/E46/E47 changes: `exp45_full_e47.patch`, against
`git archive bb09b16`). `mr_test.cu`, `run_pld_verify_102k.sh` and the KLD tool need that copy (they call the exp45-only
launchers); `mr_tiling_test.cpp` is standalone (CPU only). Results of the final run: `results_20261129_0218/`.
Decision (spec/AGENTS/KIRO-USAGE.md E47): bit-exact, but no gain on this workload; not merged.
