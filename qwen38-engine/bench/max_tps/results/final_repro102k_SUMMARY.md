# 102K reproduction (Ternary Bonsai 2.5 27B PTQ1_0)

| config | decode tok/s | ms/token | prefill reused | ids vs fp32_ref | ids vs expected (bb09b16) |
|---|---:|---:|---:|---|---|
| fp32_ref | 18.545 | 53.92 | 101957 | identical 256/256 | identical 256/256 |
| default | 19.389 | 51.58 | 101957 | identical 256/256 | identical 256/256 |
| int8 | 19.200 | 52.08 | 101957 | identical 256/256 | identical 256/256 |

Measured on the reference machine (GTX 1070 Ti, driver 580.178.04, CUDA 12.6): fp32_ref 16.04, default 16.44-16.47,
int8 18.19-18.22 tok/s; all three identical to the expected ids (spec/AGENTS/KIRO-USAGE.md E48).

