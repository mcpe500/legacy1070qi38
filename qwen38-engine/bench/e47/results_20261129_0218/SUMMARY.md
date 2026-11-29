# E47 PLD + multi-row verify at ~102K (Bonsai 2.5 27B, GTX 1070 Ti)

| run | tok/s | ms/token | ids vs base | ids vs e46 | cycles | PLD hits / candidates | drafts accepted | accept hist |
|---|---:|---:|---|---|---:|---|---|---|
| base | 16.161 | 61.88 | identical 256/256 | identical 256/256 | 0 | 0 / 0 | 0 / 0 | [0, 0, 0, 0, 0, 0] |
| e46 | 18.228 | 54.86 | identical 256/256 | identical 256/256 | 0 | 0 / 0 | 0 / 0 | [0, 0, 0, 0, 0, 0] |
| pld1_fp32 | 16.451 | 60.79 | identical 256/256 | identical 256/256 | 251 | 9 / 9 | 4 / 9 | [247, 4, 0, 0, 0, 0] |
| pld1_qres | 18.172 | 55.03 | identical 256/256 | identical 256/256 | 251 | 9 / 9 | 4 / 9 | [247, 4, 0, 0, 0, 0] |
| pld1_qres_mr | 18.072 | 55.34 | identical 256/256 | identical 256/256 | 251 | 9 / 9 | 4 / 9 | [247, 4, 0, 0, 0, 0] |
| pld2_fp32 | 16.427 | 60.88 | identical 256/256 | identical 256/256 | 248 | 8 / 16 | 7 / 16 | [244, 1, 3, 0, 0, 0] |
| pld2_qres | 18.168 | 55.04 | identical 256/256 | identical 256/256 | 248 | 8 / 16 | 7 / 16 | [244, 1, 3, 0, 0, 0] |
| pld2_qres_mr | 18.147 | 55.11 | identical 256/256 | identical 256/256 | 248 | 8 / 16 | 7 / 16 | [244, 1, 3, 0, 0, 0] |
| pld4_fp32 | 16.133 | 61.98 | identical 256/256 | identical 256/256 | 244 | 8 / 32 | 11 / 32 | [240, 1, 1, 0, 2, 0] |
| pld4_qres | 17.869 | 55.96 | identical 256/256 | identical 256/256 | 244 | 8 / 32 | 11 / 32 | [240, 1, 1, 0, 2, 0] |
| pld4_qres_mr | 17.848 | 56.03 | identical 256/256 | identical 256/256 | 244 | 8 / 32 | 11 / 32 | [240, 1, 1, 0, 2, 0] |

Expected (lossless speculation): pld*_fp32 identical to base; e46, pld*_qres, pld*_qres_mr identical to e46.

## mr_test.txt
```
bit-exactness: 32 (n, T) cases, multi-row partials vs per-row QRES partials: 0 differing
n=102400, one attention layer incl. combine (best of 20, ms):  T | FP32 decode v2 | QRES per-row | QRES multi-row
  1 |    1.582 |    1.225 |    -  
  2 |    2.916 |    2.312 | 2.7944
  3 |    4.266 |    3.384 | 3.5276
  4 |    5.612 |    4.442 | 3.9331
  5 |    6.920 |    5.465 | 5.6422
```

## kld.txt
```
state prefix 101957 tokens + continuation 64 + 128 teacher-forced decode steps (greedy ids of the production run), reference mode fp32
fp32     mean NLL 0.28455 PPL 1.3292
fp32:40  vs fp32: KLD mean 3.163e-04 median 6.814e-05 p95 1.398e-03 max 4.312e-03 | top-1 128/128 | PPL 1.3307 | dNLL +0.00117 +- 0.00122
qres     vs fp32: KLD mean 3.652e-04 median 7.866e-05 p95 1.427e-03 max 4.071e-03 | top-1 128/128 | PPL 1.3297 | dNLL +0.00043 +- 0.00176
```

