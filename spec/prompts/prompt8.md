
ivan@ivanserver:~$ 
  sudo /usr/local/cuda-12.6/bin/ncu --set full -k regex:attention_kernel_decode_iso3 -c 4 \
    -o /tmp/attn_prof /home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine/build/attn_long_test 102400 time
[sudo] password for ivan: 
==PROF== Connected to process 839135 (/home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine/build/attn_long_test)
[TIME] kv=f32  n=102400 T=64: reuse kernel 66.42 ms, reuse + slices 58.13 ms, old tiled 1253.19 ms (21.6x)
[TIME] kv=iso3 n=102400 T=64: reuse kernel 76.79 ms, reuse + slices 64.50 ms, old tiled 1704.53 ms (26.4x)
==ERROR== Profiling is not supported on device 0. To find out supported GPUs refer --list-chips option.
[TIME] kv=iso3 n=102400 decode T=1: split-K 6.893 ms, v2 slices 2.754 ms (2.50x)
[TIME] kv=iso3 n=102400 decode T=5: split-K 29.021 ms, v2 slices 12.170 ms (2.38x)
attn_long_test: PASS (0 failing cases)
==PROF== Disconnected from process 839135
ivan@ivanserver:~$ 
