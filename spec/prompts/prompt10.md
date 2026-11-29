
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ nano spec/prompts/prompt9.md
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ 
  sudo bash ~/kiro-tmp/run_nvprof.sh
[TIME] kv=f32  n=102400 T=64: reuse kernel 65.85 ms, reuse + slices 57.79 ms, old tiled 1279.86 ms (22.1x)
[TIME] kv=iso3 n=102400 T=64: reuse kernel 77.40 ms, reuse + slices 64.50 ms, old tiled 1703.01 ms (26.4x)
[TIME] kv=iso3 n=102400 decode T=1: split-K 6.885 ms, v2 slices 2.739 ms (2.51x)
nvprof rc=12, report: /home/ivan/kiro-tmp/attn_nvprof.txt
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ 
