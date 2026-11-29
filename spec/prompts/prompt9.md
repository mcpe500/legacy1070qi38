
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
ivan@ivanserver:~$ cd kiroween-2026/legacy1070qi38/
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ nano spec/prompts/prompt8.md
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ cd /home/ivan/kiroween-2026/legacy1070qi38/qwen38-engine
  sudo env LD_LIBRARY_PATH=/usr/local/cuda-12.6/extras/CUPTI/lib64:/usr/local/cuda-12.6/lib64 \
    /usr/local/cuda-12.6/bin/nvprof --kernels attention_kernel_decode_iso3 \
    --metrics
  achieved_occupancy,ipc,issue_slot_utilization,dram_read_throughput,l2_read_throughput,tex_cache_throughput,tex_cache_hit_rate,gld_transactions_per_request,gld_efficiency,stall_memory_dependency,stall_ 
  exec_dependency,stall_pipe_busy,stall_memory_throttle,stall_not_selected,stall_sync,stall_inst_fetch,stall_constant_memory_dependency,inst_executed_global_loads,warp_execution_efficiency \
    --log-file /home/ivan/kiro-tmp/attn_nvprof.txt \
    build/attn_long_test 102400 time
  sudo chown ivan:ivan /home/ivan/kiro-tmp/attn_nvprof.txt
======== Error: Missing argument for option : --metrics
======== Warning: The option --kernels "attention_kernel_decode_iso3" has no effect. The --kernels <kernel filter> option applies to --events, --metrics and --source-level-analysis options that follow it.
======== Error: missing command-line arguments.
achieved_occupancy,ipc,issue_slot_utilization,dram_read_throughput,l2_read_throughput,tex_cache_throughput,tex_cache_hit_rate,gld_transactions_per_request,gld_efficiency,stall_memory_dependency,stall_: command not found
exec_dependency,stall_pipe_busy,stall_memory_throttle,stall_not_selected,stall_sync,stall_inst_fetch,stall_constant_memory_dependency,inst_executed_global_loads,warp_execution_efficiency: command not found
chown: cannot access '/home/ivan/kiro-tmp/attn_nvprof.txt': No such file or directory
ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ nano spec/prompts/prompt9.md
ivan@ivanserver:~/kiroween-2026/legacy1070qi38/qwen38-engine$ cd ..
ivan@ivanserver:~/kiroween-2026/legacy1070qi38$ nano spec/prompts/prompt9.md
