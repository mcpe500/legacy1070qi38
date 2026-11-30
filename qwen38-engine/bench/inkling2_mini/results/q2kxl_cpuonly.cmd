taskset -c 0-3 /home/user/llama-upstream/build-cuda61/bin/llama-bench -m /home/user/models/inkling2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf -t 4 -o json -ngl 0 -fa on -p 128 -n 32 -r 1 
