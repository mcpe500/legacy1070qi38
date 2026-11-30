taskset -c 0-3 /home/user/llama-upstream/build-cuda61/bin/llama-bench -m /home/user/models/inkling2-mini/Inkling-2-Mini-UD-Q2_K_XL.gguf -t 4 -o json -ngl 99 -fa on -ot _exps\\.=CPU -p 512 -n 64 -r 2 
