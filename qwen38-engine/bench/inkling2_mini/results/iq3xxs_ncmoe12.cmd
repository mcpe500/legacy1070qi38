taskset -c 0-3 /home/user/llama-upstream/build-cuda61/bin/llama-bench -m /home/user/models/inkling2-mini/Inkling-2-Mini-UD-IQ3_XXS.gguf -t 4 -o json -ngl 99 -fa on -ncmoe 12 -p 0 -n 64 -r 2 
