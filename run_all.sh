#!/bin/bash
# Reproduce: download the three GGUF files into ../models (see README), then run this script.
set -e
for m in Qwen2.5-0.5B-Instruct-Q4_K_M Llama-3.2-1B-Instruct-Q4_K_M Qwen2.5-1.5B-Instruct-Q4_K_M; do
  python3 run_eval.py --model ../models/$m.gguf --n-arc 150 --ifeval-topics 4 --out results/$m.json
done
