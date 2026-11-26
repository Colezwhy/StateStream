#!/bin/bash
# Qwen3-VL-8B-Instruct as the agent, served with vLLM (one GPU, ~35% of 80 GB is enough).
#   bash scripts/serve_vlm.sh /path/to/Qwen3-VL-8B-Instruct [port]
MODEL=${1:?path to Qwen3-VL-8B-Instruct}; PORT=${2:-8011}
vllm serve "$MODEL" --port "$PORT" --served-model-name qwen3vl8b --max-model-len 8192 --quantization fp8 \
  --gpu-memory-utilization 0.35 --limit-mm-per-prompt '{"image": 2}' --mm-processor-kwargs '{"max_pixels": 235520}'
