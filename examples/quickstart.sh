#!/usr/bin/env bash
set -euo pipefail

# 1. Copy .env.example if .env does not exist (defaults to EM_BASE_URL=local)
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example (local Apple Silicon MLX mode)."
fi

# 2. Synthesize 5-step Reflection QA dataset from the sample corpus (100% local)
engram ingest examples/sample_corpus --out data/demo --local

# 3. Train local MEM LoRA adapter on Apple Silicon (MLX backend)
engram train \
  --data data/demo \
  --backend mlx \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --name demo \
  --iters 100

# 4. Ask a multi-hop question with full 3-stage trace
engram ask \
  "Which cryptography protocol did the lead architect of Project Helios design before joining Meridian Labs?" \
  --adapter artifacts/adapters/demo \
  --local \
  --trace

# 5. Run distractor-noise benchmark
engram eval --corpus examples/sample_corpus --adapter artifacts/adapters/demo --local
