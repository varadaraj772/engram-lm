# Track C Hardware & Resource Preflight Report (Apple M5 Pro, 24 GB)

## 1. Observed System State (2026-12-06)
- **Physical unified memory (`sysctl hw.memsize`):** `25,769,803,776` bytes (`24.0 GB`)
- **Memory pressure (`memory_pressure -Q`):** `81%` free
- **Swap (`sysctl vm.swapusage`):** `1801.19M` used / `1270.81M` free (`3072.00M` total)
- **Active model processes:** None (`mlx`, `engram`, and `ollama` are not running)

## 2. Cached Base Model Verification (Zero Downloads Required)
- **`Qwen/Qwen2.5-1.5B-Instruct` (`MEM` base model):** Cached (`2.9 GB` on disk at `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306`).
- **`Qwen/Qwen2.5-3B-Instruct` (`EM` & Track B reader):** Cached (`5.8 GB` on disk at `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1`).

## 3. Peak Unified Memory Estimates (Sequential Execution Only)
| Stage | Models Loaded | Estimated Peak Unified Memory |
| :--- | :--- | :---: |
| `engram ingest` (`--local`) | `Qwen/Qwen2.5-3B-Instruct` (MLX) | `~6.5 GB` |
| `engram train` (`--backend mlx`) | `Qwen/Qwen2.5-1.5B-Instruct` + LoRA (MLX) | `~4.1 GB` |
| `engram eval --local --rag-reader mlx` | `EM` (`3B`, cached once in `_MODEL_CACHE`) + `MEM` (`1.5B` + LoRA) | `~9.2 GB` |

## 4. Safety Controls
- Run each stage (`ingest` -> `train` -> `eval`) **sequentially**, never concurrently.
- Always pass `HF_HUB_OFFLINE=1` to prevent network model downloads.
- Keep `preflight_check` enabled (`min_free_pct=20.0`, `max_swap_mb=4096.0` under pressure); never use `--force-memory`.
- Stop immediately if `memory_pressure` drops below 20% free or swap grows unexpectedly.
