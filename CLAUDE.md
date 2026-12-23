# CLAUDE.md

Context for picking this project up in Claude Code. The full write-up, with results and figures, is in `README.md`.

## What this is

Experiments on whether superposition in LLMs behaves like a Bloom filter (related concepts sharing "bits", a threshold reading them out), and whether compressing an aligned model breaks its safety behaviour faster than its general quality. Models: GPT-2 small, Gemma 2 2B and Gemma 2 2B-it, with public sparse autoencoders (`gpt2-small-res-jb`, Gemma Scope).

## Where things stand

- Experiments 1-4 (ghost features, margins and quantisation, feature-aware GPTQ, threshold gap) are finished. Supported: interference grows with load and follows meaning. Not supported: a protective threshold margin, or margins as a compression tool.
- Experiment 5 (safety audit, `notebooks/safety_audit.ipynb`) is finished through the layer check:
  - 4-bit round-to-nearest raised harmful compliance from 1.6% to 5.5% with perplexity up 6%; GPTQ 4-bit kept refusals at 97.7% (full precision 98.4%).
  - At 3 bits (83.6% refusals), keeping only the MLP of layer 18 or layer 21 at full precision (3.1% of weights) restored refusals to 96-97%. Layers 5, 12 and 23, and layer 21's attention, did not.
- Correction already made: an earlier "on/off asymmetry" compared percentages over very different totals. Always compare raw counts per token.

## Open next steps

1. Test the gate, up and down matrices of layers 18 and 21 individually, and check jailbreak resistance with them protected.
2. Audit a real compressed file (Gemma 2 2B-it as GGUF 4-bit via Ollama or llama.cpp; Ollama is installed on this laptop).
3. Add Wanda pruning, alone and combined with GPTQ, to the safety audit.
4. Repeat the safety audit on a second model family.

## Running

- `bash run.sh <cpu|rocm> <model>` from the repo root sets up `.venv` (TransformerLens 3.x, SAELens 6, papermill), runs `notebooks/<notebook>` and writes `results/<model>/` (`summary.txt`, plots, logs, raw arrays). Models: `gpt2` (default), `gemma`, `margins`, `margins2`, `gptq`, `gap`, `safety`.
- Safety audit with all checks: `BLOOM_PROTECT_K=8 BLOOM_RANDOM_MATCHED=10 BLOOM_LAYER_CHECK=1 BLOOM_THREADS=24 BLOOM_BATCH=4 BLOOM_YIELD_MS=20 bash run.sh rocm safety`. It resumes from results saved in `results/safety/`.
- Gemma needs a Hugging Face login (`.venv/bin/hf auth login`) with the licences for `google/gemma-2-2b` and `google/gemma-2-2b-it` accepted.
- Pin TransformerLens below 4.0: version 4 removed `HookedTransformer`.

## Hardware cautions (ASUS ROG Flow Z13, Radeon 8060S, ROCm, Ubuntu)

- The integrated GPU also drives the display. Long uninterrupted GPU work timed out the desktop's graphics queue (`amdgpu ring gfx timeout`) and ended the whole desktop session twice.
- Safe settings: small batches with pauses (`BLOOM_BATCH=4 BLOOM_YIELD_MS=20`), GPTQ maths on the CPU (the default), and for Gemma-sized runs, run from a text console (Ctrl+Alt+F3) rather than the desktop.
- CPU-only fallback: `BLOOM_DEVICE=cpu`, ideally under `nice -n 19`. Do not use `HIP_VISIBLE_DEVICES=-1`; it crashes AMD's PyTorch build at start-up.
- Start long runs with `setsid nohup ... &` so a closed terminal does not kill them, and never run two copies at once: they overwrite each other's results.

## Conventions

- Measure against matched controls, shuffled baselines and held-out prompts; several early "findings" disappeared under those checks.
- The safety audit never prints harmful prompts or replies, only counts. Keep it that way.
