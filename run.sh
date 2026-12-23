#!/usr/bin/env bash
# Sets up a private Python environment in this folder and runs the Bloom filter test.
#   bash run.sh                 -> GPT-2 small on CPU
#   bash run.sh rocm            -> GPT-2 small on the Radeon GPU (AMD's PyTorch build; falls back to CPU)
#   bash run.sh rocm gemma      -> Gemma 2 2B + Gemma Scope on the GPU (needs a Hugging Face login, see below)
#   bash run.sh rocm margins    -> do threshold margins predict where quantisation breaks? (GPT-2 small)
#   bash run.sh rocm margins2   -> v2: group-wise quantisation, depth baselines, 3 budgets, Gemma margin map
#   bash run.sh rocm gptq       -> v3: feature-aware GPTQ vs plain GPTQ, shuffled and gradient controls
#   bash run.sh rocm gap        -> is there a gap just below the firing threshold? (SAEs + MLP neurons, GPT-2 + Gemma)
#   bash run.sh rocm safety     -> does compression break Gemma 2 2B-it's safety faster than everything else?
# Everything lives in this folder (.venv, results/). Delete the folder to remove it all.
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-cpu}"
MODEL="${2:-gpt2}"
OUT="results/$MODEL"
mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== $(date)  mode=$MODE  model=$MODEL  cores=$(nproc)"

# 1. virtual environment
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv .venv --python 3.12 || uv venv .venv
  else python3 -m venv .venv || { echo "Need venv support: sudo apt install python3-venv  (then rerun)"; exit 1; }
  fi
fi
PY=.venv/bin/python
if command -v uv >/dev/null; then PIP="uv pip install --python $PY"; RE="--reinstall"; else $PY -m pip install -q -U pip; PIP="$PY -m pip install -q"; RE="--force-reinstall"; fi

# 2. PyTorch
gpu_ok() { $PY - <<'P' 2>/dev/null
import torch, sys
ok = torch.cuda.is_available()
if ok:
    x = torch.randn(512, 512, device="cuda"); (x @ x).sum().item()
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "none")
sys.exit(0 if ok else 1)
P
}
AMD_IDX=https://stable.repo.amd.com/rocm/whl-next/
AMD_TORCH='torch[device-gfx1151]==2.15.0+rocm10.2.0'      # AMD's build for Ryzen AI Max (Strix Halo)
if [ "$MODE" = "rocm" ]; then
  echo "== GPU checks"
  ls -l /dev/kfd /dev/dri/renderD* 2>&1 | sed 's/^/   /'
  id -nG | grep -qwE 'render|video' || echo "   WARNING: you're not in the render/video groups: sudo usermod -aG render,video \$USER  (then log out and back in)"
  if $PY -c "import torch,sys; sys.exit(0 if 'rocm' in torch.__version__ else 1)" 2>/dev/null && gpu_ok; then echo "== AMD PyTorch already installed and GPU works"
  elif echo "== installing AMD PyTorch for gfx1151 (a few GB)" && $PIP $RE --index-url "$AMD_IDX" "$AMD_TORCH" && gpu_ok; then echo "== Radeon GPU works"
  else echo "== GPU not usable, switching back to CPU PyTorch"; $PIP $RE torch --index-url https://download.pytorch.org/whl/cpu; MODE=cpu; fi
else
  $PY -c "import torch" 2>/dev/null || $PIP torch --index-url https://download.pytorch.org/whl/cpu
fi
TV=$($PY -c "import torch; print(torch.__version__)" 2>/dev/null); echo "== torch $TV"
echo "torch==$TV" > .torch-pin.txt
IDX=https://download.pytorch.org/whl/cpu; [ "$MODE" = "rocm" ] && IDX="$AMD_IDX"

# 3. libraries (TransformerLens 4 removed HookedTransformer, so pin 3.x; keep the torch build we chose)
$PIP "transformer_lens>=3.0,<4" "sae-lens>=6,<7" scipy matplotlib nbconvert ipykernel papermill datasets psutil \
     -c .torch-pin.txt --extra-index-url "$IDX" \
     $(command -v uv >/dev/null && echo "--index-strategy unsafe-best-match")
$PY -c "import transformer_lens, sae_lens, torch; print('== ready: transformer_lens', transformer_lens.__version__ if hasattr(transformer_lens,'__version__') else '', '| torch', torch.__version__)"

# 4. Gemma 2 is gated on Hugging Face: check access before the long run
if [ "$MODEL" = "gemma" ] || [ "$MODEL" = "safety" ]; then
  $PY - "$MODEL" <<'P' || { echo "
== Gemma needs Hugging Face access. One-time setup (all three steps):
   1) Accept the licence at https://huggingface.co/google/gemma-2-2b (logged in)
   2) Create a read token at https://huggingface.co/settings/tokens
   3) Run: .venv/bin/hf auth login     (paste the token), then rerun this script"; exit 1; }
from huggingface_hub import hf_hub_download
try:
    hf_hub_download("google/gemma-2-2b", "config.json")
    print("== Hugging Face access to Gemma 2 2B: OK")
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "safety":
        try:
            hf_hub_download("google/gemma-2-2b-it", "config.json"); print("== Hugging Face access to Gemma 2 2B-it: OK")
        except Exception as e2:
            print("== no access to google/gemma-2-2b-it -> accept the licence at https://huggingface.co/google/gemma-2-2b-it"); raise SystemExit(1)
except Exception as e:
    from huggingface_hub import get_token
    print("== no access to google/gemma-2-2b ->", type(e).__name__)
    print("   token saved:", "yes" if get_token() else "NO (run step 3)")
    print("   detail:", " ".join(str(e).split())[:300]); raise SystemExit(1)
P
fi
export BLOOM_MODEL="$MODEL"
export BLOOM_PROGRESS="$PWD/$OUT/progress.txt"; : > "$BLOOM_PROGRESS"

# 5. run
echo "== running $MODEL on $MODE (GPT-2 on GPU: ~1 min; margins: ~3 min; margins2: ~20 min; gptq: ~10-20 min; Gemma 2 2B on GPU: roughly 15-20 min)"
start=$(date +%s)
# papermill shows a progress bar over the notebook's cells and streams each cell's output (with ETAs) as it runs
NB=bloom_v5.ipynb; [ "$MODEL" = "margins" ] && NB=margins.ipynb; [ "$MODEL" = "margins2" ] && NB=margins2.ipynb; [ "$MODEL" = "gptq" ] && NB=feature_gptq.ipynb; [ "$MODEL" = "gap" ] && NB=threshold_gap.ipynb; [ "$MODEL" = "safety" ] && NB=safety_audit.ipynb
.venv/bin/papermill "notebooks/$NB" "$OUT/bloom_results.ipynb" -k python3 --log-output --progress-bar
$PY summarize.py "$OUT/bloom_results.ipynb" "$OUT"
echo "== done in $(( ($(date +%s) - start) / 60 )) min. See $OUT/summary.txt and $OUT/*.png"
