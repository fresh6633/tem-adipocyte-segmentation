#!/usr/bin/env bash
# setup_envs.sh — Imperial CX3 setup.
# Run once on the LOGIN node (login.cx3.hpc.imperial.ac.uk) — it needs internet.
set -euo pipefail

echo "Loading Anaconda on CX3..."
module load tools/prod
# Imperial users typically have their own Anaconda install via "module load anaconda3/personal".
# If that module isn't available, fall back to the system module:
module load anaconda3/personal 2>/dev/null || module load anaconda3

# Make conda available in this non-interactive shell
source "$(conda info --base)/etc/profile.d/conda.sh"

# 1. mitonet env
if ! conda env list | grep -q "^mitonet "; then
  conda create -n mitonet python=3.10 -y
fi
conda activate mitonet
pip install --upgrade pip
pip install "napari[all]" empanada-napari tifffile pandas scikit-image scipy
conda deactivate

# 2. cellpose env
if ! conda env list | grep -q "^cellpose "; then
  conda create -n cellpose python=3.10 -y
fi
conda activate cellpose
pip install --upgrade pip
pip install cellpose tifffile pandas scikit-image scipy matplotlib
conda deactivate

# 3. Pre-download MitoNet_v1_mini weights to $HOME/.empanada
echo "Pre-caching MitoNet weights..."
conda activate mitonet
python - <<'PY'
from empanada_napari.utils import get_configs
from empanada.config_loaders import read_yaml
from empanada_napari.inference import Engine2d
cfg = read_yaml(get_configs()['MitoNet_v1_mini'])
Engine2d(cfg, inference_scale=1, confidence_thr=0.3, use_gpu=False)
print('MitoNet_v1_mini weights cached')
PY
conda deactivate

# 4. Pre-download Cellpose cpsam weights
echo "Pre-caching Cellpose weights..."
conda activate cellpose
python - <<'PY'
from cellpose import models
models.CellposeModel(gpu=False)
print('Cellpose cpsam weights cached')
PY
conda deactivate

echo ""
echo "Setup complete on CX3."
echo "Envs: mitonet, cellpose"
echo "Weight cache: ~/.empanada/ and Cellpose cache dir"
echo "Now submit jobs with:  qsub run_pipeline.pbs"
