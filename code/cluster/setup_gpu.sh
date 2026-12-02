#!/bin/bash
# Adds the JAX/GPU stack to the project venv. Run once, ideally inside a short GPU job so CUDA
# libraries can be checked:  srun -p mit_normal_gpu -G l40s:1 -c 4 -t 30 --pty bash cluster/setup_gpu.sh
# If the jax CUDA extra name changed, see https://docs.jax.dev/en/latest/installation.html
set -e
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || bash cluster/setup.sh
uv pip install --python .venv/bin/python "jax[cuda12]" optax pgx
.venv/bin/python -c "import jax; print(jax.devices())"
.venv/bin/python test_jax_poker.py
