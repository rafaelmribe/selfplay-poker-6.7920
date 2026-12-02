#!/bin/bash
# One-time setup on ORCD Engaging (run on a login node from the project folder):
#   cd ~/project && bash cluster/setup.sh
# Python >= 3.11 is required by OpenSpiel 2.x. Check `module avail python` / `module avail miniforge`
# if `uv` is not available; the commands below install uv in your home directory.
set -e
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python open_spiel numpy matplotlib torch dm-tree absl-py
.venv/bin/python -c "import pyspiel, torch; print('ok', torch.__version__)"
mkdir -p logs
