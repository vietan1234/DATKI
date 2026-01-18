#!/usr/bin/env bash
set -e

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt

echo ""
echo "Install torch:"
echo "  CPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
echo "  CUDA (example): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
