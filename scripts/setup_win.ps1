python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
Write-Host ""
Write-Host "Install torch:"
Write-Host "  CPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
Write-Host "  CUDA (example): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
