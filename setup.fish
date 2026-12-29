#!/usr/bin/env fish
# MeMo setup for CachyOS / Arch with an NVIDIA GPU.
# Run from the project folder:  fish setup.fish

function die
    echo $argv >&2
    exit 1
end

cd (dirname (realpath (status filename))); or die "Cannot enter the script folder."

test (id -u) -ne 0; or die "Run as your normal user, not with sudo."

# The driver is left to CachyOS's hardware tool; this only checks it.
if not command -q nvidia-smi; or not nvidia-smi >/dev/null
    die "No working NVIDIA driver. Run:  sudo chwd -a   then reboot."
end
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# System packages (poppler provides pdftotext for converting PDFs).
# If a download fails with 404, run 'sudo pacman -Syu' and try again.
paru -S --needed --noconfirm uv git poppler; or die "pacman failed."

# A private Python 3.12, so system Python upgrades don't break the project.
if not test -d .venv
    uv venv --python 3.12 .venv; or die "Could not create .venv"
end
set -x VIRTUAL_ENV $PWD/.venv

# uv picks the PyTorch build that matches your driver.
uv pip install torch --torch-backend=auto; or die "PyTorch install failed."
uv pip install transformers accelerate openai; or die "Package install failed."

# flash-attn is painful to build, so use PyTorch's built-in attention.
if test -f config.py
    sed -i 's/attention: str = "flash_attention_2"/attention: str = "sdpa"/' config.py
end

mkdir -p data/raw data/eval prompts checkpoints

echo '
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16)
(x @ x).sum().item()
print("OK: torch", torch.__version__, "on", torch.cuda.get_device_name(0))
if not torch.cuda.is_bf16_supported():
    print("WARNING: no native bf16 on this GPU; train.py expects it.")
' | .venv/bin/python; or die "GPU test failed."

echo
echo "Done. Activate with:  source .venv/bin/activate.fish"
