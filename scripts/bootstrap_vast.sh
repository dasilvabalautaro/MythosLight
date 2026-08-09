#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${MYTHOS_PROJECT_DIR:-$PWD}"

if [[ ! -f "$PROJECT_DIR/pyproject.toml" ]]; then
  echo "Error: ejecuta este script desde la raíz clonada de Mythos Light." >&2
  exit 1
fi

cd "$PROJECT_DIR"

python - <<'PY'
try:
    import torch
    import torchvision
except ImportError as error:
    raise SystemExit(
        "PyTorch/torchvision no están instalados. Usa la plantilla PyTorch de Vast.ai."
    ) from error

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA no está disponible. Revisa la plantilla, el driver y la asignación de GPU."
    )

print(f"PyTorch: {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
PY

python -m pip install --upgrade pip
python -m pip install -e '.[gpu,dev]'

mythos-light download-model
mythos-light check-model --image-size 128

pytest
ruff check .
mypy src

echo "Vast.ai listo: CUDA, dependencias, SegFormer y verificaciones completadas."
