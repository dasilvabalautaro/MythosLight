#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${MYTHOS_PROJECT_DIR:-$PWD}"

if [[ ! -f "$PROJECT_DIR/pyproject.toml" ]]; then
  echo "Error: ejecuta este script desde la raíz clonada de Mythos Light." >&2
  exit 1
fi

cd "$PROJECT_DIR"
source scripts/vast_env.sh

python - <<'PY'
try:
    import torch
    import torchvision
except (ImportError, RuntimeError, OSError) as error:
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
python -m pip install -e '.[gpu,evaluation,dev]'

# La instalación del proyecto no debe reemplazar el runtime CUDA de la plantilla.
python -m pip check

mythos-light download-model
mythos-light check-model --image-size 128

pytest
ruff check .
mypy src

python scripts/preflight_vast.py \
  --min-vram-gib "${MYTHOS_MIN_VRAM_GIB:-20}" \
  --min-free-disk-gib "${MYTHOS_MIN_FREE_DISK_GIB:-80}"

echo "Vast.ai listo: CUDA, dependencias, SegFormer y verificaciones completadas."
