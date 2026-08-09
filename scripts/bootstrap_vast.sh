#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${MYTHOS_PROJECT_DIR:-$PWD}"

if [[ ! -f "$PROJECT_DIR/pyproject.toml" ]]; then
  echo "Error: ejecuta este script desde la raíz clonada de Mythos Light." >&2
  exit 1
fi

cd "$PROJECT_DIR"
source scripts/vast_env.sh
echo "Python: $MYTHOS_PYTHON"

"$MYTHOS_PYTHON" - <<'PY'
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

"$MYTHOS_PYTHON" -m pip install --upgrade pip
"$MYTHOS_PYTHON" -m pip install -e '.[gpu,evaluation,datasets,dev]'

# La instalación del proyecto no debe reemplazar el runtime CUDA de la plantilla.
"$MYTHOS_PYTHON" -m pip check

MODEL_DIR="${MYTHOS_MODEL_DIR:-${MYTHOS_MODEL_PATH:-models/segformer-b0-ade-512}}"
if [[ -f "$MODEL_DIR/config.json" \
  && -f "$MODEL_DIR/preprocessor_config.json" \
  && -f "$MODEL_DIR/model.safetensors" ]]; then
  echo "SegFormer ya fue restaurado en $MODEL_DIR; se omite la descarga."
else
  "$MYTHOS_PYTHON" -m mythos_light download-model --destination "$MODEL_DIR"
fi
"$MYTHOS_PYTHON" -m mythos_light check-model --model-path "$MODEL_DIR" --image-size 128

pytest
ruff check .
mypy src

"$MYTHOS_PYTHON" scripts/preflight_vast.py \
  --min-vram-gib "${MYTHOS_MIN_VRAM_GIB:-20}" \
  --min-free-disk-gib "${MYTHOS_MIN_FREE_DISK_GIB:-80}"

echo "Vast.ai listo: CUDA, dependencias, SegFormer y verificaciones completadas."
