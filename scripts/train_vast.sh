#!/usr/bin/env bash
set -euo pipefail

MYTHOS_PROJECT_DIR="${MYTHOS_PROJECT_DIR:-$PWD}"
if [[ ! -f "$MYTHOS_PROJECT_DIR/pyproject.toml" ]]; then
  echo "Error: ejecuta scripts/train_vast.sh desde la raíz de Mythos Light." >&2
  exit 1
fi
cd "$MYTHOS_PROJECT_DIR"
source scripts/vast_env.sh

MYTHOS_RUN_NAME="${MYTHOS_RUN_NAME:-editor-v2}"
if [[ ! "$MYTHOS_RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Error: MYTHOS_RUN_NAME sólo admite letras, números, punto, guion y guion bajo." >&2
  exit 1
fi

MYTHOS_MODEL_PATH="${MYTHOS_MODEL_PATH:-models/segformer-b0-ade-512}"
MYTHOS_MANIFEST="${MYTHOS_MANIFEST:-data/edit_tasks/editor_tasks_v2/task-manifest.json}"
MYTHOS_OUTPUT_DIR="${MYTHOS_OUTPUT_DIR:-artifacts/edit-tasks/$MYTHOS_RUN_NAME}"
MYTHOS_IMAGE_SIZE="${MYTHOS_IMAGE_SIZE:-256}"
MYTHOS_EPOCHS="${MYTHOS_EPOCHS:-5}"
MYTHOS_BATCH_SIZE="${MYTHOS_BATCH_SIZE:-4}"
MYTHOS_TRAIN_SAMPLES="${MYTHOS_TRAIN_SAMPLES:-150000}"
MYTHOS_EVAL_SAMPLES="${MYTHOS_EVAL_SAMPLES:-6000}"
MYTHOS_LEARNING_RATE="${MYTHOS_LEARNING_RATE:-0.0002}"
MYTHOS_SSIM_WEIGHT="${MYTHOS_SSIM_WEIGHT:-0.1}"
MYTHOS_OUTSIDE_WEIGHT="${MYTHOS_OUTSIDE_WEIGHT:-10}"
MYTHOS_STYLE_WEIGHT="${MYTHOS_STYLE_WEIGHT:-0}"
MYTHOS_PERCEPTUAL_WEIGHT="${MYTHOS_PERCEPTUAL_WEIGHT:-0.05}"
MYTHOS_EDGE_WEIGHT="${MYTHOS_EDGE_WEIGHT:-0.1}"
MYTHOS_REPLACEMENT_WEIGHT="${MYTHOS_REPLACEMENT_WEIGHT:-0.25}"
MYTHOS_ADVERSARIAL_WEIGHT="${MYTHOS_ADVERSARIAL_WEIGHT:-0.02}"
MYTHOS_DISCRIMINATOR_LR="${MYTHOS_DISCRIMINATOR_LR:-0.00005}"
MYTHOS_DISCRIMINATOR_CHANNELS="${MYTHOS_DISCRIMINATOR_CHANNELS:-16}"
MYTHOS_PIPELINE_VERSION="${MYTHOS_PIPELINE_VERSION:-2}"
MYTHOS_NUM_WORKERS="${MYTHOS_NUM_WORKERS:-8}"
MYTHOS_MIN_VRAM_GIB="${MYTHOS_MIN_VRAM_GIB:-20}"
MYTHOS_MIN_FREE_DISK_GIB="${MYTHOS_MIN_FREE_DISK_GIB:-80}"
MYTHOS_RESUME="${MYTHOS_RESUME:-auto}"
MYTHOS_SEED="${MYTHOS_SEED:-42}"

case "$MYTHOS_RESUME" in
  auto|never|required) ;;
  *) echo "Error: MYTHOS_RESUME debe ser auto, never o required." >&2; exit 1 ;;
esac

MYTHOS_STATE_PATH="$MYTHOS_OUTPUT_DIR/training-state-latest.pt"
MYTHOS_GENERATOR_PATH="$MYTHOS_OUTPUT_DIR/task-editor.safetensors"
MYTHOS_DISCRIMINATOR_PATH="$MYTHOS_OUTPUT_DIR/task-discriminator.safetensors"
MYTHOS_RESUME_FROM=""

if [[ -f "$MYTHOS_STATE_PATH" ]]; then
  if [[ "$MYTHOS_RESUME" == "never" ]]; then
    echo "Error: el run ya contiene estado y MYTHOS_RESUME=never." >&2
    exit 1
  fi
  if [[ ! -f "$MYTHOS_GENERATOR_PATH" || ! -f "$MYTHOS_DISCRIMINATOR_PATH" ]]; then
    echo "Error: el estado existe pero faltan los dos checkpoints SafeTensors." >&2
    exit 1
  fi
  MYTHOS_RESUME_FROM="$MYTHOS_STATE_PATH"
elif [[ "$MYTHOS_RESUME" == "required" ]]; then
  echo "Error: MYTHOS_RESUME=required pero no existe $MYTHOS_STATE_PATH." >&2
  exit 1
elif [[ -d "$MYTHOS_OUTPUT_DIR" ]] && [[ -n "$(ls -A "$MYTHOS_OUTPUT_DIR")" ]]; then
  echo "Error: el output existe y no contiene un estado reanudable: $MYTHOS_OUTPUT_DIR" >&2
  exit 1
fi

MYTHOS_COMMAND=(
  "$MYTHOS_PYTHON" -m mythos_light train-edit-tasks
  --model-path "$MYTHOS_MODEL_PATH"
  --manifest "$MYTHOS_MANIFEST"
  --output-dir "$MYTHOS_OUTPUT_DIR"
  --image-size "$MYTHOS_IMAGE_SIZE"
  --epochs "$MYTHOS_EPOCHS"
  --batch-size "$MYTHOS_BATCH_SIZE"
  --train-samples "$MYTHOS_TRAIN_SAMPLES"
  --eval-samples "$MYTHOS_EVAL_SAMPLES"
  --learning-rate "$MYTHOS_LEARNING_RATE"
  --ssim-weight "$MYTHOS_SSIM_WEIGHT"
  --outside-weight "$MYTHOS_OUTSIDE_WEIGHT"
  --style-weight "$MYTHOS_STYLE_WEIGHT"
  --perceptual-weight "$MYTHOS_PERCEPTUAL_WEIGHT"
  --edge-weight "$MYTHOS_EDGE_WEIGHT"
  --replacement-weight "$MYTHOS_REPLACEMENT_WEIGHT"
  --adversarial-weight "$MYTHOS_ADVERSARIAL_WEIGHT"
  --discriminator-learning-rate "$MYTHOS_DISCRIMINATOR_LR"
  --discriminator-base-channels "$MYTHOS_DISCRIMINATOR_CHANNELS"
  --checkpoint-every 1
  --balanced-sampling
  --require-cuda
  --mixed-precision
  --num-workers "$MYTHOS_NUM_WORKERS"
  --seed "$MYTHOS_SEED"
  --pipeline-version "$MYTHOS_PIPELINE_VERSION"
)
if [[ -n "$MYTHOS_RESUME_FROM" ]]; then
  MYTHOS_COMMAND+=(--resume-from "$MYTHOS_RESUME_FROM")
fi

echo "Run: $MYTHOS_RUN_NAME"
echo "Output: $MYTHOS_OUTPUT_DIR"
echo "Python: $MYTHOS_PYTHON"
printf 'Comando:'
printf ' %q' "${MYTHOS_COMMAND[@]}"
printf '\n'

if [[ "${MYTHOS_DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

"$MYTHOS_PYTHON" scripts/preflight_vast.py \
  --model-path "$MYTHOS_MODEL_PATH" \
  --manifest "$MYTHOS_MANIFEST" \
  --train-samples "$MYTHOS_TRAIN_SAMPLES" \
  --eval-samples "$MYTHOS_EVAL_SAMPLES" \
  --min-vram-gib "$MYTHOS_MIN_VRAM_GIB" \
  --min-free-disk-gib "$MYTHOS_MIN_FREE_DISK_GIB" \
  --output "artifacts/environment/preflight-$MYTHOS_RUN_NAME.json"

mkdir -p "$MYTHOS_OUTPUT_DIR"
"${MYTHOS_COMMAND[@]}" 2>&1 | tee -a "$MYTHOS_OUTPUT_DIR/training.log"

echo "Entrenamiento terminado. No destruyas la instancia antes de exportar:"
echo "  $MYTHOS_OUTPUT_DIR"
