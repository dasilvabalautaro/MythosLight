# Evaluación avanzada del editor

## Principio

Las métricas se calculan sobre el split `test` del manifiesto orientado a
tareas. No se mezclan con el costo de entrenamiento y no modifican el
checkpoint. El comando base sólo necesita SegFormer:

```bash
python -m mythos_light evaluate-edit-tasks \
  --checkpoint artifacts/edit-tasks/task-editor.safetensors \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --samples 1000 --image-size 256
```

Genera `artifacts/edit-tasks/evaluation/advanced-evaluation.json` con resultado
global, resultado por tarea, configuración y alcance exacto de cada métrica.

## Métricas

### Preservación semántica

Siempre está activa. SegFormer ADE20K segmenta resultado y target; se calcula
mean IoU únicamente dentro de la máscara solicitada. Se reporta globalmente y
por `inpaint`, `remove` y `replace`.

Esta métrica mide concordancia semántica con el target conocido, no calidad
anatómica ni identidad de una persona.

### LPIPS, FID y KID

Son métricas estándar opcionales proporcionadas por TorchMetrics 1.9. Se
instalan sólo en la máquina de evaluación:

```bash
python -m pip install -e '.[gpu,evaluation]'
```

Luego:

```bash
python -m mythos_light evaluate-edit-tasks \
  --checkpoint artifacts/edit-tasks/task-editor.safetensors \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --samples 5000 --kid-subset-size 50 \
  --standard-metrics
```

Para evitar que el gran fondo copiado oculte errores de edición, las tres
métricas reciben un recorte de la caja de la máscara con 10% de contexto:

- LPIPS se informa globalmente y por tarea; menor es mejor.
- FID y KID comparan las distribuciones completas de recortes; menor es mejor.
- KID incluye media y desviación entre subconjuntos.

Por este recorte, los valores no deben compararse con FID/KID publicados sobre
imágenes completas. FID es inestable con pocas muestras; una corrida seria debe
usar miles de ejemplos. TorchMetrics descarga los pesos de AlexNet/Inception la
primera vez. Referencias: [LPIPS](https://lightning.ai/docs/torchmetrics/stable/image/learned_perceptual_image_patch_similarity.html),
[FID](https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html)
y [KID](https://lightning.ai/docs/torchmetrics/latest/image/kernel_inception_distance.html).

### Pose

La pose es opcional porque Keypoint R-CNN añade un modelo ResNet-50-FPN y una
descarga considerable:

```bash
python -m mythos_light evaluate-edit-tasks \
  --checkpoint artifacts/edit-tasks/task-editor.safetensors \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --samples 1000 --pose-metrics
```

El evaluador detecta personas independientemente en resultado y target, empareja
las cajas con mayor IoU y calcula PCK@0.1: un keypoint es correcto si su distancia
es menor al 10% del lado mayor de la persona target. También registra la tasa de
pares detectables; PCK sin esta tasa sería engañoso cuando el detector falla.
La implementación de detección de pose de torchvision sigue marcada como beta,
por lo que fijamos la versión del entorno de entrenamiento. Referencia oficial:
[Keypoint R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.keypointrcnn_resnet50_fpn.html).

## Evaluación completa en Vast.ai

```bash
python -m pip install -e '.[gpu,evaluation]'

python -m mythos_light evaluate-edit-tasks \
  --checkpoint artifacts/edit-tasks/task-editor.safetensors \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --output-dir artifacts/edit-tasks/evaluation \
  --image-size 256 --batch-size 4 --samples 5000 \
  --kid-subset-size 50 \
  --standard-metrics --pose-metrics
```

Los pesos descargados deben permanecer en la caché del volumen persistente. Si
la VRAM no alcanza, reduce `--batch-size`; no reduzcas `--samples` sólo para
obtener un FID rápido y presentarlo como resultado final.

## Muestreo balanceado

El manifiesto v3 incorpora `object_a_label` y `object_b_label` desde
`cutout-manifest.json`. Durante entrenamiento, `WeightedRandomSampler` equilibra
primero las tres tareas y luego las clases dentro de cada tarea: inpainting
forma un grupo propio, eliminación usa la clase del objeto A y reemplazo la del
objeto B.

El balance está activo por defecto. Puede desactivarse para una ablación:

```bash
python -m mythos_light train-edit-tasks --no-balanced-sampling ...
```

Los manifiestos v2 siguen funcionando, pero todos sus objetos aparecen como
`unknown`; para balance real por clase se debe regenerar el dataset v3 desde los
recortes Open Images auditados.

## Interpretación

Ninguna métrica individual aprueba el modelo. Antes de producción deben
converger conjuntamente:

- menor LPIPS/FID/KID;
- mayor mIoU semántico y PCK;
- tasa de detección de pose estable;
- error fuera de máscara igual a cero;
- evaluación humana separada para realismo, continuidad de bordes y fallos por
  tipo de persona u objeto.
