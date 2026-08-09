# Editor task-aware v2

## Motivo del cambio

`editor-v1` completó cinco épocas sobre 150 000 recetas por época. Conservó
perfectamente el exterior de la máscara (`outside_mae=0`) y redujo
`eval_loss` de 0.1999 a 0.1877, pero la revisión visual mostró desenfoque,
rastros al eliminar y reemplazos que no reproducían el objeto de condición.
Al mismo tiempo, la pérdida del discriminador bajó de 0.1162 a 0.0702.

El checkpoint v1 se conserva como baseline. No se continúa ni se mezcla con
v2.

## Cambios técnicos

1. **Geometría compartida.** Objeto fuente y objeto objetivo usan el mismo
   tamaño máximo y anclaje normalizado. La condición de reemplazo se coloca en
   esas mismas coordenadas, en vez de permanecer centrada y desconectada de la
   máscara.
2. **Pérdida de bordes.** Se comparan gradientes horizontales y verticales
   dentro de la región editada para penalizar la solución borrosa que puede
   favorecer MAE.
3. **Fidelidad de reemplazo.** Las muestras `replace` reciben una penalización
   supervisada adicional dentro de su máscara. Se registra por separado como
   `replacement_fidelity`.
4. **Adversarial equilibrado.** El perfil Vast reduce PatchGAN de 32 a 16
   canales base y su learning rate de `1e-4` a `5e-5`.
5. **Núcleo fotográfico primero.** `style_weight=0` evita que estadísticas de
   una pintura Monet compitan con el target fotográfico conocido. CycleGAN y
   la condición de estilo permanecen como etapa posterior: se integrarán con
   targets estilizados o una ruta de estilo explícita, no como una restricción
   contradictoria sobre las tres tareas base.
6. **Reanudación estricta.** El estado v2 firma resolución, batch, muestras,
   pesos de pérdida, tasas, discriminador, AMP, balance y seed. Un checkpoint
   v1 o una configuración distinta se rechazan antes de restaurar.

Las nuevas métricas `edge_distance` y `replacement_fidelity` aparecen tanto en
`training-metrics.json` como en `training-costs.svg`.

## Datos reutilizados

No se vuelven a descargar COCO, Open Images, recortes ni Monet. El manifiesto
`data/edit_tasks/editor_tasks_v2/task-manifest.json` conserva rutas y seeds; la
geometría corregida se deriva determinísticamente al cargar cada receta.

## Alcance real de eliminación

El dataset actual superpone un recorte conocido sobre una fotografía y usa la
fotografía original como target. Por tanto, enseña eliminación e inpainting de
objetos sintéticos con fondo conocido. No contiene la anatomía que estaba
oculta bajo una prenda real y no puede aprenderla por sí solo.

Una etapa futura de síntesis anatómica necesita datos específicos de personas
adultas, con consentimiento y procedencia auditada, además de segmentación
corporal/pose. COCO Person Keypoints aporta contexto y pose visible, no ground
truth de anatomía oculta.

## Perfil Vast.ai

El perfil versionado es `configs/vast-editor-v2.env`. Nunca reutiliza
`artifacts/edit-tasks/editor-v1`:

```bash
export MYTHOS_PYTHON=/venv/main/bin/python
source configs/vast-editor-v2.env
export MYTHOS_RUN_NAME="editor-v2-smoke"
export MYTHOS_IMAGE_SIZE="64"
export MYTHOS_EPOCHS="1"
export MYTHOS_BATCH_SIZE="2"
export MYTHOS_TRAIN_SAMPLES="96"
export MYTHOS_EVAL_SAMPLES="30"
export MYTHOS_NUM_WORKERS="2"
export MYTHOS_RESUME="never"
bash scripts/train_vast.sh
```

Después del smoke se ejecuta una calibración nueva a 256 px. Sólo si ambas
terminan con pérdidas finitas, `outside_mae=0`, checkpoints completos y una
mejora visual de reemplazo se autoriza una corrida completa.
