# Dataset y entrenamiento orientados a tareas v2

## Estado

La primera línea entrenable para las tres operaciones ya está implementada. Es
una base reproducible con objetivos supervisados y un PatchGAN local
condicionado; todavía no es el entrenamiento fotográfico final.

## Contrato técnico de muestra

Cada elemento que entrega `TaskAwareEditDataset` contiene tensores:

```text
source_image     (3,H,W) float [0,1]
edit_mask        (1,H,W) float {0,1}
task_id          ()      long: 0=inpaint, 1=remove, 2=replace
condition_image  (3,H,W) referencia del objeto nuevo o ceros
style_image      (3,H,W) referencia impresionista de Monet
target_image     (3,H,W) ground truth conocido
```

Las recetas se guardan en `task-manifest.json`, con rutas de procedencia y seed
por muestra. Las imágenes originales no se duplican.

## Derivación de las tareas

- **Inpainting:** `target` es una imagen real; la entrada oculta una máscara
  rectangular/de pincel reproducible.
- **Eliminación:** se parte de una escena limpia, se añade un recorte y la escena
  original queda como target conocido.
- **Reemplazo:** se compone un objeto A en la entrada y un objeto B en el target;
  B también se entrega como condición.

Antes de componer, `PhotometricHarmonizer` aproxima por canal la media y
desviación del objeto a la región del fondo que ocupará. Limita el cambio para
no borrar su identidad y suaviza el alfa del borde. La intensidad se deriva del
`seed` de la receta: una misma muestra produce siempre el mismo resultado.

Los objetos deben ser PNG RGBA con fondo transparente. Para producción, los
recortes deben derivarse de máscaras de segmentación de Open Images u otra
fuente con procedencia verificable. Las fotografías rectangulares sin máscara no
se aceptan como recortes porque introducirían el fondo del donante.

## Preparación

Las segmentaciones binarias oficiales de Open Images V7 se convierten primero
en PNG RGBA. El conversor adapta la máscara al tamaño de la fotografía con
interpolación nearest-neighbor, recorta por el contorno real y conserva MID,
BoxID, IoU estimado, caja, licencia, autor y URL cuando se entregan los CSV de
metadata:

```bash
python -m mythos_light prepare-open-images-cutouts \
  --split train \
  --images-dir data/sources/open-images/images/train \
  --masks-dir data/sources/open-images/masks/train \
  --annotations-csv data/sources/open-images/annotations/train-masks-data.csv \
  --class-descriptions-csv data/sources/open-images/class-descriptions-boxable.csv \
  --image-metadata-csv data/sources/open-images/train-images-with-rotation.csv \
  --max-cutouts 10000

python -m mythos_light prepare-open-images-cutouts \
  --split validation \
  --images-dir data/sources/open-images/images/validation \
  --masks-dir data/sources/open-images/masks/validation \
  --annotations-csv data/sources/open-images/annotations/validation-masks-data.csv \
  --class-descriptions-csv data/sources/open-images/class-descriptions-boxable.csv \
  --image-metadata-csv data/sources/open-images/validation-images-with-rotation.csv \
  --max-cutouts 1000
```

`--label /m/...` puede repetirse para limitar el inventario a categorías de
objetos útiles. Sin ese argumento se conservan todas las clases segmentadas.
Cada split genera su propio `cutout-manifest.json`; un destino existente no se
sobrescribe silenciosamente.

Después se construyen las recetas de edición:

```bash
python -m mythos_light prepare-edit-tasks \
  --source-dataset data/cyclegan/photographic_editor_v1 \
  --cutout-train-dir data/sources/open-images-cutouts/train \
  --cutout-test-dir data/sources/open-images-cutouts/validation \
  --train-samples-per-task 1000 \
  --eval-samples-per-task 100
```

El comando valida los cuatro splits del dataset compuesto, exige al menos dos
recortes válidos por split y crea por defecto:

```text
data/edit_tasks/editor_tasks_v2/task-manifest.json
```

## Generador condicionado

`TaskConditionedSegformerGenerator` recibe imagen, máscara, tarea, referencia de
objeto y referencia de estilo. SegFormer procesa la imagen con el área editada
oculta, por lo que no tiene acceso accidental al target. Un embedding de tarea y
dos encoders de condición se fusionan con la rama U-Net/ResNet.

La composición final es estricta:

```text
salida = entrada × (1 − máscara) + región_generada × máscara
```

Por construcción, el error máximo fuera de la máscara es cero.

## Entrenamiento base

```bash
python -m mythos_light train-edit-tasks \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --image-size 128 \
  --epochs 1 \
  --batch-size 2 \
  --perceptual-weight 0.05 \
  --adversarial-weight 0.02 \
  --discriminator-learning-rate 0.0001 \
  --checkpoint-every 1
```

La pérdida actual combina MAE dentro de la máscara, SSIM enmascarado, bordes y
una penalización fuera de máscara. `editor-v2` añade fidelidad supervisada para
reemplazo y alinea espacialmente su condición con el objeto target. El perfil
fotográfico fija `--style-weight 0`: la comparación Monet sigue disponible,
pero no compite con el target conocido hasta que exista una ruta explícita con
targets estilizados. Registra MAE separado para inpainting, eliminación y
reemplazo, además de `edge_distance` y `replacement_fidelity`, y guarda:

- `task-editor.safetensors`;
- `task-discriminator.safetensors`;
- `evaluation-samples.png` con seis columnas;
- `training-metrics.json`;
- `training-costs.svg`, con costo total, perceptual, adversarial y MAE por tarea;
- `training-state-latest.pt`, estado atómico para reanudar.

## Perceptual multiescala

`SegformerMultiScalePerceptualLoss` vuelve a usar el encoder MiT-B0 congelado.
Compara predicción y target en sus cuatro escalas semánticas, normaliza los
canales y pondera sólo los parches que intersectan la máscara. No requiere otro
modelo como VGG ni una descarga adicional. El valor se registra como
`perceptual_distance` y se controla con `--perceptual-weight`.

## Adversarial condicionado

`TaskConditionedPatchDiscriminator` recibe imagen candidata, imagen fuente,
máscara y embedding de tarea. La pérdida LSGAN pesa diez veces más los parches
que intersectan la máscara que el contexto exterior. Así evalúa textura y
continuidad dentro de la edición sin obtener una señal trivial del gran fondo
que el generador copia exactamente.

El generador minimiza:

```text
L_G = L_MAE_máscara + λ_ssim L_SSIM + λ_estilo L_estilo
      + λ_fuera L_MAE_fuera + λ_adv L_LSGAN
```

El mejor generador continúa seleccionándose por la evaluación supervisada, no
por el equilibrio momentáneo del GAN. `generator_adversarial`,
`discriminator_loss` y `eval_adversarial` quedan registrados por época.

## Reanudar una corrida

Cada `--checkpoint-every N` épocas se reemplaza atómicamente
`training-state-latest.pt`. Incluye pesos de generador y discriminador, ambos
optimizadores, mejor costo, historial y estados aleatorios de CPU, CUDA y
muestreo. La recuperación ocurre al límite de una época:

```bash
python -m mythos_light train-edit-tasks \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --output-dir artifacts/edit-tasks \
  --epochs 100 \
  --resume-from artifacts/edit-tasks/training-state-latest.pt
```

`--epochs` expresa el total deseado, no épocas adicionales. Si el estado terminó
en la época 40, el ejemplo continúa en 41 y termina en 100. El cargador rechaza
estados con tamaño de imagen o arquitectura de discriminador incompatibles y
usa carga restringida de PyTorch para no ejecutar objetos arbitrarios. El
estado y los dos `.safetensors` deben restaurarse juntos dentro del mismo
`--output-dir`; de esa manera se conserva tanto el modelo actual como el mejor
modelo observado.

El sampler de entrenamiento está balanceado por la combinación `tarea:clase`
de Open Images. Consulta [evaluación avanzada](advanced-evaluation.md) para el
formato v3, las métricas y las ablaciones.

En GPU se activan explícitamente `--require-cuda`, `--mixed-precision` y
`--num-workers N`. La primera opción evita una corrida CPU accidental; AMP usa
un `GradScaler` incluido en el estado reanudable. Los workers GPU habilitan
pinned memory y copias no bloqueantes. El procedimiento de selección de
instancia, descarga de fuentes, smoke test, calibración, entrenamiento y backup
está detallado en [Vast.ai](vast-ai-setup.md).

## Verificación local

Un pase real forward + backward con SegFormer-B0, entrada 64×64 y el encoder
congelado completó en CPU en aproximadamente 0.144 s. La salida fue `(1,3,64,64)`
y el error máximo fuera de máscara fue exactamente `0.0`. La configuración
compacta usada en esa comprobación tenía 293 723 parámetros entrenables.

Después de integrar el adversarial se repitió una comprobación real a 64×64:
generador y discriminador recibieron gradientes no nulos, las pérdidas fueron
finitas y el error máximo fuera de la máscara continuó siendo exactamente
`0.0`.

La comprobación posterior con las cuatro escalas perceptuales obtuvo distancia
finita (`0.1047` con seed 42), gradiente no nulo en el generador y mantuvo el
error exterior en `0.0`. El round-trip del estado reanudable también restauró
pesos, optimizadores, época e historial en pruebas automatizadas.

## Límites actuales y siguiente iteración

- La referencia Monet ya llega al generador y tiene una pérdida explícita, pero
  las estadísticas RGB todavía representan pinceladas de forma limitada.
- El adversario local condicionado ya está integrado; un crítico global no se
  añade todavía porque podría premiar cambios fuera de la región solicitada.
- Las composiciones sintéticas validan geometría y flujo de datos, pero necesitan
  armonización de color, escala, iluminación y bordes para calidad fotográfica.
- Los targets sintéticos conocidos permiten regresión objetiva, pero no
  sustituyen la revisión de realismo sobre fotografías reales.

El preprocesador Open Images, perceptual multiescala, armonización, reanudación,
evaluación avanzada y muestreo balanceado ya están implementados. La siguiente
iteración ya añade [evaluación humana estructurada, intervalos de confianza y
un conjunto de regresión visual congelado](visual-regression-and-human-evaluation.md).
El siguiente salto de calidad debe ejecutar esta batería sobre un entrenamiento
GPU serio y analizar fallos por tarea, clase de objeto y perfil de persona.
