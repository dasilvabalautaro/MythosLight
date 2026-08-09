# Mythos Light

Base en Python para construir un editor **imagen a imagen**. La primera pieza es
SegFormer, que produce segmentación semántica de una imagen. Esa máscara servirá
más adelante como condición para el componente generativo o de *inpainting*.

El modelo inicial es
[`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512),
pero puede cambiarse por configuración.

## Requisitos

- Python 3.10 o superior.
- Acceso a Internet para la primera descarga.

Para entrenar en una GPU alquilada, consulta la guía reproducible de
[Vast.ai](docs/vast-ai-setup.md). El repositorio excluye deliberadamente datos,
pesos, checkpoints y secretos; éstos se restauran en la instancia.
La guía incluye selección de oferta, descargas oficiales, preflight CUDA,
perfil versionado, smoke test, calibración, entrenamiento AMP reanudable,
evaluación y copia externa antes de destruir la instancia.

La revisión visual de cinco épocas y el diseño correctivo del nuevo pipeline
están documentados en [`docs/editor-v2.md`](docs/editor-v2.md). `editor-v1` se
conserva como baseline y no debe reanudarse con el código v2.

## Instalación y descarga

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m mythos_light download-model
```

El comando guarda sólo los artefactos necesarios para inferencia en
`models/segformer-b0-ade-512/`, incluido `model.safetensors`, y genera
`model-manifest.json` con el commit exacto descargado.

Para elegir otro modelo o destino:

```bash
python -m mythos_light download-model \
  --model-id nvidia/segformer-b1-finetuned-ade-512-512 \
  --destination models/segformer-b1-ade-512
```

También se admiten `MYTHOS_MODEL_ID`, `MYTHOS_MODEL_REVISION` y
`MYTHOS_MODEL_DIR`; consulta [.env.example](.env.example).

La dependencia base únicamente descarga los pesos. Cuando implementemos
inferencia, instala el grupo correspondiente. Las versiones están fijadas para
ser compatibles con el iMac Intel objetivo:

```bash
python -m pip install -e '.[inference,dev]'
```

En Vast.ai se usa `.[gpu,dev]`: PyTorch y torchvision los aporta la plantilla
CUDA y el proyecto no debe sustituirlos.

Comprueba de extremo a extremo que el modelo se carga y produce una máscara:

```bash
python -m mythos_light check-model
```

Comprueba la arquitectura adaptada image-to-image:

```bash
python -m mythos_light check-image-to-image
```

## Arquitectura image-to-image

```text
imagen normalizada ──→ encoder MiT de SegFormer ──→ 4 escalas ──┐
                                                                ├─→ decoder RGB ─→ delta
imagen RGB original ─────────────────────────────────────────────┴─→ composición ─→ imagen
máscara de edición ───────────────→ condición del decoder ────────────────┤
                  └────────────────→ composición final ──────────────────┘
```

El encoder preentrenado se congela inicialmente y el decoder aprende un delta
RGB. La última convolución está inicializada en cero, por lo que el modelo
empieza como una transformación identidad. Fuera de la máscara, la composición
copia exactamente la imagen original. La implementación está en
`SegformerImageToImage`; el decoder todavía debe entrenarse con el dataset de la
tarea de edición.

## Entrenamiento con Fashion-MNIST

Instala el extra de entrenamiento y ejecuta el experimento reproducible:

```bash
python -m pip install -e '.[inference,training,dev]'
python -m mythos_light train-fashion-mnist
```

El proceso convierte las imágenes a RGB de 64 × 64, genera rectángulos
enmascarados con ruido y entrena el decoder para reconstruir el original. Guarda
el mejor checkpoint SafeTensors, las métricas y una cuadrícula con columnas
`entrada corrupta | máscara | reconstrucción | objetivo` en
`artifacts/fashion-mnist/`.

Los resultados de la primera corrida están documentados en el
[informe de Fashion-MNIST](docs/fashion-mnist-experiment.md).

## CycleGAN + SegFormer

El generador de producción base es híbrido: una rama U-Net/ResNet conserva
detalle local y recibe contexto de las cuatro escalas MiT de SegFormer. CycleGAN
utiliza dos instancias del generador y dos discriminadores PatchGAN:

```text
verano ─→ G(U-Net/ResNet + SegFormer) ─→ invierno sintético ─→ D invierno
   ↑                    │                            │
   └──── ciclo ─────────┴── G(SegFormer) invierno→verano

invierno ─→ G(U-Net/ResNet + SegFormer) ─→ verano sintético ─→ D verano
```

El experimento histórico `summer2winter_yosemite` se conserva para regresión.
La arquitectura final utiliza el dataset compuesto `photographic_editor_v1`:

```text
Dominio A = COCO Person Keypoints + Open Images
Dominio B = pinturas impresionistas de Monet
```

Fashion-MNIST puede sustituir Open Images únicamente para pruebas locales. La
preparación, estructura, licencias y comandos completos se documentan en la
[arquitectura final del editor](docs/final-editor-architecture.md).

El preset artístico predeterminado es
[`impressionist-monet`](docs/impressionist-style-dataset.md): 1 072 pinturas
para entrenamiento y 121 para prueba, con manifiesto y mapeo de splits
auditados. StyleGAN2 queda como posible generador de aumentación futura, no como
fuente primaria del primer entrenamiento artístico.

Sobre esas fuentes se implementó el dataset v2 orientado a inpainting,
eliminación y reemplazo, junto con el generador SegFormer condicionado por
máscara y tarea. Consulta [dataset y entrenamiento v2](docs/task-aware-training-v2.md)
para preparar recortes RGBA, generar el manifiesto y ejecutar el entrenamiento
supervisado inicial.

Las máscaras de instancia de Open Images se convierten sin fondo rectangular:

```bash
python -m mythos_light prepare-open-images-cutouts \
  --split train \
  --images-dir data/sources/open-images/images/train \
  --masks-dir data/sources/open-images/masks/train \
  --annotations-csv data/sources/open-images/annotations/train-masks-data.csv
```

El entrenamiento task-aware v2 combina reconstrucción enmascarada, fidelidad
de bordes/reemplazo y un PatchGAN local condicionado por máscara/tarea. Además
usa las cuatro escalas SegFormer como pérdida perceptual y armoniza
color/bordes de los objetos sintéticos. La presión artística queda separada de
los targets fotográficos hasta disponer de una ruta de estilo explícita.
Produce checkpoints separados, métricas, muestras,
`training-costs.svg` y `training-state-latest.pt` para reanudar.

La [evaluación avanzada](docs/advanced-evaluation.md) añade mIoU semántico dentro
de la máscara y, opcionalmente, LPIPS/FID/KID y preservación de pose. El muestreo
de entrenamiento queda balanceado por tarea y clase Open Images.

La [regresión visual y evaluación humana](docs/visual-regression-and-human-evaluation.md)
congela casos balanceados con hashes, compara checkpoints contra una línea base,
calcula intervalos bootstrap, genera un paquete ciego y resume las planillas de
múltiples evaluadores por tarea y clase. Es un instrumento de desarrollo
separado de cualquier contrato futuro de inferencia.

Después de preparar las fuentes, el entrenamiento predeterminado ejecuta:

```bash
python -m mythos_light train-cyclegan \
  --dataset-name photographic_editor_v1 \
  --generator-architecture hybrid \
  --epochs 5 \
  --image-size 128 \
  --lambda-cycle 5 \
  --lambda-identity 0.5 \
  --discriminator-learning-rate 0.00005
```

El comando produce checkpoint SafeTensors, muestras, métricas JSON y curvas de
costo SVG. Consulta el [informe CycleGAN](docs/cyclegan-segformer-experiment.md)
antes de interpretar el checkpoint: la corrida compacta valida el sistema, pero
no alcanza calidad fotográfica.

Para un dataset de estilo propio, crea esta estructura; el mismo trainer lo
detectará sin modificar código:

```text
data/cyclegan/mi-estilo/
├── trainA/
├── trainB/
├── testA/
└── testB/
```

Luego pasa `--dataset-name mi-estilo`. Cada época conserva un checkpoint
independiente, además del checkpoint más reciente. La arquitectura y el perfil
CPU/GPU están descritos en la [base híbrida](docs/hybrid-generator-foundation.md).

El comando selecciona MPS o CUDA sólo cuando PyTorch confirma que están
disponibles; en el iMac auditado utiliza CPU. Consulta el
[informe de compatibilidad](docs/machine-compatibility.md).

## Arquitectura

```text
src/mythos_light/
├── domain/          # Entidades y puerto ModelRepository
├── application/     # Caso de uso DownloadModel
├── infrastructure/  # Adaptador concreto para Hugging Face Hub
├── config/          # Configuración desde el entorno
└── presentation/    # CLI y composición de dependencias
```

Se aplican los patrones **Repository**, **Ports and Adapters**, **Dependency
Injection** y **Composition Root**. El dominio no importa Hugging Face, la CLI ni
frameworks; por eso podremos sustituir el origen de pesos sin cambiar el caso de
uso.

## Verificación

```bash
pytest
ruff check .
mypy src
```
