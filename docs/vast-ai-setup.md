# Entrenamiento completo en Vast.ai

## Alcance

Esta guía lleva una instancia vacía hasta un candidato evaluado de Mythos Light:

1. elegir y alquilar una GPU;
2. instalar el proyecto sin sustituir el PyTorch CUDA de la plantilla;
3. restaurar desde Drive —o descargar— y preparar COCO, Open Images y Monet;
4. ejecutar smoke test y calibración de memoria;
5. entrenar con CUDA obligatorio, AMP y checkpoints reanudables;
6. evaluar métricas automáticas, regresión visual y revisión humana;
7. copiar los artefactos fuera de Vast.ai antes de detener o destruir.

Los comandos se ejecutan desde la raíz clonada del repositorio. Los nombres que
empiezan por `TU_` o terminan en `_ID` son marcadores que hay que sustituir.

Esta revisión ejecuta exclusivamente `editor-v2`. El checkpoint `editor-v1`
queda como baseline visual y su estado no es reanudable con el pipeline v2;
consulta [`editor-v2.md`](editor-v2.md) para la evidencia y la migración.

### Qué entrenamiento es el principal

La corrida pagada principal es `train-edit-tasks`: SegFormer + generador
U-Net/ResNet condicionado + PatchGAN local para inpainting, eliminación y
reemplazo. `train-cyclegan` se conserva como experimento separado de traducción
no pareada fotografía↔Monet. No es un prerrequisito oculto: su checkpoint no se
importa actualmente al generador task-aware y una pérdida cíclica no es válida
para eliminación, porque el objeto retirado no puede recuperarse de forma
unívoca. Ejecutarlo antes gastaría GPU sin inicializar el modelo final. Esta
decisión mantiene todo el entrenamiento principal subordinado a las tres tareas.

## 0. Decisiones antes de pagar

### Hardware recomendado

Para la primera corrida seria a 256×256:

- una GPU NVIDIA de 24 GiB como mínimo; RTX 4090, RTX A5000, RTX 3090 o mejor;
- preferible 40–48 GiB si se quiere aumentar batch o resolución;
- 8 CPU virtuales y 32 GiB de RAM como mínimo; 16 CPU/64 GiB es mejor para ocho
  workers de imágenes;
- 250 GiB de disco de contenedor como punto de partida;
- al menos siete días de duración disponible para no quedar cerca del límite;
- conexión directa SSH, buena descarga y host verificado con confiabilidad alta.

El disco del contenedor y los volúmenes tienen tamaño fijo. Un contenedor
detenido conserva datos y sigue cobrando almacenamiento; destruirlo elimina sus
datos. Los volúmenes son locales y sólo pueden adjuntarse a instancias de la
misma máquina física. Consulta la documentación oficial de
[tipos de almacenamiento](https://docs.vast.ai/guides/instances/storage/types),
[volúmenes](https://docs.vast.ai/guides/instances/storage/volumes) e
[instancias](https://docs.vast.ai/guides/reference/faq/instances).

Para la primera corrida usa **on-demand**. Interruptible sólo es razonable
después de probar la reanudación y automatizar copias externas. Las instancias
interruptibles pueden pausarse al perder la puja; on-demand y reserved tienen
prioridad alta. Véase [tipos de instancia](https://docs.vast.ai/guides/instances/choosing/instance-types).

### Qué debe estar ya en Git

En la máquina local:

```bash
git status --short
pytest
ruff check .
mypy src
git push origin main
git rev-parse HEAD
```

Guarda el SHA mostrado. El repositorio no incluye `data/`, `models/`,
`artifacts/`, cachés, claves ni pesos; éstos se reconstruyen o restauran en la
instancia.

### Flujo recomendado: preparar localmente y subir paquetes a Drive

Para este proyecto no conviene repetir en cada alquiler decenas de miles de
peticiones a COCO y Open Images. El flujo principal será:

1. descargar y preparar una sola vez las fuentes pesadas en la máquina local;
2. agrupar cada fuente lógica en un `.tar` independiente;
3. calcular SHA-256 y subir los paquetes a una carpeta de Google Drive;
4. restaurar cada paquete desde `/tmp` en la instancia GPU;
5. generar en la instancia sólo los manifiestos finales y entrenar.

Un `.tar` sin gzip es intencional. JPEG, PNG, ZIP y SafeTensors ya están
comprimidos; aplicar gzip otra vez suele ahorrar poco y consume muchas horas de
CPU. El beneficio importante es convertir miles o millones de archivos en unas
pocas transferencias grandes.

En la máquina local, usa el mismo commit que se clonará en Vast.ai. Ejecuta las
descargas y la preparación descritas en 3.1, 3.2 y el primer comando de 3.3.
Descarga también SegFormer con `mythos-light download-model`. Antes de empaquetar
deben existir, como mínimo:

```bash
test -f data/sources/coco/annotations/person_keypoints_train2017.json
test -f data/sources/coco/annotations/person_keypoints_val2017.json
test -f data/sources/open-images/plans/train/subset-plan.json
test -f data/sources/open-images/plans/validation/subset-plan.json
test -d data/sources/open-images/images/train
test -d data/sources/open-images/images/validation
test -d data/sources/open-images-cutouts/train
test -d data/sources/open-images-cutouts/validation
test -d data/cyclegan/monet2photo
test -f models/segformer-b0-ade-512/model.safetensors
```

No transfieras `data/downloads/` ni todas las máscaras crudas de Open Images
después de producir correctamente los cutouts. Son reconstruibles y sólo
duplicarían espacio. Conserva las anotaciones, planes, fotografías escogidas y
cutouts que sí alimentan el dataset final.

Desde la raíz local del repositorio crea los cinco paquetes. En macOS,
`COPYFILE_DISABLE=1` evita añadir archivos auxiliares `._*`:

```bash
mkdir -p transfer/editor-datasets-v1
export COPYFILE_DISABLE=1

tar -cf transfer/editor-datasets-v1/coco-person-2017-v1.tar \
  -C . data/sources/coco

tar -cf transfer/editor-datasets-v1/open-images-editor-source-v1.tar \
  -C . \
  data/sources/open-images/annotations \
  data/sources/open-images/plans \
  data/sources/open-images/images

tar -cf transfer/editor-datasets-v1/open-images-editor-cutouts-v1.tar \
  -C . data/sources/open-images-cutouts

tar -cf transfer/editor-datasets-v1/monet2photo-v1.tar \
  -C . data/cyclegan/monet2photo

tar -cf transfer/editor-datasets-v1/segformer-b0-ade512-v1.tar \
  -C . models/segformer-b0-ade-512
```

Verifica que cada archivo se pueda listar y crea un único manifiesto de hashes:

```bash
tar -tf transfer/editor-datasets-v1/coco-person-2017-v1.tar >/dev/null
tar -tf transfer/editor-datasets-v1/open-images-editor-source-v1.tar >/dev/null
tar -tf transfer/editor-datasets-v1/open-images-editor-cutouts-v1.tar >/dev/null
tar -tf transfer/editor-datasets-v1/monet2photo-v1.tar >/dev/null
tar -tf transfer/editor-datasets-v1/segformer-b0-ade512-v1.tar >/dev/null

cd transfer/editor-datasets-v1
shasum -a 256 \
  coco-person-2017-v1.tar \
  open-images-editor-source-v1.tar \
  open-images-editor-cutouts-v1.tar \
  monet2photo-v1.tar \
  segformer-b0-ade512-v1.tar \
  > SHA256SUMS
shasum -a 256 -c SHA256SUMS
du -sh . *.tar
cd ../..
```

Sube a una misma carpeta de Drive los cinco `.tar` y `SHA256SUMS`. Conserva los
paquetes locales hasta completar una restauración y un preflight en la GPU. Para
usar `gdown` sin autenticación, comparte los archivos como **Lector / Cualquier
persona con el enlace** y copia el enlace individual de cada uno. No publiques
esos enlaces en Git. Google documenta los permisos de
[archivos compartidos](https://support.google.com/drive/answer/2494822) y
`gdown` documenta las descargas grandes y reanudables en su
[repositorio oficial](https://github.com/wkentaro/gdown).

## 1. Crear la instancia

### Opción A: interfaz web

1. Abre la búsqueda de Vast.ai.
2. Elige la plantilla oficial/recomendada **PyTorch**, con SSH directo.
3. Elige una imagen etiquetada, no `latest`, que incluya PyTorch, torchvision y
   CUDA. No uses una imagen sólo CUDA.
4. Configura `--shm-size=32gb` en las opciones Docker si la plantilla lo permite.
5. Filtra una GPU con al menos 24 GiB, máquina verificada, confiabilidad ≥0.99,
   duración suficiente y al menos un puerto directo.
6. Asigna 250 GiB de disco antes de crear. No se puede ampliar después.
7. Revisa por separado precio de GPU, disco y tráfico de salida.
8. Crea la instancia como on-demand.

Las plantillas recomendadas y sus parámetros están explicados en
[Choosing a Template](https://docs.vast.ai/guides/instances/choosing/templates).

### Opción B: CLI de Vast.ai

Instala y autentica la CLI en tu máquina, no dentro del repositorio:

```bash
curl -fsSL https://vast.ai/install.sh | bash
vastai set api-key TU_API_KEY
vastai show user
vastai create ssh-key ~/.ssh/id_ed25519.pub
```

No pegues la API key en el repositorio, una URL Git, un notebook ni el historial
compartido. Busca ofertas:

```bash
vastai search offers \
  'reliability>0.99 verified=true rentable=true num_gpus=1 gpu_ram>=24 disk_space>=250 direct_port_count>=1 duration>=7 inet_down>=200' \
  -o 'dlperf_usd-'
```

Revisa manualmente el ID, modelo, VRAM, precio total, confiabilidad, duración,
RAM/CPU, `disk_bw`, subida y costo de tráfico. `DLPerf/$` sirve para comparar
rendimiento/precio, pero no sustituye esos límites. La sintaxis y campos están
en [search offers](https://docs.vast.ai/cli/reference/search-instances).

Desde la CLI se puede crear con el hash de la plantilla PyTorch elegida:

```bash
vastai create instance TU_OFFER_ID \
  --template_hash TU_TEMPLATE_HASH \
  --disk 250 \
  --ssh --direct
```

Guarda el `new_contract` devuelto como `TU_INSTANCE_ID`. Comprueba el arranque:

```bash
vastai show instance TU_INSTANCE_ID
vastai ssh-url TU_INSTANCE_ID
```

No esperes indefinidamente si el estado se vuelve `exited`, `unknown` u
`offline`: el flujo oficial recomienda abandonar esa oferta. El recorrido CLI
completo está en [CLI Hello World](https://docs.vast.ai/cli/hello-world).

## 2. Entrar, clonar y verificar CUDA

Usa el host y puerto que muestra `vastai ssh-url`:

```bash
ssh root@TU_HOST -p TU_PUERTO
cd /workspace
git clone TU_URL_GIT MythosLight
cd MythosLight
git rev-parse HEAD
```

El SHA debe coincidir con el anotado antes de alquilar. Si el repositorio es
privado, usa una deploy key SSH de sólo lectura o el mecanismo de secretos del
proveedor; no incluyas un token en la URL.

### 2.1 Restaurar los paquetes de Drive

Haz esta restauración **antes** del bootstrap para que éste valide el SegFormer
transferido y omita su descarga desde Hugging Face. Primero comprueba dónde vive
`/tmp` y cuánto espacio tiene:

```bash
df -h /tmp /workspace
```

En muchas plantillas `/tmp` comparte el disco del contenedor; no es espacio
gratuito ni independiente. Con 250 GiB el flujo recomendado es descargar,
verificar, extraer y borrar un paquete cada vez. Si `/tmp` tiene menos espacio
que el paquete más grande, sustituye `/tmp/mythos-transfer` por
`/workspace/.mythos-transfer` en los comandos siguientes.

Instala el cliente y descarga primero el manifiesto. `--continue` permite
reanudar una descarga interrumpida por Drive:

```bash
python -m pip install --upgrade gdown

export MYTHOS_PROJECT_DIR=/workspace/MythosLight
export MYTHOS_TRANSFER_TMP=/tmp/mythos-transfer
mkdir -p "$MYTHOS_TRANSFER_TMP"

gdown --continue 'TU_URL_DRIVE_SHA256SUMS' \
  -O "$MYTHOS_TRANSFER_TMP/SHA256SUMS"
test -s "$MYTHOS_TRANSFER_TMP/SHA256SUMS"
```

Define esta función en la misma terminal. Exige que el nombre figure en
`SHA256SUMS`, valida el hash y la estructura del tar, lo extrae conservando las
rutas relativas `data/...` o `models/...`, y elimina únicamente la copia
temporal que continúa respaldada en Drive:

```bash
set -euo pipefail

restore_bundle() {
  local archive="$1"
  local drive_url="$2"
  local expected

  gdown --continue "$drive_url" -O "$MYTHOS_TRANSFER_TMP/$archive"
  expected="$(awk -v name="$archive" '$2 == name {print $1}' \
    "$MYTHOS_TRANSFER_TMP/SHA256SUMS")"
  test -n "$expected"
  printf '%s  %s\n' "$expected" "$MYTHOS_TRANSFER_TMP/$archive" \
    | sha256sum -c -
  tar -tf "$MYTHOS_TRANSFER_TMP/$archive" >/dev/null
  tar -xf "$MYTHOS_TRANSFER_TMP/$archive" -C "$MYTHOS_PROJECT_DIR"
  rm -f "$MYTHOS_TRANSFER_TMP/$archive"
  df -h "$MYTHOS_TRANSFER_TMP" "$MYTHOS_PROJECT_DIR"
}
```

Ejecuta una llamada por archivo, sustituyendo cada marcador por su enlace
individual de Drive:

```bash
restore_bundle coco-person-2017-v1.tar \
  'TU_URL_DRIVE_COCO'
restore_bundle open-images-editor-source-v1.tar \
  'TU_URL_DRIVE_OPEN_IMAGES_SOURCE'
restore_bundle open-images-editor-cutouts-v1.tar \
  'TU_URL_DRIVE_OPEN_IMAGES_CUTOUTS'
restore_bundle monet2photo-v1.tar \
  'TU_URL_DRIVE_MONET'
restore_bundle segformer-b0-ade512-v1.tar \
  'TU_URL_DRIVE_SEGFORMER'
```

No uses `sudo`, no extraigas en `/` y no cambies `MYTHOS_PROJECT_DIR`: los tar
fueron construidos para caer exactamente bajo `/workspace/MythosLight`. Verifica
la restauración antes de continuar:

```bash
test -f data/sources/coco/annotations/person_keypoints_train2017.json
test -f data/sources/open-images/plans/train/subset-plan.json
test -d data/sources/open-images/images/train
test -d data/sources/open-images-cutouts/train
test -d data/cyclegan/monet2photo/trainA
test -f models/segformer-b0-ade-512/model.safetensors
du -sh data/sources/coco data/sources/open-images \
  data/sources/open-images-cutouts data/cyclegan/monet2photo \
  models/segformer-b0-ade-512
```

Cuando todo exista, elimina sólo el manifiesto temporal y continúa:

```bash
rm -f "$MYTHOS_TRANSFER_TMP/SHA256SUMS"
rmdir "$MYTHOS_TRANSFER_TMP" 2>/dev/null || true
bash scripts/bootstrap_vast.sh
```

El bootstrap volverá a comprobar CUDA, dependencias, integridad funcional e
inferencia de SegFormer. Tener los archivos presentes no sustituye esas pruebas.

Si no utilizaste Drive, ejecuta directamente el bootstrap:

```bash
bash scripts/bootstrap_vast.sh
```

Este script:

- importa torch y torchvision antes de instalar el proyecto;
- exige que CUDA esté visible;
- instala `.[gpu,evaluation,datasets,dev]`, que deliberadamente no declara torch;
- ejecuta `pip check`, pruebas, Ruff y mypy;
- reutiliza SegFormer restaurado o lo descarga si falta, y realiza inferencia;
- ejecuta una multiplicación real en CUDA;
- exige por defecto ≥20 GiB de VRAM y ≥80 GiB libres;
- guarda `artifacts/environment/vast-preflight.json` con GPU, driver, CUDA,
  cuDNN, versiones, disco, commit y hash del modelo.

Comprueba el resultado:

```bash
python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("artifacts/environment/vast-preflight.json").read_text())
assert report["ready"], report["errors"]
assert report["runtime"]["cuda_available"] is True
print(json.dumps(report["runtime"], indent=2))
PY
```

Si falla, no empieces el entrenamiento. Corrige primero plantilla, driver,
espacio o modelo.

## 3. Preparar las fuentes

Si completaste 2.1, **omite 3.1 y 3.2**: COCO, Open Images y sus cutouts ya
están restaurados. Empieza en 3.3 para reconstruir los enlaces de estilo y crear
los manifiestos en `/workspace/MythosLight`. Esto es obligatorio porque los
manifiestos task-aware contienen rutas absolutas y no deben copiarse desde la
máquina local.

Las subsecciones 3.1 y 3.2 se conservan como procedimiento de descarga directa
y como receta para preparar los paquetes en la máquina local.

### Estructura final esperada

```text
data/
├── sources/coco/
│   ├── train2017/
│   ├── val2017/
│   └── annotations/person_keypoints_{train,val}2017.json
├── sources/open-images/
│   ├── annotations/
│   ├── images/{train,validation}/
│   ├── masks/{train,validation}/
│   └── plans/{train,validation}/
├── sources/open-images-cutouts/{train,validation}/
├── styles/impressionist-monet/
├── cyclegan/photographic_editor_v1/
└── edit_tasks/editor_tasks_v2/task-manifest.json
```

### 3.1 COCO Person Keypoints 2017

Descarga desde COCO oficial:

```bash
mkdir -p data/downloads/coco data/sources/coco

curl -fL --retry 5 \
  https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip \
  -o data/downloads/coco/train2017.zip
curl -fL --retry 5 \
  https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip \
  -o data/downloads/coco/val2017.zip
curl -fL --retry 5 \
  https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip \
  -o data/downloads/coco/annotations_trainval2017.zip

unzip -q data/downloads/coco/train2017.zip -d data/sources/coco
unzip -q data/downloads/coco/val2017.zip -d data/sources/coco
unzip -q data/downloads/coco/annotations_trainval2017.zip -d data/sources/coco

test -f data/sources/coco/annotations/person_keypoints_train2017.json
test -f data/sources/coco/annotations/person_keypoints_val2017.json
```

Fuente: [COCO Download](https://cocodataset.org/#download).

### 3.2 Open Images: metadata y segmentaciones

Las URLs de segmentación que enlaza Open Images V7 conservan `v5` en su ruta;
no cambies ese segmento. Descarga CSV y metadata:

```bash
mkdir -p data/sources/open-images/annotations

curl -fL --retry 5 \
  https://storage.googleapis.com/openimages/v5/train-annotations-object-segmentation.csv \
  -o data/sources/open-images/annotations/train-masks-data.csv
curl -fL --retry 5 \
  https://storage.googleapis.com/openimages/v5/validation-annotations-object-segmentation.csv \
  -o data/sources/open-images/annotations/validation-masks-data.csv
curl -fL --retry 5 \
  https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv \
  -o data/sources/open-images/annotations/class-descriptions-boxable.csv
curl -fL --retry 5 \
  https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv \
  -o data/sources/open-images/annotations/train-images-with-rotation.csv
curl -fL --retry 5 \
  https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv \
  -o data/sources/open-images/annotations/validation-images-with-rotation.csv
```

Open Images define cada máscara como PNG binario y cada fila mediante
`MaskPath`, `ImageID`, `LabelName`, caja e IoU estimado. Consulta la
[descarga y formato oficiales](https://storage.googleapis.com/openimages/web/download_v7.html).

Busca nombres exactos antes de elegir categorías:

```bash
python scripts/plan_open_images_subset.py \
  --class-descriptions data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --search-class shirt

python scripts/plan_open_images_subset.py \
  --class-descriptions data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --search-class boot
```

El inventario debe priorizar objetos que realmente se quieran quitar o
reemplazar. No mezcles miles de clases por conveniencia. Después de verificar
los nombres devueltos, crea planes balanceados. Este ejemplo es ilustrativo;
si un nombre no existe, el script aborta y hay que usar exactamente el mostrado
por `--search-class`:

```bash
python scripts/plan_open_images_subset.py \
  --class-descriptions data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --annotations data/sources/open-images/annotations/train-masks-data.csv \
  --output data/sources/open-images/plans/train \
  --split train \
  --class-name Shirt --class-name Dress --class-name Boot \
  --class-name Handbag --class-name Hat --class-name Jeans \
  --maximum-per-class 10000 --seed 42

python scripts/plan_open_images_subset.py \
  --class-descriptions data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --annotations data/sources/open-images/annotations/validation-masks-data.csv \
  --output data/sources/open-images/plans/validation \
  --split validation \
  --class-name Shirt --class-name Dress --class-name Boot \
  --class-name Handbag --class-name Hat --class-name Jeans \
  --maximum-per-class 2000 --seed 43
```

Cada plan contiene el CSV filtrado, `image-ids.txt`, los sufijos de archivos de
máscaras y `subset-plan.json`. Descarga sólo las fotografías seleccionadas con
el downloader oficial:

```bash
mkdir -p data/tools \
  data/sources/open-images/images/train \
  data/sources/open-images/images/validation

curl -fL --retry 5 \
  https://raw.githubusercontent.com/openimages/dataset/master/downloader.py \
  -o data/tools/openimages_downloader.py

python data/tools/openimages_downloader.py \
  data/sources/open-images/plans/train/image-ids.txt \
  --download_folder=data/sources/open-images/images/train \
  --num_processes=16

python data/tools/openimages_downloader.py \
  data/sources/open-images/plans/validation/image-ids.txt \
  --download_folder=data/sources/open-images/images/validation \
  --num_processes=16
```

Descarga los archivos de máscaras cuyos sufijos aparecen en cada plan:

```bash
mkdir -p data/downloads/open-images/train-masks \
  data/downloads/open-images/validation-masks \
  data/sources/open-images/masks/train \
  data/sources/open-images/masks/validation

while IFS= read -r MYTHOS_SUFFIX; do
  curl -fL --retry 5 \
    "https://storage.googleapis.com/openimages/v5/train-masks/train-masks-${MYTHOS_SUFFIX}.zip" \
    -o "data/downloads/open-images/train-masks/${MYTHOS_SUFFIX}.zip"
done < data/sources/open-images/plans/train/mask-archives.txt

while IFS= read -r MYTHOS_SUFFIX; do
  curl -fL --retry 5 \
    "https://storage.googleapis.com/openimages/v5/validation-masks/validation-masks-${MYTHOS_SUFFIX}.zip" \
    -o "data/downloads/open-images/validation-masks/${MYTHOS_SUFFIX}.zip"
done < data/sources/open-images/plans/validation/mask-archives.txt
```

Los 16 ZIP contienen millones de máscaras porque se agrupan sólo por el primer
carácter del ImageID. No las extraigas todas. Materializa únicamente las 42 mil
aproximadas que quedaron registradas en los planes:

```bash
python scripts/extract_open_images_masks.py \
  --plan-csv data/sources/open-images/plans/train/masks_data.csv \
  --archives-dir data/downloads/open-images/train-masks \
  --output-dir data/sources/open-images/masks/train

python scripts/extract_open_images_masks.py \
  --plan-csv data/sources/open-images/plans/validation/masks_data.csv \
  --archives-dir data/downloads/open-images/validation-masks \
  --output-dir data/sources/open-images/masks/validation
```

Convierte las segmentaciones seleccionadas a objetos RGBA:

```bash
python -m mythos_light prepare-open-images-cutouts \
  --split train \
  --images-dir data/sources/open-images/images/train \
  --masks-dir data/sources/open-images/masks/train \
  --annotations-csv data/sources/open-images/plans/train/masks_data.csv \
  --class-descriptions-csv data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --image-metadata-csv data/sources/open-images/annotations/train-images-with-rotation.csv \
  --output-dir data/sources/open-images-cutouts \
  --max-cutouts 60000 --minimum-mask-pixels 256

python -m mythos_light prepare-open-images-cutouts \
  --split validation \
  --images-dir data/sources/open-images/images/validation \
  --masks-dir data/sources/open-images/masks/validation \
  --annotations-csv data/sources/open-images/plans/validation/masks_data.csv \
  --class-descriptions-csv data/sources/open-images/annotations/class-descriptions-boxable.csv \
  --image-metadata-csv data/sources/open-images/annotations/validation-images-with-rotation.csv \
  --output-dir data/sources/open-images-cutouts \
  --max-cutouts 12000 --minimum-mask-pixels 256
```

Ambos comandos deben informar `missing_images=0` y `missing_masks=0`. Si no,
detente: no entrenes con un plan parcialmente descargado.

### 3.3 Monet y dataset compuesto

```bash
python -m mythos_light prepare-style-dataset --preset impressionist-monet

python -m mythos_light prepare-editor-dataset \
  --data-dir data \
  --dataset-name photographic_editor_v1 \
  --coco-train-images data/sources/coco/train2017 \
  --coco-train-keypoints data/sources/coco/annotations/person_keypoints_train2017.json \
  --coco-val-images data/sources/coco/val2017 \
  --coco-val-keypoints data/sources/coco/annotations/person_keypoints_val2017.json \
  --style-preset impressionist-monet \
  --object-source open-images \
  --object-train-dir data/sources/open-images/images/train \
  --object-test-dir data/sources/open-images/images/validation \
  --train-people 50000 --eval-people 5000 \
  --train-objects 30000 --eval-objects 3000 \
  --train-styles 20000 --eval-styles 2000 \
  --min-visible-keypoints 5 --seed 42
```

Los valores son máximos: no inventan imágenes si la fuente contiene menos. El
builder usa enlaces simbólicos, por lo que no se deben mover las fuentes tras
generar el dataset.

### 3.4 Recetas task-aware

```bash
python -m mythos_light prepare-edit-tasks \
  --source-dataset data/cyclegan/photographic_editor_v1 \
  --cutout-train-dir data/sources/open-images-cutouts/train \
  --cutout-test-dir data/sources/open-images-cutouts/validation \
  --output-dir data/edit_tasks \
  --dataset-name editor_tasks_v2 \
  --train-samples-per-task 50000 \
  --eval-samples-per-task 2000 \
  --seed 42
```

Esto genera 150 000 recetas train y 6 000 test, equilibradas por tarea antes
del sampler por clase. Ejecuta el preflight final de datos:

```bash
python scripts/preflight_vast.py \
  --model-path models/segformer-b0-ade-512 \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --train-samples 150000 --eval-samples 6000 \
  --min-vram-gib 20 --min-free-disk-gib 80 \
  --output artifacts/environment/preflight-editor-v2.json
```

Debe terminar con `"ready": true` y verificar la existencia de todos los
archivos referenciados por el manifiesto.

## 4. Smoke test GPU obligatorio

No lances la corrida de cinco épocas directamente. Primero valida el ciclo completo con un
directorio separado:

```bash
export MYTHOS_PYTHON=/venv/main/bin/python
source configs/vast-editor-v2.env
export MYTHOS_RUN_NAME="gpu-smoke-v2"
export MYTHOS_IMAGE_SIZE="64"
export MYTHOS_EPOCHS="1"
export MYTHOS_BATCH_SIZE="2"
export MYTHOS_TRAIN_SAMPLES="96"
export MYTHOS_EVAL_SAMPLES="30"
export MYTHOS_NUM_WORKERS="2"
export MYTHOS_RESUME="never"
bash scripts/train_vast.sh
```

La opción `--require-cuda` aborta antes de entrenar si el selector no devuelve
CUDA. `--mixed-precision` sólo se acepta junto con esa protección. Comprueba:

```bash
test -f artifacts/edit-tasks/gpu-smoke-v2/task-editor.safetensors
test -f artifacts/edit-tasks/gpu-smoke-v2/task-discriminator.safetensors
test -f artifacts/edit-tasks/gpu-smoke-v2/training-state-latest.pt
test -f artifacts/edit-tasks/gpu-smoke-v2/training-costs.svg

"$MYTHOS_PYTHON" - <<'PY'
import json
from pathlib import Path

metrics = json.loads(
    Path("artifacts/edit-tasks/gpu-smoke-v2/training-metrics.json").read_text()
)
assert metrics["history"][-1]["outside_mae"] == 0.0
print(metrics["history"][-1])
PY
```

Un valor no finito, falta de checkpoints o error exterior distinto de cero es
un fallo; no se continúa.

### Probar la reanudación antes de la corrida larga

La existencia de un `.pt` no demuestra que se pueda restaurar. Haz una prueba
de dos etapas con el lanzador:

```bash
source configs/vast-editor-v2.env
export MYTHOS_RUN_NAME="gpu-resume-smoke-v2"
export MYTHOS_IMAGE_SIZE="64"
export MYTHOS_EPOCHS="1"
export MYTHOS_BATCH_SIZE="2"
export MYTHOS_TRAIN_SAMPLES="96"
export MYTHOS_EVAL_SAMPLES="30"
export MYTHOS_NUM_WORKERS="2"
export MYTHOS_RESUME="never"
bash scripts/train_vast.sh

export MYTHOS_EPOCHS="2"
export MYTHOS_RESUME="required"
bash scripts/train_vast.sh
```

Confirma que el historial contiene exactamente las épocas 1 y 2:

```bash
"$MYTHOS_PYTHON" - <<'PY'
import json
from pathlib import Path

payload = json.loads(
    Path("artifacts/edit-tasks/gpu-resume-smoke-v2/training-metrics.json").read_text()
)
assert [row["epoch"] for row in payload["history"]] == [1, 2]
print("Reanudación verificada")
PY
```

## 5. Calibrar batch y workers

El perfil versionado está en `configs/vast-editor-v2.env`. Para probar la
configuración de 256 px durante una época corta:

```bash
source configs/vast-editor-v2.env
export MYTHOS_RUN_NAME="calibration-v2-b4"
export MYTHOS_EPOCHS="1"
export MYTHOS_TRAIN_SAMPLES="3000"
export MYTHOS_EVAL_SAMPLES="300"
export MYTHOS_RESUME="never"
bash scripts/train_vast.sh
```

En otra sesión SSH observa:

```bash
watch -n 2 nvidia-smi
tail -f artifacts/edit-tasks/calibration-v2-b4/training.log
```

Objetivo práctico: GPU ocupada de forma sostenida, sin OOM y sin disco o RAM al
límite. Si hay OOM, crea otro nombre de corrida y reduce batch 4→2→1. Si la GPU
queda esperando y CPU/disco no están saturados, aumenta workers gradualmente
2→4→8. No cambies batch, resolución y pesos simultáneamente: perderías la causa
del resultado.

## 6. Entrenamiento principal

Abre una sesión persistente. Si `tmux` está instalado:

```bash
tmux new -s mythos-training
cd /workspace/MythosLight
source configs/vast-editor-v2.env
bash scripts/train_vast.sh
```

Para separar la sesión pulsa `Ctrl-b`, luego `d`; para volver:

```bash
tmux attach -t mythos-training
```

El perfil principal fija:

- 256 px, batch 4, cinco épocas antes de una nueva revisión visual;
- 150 000 recetas train y 6 000 test por época;
- generador `2e-4`, discriminador `5e-5` con 16 canales base;
- estilo fotográfico (`style_weight=0`), bordes `0.1` y fidelidad de reemplazo `0.25`;
- muestreo balanceado por tarea/clase;
- AMP FP16 con `GradScaler` persistido;
- ocho workers, pinned memory y copias CUDA no bloqueantes;
- checkpoint atómico al final de cada época;
- seed 42 y CUDA obligatoria.

El lanzador imprime el comando final antes de ejecutarlo, corre nuevamente el
preflight y guarda `training.log`. Los defaults locales del CLI siguen usando
CPU/FP32/0 workers; el comportamiento GPU sólo se activa explícitamente.

### Monitorización durante la corrida

```bash
watch -n 2 nvidia-smi
tail -f artifacts/edit-tasks/editor-v2/training.log
df -h /workspace
```

Al terminar cada época debe aparecer una línea JSON con pérdidas, MAE por tarea,
SSIM, distancia perceptual, adversarial y segundos. También deben actualizarse:

```text
artifacts/edit-tasks/editor-v2/
├── task-editor.safetensors             # mejor generador supervisado
├── task-discriminator.safetensors      # discriminador asociado al mejor
├── training-state-latest.pt            # estado actual reanudable
├── training-metrics.json
├── training-costs.svg
├── evaluation-samples.png
└── training.log
```

`task-editor.safetensors` es el mejor observado; `training-state-latest.pt`
contiene el estado actual, ambos optimizadores, scaler AMP, RNG e historial.

## 7. Interrupción y reanudación

La recuperación ocurre al límite de una época. Si la máquina se interrumpe a
mitad de época, se repite esa época desde el último estado completo.

Al reiniciar la misma instancia:

```bash
cd /workspace/MythosLight
git status --short
source configs/vast-editor-v2.env
export MYTHOS_RESUME="required"
bash scripts/train_vast.sh
```

El lanzador exige que existan juntos estado, generador y discriminador. No
mezcla un directorio parcialmente restaurado. `MYTHOS_EPOCHS` significa total:
si el estado terminó en 3 y el perfil dice 5, continúa en 4 y acaba en 5.
No extiendas más allá de cinco sin revisar métricas y muestras. Si esa revisión
autoriza llegar a 10:

```bash
source configs/vast-editor-v2.env
export MYTHOS_EPOCHS="10"
export MYTHOS_RESUME="required"
bash scripts/train_vast.sh
```

No reanudes con distinta resolución, arquitectura, balance o modo AMP. El
loader rechaza firmas incompatibles.

Si debes migrar a otra máquina, copia datos, modelo y artefactos conservando la
misma ruta `/workspace/MythosLight`; el manifiesto task-aware contiene rutas
absolutas. Ejecuta el preflight otra vez antes de reanudar. Un volumen Vast.ai
no puede moverse a otro host físico, por lo que para esa migración se usa copia
de instancia o almacenamiento externo.

## 8. Copia externa durante y después

El checkpoint local no es backup. Desde tu máquina local, copia periódicamente
el directorio de la corrida; `vastai copy` usa rsync y admite instancias
detenidas:

```bash
mkdir -p vast-backups/editor-v2
vastai copy \
  C.TU_INSTANCE_ID:/workspace/MythosLight/artifacts/edit-tasks/editor-v2/ \
  local:vast-backups/editor-v2/
```

Para cientos de gigabytes usa almacenamiento de objetos o Cloud Sync; el SSH
proxy es apropiado sólo para transferencias pequeñas y puede ser lento. Vast.ai
documenta formatos, costos de red y alternativas en
[Data Movement](https://docs.vast.ai/guides/instances/storage/data-movement).

Conserva al menos:

- todo `artifacts/edit-tasks/editor-v2/`;
- `artifacts/environment/`;
- manifiestos bajo `data/`, no necesariamente todas las imágenes en cada copia;
- suite de regresión y sus baselines;
- commit Git exacto y archivo de configuración usado.

## 9. Evaluación automática

### Métricas avanzadas

```bash
python -m mythos_light evaluate-edit-tasks \
  --model-path models/segformer-b0-ade-512 \
  --checkpoint artifacts/edit-tasks/editor-v2/task-editor.safetensors \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --output-dir artifacts/edit-tasks/editor-v2/advanced-evaluation \
  --image-size 256 --batch-size 4 --samples 6000 \
  --kid-subset-size 50 \
  --standard-metrics --pose-metrics
```

La primera ejecución puede descargar AlexNet, Inception y Keypoint R-CNN; las
cachés ya apuntan a `.cache/vast` mediante `scripts/vast_env.sh`.

### Regresión visual congelada

```bash
python -m mythos_light prepare-regression-suite \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --output-dir data/regression \
  --suite-name editor-regression-v1 \
  --samples-per-task 100 --seed 42

python -m mythos_light evaluate-regression-suite \
  --model-path models/segformer-b0-ade-512 \
  --checkpoint artifacts/edit-tasks/editor-v2/task-editor.safetensors \
  --suite-manifest data/regression/editor-regression-v1/regression-manifest.json \
  --output-dir artifacts/regression/editor-v2 \
  --image-size 256 --batch-size 4
```

Sólo inicializa `--baseline-dir ... --initialize-baseline` después de revisar y
aceptar un checkpoint como referencia; no conviertas automáticamente el primer
resultado en baseline.

### Revisión humana

Entrega únicamente `artifacts/regression/editor-v2/human-review/`. Retén
`review-mapping.json`. Cuando regresen las planillas:

```bash
python -m mythos_light summarize-human-evaluation \
  --scores reviews/reviewer-a.csv \
  --scores reviews/reviewer-b.csv \
  --review-mapping artifacts/regression/editor-v2/review-mapping.json \
  --regression-results artifacts/regression/editor-v2/regression-results.json \
  --output-dir artifacts/regression/editor-v2/human-summary \
  --bootstrap-resamples 2000 --seed 42
```

## 10. Exportación final y cierre

Desde la máquina local:

```bash
vastai copy \
  C.TU_INSTANCE_ID:/workspace/MythosLight/artifacts/ \
  local:vast-backups/editor-v2/artifacts/

vastai copy \
  C.TU_INSTANCE_ID:/workspace/MythosLight/data/regression/ \
  local:vast-backups/editor-v2/regression/
```

Verifica localmente que existan y abran:

```bash
test -f vast-backups/editor-v2/artifacts/edit-tasks/editor-v2/task-editor.safetensors
test -f vast-backups/editor-v2/artifacts/edit-tasks/editor-v2/training-metrics.json
test -f vast-backups/editor-v2/artifacts/edit-tasks/editor-v2/training-costs.svg
test -f vast-backups/editor-v2/artifacts/regression/editor-v2/regression-results.json
```

Luego detén si deseas conservar el disco temporalmente:

```bash
vastai stop instance TU_INSTANCE_ID
```

Recuerda que el almacenamiento continúa cobrando. Destruye únicamente después
de verificar la copia externa y aceptar que se perderá todo el contenedor:

```bash
vastai destroy instance TU_INSTANCE_ID
```

## Diagnóstico rápido

| Síntoma | Acción |
|---|---|
| `torch.cuda.is_available() == False` | Cambiar plantilla/oferta; no quitar `--require-cuda`. |
| Importa torch pero no torchvision | Usar plantilla PyTorch completa o instalar una versión compatible con su torch, no una al azar. |
| CUDA OOM | Crear corrida de calibración nueva y reducir batch; después resolución si fuera necesario. |
| GPU con baja utilización | Revisar disco/CPU; aumentar `MYTHOS_NUM_WORKERS` gradualmente. |
| Disco casi lleno | Copiar artefactos, eliminar sólo archivos descargables y crear otra instancia si el tamaño fue insuficiente. |
| Estado sin SafeTensors | Restaurar los tres archivos juntos; no forzar una reanudación incompleta. |
| Pérdidas NaN/Inf | Detener, conservar estado/log, reducir LR o desactivar AMP en una corrida diagnóstica nueva. |
| FID/KID falla al inicio | Confirmar extra `evaluation`, acceso de red y caché; no reducir muestras para ocultarlo. |
| `Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK` | Actualizar Mythos Light: el preparador omite únicamente el PNG cuyo metadato comprimido excede el límite seguro de Pillow. Si una versión anterior dejó `data/edit_tasks/editor_tasks_v2` vacío, eliminarlo con `rmdir` y repetir; no elevar globalmente `MAX_TEXT_CHUNK`. |
| `scripts/train_vast.sh: python: command not found` | Actualizar Mythos Light. `vast_env.sh` resuelve un ejecutable real `python3`/`python` y el lanzador imprime la ruta seleccionada; un alias interactivo no es suficiente. |
| `RNG state must be a torch.ByteTensor` al reanudar | Actualizar Mythos Light y repetir con el mismo checkpoint. Los estados RNG cargados sobre CUDA se trasladan a CPU antes de entregarlos a la API de PyTorch; no se elimina ni reinicia la corrida. |
| SSH se desconecta | Volver a `tmux`; si el proceso murió, reanudar desde el último final de época. |
| Host llega al límite de duración | Copiar fuera antes del vencimiento y crear otra instancia. |

## Checklist de autorización de corrida

No empieza el entrenamiento principal hasta que todos sean verdaderos:

- [ ] Commit remoto y SHA registrados.
- [ ] Instancia on-demand, duración y precio revisados.
- [ ] Disco ≥250 GiB y backup externo definido.
- [ ] Paquetes Drive restaurados y todos los SHA-256 verificados.
- [ ] `bootstrap_vast.sh` finaliza sin errores.
- [ ] Preflight final devuelve `ready=true`.
- [ ] COCO train/val y keypoints presentes.
- [ ] Plan Open Images versionado y clases revisadas.
- [ ] Cero imágenes/máscaras ausentes al crear cutouts.
- [ ] Manifiesto task-aware: 150 000 train y 6 000 test.
- [ ] Smoke GPU genera todos los artefactos y `outside_mae=0`.
- [ ] Calibración 256 px sin OOM y con uso GPU razonable.
- [ ] Reanudación probada al menos una vez.
- [ ] Primera copia externa probada antes de la corrida larga.
