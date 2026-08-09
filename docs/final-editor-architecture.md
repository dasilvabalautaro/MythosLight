# Arquitectura final del editor fotográfico

## Decisión

El sistema mantiene CycleGAN como traducción **no pareada entre dos dominios**:

```text
Dominio A: contenido fotográfico
  ├── COCO Person Keypoints (personas con al menos 5 keypoints visibles)
  └── Open Images (producción) o Fashion-MNIST (smoke test local)
                    │
                    ▼
      G_AB: U-Net/ResNet + SegFormer MiT-B0
                    │
                    ▼
Dominio B: pinturas impresionistas de Claude Monet

Dominio B ──→ G_BA ──→ Dominio A     consistencia cíclica A→B→A y B→A→B
       D_A valida contenido           D_B valida el estilo objetivo
```

No se modelan personas, objetos y estilos como tres dominios CycleGAN. Personas
y objetos forman una mezcla trazable dentro de `A`; las imágenes de estilo
forman `B`. El muestreo entre A y B es independiente.

Esta proyección A/B sólo sirve para preentrenamiento adversarial y experimentos
de dominio. Las tres operaciones del producto requieren después un generador
enmascarado y condicionado. La consistencia cíclica no se aplicará a eliminación,
porque el contenido retirado no puede recuperarse de manera unívoca.

## Componentes y patrones

- **SegFormer MiT-B0 congelado:** cuatro escalas de contexto semántico.
- **Rama U-Net/ResNet:** conserva textura, bordes y detalle local.
- **Dos generadores residuales:** traducciones A→B y B→A.
- **Dos PatchGAN:** discriminadores por dominio.
- **Strategy:** `CocoPersonKeypointsSource`, `DirectoryImageSource` y
  `FashionMnistSource` adaptan fuentes incompatibles al mismo contrato.
- **Builder + Repository:** `CompositeEditorDatasetRepository` compone las
  fuentes y entrega un artefacto auditable.
- **Ports and Adapters:** la aplicación no depende de COCO, torchvision ni de
  la organización física de Open Images.

## Requisitos de las fuentes

### COCO Person Keypoints

Se requieren imágenes y anotaciones `person_keypoints` separadas para train y
validation. El preparador conserva sólo imágenes con una persona que alcance
`--min-visible-keypoints` y registra `coco_image_id` y el número máximo de
keypoints visibles. Las anotaciones todavía no participan en una pérdida de
pose; quedan disponibles para añadirla sin reconstruir el dataset.

Fuente oficial: [COCO](https://cocodataset.org/#download).

### Impresionismo de Monet

El preset `impressionist-monet` usa exclusivamente `trainA/testA` de
`monet2photo`: 1 072 pinturas para train y 121 para test. Elegir un único
movimiento evita mezclar distribuciones incompatibles y permite medir el efecto
de la condición. Consulta el
[manifiesto del preset](impressionist-style-dataset.md).

StyleGAN2 queda disponible como futura estrategia de aumento. No es la fuente
primaria porque un checkpoint general como FFHQ representa un dominio de
contenido —rostros— y no un estilo pictórico controlado.

### Objetos

- **Open Images V7 — recomendado:** usar un subconjunto filtrado, con train y
  validation en carpetas separadas. Su metadata conserva licencia y autor por
  imagen; esa información debe guardarse en el inventario de producción.
  [Descargas oficiales](https://storage.googleapis.com/openimages/web/download_v7.html).
- **Fashion-MNIST — sólo smoke test:** 60 000 imágenes de entrenamiento y
  10 000 de prueba, 28×28 y escala de grises. Permite validar rápidamente la
  canalización, pero su brecha con la fotografía real impide considerarlo un
  dataset final. [Repositorio oficial](https://github.com/zalandoresearch/fashion-mnist).

Para las tareas enmascaradas no basta una fotografía rectangular del objeto.
`prepare-open-images-cutouts` consume `masks_data.csv`, las máscaras PNG
binarias y las fotografías correspondientes; produce recortes RGBA y un
manifiesto de procedencia. El procedimiento completo está en
[dataset y entrenamiento v2](task-aware-training-v2.md).

## Preparación reproducible

Ejemplo de fuentes locales:

```text
data/
├── sources/coco/train2017/
├── sources/coco/val2017/
├── sources/coco/annotations/person_keypoints_train2017.json
├── sources/coco/annotations/person_keypoints_val2017.json
├── sources/open-images/train/
├── sources/open-images/validation/
└── styles/impressionist-monet/style-manifest.json
```

Construcción con Open Images:

```bash
python -m mythos_light prepare-editor-dataset \
  --coco-train-images data/sources/coco/train2017 \
  --coco-train-keypoints data/sources/coco/annotations/person_keypoints_train2017.json \
  --coco-val-images data/sources/coco/val2017 \
  --coco-val-keypoints data/sources/coco/annotations/person_keypoints_val2017.json \
  --style-preset impressionist-monet \
  --object-source open-images \
  --object-train-dir data/sources/open-images/train \
  --object-test-dir data/sources/open-images/validation
```

Perfil local con Fashion-MNIST:

```bash
python -m mythos_light prepare-editor-dataset \
  --dataset-name photographic_editor_smoke \
  --coco-train-images data/sources/coco/train2017 \
  --coco-train-keypoints data/sources/coco/annotations/person_keypoints_train2017.json \
  --coco-val-images data/sources/coco/val2017 \
  --coco-val-keypoints data/sources/coco/annotations/person_keypoints_val2017.json \
  --style-preset impressionist-monet \
  --object-source fashion-mnist \
  --download-fashion-mnist \
  --train-people 128 --train-objects 128 --train-styles 256 \
  --eval-people 32 --eval-objects 32 --eval-styles 64
```

El builder usa enlaces simbólicos para COCO, Open Images y Monet, evitando
duplicar datasets grandes. Fashion-MNIST se convierte a PNG RGB. Nunca mezcla
silenciosamente una versión previa: si el destino existe, exige otro
`dataset_name`.

Produce:

```text
data/cyclegan/photographic_editor_v1/
├── trainA/  # COCO personas + objetos
├── trainB/  # pinturas impresionistas de Monet
├── testA/
├── testB/
├── source-manifest.json   # origen y metadata por muestra
└── dataset-manifest.json  # conteos, tamaños, corrupción y dominios
```

## Entrenamiento

Smoke test compatible con esta máquina:

```bash
python -m mythos_light train-cyclegan \
  --dataset-name photographic_editor_smoke \
  --image-size 128 --epochs 1 --batch-size 1 \
  --train-samples 128 --eval-samples 32
```

Punto de partida para la GPU alquilada:

```bash
python -m mythos_light train-cyclegan \
  --dataset-name photographic_editor_v1 \
  --generator-architecture hybrid \
  --image-size 256 --epochs 100 --batch-size 4 \
  --train-samples 1000000 --eval-samples 512
```

El entrenamiento task-aware serio fija el peso de estilo, equilibra tarea y
clase Open Images y mantiene un test separado. FID/KID, LPIPS, preservación
semántica, pose, regresión visual y revisión humana ya están implementados. La
receta operativa completa para preparar datos, entrenar, reanudar y exportar en
GPU está en [Vast.ai](vast-ai-setup.md).

## Licencias y uso comercial

La licencia del código de un generador no sustituye la licencia de sus datos ni
de sus salidas. COCO, cada activo de Open Images y el dataset usado para ajustar
Monet deben auditarse por separado. El manifiesto de Mythos Light conserva
procedencia técnica, pero no constituye una autorización comercial.
