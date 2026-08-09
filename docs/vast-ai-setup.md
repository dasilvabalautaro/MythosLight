# Ejecución reproducible en Vast.ai

## Perfil recomendado

Mythos Light debe ejecutarse sobre la plantilla **PyTorch** de Vast.ai. Esa
plantilla ya empareja PyTorch, torchvision y CUDA; el extra `gpu` del proyecto
no vuelve a instalarlos. Antes de alquilar, el punto de partida recomendado es:

- GPU NVIDIA con al menos 24 GiB de VRAM para imágenes de 256 px;
- 120 GB de disco para código, subconjuntos COCO/Open Images, cachés y checkpoints;
- conexión de al menos 100 Mbps;
- instancia bajo demanda para la primera preparación; una instancia
  interrumpible sólo cuando los checkpoints se guarden frecuentemente.

Vast.ai indica 50 GB como mínimo general para PyTorch. Este proyecto necesita
más porque combina varias fuentes fotográficas. El tamaño del disco local no se
puede ampliar después de crear la instancia. Un volumen persistente puede
conservar datos entre instancias, pero queda ligado a la máquina física donde se
creó; los resultados importantes también deben copiarse a almacenamiento
externo.

## Qué contiene Git

El repositorio contiene código, pruebas, documentación y configuración. No
incluye:

- `.venv/` ni cachés;
- `data/`, `models/` ni `artifacts/`;
- checkpoints o pesos (`.safetensors`, `.pt`, `.pth`, `.ckpt`);
- variables `.env`, claves privadas, logs o archivos comprimidos.

Esta separación evita subir datos con licencias propias, secretos y más de 2 GB
de artefactos locales. Los pesos y datasets se descargan o reconstruyen dentro
de Vast.ai.

## Primera instalación

Después de publicar este repositorio privado en el proveedor Git elegido:

```bash
cd /workspace
git clone URL_DEL_REPOSITORIO MythosLight
cd MythosLight
bash scripts/bootstrap_vast.sh
```

El script comprueba primero que PyTorch, torchvision y CUDA sean coherentes.
Después instala Mythos Light sin reemplazar el runtime CUDA, descarga SegFormer,
ejecuta una inferencia breve y valida pruebas, lint y tipos.

Si el repositorio es privado, autentica `git clone` con una clave SSH de sólo
lectura o un token suministrado por el gestor de secretos. Nunca escribas la
credencial en `.env.example`, el historial de shell o una URL que vaya a Git.

## Restaurar fuentes no versionadas

El preset impresionista se reconstruye de forma reproducible:

```bash
mythos-light prepare-style-dataset --preset impressionist-monet
```

COCO Person Keypoints y el subconjunto segmentado de Open Images deben ubicarse
bajo `data/sources/` y conservar su metadata de procedencia y licencia. Luego se
reconstruyen el dataset compuesto y las recetas de edición con los comandos de
[arquitectura final](final-editor-architecture.md) y
[entrenamiento v2](task-aware-training-v2.md).

## Verificación antes de entrenar

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
mythos-light check-image-to-image --image-size 256
```

El entrenamiento debe escribir en `artifacts/`, que permanece fuera de Git.
Antes de destruir una instancia, exporta checkpoints, métricas y muestras. En
una instancia interrumpible, guarda un checkpoint por época y sincronízalo con
almacenamiento externo.

Para corridas largas, conserva especialmente `training-state-latest.pt`. Al
crear otra instancia o reiniciar el proceso, restáuralo junto con datasets y
pesos, y pásalo mediante `train-edit-tasks --resume-from`. El número de
`--epochs` es el total final que debe alcanzar la corrida.

La evaluación LPIPS/FID/KID se habilita con
`python -m pip install -e '.[gpu,evaluation]'`. TorchMetrics, Inception, AlexNet
y Keypoint R-CNN usan caché local; colócala en el volumen persistente para no
repetir descargas al cambiar de instancia. Consulta
[evaluación avanzada](advanced-evaluation.md).

## Regreso a esta máquina

El perfil del iMac Intel se mantiene separado:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,training,dev]'
```

Sus pins PyTorch 2.2.2/torchvision 0.17.2 no se usan en Vast.ai.
