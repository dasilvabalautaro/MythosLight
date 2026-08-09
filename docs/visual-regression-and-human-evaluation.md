# Regresión visual y evaluación humana

## Objetivo de desarrollo

Este subsistema compara checkpoints sobre recetas de edición inmutables. No es
un contrato funcional ni una política de inferencia: no define qué puede pedir
un usuario y no habilita una interfaz de producción. Su función es detectar
regresiones durante el desarrollo de las tres tareas:

- inpainting;
- eliminación de objetos mediante síntesis visual de la región oculta;
- reemplazo de objetos.

El split original puede crecer o regenerarse. Por eso la evaluación seria no
lee arbitrariamente sus primeras imágenes: primero congela una selección.

## 1. Congelar el conjunto

```bash
mythos-light prepare-regression-suite \
  --manifest data/edit_tasks/editor_tasks_v2/task-manifest.json \
  --output-dir data/regression \
  --suite-name editor-regression-v1 \
  --samples-per-task 20 \
  --seed 42
```

Se crean 60 casos: 20 por tarea. Para eliminación se rota entre clases de
`object_a`; para reemplazo, entre clases de `object_b`; inpainting forma su
propia clase. La selección es determinista y nunca completa una clase abundante
antes de dar oportunidad a las demás.

`regression-manifest.json` conserva:

- la receta exacta, seed e identificador de cada caso;
- SHA-256 del manifiesto fuente;
- SHA-256 de contenido, estilo y ambos objetos de cada receta;
- algoritmo y seed de selección;
- conteos por tarea y clase;
- una huella global del conjunto.

Los archivos no se duplican. Antes de evaluar, todos los hashes se recalculan;
si un PNG cambió o falta, la ejecución se detiene. El destino tampoco se
sobrescribe: para cambiar la selección hay que crear una versión nueva.

Los datasets y manifiestos están excluidos de Git por tamaño. En Vast.ai deben
guardarse en el volumen persistente o en almacenamiento de artefactos junto con
el experimento. Como las recetas contienen rutas absolutas, moverlas a otra
máquina exige restaurar la misma estructura o reconstruir deliberadamente una
suite nueva; los hashes impiden confundir ambas situaciones.

## 2. Inicializar una línea base

La primera línea base debe provenir de un checkpoint revisado, no simplemente
del checkpoint más reciente:

```bash
mythos-light evaluate-regression-suite \
  --checkpoint artifacts/edit-tasks/task-editor.safetensors \
  --suite-manifest data/regression/editor-regression-v1/regression-manifest.json \
  --output-dir artifacts/regression/run-baseline-v1 \
  --baseline-dir artifacts/regression/baseline-v1 \
  --initialize-baseline \
  --image-size 256 --batch-size 4
```

El evaluador produce PNG individuales, paneles diagnósticos, métricas y el
paquete humano. Además copia las predicciones a `baseline-v1` y registra sus
hashes, la huella de la suite, el tamaño de imagen y el hash del checkpoint.
Una línea base existente nunca se sobrescribe automáticamente.

## 3. Comparar un checkpoint candidato

```bash
mythos-light evaluate-regression-suite \
  --checkpoint artifacts/edit-tasks/candidate.safetensors \
  --suite-manifest data/regression/editor-regression-v1/regression-manifest.json \
  --output-dir artifacts/regression/run-candidate-001 \
  --baseline-dir artifacts/regression/baseline-v1 \
  --maximum-baseline-mae 0.002 \
  --image-size 256 --batch-size 4
```

Cada corrida necesita un directorio nuevo. El JSON resultante informa:

- MAE dentro de la máscara contra el target sintético conocido, global y por
  tarea;
- error máximo fuera de la máscara contra la fuente;
- MAE y error máximo píxel a píxel contra la línea base;
- intervalo de confianza bootstrap del 95% para las medias;
- hash de cada predicción y del checkpoint.

`--maximum-baseline-mae` es opcional. Cuando se proporciona, `passed` sólo es
verdadero si ningún caso supera el umbral. La diferencia contra baseline mide
estabilidad, no calidad: una salida idéntica puede seguir siendo mala y una
mejora legítima puede cambiar muchos píxeles. La decisión debe combinar estas
métricas, la evaluación avanzada y la revisión humana.

## 4. Evaluación humana ciega

La carpeta `human-review/` contiene únicamente:

- paneles renombrados y barajados como `review-00001.png`;
- `scores.csv` con la instrucción y campos vacíos.

Cada panel muestra `source | mask | condition | output`. No muestra target,
checkpoint ni identificador interno. `review-mapping.json` queda un nivel por
encima y no debe entregarse hasta terminar la puntuación.

Escala recomendada para las cinco dimensiones: 1 = fallo grave, 3 = aceptable
con defectos visibles, 5 = convincente. `failure_flags` admite etiquetas
separadas por `;`, por ejemplo `deformation`, `boundary`, `texture`,
`wrong_object`, `residual_object`, `pose`, `anatomy` o `artifact`. Cada revisor
debe completar `reviewer_id`; los comentarios explican fallos que la escala no
capture.

Las comparaciones con target permanecen en `comparisons/` para diagnóstico de
ingeniería y no forman parte del paquete ciego. Después de recibir el CSV se usa
el mapa reservado para agregar resultados por tarea, clase y checkpoint.

## Artefactos

```text
artifacts/regression/run-candidate-001/
├── predictions/              # salida RGB individual
├── comparisons/              # source, mask, condition, style, output, target
├── human-review/             # paquete que recibe el evaluador
│   ├── review-*.png
│   └── scores.csv
├── review-mapping.json       # se retiene durante la revisión
└── regression-results.json
```

`data/`, `artifacts/`, pesos y checkpoints ya están cubiertos por `.gitignore`.
El repositorio conserva código, pruebas y documentación; el almacenamiento de
experimentos conserva datos, baselines y resultados.
