# Experimento CycleGAN + SegFormer

## Objetivo y dataset

Se implementó traducción no pareada `verano ↔ invierno` con el dataset
`summer2winter_yosemite`:

| Partición | Dominio A: verano | Dominio B: invierno |
|---|---:|---:|
| Entrenamiento disponible | 1,231 | 962 |
| Prueba disponible | 309 | 238 |

La corrida compacta utilizó 128 imágenes por dominio para entrenamiento y 32
para evaluación, redimensionadas a 128 × 128.

## Arquitectura

- Dos generadores residuales independientes.
- Cada generador usa un encoder MiT-B0 de SegFormer congelado y un decoder RGB
  multiescala entrenable.
- Dos discriminadores PatchGAN compactos.
- Least-squares GAN, consistencia cíclica L1 e identidad L1.
- Replay buffer de 50 imágenes para cada dominio.

## Configuración ajustada

| Parámetro | Valor |
|---|---:|
| Épocas | 5 |
| Batch | 4 |
| Learning rate generadores | 0.0002 |
| Learning rate discriminadores | 0.00005 |
| Peso de ciclo | 5.0 |
| Peso de identidad | 0.5 |
| Dispositivo | CPU |
| Duración | 6.45 minutos |

## Costos observados

| Época | G total | G adversarial | Ciclo | Identidad | D verano | D invierno | MAE ciclo |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.6601 | 1.5980 | 0.0573 | 0.0047 | 0.6119 | 0.6255 | 0.00347 |
| 2 | 0.8630 | 0.8371 | 0.0222 | 0.0037 | 0.3476 | 0.3611 | 0.00222 |
| 3 | 0.8016 | 0.7832 | 0.0161 | 0.0023 | 0.3000 | 0.2997 | **0.00084** |
| 4 | **0.7825** | 0.7536 | 0.0248 | 0.0041 | 0.2662 | 0.2711 | 0.00560 |
| 5 | 0.7869 | **0.7112** | 0.0644 | 0.0114 | 0.2597 | 0.2600 | 0.00856 |

## Evaluación

El checkpoint final se recargó sin claves faltantes o inesperadas; todos sus
parámetros y salidas son finitos. Sobre 32 imágenes de prueba:

- Magnitud media de edición verano→invierno: 0.0183 MAE.
- Magnitud media de edición invierno→verano: 0.0189 MAE.
- Reconstrucción cíclica A: 0.00840 MAE.
- Reconstrucción cíclica B: 0.00872 MAE.

La distancia entre las medias RGB de ambos dominios era 0.1018. Después de la
traducción fue 0.1121 en verano→invierno y 0.1109 en invierno→verano: el modelo
se alejó ligeramente de la distribución cromática objetivo. Visualmente aparecen
cambios de temperatura, pero también halos y bandas de color.

## Conclusión

La infraestructura CycleGAN funciona y el juego adversarial llega a un balance
razonable, pero el experimento compacto **no consigue todavía una edición
fotográfica válida**. La mejor consistencia ocurrió en la época 3; después, el
costo adversarial siguió bajando mientras empeoraba la reconstrucción.

El cambio recomendado —rama convolucional local ResNet/U-Net con SegFormer como
condición semántica— ya se implementó como la arquitectura `hybrid`. También se
añadieron checkpoints por época y soporte para datasets personalizados. Consulta
la [base híbrida](hybrid-generator-foundation.md). Este informe conserva los
resultados de la arquitectura `fpn`; no deben atribuirse al nuevo generador.

## Artefactos

- `artifacts/cyclegan-summer-winter-tuned/semantic-cyclegan.safetensors`
- `artifacts/cyclegan-summer-winter-tuned/training-metrics.json`
- `artifacts/cyclegan-summer-winter-tuned/cost-curves.svg`
- `artifacts/cyclegan-summer-winter-tuned/evaluation-samples.png`
