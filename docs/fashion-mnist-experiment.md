# Experimento Fashion-MNIST

## Objetivo

Validar de extremo a extremo que `SegformerImageToImage` puede entrenarse en el
iMac objetivo. Este experimento es reconstrucción enmascarada, no una validación
de edición fotográfica.

Cada imagen Fashion-MNIST se convierte de 28 × 28 en escala de grises a RGB de
64 × 64. Una región rectangular se sustituye por ruido y su máscara se entrega
al decoder como condición. El objetivo es reconstruir los píxeles originales de
esa región.

## Configuración ejecutada

| Parámetro | Valor |
|---|---:|
| Entrenamiento | 5,000 imágenes |
| Evaluación | 1,000 imágenes del conjunto de prueba |
| Épocas | 3 |
| Batch | 32 |
| Optimizador | AdamW |
| Learning rate | 0.001 |
| Pérdida | MAE enmascarado + 0.2 × (1 − SSIM) |
| Encoder | SegFormer MiT congelado |
| Dispositivo | CPU |

## Resultados

| Estado | MAE ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|
| Entrada corrupta, sin modelo | 0.3751 | 6.81 dB | 0.0482 |
| Época 1 | 0.2056 | 10.47 dB | 0.3153 |
| Época 2 | 0.1879 | 11.22 dB | 0.3674 |
| Época 3 | **0.1777** | **11.75 dB** | **0.3785** |

La época 3 redujo el MAE aproximadamente un 52.6 % frente a dejar el ruido sin
corregir y elevó el PSNR en 4.94 dB. Cada época tardó entre 172 y 182 segundos;
la corrida completa tomó unos 8.9 minutos.

El checkpoint volvió a cargarse sin claves faltantes o inesperadas y produjo
salidas finitas de forma `(batch, 3, 64, 64)`.

## Artefactos

- `artifacts/fashion-mnist/model.safetensors`: mejor checkpoint, 16 MB.
- `artifacts/fashion-mnist/training-metrics.json`: configuración e historial.
- `artifacts/fashion-mnist/evaluation-samples.png`: entrada, máscara,
  reconstrucción y objetivo.

## Interpretación y límites

La tendencia confirma que el decoder aprende y que la máscara funciona como
condición. Visualmente recupera estructura de las prendas, pero todavía deja
artefactos y produce bordes borrosos.

Fashion-MNIST es monocromático, pequeño y muy distinto de las imágenes naturales
con las que se preentrenó SegFormer. Además, la misma partición de evaluación se
observó al finalizar cada época, por lo que estas métricas no sustituyen una
prueba final ciega. El siguiente dataset deberá ser RGB, usar particiones
separadas de validación y prueba, y contener pares acordes a la edición deseada.
