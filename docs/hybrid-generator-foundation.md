# Base híbrida SegFormer + U-Net/ResNet

## Propósito

Esta arquitectura sustituye el decoder exclusivamente semántico del primer
experimento CycleGAN. Está diseñada para entrenarse seriamente en GPU y seguir
ejecutando inferencia en el iMac Intel.

## Flujo del generador

```text
imagen RGB ─┬─→ rama convolucional local ─→ full, 1/2, 1/4 resolución ─┐
            │                                                         ├─→ fusión
            └─→ encoder MiT-B0 congelado ─→ 1/4, 1/8, 1/16, 1/32 ────┘
                                                                      ↓
                                                     bloques ResNet + skips U-Net
                                                                      ↓
                                                           delta RGB residual
                                                                      ↓
                                                             imagen editada
```

La rama local mantiene bordes, texturas y detalles finos. SegFormer aporta
contexto semántico global. El decoder termina en una convolución inicializada en
cero, de modo que cada generador comienza como identidad.

## Compatibilidad

- `hybrid`: arquitectura nueva y predeterminada para futuros entrenamientos.
- `fpn`: arquitectura anterior, conservada para cargar los checkpoints de los
  experimentos ya realizados.
- El selector utiliza CUDA cuando está disponible y CPU como respaldo.
- Los encoders están congelados inicialmente y pueden descongelarse en una fase
  posterior de fine-tuning.

## Medición local

Un generador híbrido tiene 4,977,187 parámetros, de los cuales 1,657,795 son
entrenables con el encoder congelado. En el iMac objetivo, una inferencia real a
512 × 512 tardó aproximadamente 0.49 segundos en CPU después del calentamiento.

El CycleGAN completo tiene 11,341,960 parámetros y 4,703,176 entrenables. Un
smoke training a 128 × 128 completó forward, backward, evaluación y checkpoint
en 5.03 segundos para ocho imágenes.

## Entrenamiento serio en GPU

La corrida futura debe usar el dataset completo, resolución de al menos 256,
checkpoints por época y validación cualitativa periódica:

```bash
python -m mythos_light train-cyclegan \
  --generator-architecture hybrid \
  --dataset-name mi-estilo \
  --image-size 256 \
  --epochs 100 \
  --batch-size 4 \
  --train-samples 1000000 \
  --eval-samples 256
```

Los límites reales de muestras se ajustan automáticamente al tamaño de cada
dominio. Antes de esa corrida se deben definir el estilo objetivo, las licencias
del dataset y métricas perceptuales como FID/KID además de la consistencia
cíclica.
