# Compatibilidad de la máquina objetivo

Perfil comprobado el 8 de agosto de 2026:

| Componente | Característica |
|---|---|
| Equipo | iMac Intel, CPU Core i7 de 8 núcleos a 3.8 GHz |
| Memoria | 32 GB RAM |
| GPU | AMD Radeon Pro 5500 XT, 8 GB VRAM, Metal compatible |
| Sistema | macOS 26.5.2, arquitectura x86_64 |
| Disco disponible | 163 GiB al comprobarlo |
| Python | CPython 3.12 x86_64 |

## Decisión de runtime

PyTorch 2.2.2 es el último wheel que `pip` ofrece para Python 3.12 sobre macOS
Intel. En esta máquina `torch.backends.mps.is_built()` devuelve `True`, pero
`torch.backends.mps.is_available()` devuelve `False`; por tanto, la estrategia
automática selecciona CPU. CUDA no es aplicable a la GPU AMD.

Para conservar compatibilidad se fijan PyTorch 2.2.2, NumPy 1.26.x y
Transformers 4.x en el extra `inference`.

## Resultado medido

La prueba con SegFormer-B0 y una imagen sintética de 512 × 512 produjo:

- 3,752,694 parámetros cargados desde SafeTensors.
- Tensor de entrada `(1, 3, 512, 512)`.
- Logits `(1, 150, 128, 128)`.
- Máscara final `(512, 512)`.
- Aproximadamente 0.35 segundos por pase CPU después del calentamiento.

La cifra es una referencia, no un benchmark estable: cambiará con la carga del
sistema y el tipo de imagen.

## Arquitectura adaptada

La variante `SegformerImageToImage`, con el encoder congelado y decoder RGB de
128 canales, también se comprobó a 512 × 512 sobre CPU:

- 4,263,171 parámetros totales.
- 943,779 parámetros entrenables.
- Entrada RGB `(1, 3, 512, 512)` y salida RGB del mismo tamaño.
- Aproximadamente 0.37 segundos para el pase completo.

Esta prueba valida la arquitectura y la compatibilidad del runtime. La salida
inicial es deliberadamente idéntica a la entrada; el decoder requiere
entrenamiento para aprender una operación de edición.
