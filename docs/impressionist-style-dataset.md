# Preset de estilo: Impresionismo de Monet

## Elección

El primer estilo específico de Mythos Light es `impressionist-monet`. Se eligió
un solo artista y movimiento para mantener coherente la distribución visual y
medir si el generador utiliza realmente la referencia antes de introducir
Cubismo u otros estilos.

La fuente es el dominio artístico de `monet2photo`, distribuido por el proyecto
CycleGAN. El mapeo auditado es:

| Uso | Split original | Dominio | Imágenes | Resolución |
|---|---|---|---:|---:|
| Train de estilo | `trainA` | Pinturas de Claude Monet | 1 072 | 256×256 |
| Test de estilo | `testA` | Pinturas de Claude Monet | 121 | 256×256 |

`trainB` y `testB` contienen fotografías y no se usan como referencias
impresionistas. El ZIP local tiene SHA-256
`88f91b00fc228f97c9411fbf1880ec1d119c98f1722e4cfcfaa2fb35fac05b04`.

## Preparación

```bash
python -m mythos_light prepare-style-dataset \
  --preset impressionist-monet \
  --data-dir data
```

El comando descarga `monet2photo` sólo cuando falta, audita corrupción y
dimensiones, valida el mapeo del dominio y escribe:

```text
data/styles/impressionist-monet/style-manifest.json
```

`prepare-editor-dataset` usa este preset por defecto, así que ya no requiere
pasar manualmente `--style-train-dir` y `--style-test-dir`. Para una fuente
propia todavía se admite `--style-preset custom` con ambas carpetas.

## Uso en el modelo

Cada muestra task-aware recibe una pintura independiente como `style_image`. El
generador la codifica por una rama de condición. La pérdida de estilo sólo se
calcula dentro de `edit_mask` y combina:

- media de color por canal;
- desviación estándar por canal;
- matriz de Gram RGB normalizada.

El peso inicial es `--style-weight 0.05`. Esta aproximación es ligera y corre en
CPU, pero no reemplaza una pérdida perceptual profunda: captura paleta y
correlaciones cromáticas mejor que pinceladas complejas. La siguiente versión
deberá comparar features multiescala de un encoder visual congelado.

## Smoke test local

Se ejecutaron dos pasos de optimización a 64×64 usando una fotografía del dominio
`trainB` y la pintura `trainA/00001.jpg` como referencia. La distancia de estilo
bajó de `0.9289` a `0.5771`, el costo total de `0.3391` a `0.2612` y la suma de
gradientes absolutos del encoder de estilo fue `1.9679`. El error máximo fuera de
la máscara permaneció en `0.0`. La ejecución tardó aproximadamente `0.092 s` en
CPU.

Esta prueba demuestra conectividad y capacidad de optimización; dos pasos no
demuestran transferencia impresionista visual ni generalización.

## Procedencia y licencia

El archivo fue publicado por el proyecto
[CycleGAN](https://github.com/junyanz/CycleGAN); sus pinturas se recopilaron a
través de WikiArt. El paquete no ofrece una licencia comercial uniforme por
activo. Mythos Light lo clasifica para investigación hasta completar una
auditoría individual de procedencia y derechos.
