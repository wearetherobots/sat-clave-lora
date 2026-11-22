# Resultados: fine-tuning local para asignar la clave de producto o servicio del SAT

Registro del experimento que WATR corrió del 18 al 21 de noviembre de 2026. Todos los
números salen de los archivos de `results/` de este repositorio, con una excepción:
las dos cifras de la variante kNN las imprime `scripts/eval_knn.py` y no se guardan.

## Qué medimos

**Tarea.** Dado el texto del concepto de una factura (por ejemplo, "poda de árboles en
parque municipal contrato 88"), predecir la clave del catálogo `c_ClaveProdServ` de
CFDI 4.0 que le corresponde.

**Universo.** 515 claves de clase de servicios (segmentos 70 a 95 del catálogo; son las
claves que terminan en `00`). El catálogo completo tiene 52,513 claves.

**Métrica.** Acierto exacto: la clave predicha es idéntica a la correcta. Cada test tiene
515 ejemplos, uno por clave.

## Con qué

- **Hardware:** una Mac con chip M5 Max y 128 GB de memoria. Todo corrió local.
- **Modelo entrenado:** Qwen3-8B con un adaptador LoRA (rango 16, últimas 24 capas),
  entrenado con mlx-lm. Memoria pico durante el entrenamiento: 25 GB. Velocidad:
  alrededor de 0.5 iteraciones por segundo con lotes de 4.
- **Línea base:** búsqueda por similitud con el modelo de embeddings
  `intfloat/multilingual-e5-base` sobre las descripciones oficiales del catálogo. No
  se entrena nada.
- **Datos sintéticos:** un modelo "maestro" (qwen3.5:27b, servido con Ollama) escribió
  8 conceptos de factura por clave. El conjunto final tiene 5,150 ejemplos de
  entrenamiento, 515 de validación y 515 de prueba.

## Resultados

Acierto exacto, en porcentaje. "Test fácil": variantes generadas con reglas sobre el
texto oficial (mayúsculas, abreviaturas, prefijos). "Test realista": conceptos escritos
por el modelo maestro, con redacción distinta a la oficial.

| Sistema | Test fácil | Test realista |
|---|---|---|
| Qwen3-8B sin entrenar | 0.0 | no medido |
| Adaptador con media época de entrenamiento | 13.98 | no medido |
| Adaptador con 3.5 épocas, sin datos del maestro | 81.36 | 39.61 |
| Búsqueda por embeddings sobre descripciones oficiales | 91.84 | 54.37 |
| Búsqueda con los ejemplos de entrenamiento en el índice (kNN) | no medido | 32.43 |
| **Adaptador reentrenado con los datos del maestro** | no medido | **58.45** |

En el test realista, la búsqueda sobre descripciones oficiales tiene la clave correcta
entre sus cinco primeros candidatos el 76.7% de las veces; la variante kNN, el 55.53%.

Cuando el adaptador falla, falla más cerca que la búsqueda. En el test realista acierta
la familia (primeros 4 dígitos) en 74.17% de los casos contra 63.5%, y el segmento
(primeros 2 dígitos) en 81.94% contra 70.87%.

## Lo que salió mal

1. **El primer test "realista" estaba contaminado.** El modelo maestro copiaba
   instrucciones dentro del concepto ("errata ortográfica leve"), metía la clave en el
   texto y agregaba abreviaturas donde no iban. Con ese test el adaptador sacó 40.0 y
   la búsqueda 52.43. Esos dos números se descartaron. El problema era la instrucción
   que le dimos al maestro, y se corrigió ahí, no en el modelo entrenado. Las variantes
   contaminadas se conservan en `data/teacher_variants_v1_contaminado.jsonl`.
2. **La búsqueda sin entrenar le ganó al modelo en el test fácil,** 91.84 contra 81.36.
   Sin esa línea base habríamos dado por bueno un 81 que no significaba lo que parecía.
3. **Agregar ejemplos al índice de búsqueda la empeoró,** de 54.37 a 32.43. Los
   ejemplos traen relleno propio de una factura (folios, periodos, nombres de cliente)
   y la similitud empareja por ese relleno en lugar de por el servicio.

## Lo que aprendimos

- Con los mismos datos nuevos, el adaptador subió 19 puntos (de 39.61 a 58.45) y la
  búsqueda bajó 22 (de 54.37 a 32.43). El modelo entrenado aprende a ignorar el
  relleno; la similitud cruda no.
- Los dos sistemas se equivocan en casos distintos. Coinciden en su respuesta en 219 de
  515 casos (42.5%), y cuando coinciden aciertan el 90.9%. Al menos uno de los dos
  acierta en 74.2% de los casos.
- De ahí sale una regla operativa: si ambos coinciden, la clave se asigna sola; si no,
  el caso va a revisión de una persona.

## Límites

- El test realista es sintético: lo escribió un modelo de 27 mil millones de
  parámetros y trae ruido. Falta validar con conceptos de facturas reales.
- 58.45% de acierto exacto no alcanza para operar sin supervisión.
- La ventaja del adaptador sobre la búsqueda es de 4 puntos sobre 515 ejemplos; puede
  moverse con otro conjunto de prueba.
- Son 515 claves de 52,513. No medimos cómo escala.
- Este documento reporta un experimento de aprendizaje automático. No es una guía para
  clasificar facturas ni una opinión sobre obligaciones fiscales.

## Siguiente paso

Entrenar al modelo para elegir entre los candidatos que propone la búsqueda, en lugar
de memorizar las claves. Así el mismo adaptador serviría para el catálogo completo.

## Cómo reproducirlo

Ver `README.md`. Las predicciones de cada corrida están en `results/preds_*.jsonl`, y
la tabla que genera el script de evaluación, en `results/RESULTS.md`.
