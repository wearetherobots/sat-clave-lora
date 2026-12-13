# Resultados: fine-tuning local para asignar la clave de producto o servicio del SAT

Registro del experimento que WATR corrió del 18 al 21 de noviembre de 2026, con una
segunda ronda el 2 y 3 de diciembre, y una validación con facturas reales y una tercera
ronda el 3 de diciembre. Todos los
números salen de los archivos de `results/` de este repositorio, con una excepción:
las dos cifras de la variante kNN las imprime `scripts/eval_knn.py` y no se guardan.

**Resultado en una línea:** un adaptador LoRA entrenado para *elegir* entre las claves
que propone una búsqueda acierta 73.98%, contra 58.45% del adaptador que memoriza las
claves y 54.37% de la búsqueda sola.

**Eso es sobre el test sintético. Con facturas reales no se sostiene:** sobre 372
conceptos de CFDI reales, el mismo adaptador acierta 15.86%, el que memoriza 15.59% y
la búsqueda 10.22%. El detalle está en la sección "Validación con facturas reales".

**Ronda 3, con el emisor como entrada:** buscar el concepto más parecido dentro del
historial del mismo emisor, sin entrenar nada, acierta 78.44% sobre 218 conceptos
reales posteriores a la fecha de corte. El adaptador entrenado acierta 14.68% en ese
mismo test. El detalle está en la sección "Ronda 3".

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
| Adaptador reentrenado con los datos del maestro | no medido | 58.45 |
| **Adaptador que elige entre candidatas de la búsqueda (segunda ronda)** | no medido | **73.98** |

En el test realista, la búsqueda sobre descripciones oficiales tiene la clave correcta
entre sus cinco primeros candidatos el 76.7% de las veces; la variante kNN, el 55.53%.

Cuando el adaptador falla, falla más cerca que la búsqueda. En el test realista acierta
la familia (primeros 4 dígitos) en 74.17% de los casos contra 63.5%, y el segmento
(primeros 2 dígitos) en 81.94% contra 70.87%.

## Segunda ronda: elegir en lugar de memorizar

En la primera ronda el adaptador tenía que memorizar las 515 claves. En la segunda
cambiamos la pregunta: la búsqueda por embeddings propone cinco claves candidatas con su
descripción y el modelo elige leyendo las opciones.

- Las cinco candidatas salen del mismo índice de descripciones oficiales de la línea
  base. En el test realista la clave correcta está entre ellas el 76.7% de las veces.
- Las candidatas se muestran barajadas, para que el modelo no aprenda a elegir la
  primera sin leer.
- El objetivo de entrenamiento es siempre la clave correcta, esté o no en la lista.
- Partimos del adaptador de 58.45% y entrenamos 2,500 iteraciones más (unas dos épocas),
  con tasa de aprendizaje de 3e-5 y arranque gradual.

Resultado en el mismo test realista de 515 ejemplos:

| Sistema | Acierto exacto | Familia (4 dígitos) | Segmento (2 dígitos) |
|---|---|---|---|
| Búsqueda por embeddings | 54.37 | 63.50 | 70.87 |
| Adaptador que memoriza | 58.45 | 74.17 | 81.94 |
| **Adaptador que elige entre candidatas** | **73.98** | **80.97** | **85.83** |

El desglose dice si el diseño funcionó:

- Cuando la clave correcta estaba entre las cinco candidatas (395 casos), acierta 80.76%.
- Cuando no estaba (120 casos), acierta 51.67%: el modelo se sale de la lista y contesta
  con lo que memorizó.
- Respondió con una clave de la lista en 71.84% de los casos.

En la primera ronda habíamos medido que al menos uno de los dos sistemas acertaba en
74.2% de los casos. Un solo modelo que lee las candidatas llega a 73.98%.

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
4. **El primer entrenamiento de la segunda ronda divergió.** Con la misma tasa de
   aprendizaje de la primera ronda (1e-4 constante), la pérdida pasó de 0.69 a 4.29 en
   30 iteraciones al cambiar el formato de la entrada, y 300 iteraciones después seguía
   peor que al empezar. Se detuvo y se relanzó con 3e-5 y arranque gradual.

## Validación con facturas reales

El 3 de diciembre medimos los tres sistemas, sin reentrenar nada, contra conceptos de
CFDI reales: facturas emitidas y recibidas que están en la contabilidad de WATR de 2025
y en un expediente de otra empresa. Los conceptos no se publican; aquí solo van los
agregados.

Cómo se armó el test:

- 1,478 conceptos distintos extraídos de los XML. 598 quedaron fuera porque su clave no
  pertenece a las 515 clases de servicios del experimento, y 16 por usar la clave
  genérica 01010101.
- Quedaron 372 conceptos de 100 emisores distintos, en 62 clases. Se quitaron
  repeticiones (mismo texto sin dígitos y misma clase) y se limitó a 8 conceptos por
  emisor y clase.
- Las facturas reales traen la clave a 8 dígitos. Como el experimento trabaja a nivel
  clase, el objetivo es la clase de esa clave (los primeros 6 dígitos más `00`). En 160
  de los 372 casos la factura ya traía la clave a nivel clase.

| Sistema | Acierto exacto | Familia (4 dígitos) | Segmento (2 dígitos) |
|---|---|---|---|
| Búsqueda por embeddings | 10.22 | 17.74 | 29.03 |
| Adaptador que memoriza | 15.59 | 25.54 | 39.78 |
| Adaptador que elige entre candidatas | 15.86 | 24.46 | 39.52 |
| Sin modelo: la clase más frecuente del mismo emisor | 59.41 | no medido | no medido |

Lo que explica la caída:

- **La búsqueda casi nunca propone la clave correcta.** Está entre las cinco candidatas
  en 18.55% de los casos reales, contra 76.7% en el test sintético. Cuando sí está, el
  adaptador la elige 44.93% de las veces (69 casos); cuando no, acierta 9.24% (303 casos).
- **El texto real no describe el servicio.** Los conceptos reales tienen una mediana de
  5 palabras y muchos son del tipo "Fee Mayo 2025", el nombre de un platillo o un número
  de póliza. El test sintético se escribió a partir de la descripción oficial de cada
  clave, así que siempre traía la pista.
- **La señal está en quién factura, no en qué dice el concepto.** Asignar a cada
  concepto la clase más frecuente entre los otros conceptos del mismo emisor acierta
  59.41% sin ningún modelo (67.17% en los 329 casos donde el emisor tiene otro concepto
  en el test). Ningún sistema de este experimento usa al emisor.
- **Las claves reales tienen ruido.** Quien factura elige la clave con criterio propio,
  y dos emisores pueden usar claves distintas para el mismo servicio. Parte del error es
  desacuerdo con la etiqueta, y no lo medimos.

## Ronda 3: el emisor como entrada

El diseño y los criterios se publicaron antes de correrla, en [RONDA3.md](RONDA3.md).
Se corrió el 3 de diciembre con los datos que ya había, sin entrenar nada.

Datos y partición:

- Se reextrajeron los mismos CFDI con fecha y tipo de comprobante: 2,733 comprobantes
  únicos y 3,251 conceptos contando repeticiones. Quitando complementos de pago, nómina y
  la clave genérica quedan 2,450; dentro de las 515 clases del experimento, 1,541.
- Historial: todo lo anterior al 1 de octubre de 2025, 1,157 conceptos de 91 emisores,
  con repeticiones.
- Test: lo posterior a esa fecha, sin repetir concepto por emisor: 218 conceptos de 74
  emisores.

Acierto exacto a nivel clase:

| Sistema | Total (218) | Clase ya vista en el emisor (161) | Emisor sin historial (53) | Emitidas (72) | Recibidas (146) | Sin casi-duplicados (164) |
|---|---|---|---|---|---|---|
| Búsqueda por texto, como en las rondas anteriores | 9.17 | 5.59 | 20.75 | 0.00 | 13.70 | 7.93 |
| S0: clase más frecuente del emisor | 68.81 | 93.17 | 0.00 | 97.22 | 54.79 | 63.41 |
| S1: concepto más parecido dentro del historial del emisor | **78.44** | 99.38 | 20.75 | 98.61 | 68.49 | 71.34 |
| S2: el adaptador que elige, con candidatas del historial | 14.68 | 10.56 | 28.30 | 5.56 | 19.18 | 14.63 |
| S4: búsqueda por texto con el nombre del emisor | 8.26 | 5.59 | 16.98 | 0.00 | 12.33 | 6.71 |

Notas para leer la tabla:

- Hay 4 casos en los que el emisor tiene historial pero la clase es nueva para él.
  Ningún sistema acierta ninguno.
- Sin historial, S0 no tiene de dónde responder y S1 recurre a la búsqueda por texto.
- "Casi-duplicado" es un concepto que, quitando dígitos, ya aparecía en el historial del
  mismo emisor: la factura que se repite cada mes.
- Las 72 emitidas son de un solo emisor, que usa la misma clase en 70 de ellas.

Cobertura de candidatas: la clase correcta está en el historial del emisor en 73.85% de
los casos y entre las cinco candidatas de S2 en 81.19%. Entre las cinco de la búsqueda
por texto está en 13.30%.

Contra los criterios fijados de antemano:

- **Alto (S0 por debajo de 45%): no aplica.** S0 con partición temporal da 68.81%.
- **Éxito, acierto total de 75% o más: se cumple con S1 (78.44%), con reservas.** Sin
  casi-duplicados baja a 71.34%, y en facturas recibidas es 68.49%.
- **Éxito, 40% de asignación automática con 95% de precisión: no se cumple con la regla
  fijada.** La regla era que S0, S1 y S2 coincidieran: eso pasa en 6.88% de los casos (15
  casos, todos correctos). La regla de que coincidan S0 y S1 cubre 70.18% de los casos
  con 98.04% de precisión, pero se eligió después de ver los resultados y hay que
  confirmarla con datos nuevos.
- **S1 supera a S2: la conclusión es que el sistema útil es una memoria por emisor con
  una búsqueda, sin modelo entrenado.** S3, el reentrenamiento, no se corrió: su
  condición era que S2 le ganara a S1 y contar con 3,000 ejemplos reales. Hay 1,157.

Por qué falló S2: el adaptador recibe cinco candidatas sin saber cuáles vienen del
historial ni con qué frecuencia. Con un concepto como "SERVICIOS" no tiene con qué
elegir, y responde con una clave de la lista solo en 30.73% de los casos. Es una
limitación del diseño de S2: prueba el adaptador tal como estaba, no un modelo que
reciba el historial de forma explícita.

## Ronda 3, arranque en frío: el emisor sin historial

Medido el 13 de diciembre de 2026 con `scripts/ronda3_frio.py`. La pregunta: cuando un
emisor no tiene historial, ¿ayuda decirle al sistema quién factura?

Un modelo local sin entrenar recibe el catálogo completo de las 515 clases y elige. Se
compararon dos entradas sobre los mismos casos: solo el concepto, y el concepto más el
nombre y el régimen fiscal del emisor. Se corrió sobre los 218 casos de la ronda 3
escondiendo el historial, y se reporta aparte el grupo de 53 casos cuyos emisores de
verdad no tienen historial.

| Modelo sin entrenar | Solo concepto (218) | Concepto y emisor (218) | Solo concepto, sin historial (53) | Concepto y emisor, sin historial (53) |
|---|---|---|---|---|
| qwen3.5 de 4 mil millones de parámetros | 7.34 | 12.84 | 13.21 | 16.98 |
| qwen3.5 de 27 mil millones | 10.55 | 16.97 | 16.98 | 30.19 |
| qwen3.5 de 122 mil millones | 22.48 | 24.31 | 32.08 | 33.96 |

Como referencia, en esos 53 casos la búsqueda por texto acierta 20.75% y el adaptador
de la ronda 2 acierta 28.30%.

Lo que dice la tabla:

- **El arranque en frío sigue sin resolverse.** El mejor resultado es 33.96%: uno de
  cada tres. A nivel familia (4 dígitos) el mejor modelo acierta cerca de 40%.
- **Saber quién factura ayuda a los modelos chicos y casi nada al grande.** Con el modelo
  de 27 mil millones, agregar el emisor corrige 19 casos y estropea 5. Con el de 122 mil
  millones corrige 14 y estropea 10.
- **El tamaño del modelo pesa más que el dato del emisor.** Pasar de 27 a 122 mil
  millones duplica el acierto con solo el concepto (de 10.55% a 22.48%).
- **Con 53 casos, las diferencias entre 28%, 30% y 34% no son concluyentes.** Son 15, 16
  y 18 aciertos.

Consecuencia práctica: para un emisor nuevo el sistema puede sugerir, pero una persona
tiene que confirmar. Una vez confirmada, la clave entra al historial de ese emisor, que
es donde la memoria acierta 99.38%.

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
  parámetros y trae ruido. La validación con facturas reales da un resultado muy
  distinto: 15.86% en lugar de 73.98%.
- La ronda 3 tiene 218 casos de 74 emisores, y un solo emisor aporta 72. Con ese tamaño
  el margen de error del 78.44% es de unos 5 puntos hacia cada lado.
- El test real viene de pocas fuentes: 372 conceptos, la mayoría de la contabilidad de
  una sola empresa. Sirve para ver que el resultado sintético no se traslada, no para
  estimar el acierto en otra empresa.
- 73.98% de acierto exacto no alcanza para operar sin supervisión: uno de cada cuatro
  casos sigue necesitando revisión.
- El mismo test de 515 ejemplos se usó en las dos rondas. No se ajustó nada mirando sus
  resultados, pero un test nuevo sería mejor evidencia.
- En la primera ronda la ventaja del adaptador sobre la búsqueda fue de 4 puntos sobre
  515 ejemplos, una diferencia que puede moverse con otro conjunto de prueba. La de la
  segunda ronda, de casi 20 puntos, es más firme, pero sobre el mismo test sintético.
- Son 515 claves de 52,513. No medimos cómo escala.
- Este documento reporta un experimento de aprendizaje automático. No es una guía para
  clasificar facturas ni una opinión sobre obligaciones fiscales.

## Siguiente paso

1. Conseguir más volumen (la meta del diseño son 5,000 conceptos y 300 emisores) y
   repetir la ronda 3 para confirmar el 78.44% y la regla de asignación automática.
2. Para el caso sin historial, probar con información externa del emisor (su actividad
   económica registrada), porque el nombre y el régimen no alcanzaron: el mejor
   resultado sin historial es 33.96%.
3. Solo si con más datos queda un tramo que la memoria por emisor no resuelve, probar un
   modelo que reciba el historial del emisor de forma explícita.
