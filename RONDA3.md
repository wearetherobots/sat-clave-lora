# Ronda 3: diseño del experimento con el emisor como entrada

Diseño escrito el 3 de diciembre de 2026, antes de correr nada. Se publica primero para
que los criterios de éxito queden fijados antes de ver resultados.

> **Resultado (3 de diciembre de 2026).** Se corrió con los datos disponibles: S1 acierta
> 78.44%, S0 68.81% y S2 14.68% sobre 218 conceptos. El detalle y el veredicto contra
> estos criterios están en la sección "Ronda 3" de [RESULTADOS.md](RESULTADOS.md).
> Lo de abajo es el diseño tal como se escribió antes de correr.

## La pregunta

¿Cuánto sube el acierto si el sistema sabe quién factura, además de qué dice el concepto?

## Lo que ya medimos y motiva la ronda

Sobre 372 conceptos de facturas reales (ver [RESULTADOS.md](RESULTADOS.md)):

| Dato | Valor |
|---|---|
| Mejor adaptador, solo con el texto del concepto | 15.86% |
| Regla sin modelo: la clase más frecuente del mismo emisor | 59.41% |
| La clase correcta está entre las que ese emisor ya usó | 79.03% |
| La clase correcta está entre las 3 más frecuentes del emisor | 65.05% |
| Emisores con un solo concepto en el test (sin historial) | 43 de 100 |

Lectura: el historial del emisor es un generador de candidatas mucho mejor que la
búsqueda por texto (79.03% contra 18.55% de cobertura). El trabajo que queda para un
modelo es elegir dentro de ese historial, y resolver el caso sin historial.

## Datos

1. **Volver a extraer con más campos.** Además de concepto y clave: fecha, RFC y régimen
   fiscal del emisor, RFC del receptor, uso del CFDI, clave de unidad, y si la factura
   es emitida o recibida respecto de la empresa dueña de los datos.
2. **Conservar la frecuencia.** El historial se arma con todas las facturas, repetidas
   incluidas: que un emisor facture lo mismo cada mes es la señal. El test sí se
   deduplica.
3. **Más volumen.** El test actual sale de la contabilidad de un año de una empresa. La
   meta es al menos 5,000 conceptos y 300 emisores, con la descarga masiva de CFDI del
   SAT de varios ejercicios.
4. **Privacidad.** Igual que hasta ahora: los conceptos y los RFC se quedan en
   `data/real/`, fuera del repositorio. Se publican solo agregados.

## Partición

Temporal, no aleatoria: el historial es todo lo anterior a una fecha de corte y el test
es lo posterior. Así se mide lo que pasaría en operación, donde solo se conoce el pasado.

Cada resultado se reporta en tres estratos:

- **A.** El emisor tiene historial y la clase correcta ya aparece en él.
- **B.** El emisor tiene historial pero la clase correcta es nueva para él.
- **C.** El emisor no tiene historial (arranque en frío).

Y por separado para facturas emitidas y recibidas, porque son dos productos distintos:
sugerir la clave al facturar y revisar la clave de una factura que llega.

## Sistemas, del más barato al más caro

Cada uno tiene que ganarle al anterior para justificar su costo.

| # | Sistema | Entrena | Qué prueba |
|---|---|---|---|
| S0 | La clase más frecuente del emisor | no | La línea base, ahora con partición temporal |
| S1 | Vecino más cercano dentro del historial del emisor (embeddings) | no | Si el texto ayuda una vez acotado al emisor |
| S2 | El adaptador que elige, sin reentrenar, con candidatas tomadas del historial del emisor y completadas con la búsqueda | no | Si el modelo ya entrenado aporta sobre S1 |
| S3 | El adaptador reentrenado con ese formato y una línea con el régimen del emisor | sí | Si entrenar con datos reales aporta sobre S2 |
| S4 | Arranque en frío: búsqueda por texto más régimen y nombre del emisor | no | Qué se puede hacer en el estrato C |

S2 no necesita código nuevo de entrenamiento: el formato de entrada del adaptador ya es
una lista de candidatas. Solo cambia de dónde salen.

S3 se corre únicamente si S2 le gana a S1 y hay al menos 3,000 ejemplos reales de
entrenamiento. No se entrena con datos sintéticos para este test.

## Métricas

- Acierto exacto a nivel clase, total y por estrato.
- Cobertura de candidatas: en qué porcentaje la clase correcta llega a la lista.
- **Asignación automática:** porcentaje de casos que se pueden asignar sin revisión con
  al menos 95% de precisión, usando como regla que S0, S1 y S2 coincidan. Es la métrica
  que importa para operar.
- Latencia por concepto.

## Criterios fijados de antemano

- **Éxito:** 75% o más de acierto total en el test temporal, y 40% o más de casos con
  asignación automática al 95% de precisión.
- **Si S1 iguala o supera a S2 y S3:** la conclusión es que el producto es una memoria
  por emisor con una búsqueda, sin modelo entrenado. Se publica así.
- **Alto:** si S0 con partición temporal baja de 45%, el 59.41% estaba inflado por medir
  dejando un caso fuera. Se consiguen más datos antes de seguir.

## Riesgos conocidos

- **Repeticiones.** El mismo concepto facturado cada mes infla el acierto, pero también
  es la carga real de trabajo. Se reportan las dos cifras: con y sin casi-duplicados.
- **Una sola empresa.** Mientras el test salga de una contabilidad, el resultado no se
  generaliza. Un emisor aporta 58 de los 372 conceptos actuales.
- **Ruido en las claves.** Quien factura elige la clave con criterio propio. Se revisa a
  mano una muestra de 50 errores para separar errores del sistema de claves discutibles.
- **Tamaño.** Con 372 casos, una diferencia de menos de 5 puntos no es concluyente.

## Orden de trabajo

1. Reextraer con fecha, régimen y sentido de la factura; armar historial y test temporal.
2. Medir S0 y S1. Verificar el criterio de alto.
3. Medir S2 y S4. Calcular la asignación automática.
4. Decidir sobre S3 con los números en la mano y publicar el resultado, sea cual sea.
