# sat-clave-lora

Experimento de WATR: entrenar en una Mac un modelo que, dado el concepto de una
factura, prediga su clave del catálogo `c_ClaveProdServ` del SAT, y medirlo contra una
búsqueda por embeddings que no requiere entrenamiento.

**El reporte completo, con lo que salió mal, está en [RESULTADOS.md](RESULTADOS.md).**

> **Actualización del 3 de diciembre de 2026.** Las cifras de la tabla son sobre un test
> sintético. Contra 372 conceptos de facturas reales el mejor adaptador acierta 15.86%, y
> una regla sin modelo (la clase más frecuente del mismo emisor) acierta 59.41%. Está en
> la sección "Validación con facturas reales" del reporte.
>
> **Ronda 3, mismo día.** Con el emisor como entrada, buscar el concepto más parecido en
> el historial del mismo emisor acierta 78.44% sin entrenar nada. El adaptador entrenado
> acierta 14.68% en ese test.

## Resultado en una tabla

Acierto exacto (%) sobre 515 claves de clase de servicios, 515 ejemplos por test.

| Sistema | Test fácil | Test realista |
|---|---|---|
| Qwen3-8B sin entrenar | 0.0 | no medido |
| Adaptador LoRA, 3.5 épocas, sin datos sintéticos realistas | 81.36 | 39.61 |
| Búsqueda por embeddings sobre descripciones oficiales | 91.84 | 54.37 |
| Búsqueda con ejemplos de entrenamiento en el índice (kNN) | no medido | 32.43 |
| Adaptador LoRA reentrenado con datos sintéticos realistas | no medido | 58.45 |
| **Adaptador LoRA que elige entre cinco candidatas de la búsqueda** | no medido | **73.98** |

La búsqueda le ganó al modelo en el test fácil. En el realista, el adaptador que
memoriza quedó 4 puntos arriba, y el que elige entre candidatas, casi 20. Es un experimento sobre 515 de las 52,513 claves del
catálogo, con un test sintético; no es un producto.

## Qué hay aquí

```
RESULTADOS.md              el reporte
results/RESULTS.md         la tabla tal como la genera scripts/eval.py
results/preds_*.jsonl      las predicciones de cada corrida (concepto, clave correcta, predicción)
data/dataset_smoke/        test fácil: variantes por reglas sobre el texto oficial
data/dataset_smoke_v3/     test realista: con conceptos escritos por un modelo maestro
data/dataset_rerank_v3/    el test realista con cinco candidatas por ejemplo
data/teacher_variants*.jsonl   lo que escribió el maestro (la versión contaminada se conserva)
scripts/                   construcción del dataset, maestro, evaluación
configs/, train.sh         entrenamiento con mlx-lm
```

Los pesos del adaptador no están en el repositorio.

## Cómo reproducirlo

Requiere una Mac con Apple Silicon y Python 3.9 o más reciente.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# entrenar sobre el dataset realista (unas 2 épocas; ajusta --iters)
mlx_lm.lora --config configs/lora_smoke.yaml --data data/dataset_smoke_v3 \
  --iters 2500 --adapter-path adapters/prueba

# evaluar el adaptador y la línea base de búsqueda
python scripts/eval.py --mode model --run prueba --adapter-path adapters/prueba \
  --test data/dataset_smoke_v3/test.jsonl --claves data/dataset_smoke_v3/claves.json
python scripts/eval.py --mode retrieval --run busqueda \
  --test data/dataset_smoke_v3/test.jsonl --claves data/dataset_smoke_v3/claves.json
python scripts/eval_knn.py data/dataset_smoke_v3
```

La versión que elige entre candidatas (parte de un adaptador ya entrenado; ver
`configs/lora_rerank.yaml`):

```bash
python scripts/build_rerank_dataset.py --src data/dataset_smoke_v3 --out data/dataset_rerank_v3
mlx_lm.lora --config configs/lora_rerank.yaml
python scripts/eval_rerank.py --run rerank --adapter-path adapters/rerank
```

Para consultar un modelo fusionado de forma interactiva: `python scripts/ask.py`.

El adaptador de 58.45% no salió de cero: partió de uno entrenado 3.5 épocas sobre
`data/dataset_smoke` y siguió 2,500 iteraciones sobre `data/dataset_smoke_v3`.

Para regenerar los datos desde el catálogo, `scripts/build_dataset.py` descarga los
catálogos del SAT publicados por [phpcfdi/resources-sat-catalogs](https://github.com/phpcfdi/resources-sat-catalogs).
El modelo maestro se sirve con cualquier endpoint compatible con OpenAI; ver
`scripts/augment_teacher.py`.

## Licencia

MIT. Ver [LICENSE](LICENSE).

## Créditos

- Catálogos del SAT en formato abierto: [phpcfdi/resources-sat-catalogs](https://github.com/phpcfdi/resources-sat-catalogs).
- Entrenamiento: [mlx-lm](https://github.com/ml-explore/mlx-lm).
- Modelo base: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
- Embeddings: [multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base).
