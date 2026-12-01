# retrieval-lab

<!-- generated:badges -->
[![ci](https://github.com/2kLira/retrieval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/2kLira/retrieval-lab/actions/workflows/ci.yml)
<!-- /generated -->

Recuperación de pasajes para un manual de operaciones en español: BM25, embeddings densos, fusión de rankings, un reranker entrenado y una compuerta de abstención, ajustado con un set de desarrollo y evaluado una sola vez sobre un set de prueba separado.

<!-- generated:summary-es -->
Top 1: **68%** (BM25: 56%, diferencia +12 puntos, IC 95% +4 a +22, p = 0.007). Top 5: **85%**. Rechazo de preguntas sin respuesta: **58%**, respondiendo el 88% de las que sí la tienen. Set de prueba: 73 preguntas con respuesta y 12 sin respuesta, evaluado una vez.
<!-- /generated -->

Demo en vivo, corriendo por completo en el navegador: [2klira.github.io/retrieval-lab](https://2klira.github.io/retrieval-lab/)

[![Demo](docs/explorer.png)](https://2klira.github.io/retrieval-lab/)

English: [README.md](README.md)

## Resultados

![Top 1 y top 5 por sistema con intervalos de 95%](results/retrieval.png)

<!-- generated:results-es -->
| Sistema | Entrenado con | Top 1 | IC 95% | Top 5 | IC 95% | MRR | nDCG |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | nada | 56 | 45 a 67 | 74 | 63 a 84 | 64 | 68 |
| BM25 + contextual headers | nada | 53 | 42 a 64 | 78 | 68 a 88 | 64 | 69 |
| BM25 + PRF expansion | nada | 51 | 40 a 62 | 79 | 70 a 89 | 63 | 68 |
| Dense (lsa-char-128d) | nada | 62 | 51 a 73 | 85 | 77 a 93 | 72 | 76 |
| Dense + doc expansion | dev (solo índice) | 71 | 60 a 81 | 85 | 77 a 93 | 77 | 80 |
| Hybrid (RRF) | nada | 58 | 47 a 68 | 86 | 78 a 95 | 68 | 74 |
| Hybrid + LTR reranker (CV on test) | prueba (VC) | 66 | 55 a 77 | 86 | 78 a 93 | 73 | 77 |
| Final system (trained on dev) | dev | 68 | 58 a 78 | 85 | 77 a 93 | 75 | 78 |

Todos los valores ×100. La última fila es el sistema final; es la única cuyos ajustes y pesos nunca vieron el set de prueba. Pruebas pareadas de cada comparación: [docs/RESULTS.md](docs/RESULTS.md).
<!-- /generated -->

![Balance de abstención en el set de prueba](results/abstention.png)

<!-- generated:abstention-es -->
La compuerta de abstención responde el 88% de las preguntas con respuesta y rechaza 7 de las 12 que no la tienen. AUROC 0.82 (IC 95% 0.71 a 0.91).
<!-- /generated -->

## Método

El corpus es un manual de operaciones de 12 documentos de una tintorería ficticia en Oaxaca, dividido en 73 secciones. Cada sección es un chunk con su ruta de títulos, y además se indexa junto con las preguntas de desarrollo que responde (expansión de documentos con preguntas registradas, en la línea de doc2query).

La recuperación combina BM25 sobre tokens en español sin acentos y con stemming, y búsqueda por coseno sobre embeddings LSA de n-gramas de caracteres, fusionados con reciprocal rank fusion ponderada. Una regresión logística con 13 features reordena los primeros 20. Un segundo clasificador decide si la respuesta existe en el manual.

Cada componente está detrás de un protocolo y se puede apagar y medir. El backend `hf` usa `multilingual-e5-small` y un cross encoder sin cambiar el resto del código.

## Evaluación

Dos sets de preguntas disjuntos. El de desarrollo (123 con respuesta, 15 sin respuesta) entrena el reranker y la compuerta, aporta la expansión de documentos y guía una búsqueda de 96 configuraciones con una regla de selección fijada de antemano ([configs/tuned.json](configs/tuned.json)). El de prueba (una pregunta por sección, 12 sin respuesta) solo se usa para reportar.

Las etiquetas son fragmentos de evidencia, no ids de chunk, así que cualquier forma de dividir el texto se puede evaluar sin reetiquetar. Las señales de entrenamiento usan cross-fitting: ninguna pregunta se evalúa con un modelo, ni contra un índice, que la contenga. Los intervalos son bootstrap por percentiles y las comparaciones son pareadas. Reglas para escribir preguntas: [docs/EVAL_GUIDE.md](docs/EVAL_GUIDE.md). Decisiones de diseño: [docs/DESIGN.md](docs/DESIGN.md).

El tamaño de chunk casi no importa arriba de 45 palabras; abajo, las secciones pierden su propio contexto.

<!-- generated:sweep-es -->
| Palabras por chunk | Chunks | Top 5, denso |
|---:|---:|---:|
| 30 | 137 | 75 |
| 45 | 77 | 86 |
| 60 | 74 | 85 |
| 90 | 73 | 85 |
| 150 | 73 | 85 |
<!-- /generated -->

## Límites

Los embeddings con expansión y sin reranker sacan un poco más que el sistema final en prueba; la búsqueda en desarrollo no incluía ese pipeline, así que no se adoptó después de verlo. La compuerta se entrena con 15 ejemplos negativos y a veces rechaza preguntas cortas y literales. Los fallos restantes son brechas de vocabulario que los embeddings multilingües preentrenados deberían cerrar.

## Port al navegador

`docs/rag.js` reimplementa el pipeline completo en JavaScript sobre los pesos que exporta `retrieval-lab export-web`, con la proyección guardada en int16. Una prueba de paridad corre cada pregunta de prueba en ambas implementaciones dentro del CI.

<!-- generated:parity-es -->
| Verificación | Coincidencia |
|---|---:|
| Misma decisión de responder o abstenerse | 100% |
| Mismo primer pasaje | 100% |
| Mismos 5 | 100% |
| Mismos 5, mismo orden | 100% |
<!-- /generated -->

## Uso

```bash
make install                      # instalación editable con herramientas de desarrollo
make check                        # ruff, mypy --strict, pytest con cobertura
make tune                         # búsqueda en desarrollo, escribe configs/tuned.json
make eval                         # benchmark, gráficas, modelo del navegador, paridad, documentación
make demo                         # sirve docs/ en localhost:8000

retrieval-lab ask "¿Puedo dejar ropa nueva en domingo?"
retrieval-lab eval --backend hf   # multilingual-e5-small y bge-reranker-v2-m3
```

Cada número de este archivo se genera desde `results/` y se verifica en el CI. Los cambios están en [CHANGELOG.md](CHANGELOG.md).

## Autor

Guillermo Lira. Ingeniería en Tecnologías Computacionales, Tecnológico de Monterrey. Apple Developer Academy, Nápoles. [github.com/2kLira](https://github.com/2kLira)
