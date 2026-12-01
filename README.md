# retrieval-lab

<!-- generated:badges -->
[![ci](https://github.com/2kLira/retrieval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/2kLira/retrieval-lab/actions/workflows/ci.yml)
<!-- /generated -->

Passage retrieval for a Spanish operations handbook: BM25, dense embeddings, rank fusion, a learned reranker and an abstention gate, tuned on a development set and evaluated once on a held-out test set.

<!-- generated:summary-en -->
Top 1: **68%** (BM25: 56%, difference +12 points, 95% CI +4 to +22, p = 0.007). Top 5: **85%**. Refusal of unanswerable questions: **58%**, while answering 88% of answerable ones. Test set: 73 answerable and 12 unanswerable questions, scored once.
<!-- /generated -->

Live demo, running entirely in the browser: [2klira.github.io/retrieval-lab](https://2klira.github.io/retrieval-lab/)

[![Demo](docs/explorer.png)](https://2klira.github.io/retrieval-lab/)

Español: [README.es.md](README.es.md)

## Results

![Top 1 and top 5 accuracy per system with 95% intervals](results/retrieval.png)

<!-- generated:results-en -->
| System | Trained on | Top 1 | 95% CI | Top 5 | 95% CI | MRR | nDCG |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | nothing | 56 | 45 to 67 | 74 | 63 to 84 | 64 | 68 |
| BM25 + contextual headers | nothing | 53 | 42 to 64 | 78 | 68 to 88 | 64 | 69 |
| BM25 + PRF expansion | nothing | 51 | 40 to 62 | 79 | 70 to 89 | 63 | 68 |
| Dense (lsa-char-128d) | nothing | 62 | 51 to 73 | 85 | 77 to 93 | 72 | 76 |
| Dense + doc expansion | dev (index only) | 71 | 60 to 81 | 85 | 77 to 93 | 77 | 80 |
| Hybrid (RRF) | nothing | 58 | 47 to 68 | 86 | 78 to 95 | 68 | 74 |
| Hybrid + LTR reranker (CV on test) | test (CV) | 66 | 55 to 77 | 86 | 78 to 93 | 73 | 77 |
| Final system (trained on dev) | dev | 68 | 58 to 78 | 85 | 77 to 93 | 75 | 78 |

All values ×100. The last row is the shipped system; it is the only one whose settings and weights never saw the test set. Paired tests for every comparison: [docs/RESULTS.md](docs/RESULTS.md).
<!-- /generated -->

![Abstention tradeoff on the test set](results/abstention.png)

<!-- generated:abstention-en -->
The abstention gate answers 88% of answerable questions and refuses 7 of the 12 without an answer. AUROC 0.82 (95% CI 0.71 to 0.91).
<!-- /generated -->

## Method

The corpus is a 12-document operations handbook for a fictional dry cleaner in Oaxaca, split into 73 sections. Each section becomes one chunk carrying its breadcrumb, and is also indexed with the dev questions it answers (document expansion with logged questions, in the spirit of doc2query).

Retrieval runs BM25 over accent-folded, stemmed Spanish tokens and cosine search over char n-gram LSA embeddings, fused with weighted reciprocal rank fusion. A logistic regression over 13 features reranks the top 20. A second classifier decides whether the answer exists in the handbook at all.

Every component sits behind a protocol and can be switched off and measured. The `hf` backend swaps in `multilingual-e5-small` and a cross encoder without changing any other code.

## Evaluation

Two disjoint question sets. The dev set (123 answerable, 15 unanswerable) trains the reranker and the gate, supplies the document expansion and drives a 96-configuration search with a selection rule fixed in advance ([configs/tuned.json](configs/tuned.json)). The test set (one question per section, 12 unanswerable) is used only to report.

Labels are evidence fragments, not chunk ids, so any chunking can be scored without relabeling. Training signals are cross-fitted: no question is ever scored by a model, or against an index, that contains it. Intervals are percentile bootstrap; comparisons are paired. Rules for writing questions: [docs/EVAL_GUIDE.md](docs/EVAL_GUIDE.md). Design decisions: [docs/DESIGN.md](docs/DESIGN.md).

Chunk size barely matters above 45 words; below it, sections lose their own context.

<!-- generated:sweep-en -->
| Words per chunk | Chunks | Top 5, dense |
|---:|---:|---:|
| 30 | 137 | 75 |
| 45 | 77 | 86 |
| 60 | 74 | 85 |
| 90 | 73 | 85 |
| 150 | 73 | 85 |
<!-- /generated -->

## Limits

Embeddings with document expansion and no reranker score slightly above the shipped system on test; the dev search did not include that pipeline, so it was not adopted after the fact. The gate is trained on 15 negative examples and sometimes refuses short literal questions. The remaining misses are vocabulary gaps that pretrained multilingual embeddings should close.

## Browser port

`docs/rag.js` reimplements the full pipeline in JavaScript over weights exported by `retrieval-lab export-web`, with the projection stored as int16. A parity test runs every test question through both implementations in CI.

<!-- generated:parity-en -->
| Check | Agreement |
|---|---:|
| Same answer or refuse decision | 100% |
| Same top passage | 100% |
| Same top 5 | 100% |
| Same top 5, same order | 100% |
<!-- /generated -->

## Usage

```bash
make install                      # editable install with dev tools
make check                        # ruff, mypy --strict, pytest with coverage
make tune                         # dev-set search, writes configs/tuned.json
make eval                         # benchmark, charts, browser model, parity, generated docs
make demo                         # serve docs/ on localhost:8000

retrieval-lab ask "¿Puedo dejar ropa nueva en domingo?"
retrieval-lab eval --backend hf   # multilingual-e5-small and bge-reranker-v2-m3
```

Every number in this file is generated from `results/` and checked in CI. Changes are logged in [CHANGELOG.md](CHANGELOG.md).

## Author

Guillermo Lira. Computer science, Tecnológico de Monterrey. Apple Developer Academy, Naples. [github.com/2kLira](https://github.com/2kLira)
