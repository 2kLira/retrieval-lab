# How the evaluation sets were built

An evaluation is only as good as its questions. These are the rules both sets follow, so anyone can extend them without quietly making them easier.

## Two sets, two jobs

`data/eval/questions.jsonl` is the **test set**: 73 answerable questions, one per handbook section, plus 12 with no answer. It is used to report numbers and for nothing else. No setting, weight or threshold of the final system was chosen by looking at it.

`data/eval/dev.jsonl` is the **dev set**: 123 answerable questions (every section once, 50 sections twice) plus 15 with no answer. Everything that learns is trained here, and every setting is chosen here: the reranker, the abstention gate, document expansion, and the hyperparameter search in `configs/tuned.json`.

The two sets share no question and no evidence fragment, and a test checks it. Dev questions ask about different facts from the test question for the same section, so expanding a chunk with its dev questions teaches the index how people talk about that section without leaking the test question itself. Where the only remaining fact in a section would have produced a near copy of the test question, that section got a single dev question instead of two.

## One line per question

```json
{"id": "q02", "question": "Necesito mi saco para mañana, ¿cuánto más me cobran por urgencia?", "evidence": "recargo del 40 por ciento"}
{"id": "u03", "question": "¿Tienen sucursal en Puerto Escondido?", "evidence": null}
```

`evidence` is a short fragment copied exactly from the handbook. A retrieved chunk is correct if it contains that fragment after lowercasing, accent folding and whitespace normalization. `null` means the handbook does not answer the question.

## Rules for answerable questions

**Write it the way a person would ask, not the way the handbook says it.** The handbook says *servicio exprés* and *recargo*; a customer says "lo necesito para mañana" and "cuánto más me cobran". If the question shares most of its words with the answer, keyword search wins trivially and the test measures nothing.

**Keep the evidence short and unique.** Three to eight words, enough to point to one place in the handbook and short enough to survive inside the smallest chunk size in the sweep. A unit test fails if any fragment stops matching.

**One test question per section, no favourites.** Every section of the handbook has exactly one test question, so no topic is over represented and the score cannot be inflated by asking ten easy questions about prices.

**Include the traps.** Several sections are near duplicates on purpose (standard vs express delivery times, volume discounts vs loyalty rewards vs corporate rates). Questions for those sections are where rankers get confused, and they should.

## Rules for unanswerable questions

**Plausible, on topic, and absent.** "¿Lavan tenis?" is something a real customer of a dry cleaner would ask. "¿Quién ganó el mundial?" is not, and would make abstention look easier than it is.

**Not answerable by exclusion.** If the handbook lists the accepted payment methods, then "¿aceptan PayPal?" has an answer (no) and does not belong in this group.

**Close to real content when possible.** "¿Cuál es el sueldo base de un operador?" lands next to the section on productivity bonuses. Those near misses are the hard case for abstention.

## Keeping dev as hard as test

The first dev set I wrote was too literal: on average half of each question's words appeared in its answer, against 39% for the test set. A reranker trained on it learned to trust word overlap that test questions do not have, and scored *worse* on test than one cross-validated on test itself. I rewrote the 30 most literal dev questions until dev was at least as hard as test by that measure (a property of the data, checked without looking at any model's test results), and `test_dev_is_not_lexically_easier_than_test` keeps it that way.

## Things I do not do

I do not edit questions after seeing how the system scores them. When a question is genuinely broken (an ambiguous wording, a typo in the evidence), I fix it in its own commit with the reason in the message, and rerun everything.

I do not tune anything on the test set. The search in `tune.py` never loads it; it scores every candidate by cross validation on dev, with a selection rule fixed before running it.
