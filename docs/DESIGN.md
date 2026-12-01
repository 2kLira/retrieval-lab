# Design notes

The decisions behind retrieval-lab, written for an engineer reviewing the code: what I chose, what I rejected, and what each choice costs. Numbers live in [RESULTS.md](RESULTS.md); this document explains them.

## The question I wanted to answer

The goal was never "build a chatbot." It was to be able to say, with a number and an error bar, whether a change to a RAG pipeline makes retrieval better. Everything else follows. If a component cannot be switched off and measured, it does not go in.

## Code structure

The package separates three things that are usually tangled in ML projects.

**Mechanism** (`text`, `chunking`, `embeddings`, `retrievers`, `rerank`, `abstain`, `pipeline`) knows nothing about evaluation. Retrievers, embedders and rerankers are `Protocol`s, so the offline and pretrained backends are interchangeable without inheritance, and every tunable number lives in one frozen `Config` dataclass rather than as defaults scattered across constructors.

**Experiments** (`evaluate`, `metrics`, `stats`, `benchmark`) produce plain data. `run_benchmark` returns a dictionary and touches no files, which is what makes it testable and what lets the regression test reuse it.

**Presentation** (`reporting`, `docgen`, `plots`, `export_web`) turns that data into files. None of it computes anything new.

The whole package passes `mypy --strict`. That is not decoration: typing `Hit` as a `NamedTuple` surfaced that its first field was called `index`, silently shadowing `tuple.index`. It is now `chunk_idx`.

## Dev and test, and how I got it wrong first

Until version 1.0 there was one question set, and the reranker was cross-validated on it. That is leakage-free in the narrow sense (no question is scored by a model that trained on it), but every setting was still chosen while looking at the same questions that produced the reported numbers. Version 1.1 splits the work: a **dev set** for training and every decision, and a **test set** that is scored once.

The first dev set I wrote was too literal. Measured without any model, half of each dev question's words appeared in its answer chunk; for test it was 39%. A reranker trained on it learned to trust word overlap and did *worse* on test than the old one cross-validated on test. That gap is the real lesson: cross-validating on the test set trains on questions written in exactly the test's style, so the old numbers were optimistic in a way no leakage check would catch. I rewrote the most literal dev questions until dev was at least as hard as test by that same model-free measure, and `test_dev_is_not_lexically_easier_than_test` keeps it that way.

## Validation has to look like deployment

Document expansion indexes each chunk together with the dev questions it answers (doc2query, with real logged questions instead of generated ones). Evaluating it on dev needs care twice over.

First, a dev question must never be scored against an index that contains its own text, or the score is meaningless. Second, the held-out question must still have *other* logged questions for its section, because that is what production looks like: a new question arrives after earlier ones were logged. With one dev question per section, holding a question out removed its section's only expansion, cross validation reported that expansion was useless, and the search rejected it. That was a property of the validation, not of the technique.

The fix is in `crossfit.py`. Dev now has a second question for 50 sections (about different facts than the test question, so nothing leaks), `assign_folds` keeps two questions about one section in different folds, and every fold gets its own index expanded only with the other folds' questions. Reranker features and gate features for each dev question are computed on its fold's index, so the reranker never learns that "the question appears almost verbatim in the right chunk". With validation that resembles deployment, dev chose expansion on its own.

## Hyperparameter search

`tune.py` scores 96 configurations (expansion on or off, fusion weights, reranker feature set, regularization, candidate depth) by cross-fitted MRR@10 on dev. The selection rule was fixed before running: best dev MRR@10, and among configs within 0.005 of it, the one that changes the fewest defaults. It never loads the test set. Its full output, leaderboard included, is committed as `configs/tuned.json`.

One honest loose end: on test, embeddings plus expansion *without* the reranker score slightly above the final system. The search space never included dropping the reranker. Changing the system after seeing that row would be tuning on test, so it stays as the next experiment, to be decided on dev.

## Labels are evidence spans, not chunk ids

The usual way to label a retrieval set is "question q01 should return chunk 17." That breaks the moment chunk size changes, and chunking is one of the first things you want to tune. So every question carries a short exact fragment from the handbook (`"recargo del 40 por ciento"`), and a chunk is relevant if it contains that fragment after accent and whitespace normalization.

The payoff is the chunk size sweep: five chunkings, same questions, zero relabeling. The cost is that fragments must stay short enough to survive inside the smallest chunk. A parametrized test checks every fragment at every size in the sweep.

## Why build BM25 and vector search by hand

Libraries exist for both. I wrote them because the project is about understanding where retrieval fails, and a forty line BM25 is easier to reason about than a configuration object. At 73 chunks a brute force matrix product is faster than any approximate index; `DenseRetriever.scores` is the only method that would change to plug in FAISS or pgvector.

## A zero score is not a retrieval

An early version let BM25 fill its top k with chunks that scored exactly zero, ordered by whatever the sort happened to do. Those "results" share no word with the query; counting them as retrieved meant BM25's recall depended on tie order. When I made all sorts stable (so Python and JavaScript agree), BM25's recall@5 moved by several points from tie-breaking alone, which is how I noticed. BM25 now returns only chunks that share at least one term, and the baseline is honest.

## Two embedding backends

The offline backend is char n-gram TF-IDF compressed to 72 dimensions with truncated SVD (the corpus has 73 chunks, which caps the rank). It is a real dense embedding, cosine-compared and normalized, that downloads nothing, so CI, the browser demo and anyone cloning the repo get identical numbers in seconds. Char n-grams matter for Spanish: "planchado", "planchar" and "plancha" share most of their trigrams before any stemming.

The `hf` backend uses `multilingual-e5-small` with the `query:` / `passage:` prefixes it was trained with. Dropping those prefixes, or using an English-only model, degrades retrieval with no error message, which is exactly the kind of silent failure an evaluation harness exists to catch.

## Fusing ranks, not scores

BM25 scores are unbounded and depend on query length; cosine similarities live in [-1, 1]. Adding them needs a normalization that is itself a hyperparameter. Reciprocal rank fusion only uses positions and has one knob, k = 60 from the original paper, not tuned here.

The data shows the limit: plain RRF finds more right passages overall but puts a worse one first than embeddings alone, because it gives the weaker BM25 an equal vote. I did not fix that by tuning fusion weights on the test set. The reranker fixes it, with weights learned under cross validation.

## A learned reranker, not only a cross encoder

The default reranker is logistic regression over nine features per (question, chunk) pair: relative BM25 score, cosine similarity and its gap to the best candidate, first-stage rank, query term coverage in the chunk, in its heading and in its best single sentence, bigram overlap, and number matches. An extended set adds four more, raw char n-gram similarity to the chunk and to its heading, and the candidate's rank under each first-stage retriever; dev chose the extended set.

Why not just a cross encoder? It runs anywhere, including a browser. Its weights are readable, so it explains itself (cosine similarity and query coverage dominate; raw BM25 barely matters once coverage is known). And it is trained on this domain's own failures. The cross encoder sits behind the same `Reranker` protocol for the `hf` backend; comparing the two is the most interesting open question in the repo.

## No leakage, and tests that prove it

Every learned part of the final system is trained on dev, with out-of-fold, cross-fitted signals. The ablation reranker is cross-validated on test by question. Thresholds are chosen on training data only.

"Trust me, it is cross-validated" is not a guarantee, so `test_reranker_cv_never_scores_a_question_it_trained_on` wraps the reranker in a spy that fails if it is ever asked to score a question from its own training set, and `test_cross_fit_never_indexes_a_question_with_itself` spies on index construction the same way.

When two extra reranker features produced a gain inside the noise, I removed them. Keeping them would have been tuning on the test set with extra steps.

## Statistics

With 73 questions one question is worth 1.4 points of any metric, so "84% vs 85%" means nothing alone. Every system gets a bootstrap interval, and every comparison that matters gets a paired bootstrap: both systems answered the same questions, so resampling per-question differences has far less noise than comparing two independent intervals. Exact-zero resamples are split between tails so they cannot inflate the p value. Property tests check the basics: identical systems always give p = 1, intervals always contain the sample mean, AUROC is antisymmetric.

## Abstention

A RAG system that always answers will eventually answer confidently from the wrong paragraph. Twelve questions have no answer in the handbook, and the system is scored on refusing them.

The first attempt used the reranker's top probability with a fixed threshold. It refused nothing: that probability orders chunks within one query, it does not compare confidence across queries. The current gate is a separate query-level classifier over five signals, including the share of query words absent from the whole corpus.

Trained on dev (15 negatives, cross-fitted signals) it improved a lot: it now refuses more than half of unanswerable test questions while answering more of the answerable ones, and the combined model beats every single signal.

It still has a flaw I can explain. With few negatives and correlated signals, the logistic regression puts a negative weight on "share of the question found in the best passage", so it sometimes refuses short, literal questions it should answer. A monotone version (no evidence signal may push towards refusing) behaves sensibly but scored slightly lower on dev by cross-validated AUROC, inside the noise. One of the examples that made me notice was a test question, so switching on that basis would be tuning on test; the dev-selected model stays, documented. More unanswerable dev questions are the real fix. The operating point keeps 80% of answerable dev questions, a product decision fixed before looking at results.

## Running in the browser

A recruiter or a client will not clone a repo and install scikit-learn, so the trained offline pipeline is exported to `docs/model.js` and reimplemented in `docs/rag.js`, about 180 lines with no dependencies.

The size problem is the SVD projection: 72 components over thousands of char n-grams, 2.4 MB as float32. It first shipped as int8. That was fine until the reranker gained rank features: two candidates with cosines 0.5066 and 0.5079 swapped order after int8 rounding, the rank feature turned that swap into a jump from 1 to 0.5, and the browser answered differently from Python. The projection now ships as int16, half the size of float32 and accurate enough that browser and Python agree exactly on every test question. A property test bounds the reconstruction error at half a quantization step for both widths.

The correctness problem is that a port is a second implementation, and second implementations drift. The details that mattered: sklearn's `char_wb` analyzer pads every word with spaces and has an early exit for short words (a word shorter than n is counted once and stops the loop; the port missed this at first and the parity test caught it the day the extended features made it matter); numpy's default `argsort` is not stable, so both sides now sort stably with index tie-breaks; JavaScript has no `unicodedata`, so folding is NFKD plus stripping combining marks, in the same order as Python. `tests/web_parity.mjs` runs every test question through both and fails unless the answer-or-refuse decision matches everywhere and every rank-1 disagreement is a near tie. Today they agree on everything, down to the order of the top five.

## Documentation is generated, and tested

Between two versions I changed the tie-breaking in the sort, regenerated every result file, and left the README quoting the old numbers. Nobody would have noticed for a while, which is the problem. Since then every number in the READMEs sits in a block written by `docgen.py` from `results/`, and CI runs `retrieval-lab docs --check` after the benchmark: a README that disagrees with its own results fails the build. Latency is deliberately excluded, because it depends on the machine.

A regression test freezes every headline metric for the same reason. Any change that moves a number has to be a deliberate update to `tests/fixtures/expected_metrics.json`, visible in review.

## Generation

`answer.py` sends the top chunks to an LLM that must cite chunk ids and say when the answer is not in the fragments. Without an API key it falls back to the best matching sentence. Generation quality (faithfulness, citation accuracy) is not benchmarked yet; that needs human labels or an LLM judge with its own validation, and I would rather not report a number I cannot defend.

## What I would do next

Add "no reranker" to the dev search space and let dev decide between the two pipelines. Grow the unanswerable dev questions to at least fifty, then revisit the monotone gate. Run the `hf` backend and compare the cross encoder with the learned reranker on the same folds. Add a small human-labeled generation set to anchor an LLM judge.
