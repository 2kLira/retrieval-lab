/* retrieval-lab, browser port.
 *
 * The full offline pipeline from retrieval_lab/, line for line: Spanish
 * tokenizer, BM25, char n-gram LSA embeddings, reciprocal rank fusion, the
 * learned reranker and the abstention gate. Weights come from docs/model.js,
 * exported by `python -m retrieval_lab.export_web`.
 *
 * tests/web_parity.mjs runs every eval question through this file and
 * through Python and fails CI if they disagree.
 */
(function (root) {
  "use strict";

  function decode(b64, Type) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Type(bytes.buffer);
  }

  function create(M) {
    // ------------------------------------------------------------ text.py
    const STOP = new Set(M.text.stopwords);
    const SUFFIXES = M.text.suffixes;
    const TOKEN = /[a-z0-9]+(?:[.,][0-9]+)?/g;

    // NFKD before lowercasing, as in text.py: "𝔍" only becomes "J" after decomposition.
    const fold = s => s.normalize("NFKD").toLowerCase().replace(/[\u0300-\u036f]/g, "");
    function stem(t) {
      if (/^\d+$/.test(t) || t.length <= 4) return t;
      for (const suf of SUFFIXES) if (t.endsWith(suf) && t.length - suf.length >= 4) return t.slice(0, -suf.length);
      return t;
    }
    const tokenize = s => (fold(s).match(TOKEN) || []).filter(t => !STOP.has(t)).map(stem);
    const counter = arr => arr.reduce((m, t) => (m[t] = (m[t] || 0) + 1, m), {});

    const chunks = M.chunks.map(c => ({ ...c, crumb: `${c.title} > ${c.heading}` }));
    // what gets indexed: breadcrumb, body and (if any) the past questions it answered, as in Chunk.index_text
    const indexText = c => [c.crumb, c.body, c.expansion].filter(Boolean).join("\n");
    const N = chunks.length;

    // ------------------------------------------------------------ BM25
    const B = M.bm25;
    function bm25Terms(terms) {
      const out = new Float32Array(N);
      for (let i = 0; i < N; i++) {
        const tf = B.tf[i], norm = B.k1 * (1 - B.b + B.b * B.lens[i] / B.avgdl);
        for (const t in terms) {
          const f = tf[t];
          if (f) out[i] += terms[t] * B.idf[t] * f * (B.k1 + 1) / (f + norm);
        }
      }
      return out;
    }
    const bm25 = q => bm25Terms(counter(tokenize(q)));

    // ------------------------------------------------------------ dense (char_wb 3-5 TF-IDF -> SVD)
    const D = M.dense;
    const vocab = new Map(D.vocab.map((g, i) => [g, i]));
    const comp = decode(D.comp_q16, Int16Array);
    const matrix = decode(D.matrix, Float32Array);
    const idf = decode(D.idf, Float32Array);
    const F = D.vocab.length, K = D.dims;

    const [NG_LO, NG_HI] = D.ngrams || [3, 5];
    function charNgrams(text) {
      const out = [];
      for (const word of fold(text).split(/\s+/).filter(Boolean)) {
        const w = " " + word + " ";
        for (let n = NG_LO; n <= NG_HI; n++) {
          let off = 0;
          out.push(w.slice(off, off + n));
          while (off + n < w.length) { off++; out.push(w.slice(off, off + n)); }
          if (off === 0) break;  // sklearn's char_wb counts a word shorter than n once, then stops
        }
      }
      return out;
    }
    // sublinear, l2-normalized char n-gram TF-IDF as a sparse Map(feature -> weight), like sklearn
    function tfidf(text) {
      const tf = new Map();
      for (const g of charNgrams(text)) { const j = vocab.get(g); if (j !== undefined) tf.set(j, (tf.get(j) || 0) + 1); }
      let norm = 0;
      for (const [j, f] of tf) { const v = (1 + Math.log(f)) * idf[j]; tf.set(j, v); norm += v * v; }
      norm = Math.sqrt(norm) || 1;
      for (const [j, v] of tf) tf.set(j, v / norm);
      return tf;
    }
    function sparseDot(a, b) { let s = 0; for (const [j, v] of a) { const w = b.get(j); if (w) s += v * w; } return s; }
    function embed(text) {
      const x = tfidf(text);
      const z = new Float32Array(K);
      for (let k = 0; k < K; k++) {
        let s = 0; const row = k * F;
        for (const [j, v] of x) s += comp[row + j] * v;
        z[k] = s * D.comp_scale[k];
      }
      let zn = 0; for (let k = 0; k < K; k++) zn += z[k] * z[k];
      zn = Math.sqrt(zn) || 1e-12;
      for (let k = 0; k < K; k++) z[k] /= zn;
      return z;
    }
    function dense(q) {
      const z = embed(q), out = new Float32Array(N);
      for (let i = 0; i < N; i++) { let s = 0; for (let k = 0; k < K; k++) s += matrix[i * K + k] * z[k]; out[i] = s; }
      return out;
    }

    // ------------------------------------------------------------ retrieval
    const topk = (scores, k) => Array.from(scores.keys()).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, k).map(i => [i, scores[i]]);
    function rrf(rankings, k, weights) {
      const fused = new Map();
      rankings.forEach((r, n) => r.forEach(([i], rank) => fused.set(i, (fused.get(i) || 0) + weights[n] / (k + rank + 1))));
      return [...fused.entries()].sort((a, b) => b[1] - a[1]);
    }

    // ------------------------------------------------------------ rerank.py features
    const sentences = chunks.map(c => c.body.split(/(?<=[.!?])\s+/).filter(s => s.trim()).map(s => new Set(tokenize(s))));
    const bodySet = chunks.map(c => new Set(tokenize(c.body)));
    const headSet = chunks.map(c => new Set(tokenize(c.heading)));
    const bigrams = toks => new Set(toks.slice(1).map((t, i) => toks[i] + " " + t));
    const bodyBig = chunks.map(c => bigrams(tokenize(c.body)));
    const inter = (a, b) => { let n = 0; for (const x of a) if (b.has(x)) n++; return n; };
    const sigmoid = z => 1 / (1 + Math.exp(-z));
    const EXTENDED = M.reranker.features === "extended";
    const charBody = EXTENDED ? chunks.map(c => tfidf(indexText(c))) : null;
    const charHead = EXTENDED ? chunks.map(c => tfidf(c.heading)) : null;
    function inverseRank(values) {  // 1 / (1 + rank), highest first, ties keep candidate order
      const order = values.map((v, i) => i).sort((a, b) => values[b] - values[a] || a - b);
      const out = new Array(values.length);
      order.forEach((i, r) => { out[i] = 1 / (1 + r); });
      return out;
    }
    const linear = (W, x) => sigmoid(x.reduce((s, v, i) => s + ((v - W.mean[i]) / W.scale[i]) * W.coef[i], W.intercept));

    function rerankFeatures(query, cands, bs, ds) {
      const q = tokenize(query), qs = new Set(q.length ? q : [""]), qb = bigrams(q);
      const qnums = [...qs].filter(t => /\d/.test(t));
      const b = cands.map(([i]) => bs[i]), d = cands.map(([i]) => ds[i]);
      const bmax = Math.max(Math.max(...b), 1e-9), dmax = Math.max(...d);
      const qv = EXTENDED ? tfidf(query) : null;
      const bRank = EXTENDED ? inverseRank(b) : null, dRank = EXTENDED ? inverseRank(d) : null;
      return cands.map(([ci], r) => {
        const body = new Set([...bodySet[ci], ...headSet[ci]]);
        return [
          b[r] / bmax, d[r], d[r] - dmax, 1 / (r + 1),
          inter(qs, body) / qs.size,
          inter(qs, headSet[ci]) / qs.size,
          Math.max(0, ...sentences[ci].map(s => inter(qs, s) / qs.size)),
          qb.size ? inter(qb, bodyBig[ci]) / qb.size : 0,
          qnums.some(t => bodySet[ci].has(t)) ? 1 : 0,
          ...(EXTENDED ? [sparseDot(qv, charBody[ci]), sparseDot(qv, charHead[ci]), bRank[r], dRank[r]] : []),
        ];
      });
    }

    // ------------------------------------------------------------ abstain.py features
    function gateFeatures(query, top, prob, bs, ds) {
      const qs = new Set(tokenize(query)); if (!qs.size) qs.add("");
      const topTerms = new Set(tokenize(indexText(chunks[top])));
      return [
        [...qs].filter(t => !(t in B.idf)).length / qs.size,
        Math.max(...bs), Math.max(...ds), prob,
        inter(qs, topTerms) / qs.size,
      ];
    }

    // ------------------------------------------------------------ public
    function search(query, k = 5) {
      const t0 = performance.now();
      const bs = bm25(query), ds = dense(query);
      const lex = topk(bs, M.fusion.depth).filter(([, s]) => s > 0), sem = topk(ds, M.fusion.depth);
      const cands = rrf([lex, sem], M.fusion.rrf_k, M.fusion.weights || [1, 1]).slice(0, M.fusion.rerank_depth);
      const X = rerankFeatures(query, cands, bs, ds);
      const probs = X.map(x => linear(M.reranker, x));
      const order = probs.map((p, i) => i).sort((a, b) => probs[b] - probs[a] || a - b);
      const final = order.map(i => [cands[i][0], probs[i]]);
      const gx = gateFeatures(query, final[0][0], final[0][1], bs, ds);
      const gateScore = linear(M.gate, gx);
      return {
        ms: performance.now() - t0,
        answer: gateScore >= M.gate.threshold,
        gateScore, gateFeatures: gx,
        candidates: cands.map(([i]) => chunks[i].id), features: X,  // for parity debugging
        stages: {
          bm25: lex.slice(0, k).map(([i, s]) => ({ chunk: chunks[i], score: s })),
          dense: sem.slice(0, k).map(([i, s]) => ({ chunk: chunks[i], score: s })),
          hybrid: cands.slice(0, k).map(([i, s]) => ({ chunk: chunks[i], score: s })),
          final: final.slice(0, k).map(([i, p]) => ({ chunk: chunks[i], score: p })),
        },
      };
    }

    function bestSentence(query, chunkList) {
      const q = new Set(tokenize(query)); let best = null, score = -1;
      for (const c of chunkList) for (const s of c.body.split(/(?<=[.!?])\s+/)) {
        const v = inter(q, new Set(tokenize(s))) / (q.size || 1);
        if (v > score) { score = v; best = { sentence: s, chunk: c }; }
      }
      return best;
    }

    return { search, bestSentence, tokenize, chunks };
  }

  root.RAG = { create };
  if (typeof module !== "undefined") module.exports = { create };
})(typeof globalThis !== "undefined" ? globalThis : window);
