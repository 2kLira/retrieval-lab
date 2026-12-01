// Browser port vs Python, on every eval question.
//
// Runs docs/rag.js against tests/fixtures/web_parity.json (written by
// `retrieval-lab export-web`). The contract:
//   1. the answer / refuse decision must match on every question;
//   2. rank 1 may differ only where the two candidates are a near tie
//      (reranker probabilities within TIE), which int8 quantization can flip.
// Agreement rates are written to results/web-parity.json for the README.
import fs from "node:fs";
import vm from "node:vm";
import { createRequire } from "node:module";

const TIE = 0.01;
const require = createRequire(import.meta.url);
const root = new URL("../", import.meta.url);
globalThis.window = globalThis;
vm.runInThisContext(fs.readFileSync(new URL("docs/model.js", root), "utf8"));
const { create } = require("../docs/rag.js");
const rag = create(globalThis.MODEL);
const fixtures = JSON.parse(fs.readFileSync(new URL("tests/fixtures/web_parity.json", root), "utf8"));

const failures = [];
let top1 = 0, sameOrder = 0, sameSet = 0, gate = 0;
for (const f of fixtures) {
  const r = rag.search(f.question, 20);
  const ids = r.stages.final.map(h => h.chunk.id);
  const top5 = ids.slice(0, 5);

  if (top5[0] === f.top5[0]) top1++;
  else {
    const mine = r.stages.final[0].score;
    const theirs = r.stages.final.find(h => h.chunk.id === f.top5[0]);
    const gap = theirs ? mine - theirs.score : Infinity;
    if (gap > TIE) failures.push(`${f.id}: rank 1 differs by ${gap.toFixed(4)} (js ${top5[0]}, py ${f.top5[0]})`);
  }
  if (top5.join() === f.top5.join()) sameOrder++;
  if ([...top5].sort().join() === [...f.top5].sort().join()) sameSet++;
  if (r.answer === f.answer) gate++;
  else failures.push(`${f.id}: gate js=${r.answer} py=${f.answer}`);
}

const n = fixtures.length;
const report = {
  questions: n,
  same_top1: top1 / n,
  same_answer_decision: gate / n,
  same_top5_set: sameSet / n,
  same_top5_order: sameOrder / n,
  top1_tie_tolerance: TIE,
};
fs.writeFileSync(new URL("results/web-parity.json", root), JSON.stringify(report, null, 1) + "\n");
console.log(JSON.stringify(report, null, 1));
if (failures.length) {
  console.error("\nparity failures:\n  " + failures.join("\n  "));
  process.exit(1);
}
console.log(`\nok: ${n} questions, every rank-1 difference is a near tie (< ${TIE})`);
