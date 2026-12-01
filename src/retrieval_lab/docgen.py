"""Keeps every number in the READMEs generated from results/.

Hand-written prose lives around marked blocks:

    <!-- generated:summary-en -->
    ...replaced on every run...
    <!-- /generated -->

``retrieval-lab docs`` rewrites the blocks; ``retrieval-lab docs --check``
exits non-zero if any block is stale, which CI runs after the benchmark.

One number format everywhere: rates as whole percentages, intervals beside
them, computed from the same rounding as the demo page and the charts. Only
deterministic numbers are generated; latency depends on the machine, so it
lives in docs/RESULTS.md and never in a block that CI compares.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .config import DEFAULT, REPO_ROOT, Config

__all__ = ["BLOCKS", "pct", "render_blocks", "sync"]

Report = dict[str, Any]
_BLOCK_RE = re.compile(r"(<!-- generated:(?P<name>[\w-]+) -->\n)(?P<body>.*?)(<!-- /generated -->)", re.DOTALL)
DOCUMENTS = ("README.md", "README.es.md")
REPO = "https://github.com/2kLira/retrieval-lab"


def pct(x: float) -> str:
    """The one rounding rule: a rate in [0, 1] as a whole percentage, without the sign."""
    return f"{round(x * 100)}"


def _signed(x: float) -> str:
    return f"{round(x * 100):+d}"


def _runs(m: Report) -> dict[str, Report]:
    return {r["system"]: r for r in m["runs"]}


def _vs_bm25(m: Report, metric: str) -> Report:
    result: Report = m["significance"][metric][f"{m['runs'][-1]['system']} vs BM25"]
    return result


def _p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def badges(m: Report, _: Report) -> str:
    return f"[![ci]({REPO}/actions/workflows/ci.yml/badge.svg)]({REPO}/actions/workflows/ci.yml)\n"


def _summary(m: Report, lang: str) -> str:
    final, bm25 = m["runs"][-1], _runs(m)["BM25"]
    ab, sig = m["abstention"], _vs_bm25(m, "hit@1")
    lo, hi = sig["ci"]
    if lang == "es":
        return (
            f"Top 1: **{pct(final['hit@1'])}%** (BM25: {pct(bm25['hit@1'])}%, diferencia {_signed(sig['diff'])} "
            f"puntos, IC 95% {_signed(lo)} a {_signed(hi)}, {_p(sig['p'])}). "
            f"Top 5: **{pct(final['recall@5'])}%**. "
            f"Rechazo de preguntas sin respuesta: **{pct(ab['unanswerable_abstained'])}%**, respondiendo el "
            f"{pct(ab['answerable_kept'])}% de las que sí la tienen. "
            f"Set de prueba: {m['n_questions']} preguntas con respuesta y {m['n_unanswerable']} sin respuesta, "
            "evaluado una vez.\n"
        )
    return (
        f"Top 1: **{pct(final['hit@1'])}%** (BM25: {pct(bm25['hit@1'])}%, difference {_signed(sig['diff'])} points, "
        f"95% CI {_signed(lo)} to {_signed(hi)}, {_p(sig['p'])}). "
        f"Top 5: **{pct(final['recall@5'])}%**. "
        f"Refusal of unanswerable questions: **{pct(ab['unanswerable_abstained'])}%**, while answering "
        f"{pct(ab['answerable_kept'])}% of answerable ones. "
        f"Test set: {m['n_questions']} answerable and {m['n_unanswerable']} unanswerable questions, scored once.\n"
    )


def _trained_on(system: str, final: str, lang: str) -> str:
    if system == final:
        return "dev"
    if "CV on test" in system:
        return "test (CV)" if lang == "en" else "prueba (VC)"
    if "expansion" in system and "PRF" not in system:
        return "dev (index only)" if lang == "en" else "dev (solo índice)"
    return "nothing" if lang == "en" else "nada"


def _table(m: Report, lang: str) -> str:
    final = m["runs"][-1]["system"]
    ci = m["significance"]
    head = (
        ["System", "Trained on", "Top 1", "95% CI", "Top 5", "95% CI", "MRR", "nDCG"]
        if lang == "en"
        else ["Sistema", "Entrenado con", "Top 1", "IC 95%", "Top 5", "IC 95%", "MRR", "nDCG"]
    )
    lines = ["| " + " | ".join(head) + " |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in m["runs"]:
        s = r["system"]
        h_lo, h_hi = ci["hit@1"]["ci"][s]
        r_lo, r_hi = ci["recall@5"]["ci"][s]
        cells = [
            s,
            _trained_on(s, final, lang),
            pct(r["hit@1"]),
            f"{pct(h_lo)} to {pct(h_hi)}" if lang == "en" else f"{pct(h_lo)} a {pct(h_hi)}",
            pct(r["recall@5"]),
            f"{pct(r_lo)} to {pct(r_hi)}" if lang == "en" else f"{pct(r_lo)} a {pct(r_hi)}",
            pct(r["mrr@10"]),
            pct(r["ndcg@10"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    note = (
        "All values ×100. The last row is the shipped system; it is the only one whose settings and weights "
        "never saw the test set. Paired tests for every comparison: [docs/RESULTS.md](docs/RESULTS.md)."
        if lang == "en"
        else "Todos los valores ×100. La última fila es el sistema final; es la única cuyos ajustes y pesos "
        "nunca vieron el set de prueba. Pruebas pareadas de cada comparación: [docs/RESULTS.md](docs/RESULTS.md)."
    )
    return "\n".join(lines) + "\n\n" + note + "\n"


def _abstention(m: Report, lang: str) -> str:
    ab = m["abstention"]
    lo, hi = ab["auroc_classifier_ci"]
    n_neg = ab["n_unanswerable"]
    refused = round(ab["unanswerable_abstained"] * n_neg)
    if lang == "es":
        return (
            f"La compuerta de abstención responde el {pct(ab['answerable_kept'])}% de las preguntas con respuesta "
            f"y rechaza {refused} de las {n_neg} que no la tienen. AUROC {ab['auroc_classifier']:.2f} "
            f"(IC 95% {lo:.2f} a {hi:.2f}).\n"
        )
    return (
        f"The abstention gate answers {pct(ab['answerable_kept'])}% of answerable questions and refuses {refused} "
        f"of the {n_neg} without an answer. AUROC {ab['auroc_classifier']:.2f} (95% CI {lo:.2f} to {hi:.2f}).\n"
    )


def _sweep(m: Report, lang: str) -> str:
    head = (
        "| Words per chunk | Chunks | Top 5, dense |"
        if lang == "en"
        else "| Palabras por chunk | Chunks | Top 5, denso |"
    )
    rows = [head, "|---:|---:|---:|"]
    rows += [f"| {r['max_words']} | {r['n_chunks']} | {pct(r['dense recall@5'])} |" for r in m["chunk_sweep"]]
    return "\n".join(rows) + "\n"


def _parity(p: Report, lang: str) -> str:
    if not p:
        return "_Run `node tests/web_parity.mjs` to fill this table._\n"
    names = (
        ["Same answer or refuse decision", "Same top passage", "Same top 5", "Same top 5, same order"]
        if lang == "en"
        else ["Misma decisión de responder o abstenerse", "Mismo primer pasaje", "Mismos 5", "Mismos 5, mismo orden"]
    )
    keys = ["same_answer_decision", "same_top1", "same_top5_set", "same_top5_order"]
    head = "| Check | Agreement |" if lang == "en" else "| Verificación | Coincidencia |"
    rows = [head, "|---|---:|"] + [f"| {n} | {pct(p[k])}% |" for n, k in zip(names, keys, strict=True)]
    return "\n".join(rows) + "\n"


def _bilingual(fn: Callable[[Report, str], str]) -> dict[str, Callable[[Report, Report], str]]:
    return {"en": lambda m, _: fn(m, "en"), "es": lambda m, _: fn(m, "es")}


BLOCKS: dict[str, Callable[[Report, Report], str]] = {"badges": badges}
for _name, _fn in (("summary", _summary), ("results", _table), ("abstention", _abstention), ("sweep", _sweep)):
    for _lang, _render in _bilingual(_fn).items():
        BLOCKS[f"{_name}-{_lang}"] = _render
BLOCKS["parity-en"] = lambda _, p: _parity(p, "en")
BLOCKS["parity-es"] = lambda _, p: _parity(p, "es")


def _load(path: Path) -> Report:
    loaded: Report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return loaded


def render_blocks(m: Report, parity: Report) -> dict[str, str]:
    return {name: fn(m, parity) for name, fn in BLOCKS.items()}


def _apply(text: str, blocks: dict[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in blocks:
            raise KeyError(f"unknown generated block {name!r}")
        return match.group(1) + blocks[name] + match.group(4)

    return _BLOCK_RE.sub(replace, text)


def sync(config: Config = DEFAULT, *, check: bool = False, documents: Iterable[str] = DOCUMENTS) -> list[str]:
    """Rewrite generated blocks. Returns the documents that changed (or would change, with ``check``)."""
    m = _load(config.paths.results / "metrics-offline.json")
    if not m:
        raise FileNotFoundError("results/metrics-offline.json is missing; run `retrieval-lab eval` first")
    blocks = render_blocks(m, _load(config.paths.results / "web-parity.json"))
    stale = []
    for name in documents:
        path = REPO_ROOT / name
        before = path.read_text(encoding="utf-8")
        after = _apply(before, blocks)
        if after != before:
            stale.append(name)
            if not check:
                path.write_text(after, encoding="utf-8")
    return stale
