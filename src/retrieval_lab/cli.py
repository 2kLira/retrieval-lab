"""Command line interface.

retrieval-lab eval                  full benchmark: results/, docs/RESULTS.md, browser model
retrieval-lab eval --backend hf     same, with multilingual-e5 and a cross encoder
retrieval-lab ask "¿Puedo pagar con cheque?"
retrieval-lab plot
retrieval-lab export-web
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

from .config import DEFAULT

__all__ = ["main"]


def _eval(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark
    from .export_web import export
    from .reporting import write_all

    started = time.perf_counter()
    bench = run_benchmark(args.backend, sweep=not args.no_sweep)
    written = write_all(bench)
    if args.backend == "offline":
        export()
    m = bench.report

    head = f"{m['n_chunks']} chunks · {m['n_questions']} answerable + {m['n_unanswerable']} unanswerable"
    print(f"{head} · {args.backend}\n")
    print(f"{'system':32} {'hit@1':>7} {'recall@5':>9} {'mrr@10':>7} {'ndcg@10':>8}")
    for r in m["runs"]:
        print(f"{r['system']:32} {r['hit@1']:7.3f} {r['recall@5']:9.3f} {r['mrr@10']:7.3f} {r['ndcg@10']:8.3f}")
    print(f"\ncandidate recall@{m['candidate_depth']}: {m['candidate_recall']:.3f}")
    for name, v in m["significance"]["recall@5"].items():
        if " vs " in name:
            lo, hi = v["ci"]
            print(f"recall@5  {name}: Δ={v['diff']:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p={v['p']:.3f}")
    a = m["abstention"]
    print(
        f"\nabstention: AUROC {a['auroc_classifier']} · refuses {a['unanswerable_abstained']:.0%} of unanswerable"
        f" · answers {a['answerable_kept']:.0%} of answerable"
    )
    n_files = len(written) + (2 if args.backend == "offline" else 0)
    print(f"\nwrote {n_files} files in {time.perf_counter() - started:.1f}s")
    return 0


def _ask(args: argparse.Namespace) -> int:
    from .answer import answer
    from .crossfit import train_final

    index = train_final(DEFAULT.tuned(), backend=args.backend)  # tuned and trained on the dev set only

    hits = index.retrieve(args.question, k=args.k)
    for rank, hit in enumerate(hits, 1):
        print(f"{rank}. {hit.score:.3f}  {index.chunks[hit.chunk_idx].breadcrumb}")
    if not index.should_answer(args.question, hits):
        print("\nNo encuentro esto en la documentación.")
        return 0
    print("\n" + answer(args.question, [index.chunks[h.chunk_idx] for h in hits]))
    return 0


def _plot(args: argparse.Namespace) -> int:
    from .plots import render

    for path in render(args.backend):
        print(path)
    return 0


def _export_web(_: argparse.Namespace) -> int:
    from .export_web import export

    print(export())
    return 0


def _tune(_: argparse.Namespace) -> int:
    from .tune import search

    result = search()
    print(f"searched {result['searched']} configs on the dev set in {result['seconds']}s")
    print(f"default  dev {result['default_dev']}")
    print(f"selected dev {result['winner_dev']}")
    print(f"overrides {result['overrides'] or 'none: the defaults won'}")
    return 0


def _docs(args: argparse.Namespace) -> int:
    from .docgen import sync

    stale = sync(check=args.check)
    if args.check and stale:
        print(f"stale generated numbers in: {', '.join(stale)}. Run `retrieval-lab docs`.", file=sys.stderr)
        return 1
    print("docs up to date" if not stale else f"updated: {', '.join(stale)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retrieval-lab", description="A measured RAG retrieval stack.")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="run every experiment and write reports")
    ev.add_argument("--backend", choices=["offline", "hf"], default="offline")
    ev.add_argument("--no-sweep", action="store_true", help="skip the chunk size sweep")
    ev.set_defaults(func=_eval)

    ask = sub.add_parser("ask", help="retrieve and answer one question")
    ask.add_argument("question")
    ask.add_argument("--backend", choices=["offline", "hf"], default="offline")
    ask.add_argument("-k", type=int, default=3, help="passages to show")
    ask.set_defaults(func=_ask)

    plot = sub.add_parser("plot", help="render README charts from results/")
    plot.add_argument("--backend", choices=["offline", "hf"], default="offline")
    plot.set_defaults(func=_plot)

    web = sub.add_parser("export-web", help="export the offline model for docs/rag.js")
    web.set_defaults(func=_export_web)
    tune = sub.add_parser("tune", help="hyperparameter search on the dev set only, writes configs/tuned.json")
    tune.set_defaults(func=_tune)

    docs = sub.add_parser("docs", help="regenerate the numbers inside README.md and README.es.md")
    docs.add_argument("--check", action="store_true", help="fail instead of writing if anything is stale")
    docs.set_defaults(func=_docs)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
