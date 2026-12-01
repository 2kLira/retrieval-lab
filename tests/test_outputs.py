"""Everything the benchmark writes: reports, charts and the browser model."""

import json
import re

from retrieval_lab import Config
from retrieval_lab.benchmark import FINAL, Benchmark
from retrieval_lab.export_web import export
from retrieval_lab.plots import render
from retrieval_lab.reporting import results_markdown, write_all


def test_report_has_every_section(bench: Benchmark) -> None:
    report = bench.report
    for key in ("runs", "significance", "abstention", "latency", "reranker_weights", "candidate_recall"):
        assert key in report
    assert [r["system"] for r in report["runs"]][-1] == FINAL
    assert report["tuned_overrides"], "the final system should carry the dev-chosen settings"
    assert report["n_questions"] + report["n_unanswerable"] == len(bench.questions)


def test_final_system_beats_keyword_search_significantly(bench: Benchmark) -> None:
    sig = bench.report["significance"]["mrr@10"][f"{FINAL} vs BM25"]
    assert sig["diff"] > 0
    assert sig["ci"][0] > 0


def test_write_all_produces_valid_files(bench: Benchmark, tmp_config: Config) -> None:
    written = write_all(bench, tmp_config)
    names = {p.name for p in written}
    assert {"metrics-offline.json", "failures-offline.md", "data.js"} <= names
    data = (tmp_config.paths.docs / "data.js").read_text(encoding="utf-8")
    payload = json.loads(data.removeprefix("window.DATA = ").removesuffix(";\n"))
    assert len(payload["questions"]) == len(bench.questions)
    assert all(len(q["rank"]) == 4 for q in payload["questions"])
    assert all("expansion" not in c for c in payload["chunks"]), "the explorer shows bodies, never logged questions"


def test_results_markdown_tables_are_well_formed(bench: Benchmark) -> None:
    md = results_markdown(bench.report)
    for line in md.splitlines():
        if line.startswith("|"):
            assert line.endswith("|"), line
    assert re.search(r"Classifier AUROC \*\*0\.\d+\*\*", md)


def test_charts_render(bench: Benchmark, tmp_config: Config) -> None:
    write_all(bench, tmp_config)
    outputs = render("offline", tmp_config)
    assert outputs
    assert all(p.stat().st_size > 10_000 for p in outputs)


def test_export_web_writes_model_and_fixtures(tmp_config: Config) -> None:
    summary = export(tmp_config)
    assert summary["questions"] == 85
    model_js = (tmp_config.paths.docs / "model.js").read_text(encoding="utf-8")
    model = json.loads(model_js.removeprefix("window.MODEL = ").removesuffix(";\n"))
    assert model["version"] == 1
    assert len(model["chunks"]) == 73
    assert 0 < model["gate"]["threshold"] < 1
    fixtures = json.loads((tmp_config.paths.fixtures / "web_parity.json").read_text(encoding="utf-8"))
    assert len(fixtures) == 85
