import pytest

from retrieval_lab.cli import build_parser, main
from retrieval_lab.docgen import BLOCKS, _apply, render_blocks, sync


def test_parser_knows_every_command() -> None:
    parser = build_parser()
    for argv in (["eval"], ["ask", "hola"], ["plot"], ["export-web"], ["docs", "--check"]):
        assert parser.parse_args(argv).command == argv[0]


def test_ask_refuses_out_of_scope(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "¿Tienen sucursal en Monterrey?"]) == 0
    assert "No encuentro esto" in capsys.readouterr().out


def test_ask_answers_in_scope(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "Se me cayó vino en una blusa de seda", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "Manchas de vino tinto" in out
    assert "No encuentro" not in out


def test_generated_blocks_replace_only_their_body() -> None:
    blocks = {"x": "new\n"}
    text = "before\n<!-- generated:x -->\nold\n<!-- /generated -->\nafter\n"
    assert _apply(text, blocks) == "before\n<!-- generated:x -->\nnew\n<!-- /generated -->\nafter\n"


def test_unknown_block_is_an_error() -> None:
    with pytest.raises(KeyError):
        _apply("<!-- generated:nope -->\n<!-- /generated -->", {})


def test_every_block_renders_from_committed_results() -> None:
    import json

    from retrieval_lab import DEFAULT

    m = json.loads((DEFAULT.paths.results / "metrics-offline.json").read_text(encoding="utf-8"))
    rendered = render_blocks(m, {})
    assert set(rendered) == set(BLOCKS)
    assert all(text.endswith("\n") for text in rendered.values())


def test_committed_readmes_are_in_sync() -> None:
    assert sync(check=True) == [], "README numbers are stale: run `retrieval-lab docs`"


def test_plot_command_renders_committed_results(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plot"]) == 0
    assert "retrieval.png" in capsys.readouterr().out


def test_docs_check_passes_on_a_synced_repo(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["docs", "--check"]) == 0
