import json

from jazbaat.cli import main


def test_cli_analyze_json(capsys):
    assert main(["yeh acha nahi", "--json"]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["label"] == "negative"
    assert line["script"] == "roman"


def test_cli_reads_stdin(monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("zabardast\n\nbakwas\n"))
    assert main(["analyze"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [l.split()[0] for l in out] == ["positive", "negative"]
