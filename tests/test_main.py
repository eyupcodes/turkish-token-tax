"""``python -m turkish_token_tax`` runs the same CLI as the ``ttt`` script."""

import runpy

import pytest

from turkish_token_tax import __version__


def test_python_dash_m_runs_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["ttt", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("turkish_token_tax", run_name="__main__")

    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out
