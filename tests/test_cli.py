"""Tests for prop-mc CLI subcommands."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from prop_mc.cli import main as cli_main


def test_cli_run_and_sweep_on_csv_and_parquet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(7)
    df = pl.DataFrame({"pnl": rng.normal(75.0, 300.0, size=150)})
    csv_path = tmp_path / "pnl.csv"
    pq_path = tmp_path / "pnl.parquet"
    df.write_csv(csv_path)
    df.write_parquet(pq_path)

    html_out = tmp_path / "report.html"
    json_out = tmp_path / "report.json"

    assert (
        cli_main(
            [
                "run",
                str(csv_path),
                "--trials",
                "200",
                "--block-size",
                "3",
                "--html",
                str(html_out),
                "--json",
                str(json_out),
            ]
        )
        == 0
    )
    assert html_out.exists() and json_out.exists()
    assert "Net EV" in capsys.readouterr().out

    assert (
        cli_main(
            [
                "sweep",
                str(pq_path),
                "--trials",
                "100",
                "--scales",
                "0.5,1.0",
                "--dll",
                "0",
                "--consistency",
                "0",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "0.50x" in out and "1.00x" in out

    bad = tmp_path / "pnl.json"
    bad.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported file format"):
        cli_main(["run", str(bad)])
    with pytest.raises(ValueError, match="missing PnL column"):
        cli_main(["run", str(csv_path), "--pnl-col", "nope"])
