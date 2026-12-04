"""Command-line simulator for prop-firm survival and risk-sizing sweeps."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from prop_mc.rules import PropRules, preset_50k_eod
from prop_mc.simulate import optimize_scale, simulate_eval


def _load_pnl(path: Path, col: str) -> pl.Series:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pl.read_csv(path)
    elif suffix == ".parquet":
        df = pl.read_parquet(path)
    else:
        raise ValueError(f"unsupported file format {suffix!r}; expected .csv or .parquet")
    if col not in df.columns:
        raise ValueError(f"input file is missing PnL column {col!r}")
    return df[col].cast(pl.Float64)


def _rules_from_args(args: argparse.Namespace) -> PropRules:
    base = preset_50k_eod()
    return PropRules(
        account_size=args.account,
        profit_target=args.target,
        max_drawdown=args.max_dd,
        trailing_mode=args.trailing,
        daily_loss_limit=None if args.dll <= 0 else args.dll,
        dll_mode=args.dll_mode,
        consistency_cap=None if args.consistency <= 0 else args.consistency,
        min_trading_days=base.min_trading_days,
        max_days=args.max_days,
        eval_fee=args.eval_fee,
        activation_fee=args.activation_fee,
        payout_target=args.payout_target,
        payout_split=args.split,
        max_payouts=args.max_payouts,
    )


def _add_rule_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("path", type=Path, help="Input .csv or .parquet file of daily USD PnL.")
    p.add_argument("--pnl-col", default="pnl", help="Daily USD PnL column (default: pnl).")
    p.add_argument("--trials", type=int, default=5_000, help="Monte Carlo paths (default: 5000).")
    p.add_argument("--block-size", type=int, default=1, help="Bootstrap block length in days.")
    p.add_argument("--seed", type=int, default=7, help="RNG seed.")
    p.add_argument("--account", type=float, default=50_000.0)
    p.add_argument("--target", type=float, default=3_000.0)
    p.add_argument("--max-dd", type=float, default=2_000.0)
    p.add_argument("--trailing", choices=("eod", "static"), default="eod")
    p.add_argument("--dll", type=float, default=1_200.0, help="Daily loss limit (<=0 disables).")
    p.add_argument("--dll-mode", choices=("flatten", "breach"), default="flatten")
    p.add_argument("--consistency", type=float, default=0.50, help="Cap in (0,1] (<=0 disables).")
    p.add_argument("--max-days", type=int, default=252)
    p.add_argument("--eval-fee", type=float, default=150.0)
    p.add_argument("--activation-fee", type=float, default=0.0)
    p.add_argument("--payout-target", type=float, default=3_000.0)
    p.add_argument("--split", type=float, default=0.90)
    p.add_argument("--max-payouts", type=int, default=3)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prop-mc",
        description="Monte Carlo survival and net-EV simulator for futures prop-firm accounts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Simulate one account configuration.")
    _add_rule_flags(run_p)
    run_p.add_argument("--scale", type=float, default=1.0, help="Position size multiplier.")
    run_p.add_argument("--html", type=Path, default=None, help="Write dark-theme HTML report.")
    run_p.add_argument("--json", type=Path, default=None, help="Write JSON report.")

    sweep_p = sub.add_parser("sweep", help="Sweep position size multipliers for optimal net EV.")
    _add_rule_flags(sweep_p)
    sweep_p.add_argument(
        "--scales",
        default="0.25,0.5,0.75,1.0,1.25,1.5,2.0",
        help="Comma-separated scale multipliers.",
    )

    args = parser.parse_args(argv)
    pnl = _load_pnl(args.path, args.pnl_col).to_numpy()
    rules = _rules_from_args(args)

    if args.command == "run":
        res = simulate_eval(
            pnl,
            rules,
            n_trials=args.trials,
            block_size=args.block_size,
            scale=args.scale,
            seed=args.seed,
        )
        print(res.to_markdown())
        if args.html is not None:
            args.html.write_text(res.to_html(), encoding="utf-8")
        if args.json is not None:
            args.json.write_text(res.to_json(), encoding="utf-8")
        return 0

    scales = [float(s.strip()) for s in args.scales.split(",") if s.strip()]
    results = optimize_scale(
        pnl, rules, scales=scales, n_trials=args.trials, block_size=args.block_size, seed=args.seed
    )
    print(f"{'scale':>7s} {'pass':>7s} {'ruin':>7s} {'d2p':>6s} {'joint':>7s} {'net_ev':>10s}")
    for r in results:
        d2p = "n/a" if r.median_days_to_pass is None else f"{r.median_days_to_pass:.0f}d"
        print(
            f"{r.scale:6.2f}x {r.pass_rate_horizon:7.1%} {r.ruin_rate:7.1%} "
            f"{d2p:>6s} {r.joint_payout_rate:7.1%} ${r.net_ev_usd:9,.2f}"
        )
    return 0
