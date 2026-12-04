"""Vectorized Monte Carlo simulator for prop-firm evaluation and funded survival."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from prop_mc.rules import PropRules


@dataclass(frozen=True)
class SimulationResult:
    """Summary metrics from a Monte Carlo prop-firm simulation."""

    n_trials: int
    scale: float
    block_size: int
    pass_rate_30d: float
    pass_rate_60d: float
    pass_rate_horizon: float
    ruin_rate: float
    timeout_rate: float
    dll_hit_rate: float
    consistency_delay_rate: float
    median_days_to_pass: float | None
    funded_payout_rate: float
    joint_payout_rate: float
    expected_payout_usd: float
    net_ev_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trials": self.n_trials,
            "scale": self.scale,
            "block_size": self.block_size,
            "pass_rate_30d": self.pass_rate_30d,
            "pass_rate_60d": self.pass_rate_60d,
            "pass_rate_horizon": self.pass_rate_horizon,
            "ruin_rate": self.ruin_rate,
            "timeout_rate": self.timeout_rate,
            "dll_hit_rate": self.dll_hit_rate,
            "consistency_delay_rate": self.consistency_delay_rate,
            "median_days_to_pass": self.median_days_to_pass,
            "funded_payout_rate": self.funded_payout_rate,
            "joint_payout_rate": self.joint_payout_rate,
            "expected_payout_usd": self.expected_payout_usd,
            "net_ev_usd": self.net_ev_usd,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        d2p = "n/a" if self.median_days_to_pass is None else f"{self.median_days_to_pass:.0f}d"
        pass_triple = (
            f"{self.pass_rate_30d:.1%} / {self.pass_rate_60d:.1%} / {self.pass_rate_horizon:.1%}"
        )
        lines = [
            (
                f"# prop-mc ({self.n_trials:,} paths, scale={self.scale:.2f}x, "
                f"block={self.block_size}d)"
            ),
            "",
            "| metric | value |",
            "| :--- | ---: |",
            f"| Pass rate (30d / 60d / horizon) | {pass_triple} |",
            f"| Drawdown ruin rate | {self.ruin_rate:.1%} |",
            f"| Timeout rate | {self.timeout_rate:.1%} |",
            f"| DLL hit rate | {self.dll_hit_rate:.1%} |",
            f"| Consistency delay rate | {self.consistency_delay_rate:.1%} |",
            f"| Median days to pass | {d2p} |",
            f"| Funded payout rate (given pass) | {self.funded_payout_rate:.1%} |",
            f"| Joint payout rate | {self.joint_payout_rate:.1%} |",
            f"| Expected gross payout | ${self.expected_payout_usd:,.2f} |",
            f"| Net EV (after fees) | ${self.net_ev_usd:,.2f} |",
        ]
        return "\n".join(lines)

    def to_html(self, *, title: str = "prop-mc report") -> str:
        d2p = "n/a" if self.median_days_to_pass is None else f"{self.median_days_to_pass:.0f}d"
        ev_color = "#2ec4b6" if self.net_ev_usd > 0.0 else "#e63946"
        pass_triple = (
            f"{self.pass_rate_30d:.1%} / {self.pass_rate_60d:.1%} / {self.pass_rate_horizon:.1%}"
        )
        ev_html = f"<span style='color:{ev_color};font-weight:700'>${self.net_ev_usd:,.2f}</span>"
        rows = [
            ("Pass rate (30d / 60d / horizon)", pass_triple),
            ("Drawdown ruin rate", f"{self.ruin_rate:.1%}"),
            ("Timeout rate", f"{self.timeout_rate:.1%}"),
            ("DLL hit rate", f"{self.dll_hit_rate:.1%}"),
            ("Consistency delay rate", f"{self.consistency_delay_rate:.1%}"),
            ("Median days to pass", d2p),
            ("Funded payout rate (given pass)", f"{self.funded_payout_rate:.1%}"),
            ("Joint payout rate", f"{self.joint_payout_rate:.1%}"),
            ("Expected gross payout", f"${self.expected_payout_usd:,.2f}"),
            ("Net EV (after fees)", ev_html),
        ]
        body = "\n".join(
            f"<tr><td>{html.escape(k)}</td><td style='text-align:right'>{v}</td></tr>"
            for k, v in rows
        )
        t_esc = html.escape(title)
        return (
            "<!doctype html>\n<html lang='en'><head><meta charset='utf-8'>"
            f"<title>{t_esc}</title>"
            "<style>"
            "body{background:#0d0b0c;color:#efe6e4;font-family:ui-sans-serif,system-ui,sans-serif;"
            "margin:0;padding:32px;line-height:1.5}"
            ".wrap{max-width:720px;margin:0 auto}"
            "h1{margin:0 0 6px 0;font-size:24px}"
            ".meta{color:#b8b3b1;margin:0 0 20px 0;font-size:14px}"
            "table{width:100%;border-collapse:collapse;background:#161113;border:1px solid #2a2224}"
            "th,td{padding:10px 12px;border-bottom:1px solid #2a2224;font-size:14px}"
            "th{background:#1a0e10;color:#b8b3b1;text-align:left}"
            "</style></head><body><div class='wrap'>"
            f"<h1>{t_esc}</h1>"
            f"<div class='meta'>{self.n_trials:,} paths · scale {self.scale:.2f}x · "
            f"block {self.block_size}d</div>"
            "<table><thead><tr><th>Metric</th><th style='text-align:right'>Value</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div></body></html>"
        )


def _clean_pnl(daily_pnl: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(daily_pnl, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 5:
        raise ValueError(f"daily_pnl must be 1-D with at least 5 observations, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("daily_pnl must be finite (no NaN or inf)")
    return arr


def sample_paths(
    daily_pnl: ArrayLike,
    *,
    n_trials: int = 5_000,
    n_days: int = 252,
    block_size: int = 1,
    seed: int = 7,
) -> NDArray[np.float64]:
    """Sample ``(n_trials, n_days)`` daily PnL paths via i.i.d. or circular block bootstrap."""
    pnl = _clean_pnl(daily_pnl)
    if n_trials < 1 or n_days < 1:
        raise ValueError("n_trials and n_days must be >= 1")
    if block_size < 1 or block_size > pnl.size:
        raise ValueError(f"block_size must lie in [1, {pnl.size}], got {block_size}")

    rng = np.random.default_rng(seed)
    n = pnl.size
    if block_size == 1:
        idx = rng.integers(0, n, size=(n_trials, n_days))
        return pnl[idx]

    n_blocks = (n_days + block_size - 1) // block_size
    starts = rng.integers(0, n, size=(n_trials, n_blocks))
    offsets = np.arange(block_size, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return pnl[idx.reshape(n_trials, n_blocks * block_size)[:, :n_days]]


def _run_stage(
    paths: NDArray[np.float64],
    rules: PropRules,
    *,
    target: float,
    apply_consistency: bool,
    min_days: int,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.int64],
    NDArray[np.bool_],
    NDArray[np.bool_],
]:
    """Run one stage (evaluation or one funded payout cycle) vectorized across trials."""
    n_trials, n_days = paths.shape
    equity = np.full(n_trials, rules.account_size, dtype=np.float64)
    peak = equity.copy()
    floor = np.full(n_trials, rules.account_size - rules.max_drawdown, dtype=np.float64)
    max_day_win = np.zeros(n_trials, dtype=np.float64)

    active = np.ones(n_trials, dtype=np.bool_)
    passed = np.zeros(n_trials, dtype=np.bool_)
    ruined = np.zeros(n_trials, dtype=np.bool_)
    pass_day = np.zeros(n_trials, dtype=np.int64)
    dll_hit = np.zeros(n_trials, dtype=np.bool_)
    cons_delayed = np.zeros(n_trials, dtype=np.bool_)

    dll = rules.daily_loss_limit
    cap = rules.consistency_cap if apply_consistency else None

    for day in range(1, n_days + 1):
        if not np.any(active):
            break
        step = paths[:, day - 1]
        if dll is not None:
            hit_now = active & (step <= -dll)
            dll_hit |= hit_now
            if rules.dll_mode == "breach":
                ruined |= hit_now
                active &= ~hit_now
                step_eff = step
            else:
                step_eff = np.maximum(step, -dll)
        else:
            step_eff = step

        equity = np.where(active, equity + step_eff, equity)
        breached_dd = active & (equity <= floor)
        ruined |= breached_dd
        active &= ~breached_dd

        if rules.trailing_mode == "eod":
            peak = np.where(active, np.maximum(peak, equity), peak)
            floor = np.where(
                active,
                np.minimum(rules.account_size, peak - rules.max_drawdown),
                floor,
            )

        max_day_win = np.where(active, np.maximum(max_day_win, step_eff), max_day_win)
        profit = equity - rules.account_size
        hit_target = active & (profit >= target) & (day >= min_days)
        if cap is not None:
            consistent = max_day_win <= cap * profit + 1e-9
            cons_delayed |= hit_target & ~consistent
            won_now = hit_target & consistent
        else:
            won_now = hit_target

        passed |= won_now
        pass_day = np.where(won_now, day, pass_day)
        active &= ~won_now

    return passed, ruined, pass_day, dll_hit, cons_delayed


def simulate_eval(
    daily_pnl: ArrayLike,
    rules: PropRules,
    *,
    n_trials: int = 5_000,
    block_size: int = 1,
    scale: float = 1.0,
    cost_drag: float = 0.0,
    seed: int = 7,
) -> SimulationResult:
    """Simulate evaluation and funded payout survival for ``daily_pnl`` under ``rules``.

    ``scale`` multiplies per-day PnL (e.g. ``0.5`` halves contract size) and
    ``cost_drag`` subtracts a fixed additional per-day USD friction (scaled by
    ``scale``).
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    if cost_drag < 0.0:
        raise ValueError(f"cost_drag must be non-negative, got {cost_drag}")

    pnl = _clean_pnl(daily_pnl) * float(scale) - float(cost_drag) * float(scale)
    eval_paths = sample_paths(
        pnl, n_trials=n_trials, n_days=rules.max_days, block_size=block_size, seed=seed
    )
    passed, ruined, pass_day, dll_hit, cons_delayed = _run_stage(
        eval_paths,
        rules,
        target=rules.profit_target,
        apply_consistency=True,
        min_days=rules.min_trading_days,
    )

    pass_rate_h = float(np.mean(passed))
    pass_30 = float(np.mean(passed & (pass_day <= 30)))
    pass_60 = float(np.mean(passed & (pass_day <= 60)))
    ruin_rate = float(np.mean(ruined))
    timeout_rate = float(np.mean(~passed & ~ruined))
    dll_rate = float(np.mean(dll_hit))
    cons_rate = float(np.mean(cons_delayed))
    d2p = float(np.median(pass_day[passed])) if np.any(passed) else None

    # Stage 2: funded payout cycles on independent resampled paths for passers.
    n_passed = int(np.sum(passed))
    payout_counts = np.zeros(n_trials, dtype=np.int64)
    if n_passed > 0 and rules.max_payouts > 0:
        alive = passed.copy()
        for cycle in range(rules.max_payouts):
            if not np.any(alive):
                break
            cycle_paths = sample_paths(
                pnl,
                n_trials=n_trials,
                n_days=rules.max_days,
                block_size=block_size,
                seed=seed + 1_000 + cycle,
            )
            won_c, _ruin_c, _d_c, _dll_c, _cd_c = _run_stage(
                cycle_paths,
                rules,
                target=rules.payout_target,
                apply_consistency=False,
                min_days=1,
            )
            won_alive = alive & won_c
            payout_counts += won_alive.astype(np.int64)
            alive = won_alive

    got_payout = payout_counts >= 1
    funded_rate = float(np.sum(got_payout)) / n_passed if n_passed > 0 else 0.0
    joint_rate = float(np.mean(got_payout))
    payout_usd = rules.payout_target * rules.payout_split
    expected_payout = float(np.mean(payout_counts)) * payout_usd
    net_ev = expected_payout - rules.eval_fee - pass_rate_h * rules.activation_fee

    return SimulationResult(
        n_trials=n_trials,
        scale=float(scale),
        block_size=block_size,
        pass_rate_30d=pass_30,
        pass_rate_60d=pass_60,
        pass_rate_horizon=pass_rate_h,
        ruin_rate=ruin_rate,
        timeout_rate=timeout_rate,
        dll_hit_rate=dll_rate,
        consistency_delay_rate=cons_rate,
        median_days_to_pass=d2p,
        funded_payout_rate=funded_rate,
        joint_payout_rate=joint_rate,
        expected_payout_usd=expected_payout,
        net_ev_usd=net_ev,
    )


def optimize_scale(
    daily_pnl: ArrayLike,
    rules: PropRules,
    *,
    scales: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    n_trials: int = 5_000,
    block_size: int = 1,
    seed: int = 7,
) -> list[SimulationResult]:
    """Sweep contract/risk scaling multipliers to map the pass-rate vs. net-EV frontier."""
    if not scales:
        raise ValueError("scales must be a non-empty sequence of positive floats")
    return [
        simulate_eval(
            daily_pnl,
            rules,
            n_trials=n_trials,
            block_size=block_size,
            scale=float(s),
            seed=seed,
        )
        for s in scales
    ]


def stress_cost_sensitivity(
    gross_daily_pnl: ArrayLike,
    daily_costs: ArrayLike,
    rules: PropRules,
    *,
    multipliers: Sequence[float] = (1.0, 1.5, 2.0),
    n_trials: int = 5_000,
    block_size: int = 1,
    seed: int = 7,
) -> dict[str, SimulationResult]:
    """Measure how 1x / 1.5x / 2x execution costs erode prop pass rate and net EV."""
    gross = _clean_pnl(gross_daily_pnl)
    costs = np.asarray(daily_costs, dtype=np.float64)
    if costs.ndim != 1 or costs.size != gross.size:
        raise ValueError("gross_daily_pnl and daily_costs must have equal 1-D length")
    if not np.all(np.isfinite(costs)) or np.any(costs < 0.0):
        raise ValueError("daily_costs must be finite and non-negative")
    if not multipliers or any(m < 0.0 for m in multipliers):
        raise ValueError("multipliers must be non-empty and non-negative")

    return {
        f"{m:.2g}x": simulate_eval(
            gross - float(m) * costs,
            rules,
            n_trials=n_trials,
            block_size=block_size,
            seed=seed,
        )
        for m in multipliers
    }
