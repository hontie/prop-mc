#!/usr/bin/env python3
"""Regenerate every dark-theme figure in docs/ and print the sizing table quoted in README.md.

    uv run python examples/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from prop_mc import optimize_scale, preset_50k_eod, sample_paths

DOCS = Path(__file__).resolve().parents[1] / "docs"

# Shared Modeus Lab palette, matching clockbars, tradesigns, and auditbacktest.
GROUND = "#0d0b0c"
INK = "#efe6e4"
MUTED = "#8a7f7d"
CRIMSON = "#e63946"
CRIMSON_DEEP = "#891826"
SILVER = "#b8b3b1"
GRID = "#2a2224"


def style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(GROUND)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(MUTED)
    ax.grid(alpha=0.35, linewidth=0.6, color=GRID)
    ax.set_axisbelow(True)


def make_sizing_frontier(daily_pnl: np.ndarray) -> None:
    """Pass rate, ruin rate, and net EV across contract scaling multipliers."""
    rules = preset_50k_eod()
    scales = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
    results = optimize_scale(
        daily_pnl, rules, scales=scales, n_trials=5_000, block_size=5, seed=7
    )

    print(f"{'scale':>7s} {'pass':>7s} {'ruin':>7s} {'d2p':>6s} {'joint':>7s} {'net_ev':>10s}")
    for r in results:
        d2p = "n/a" if r.median_days_to_pass is None else f"{r.median_days_to_pass:.0f}d"
        print(
            f"{r.scale:6.2f}x {r.pass_rate_horizon:7.1%} {r.ruin_rate:7.1%} "
            f"{d2p:>6s} {r.joint_payout_rate:7.1%} ${r.net_ev_usd:9,.2f}"
        )

    xs = [r.scale for r in results]
    pass_rates = [r.pass_rate_horizon * 100.0 for r in results]
    ruin_rates = [r.ruin_rate * 100.0 for r in results]
    evs = [r.net_ev_usd for r in results]
    best = max(results, key=lambda r: r.net_ev_usd)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=150, facecolor=GROUND)
    fig.subplots_adjust(bottom=0.22, wspace=0.26, top=0.84)

    ax1.plot(
        xs, pass_rates, color=SILVER, linewidth=2.2, marker="s", markersize=4.5, label="pass rate"
    )
    ax1.plot(
        xs, ruin_rates, color=CRIMSON, linewidth=2.4, marker="o",
        markersize=4.5, label="drawdown ruin rate",
    )
    ax1.axvline(best.scale, color=CRIMSON_DEEP, linestyle="--", linewidth=1.2)
    ax1.set_xlabel("contract size multiplier", color=MUTED, fontsize=9)
    ax1.set_ylabel("share of paths (%)", color=MUTED, fontsize=9)
    ax1.set_ylim(0, 100)
    ax1.set_title("Oversizing raises ruin faster than pass speed", color=INK, fontsize=10.5, pad=8)
    ax1.legend(loc="center right", frameon=False, labelcolor=INK, fontsize=8.5)
    style_axes(ax1)

    ax2.plot(xs, evs, color=CRIMSON, linewidth=2.4, marker="o", markersize=5.0)
    ax2.fill_between(xs, 0, evs, color=CRIMSON_DEEP, alpha=0.28)
    ax2.axhline(0.0, color=MUTED, linestyle=":", linewidth=1.0)
    ax2.annotate(
        f"peak EV: ${best.net_ev_usd:,.0f} at {best.scale:.2f}x",
        xy=(best.scale, best.net_ev_usd),
        xytext=(best.scale + 0.35, best.net_ev_usd - 120),
        color=INK,
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color=INK, linewidth=0.9),
    )
    ax2.set_xlabel("contract size multiplier", color=MUTED, fontsize=9)
    ax2.set_ylabel("net expected value after fees (USD)", color=MUTED, fontsize=9)
    ax2.set_title("Net EV peaks well below aggressive sizing", color=INK, fontsize=10.5, pad=8)
    style_axes(ax2)

    fig.suptitle(
        "$50K EOD-trailing prop account: Sharpe is scale-invariant, net EV is not",
        color=INK,
        fontsize=12,
        y=0.96,
    )
    fig.text(
        0.5,
        0.04,
        "5,000 block-bootstrapped paths (block = 5d) from a positive-expectancy stream "
        "(mean +$65/day, std $320/day). $3K target, $2K EOD DD, $1.2K DLL, 50% consistency.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.savefig(DOCS / "sizing_frontier.png", facecolor=GROUND)
    print(f"wrote {DOCS / 'sizing_frontier.png'}")


def make_equity_fan(daily_pnl: np.ndarray) -> None:
    """100 simulated prop evaluation trajectories: passing vs trailing-DD ruin."""
    rules = preset_50k_eod()
    paths = sample_paths(daily_pnl, n_trials=100, n_days=120, block_size=5, seed=7)

    fig, ax = plt.subplots(figsize=(10.4, 5.0), dpi=150, facecolor=GROUND)
    fig.subplots_adjust(bottom=0.20, top=0.86)
    style_axes(ax)

    n_pass = 0
    n_ruin = 0
    for row in paths:
        eq = [rules.account_size]
        peak = rules.account_size
        floor = rules.account_size - rules.max_drawdown
        max_win = 0.0
        outcome = "open"
        for step in row:
            step_eff = max(float(step), -1_200.0)
            nxt = eq[-1] + step_eff
            eq.append(nxt)
            if nxt <= floor:
                outcome = "ruin"
                break
            peak = max(peak, nxt)
            floor = min(rules.account_size, peak - rules.max_drawdown)
            max_win = max(max_win, step_eff)
            profit = nxt - rules.account_size
            if profit >= rules.profit_target and max_win <= 0.50 * profit + 1e-9:
                outcome = "pass"
                break
        days = np.arange(len(eq))
        if outcome == "pass":
            n_pass += 1
            ax.plot(days, eq, color=SILVER, linewidth=0.95, alpha=0.55)
        elif outcome == "ruin":
            n_ruin += 1
            ax.plot(days, eq, color=CRIMSON, linewidth=0.95, alpha=0.45)
        else:
            ax.plot(days, eq, color=MUTED, linewidth=0.7, alpha=0.25)

    ax.axhline(53_000.0, color=INK, linestyle="--", linewidth=1.3, label="profit target ($53,000)")
    ax.axhline(
        50_000.0, color=MUTED, linestyle=":", linewidth=1.0, label="EOD floor lock ($50,000)"
    )
    ax.axhline(
        48_000.0, color=CRIMSON, linestyle="--", linewidth=1.3, label="initial floor ($48,000)"
    )
    ax.set_xlim(0, 120)
    ax.set_ylim(47_400, 54_200)
    ax.set_xlabel("trading day", color=MUTED, fontsize=9)
    ax.set_ylabel("account equity (USD)", color=MUTED, fontsize=9)
    ax.set_title(
        f"100 evaluation paths at 1.0x: {n_pass} passed (silver) vs {n_ruin} ruined (crimson)",
        color=INK,
        fontsize=11,
        pad=10,
    )
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=8.5)
    fig.text(
        0.5,
        0.035,
        "Some paths cross $53,000 and keep running because a single oversized winning day "
        "triggered the 50% consistency cap.",
        ha="center",
        fontsize=8,
        color=MUTED,
        style="italic",
    )
    fig.savefig(DOCS / "equity_fan.png", facecolor=GROUND)
    print(f"wrote {DOCS / 'equity_fan.png'} | passed={n_pass}, ruined={n_ruin}")


def main() -> None:
    rng = np.random.default_rng(7)
    daily_pnl = rng.normal(65.0, 320.0, size=500)
    DOCS.mkdir(parents=True, exist_ok=True)
    make_sizing_frontier(daily_pnl)
    make_equity_fan(daily_pnl)


if __name__ == "__main__":
    main()
