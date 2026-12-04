"""Compare contract sizing on a synthetic $50K EOD-trailing prop account."""

from __future__ import annotations

import numpy as np

from prop_mc import optimize_scale, preset_50k_eod


def main() -> int:
    rng = np.random.default_rng(7)
    # Positive-expectancy intraday strategy: mean +$65/day, std $320/day (Sharpe ~3.2)
    daily_pnl = rng.normal(65.0, 320.0, size=500)
    rules = preset_50k_eod()

    results = optimize_scale(
        daily_pnl,
        rules,
        scales=(0.5, 1.0, 1.5, 2.0, 3.0),
        n_trials=3_000,
        block_size=5,
        seed=7,
    )
    print(f"{'scale':>7s} {'pass':>7s} {'ruin':>7s} {'d2p':>6s} {'joint':>7s} {'net_ev':>10s}")
    for r in results:
        d2p = "n/a" if r.median_days_to_pass is None else f"{r.median_days_to_pass:.0f}d"
        print(
            f"{r.scale:6.2f}x {r.pass_rate_horizon:7.1%} {r.ruin_rate:7.1%} "
            f"{d2p:>6s} {r.joint_payout_rate:7.1%} ${r.net_ev_usd:9,.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
