# prop-mc

[![CI](https://github.com/hontie/prop-mc/actions/workflows/ci.yml/badge.svg)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/prop-mc)](https://pypi.org/project/prop-mc/)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/prop-mc/)
[![Typing](https://img.shields.io/badge/typing-mypy_strict-blue)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A positive-Sharpe trading strategy can still have negative expected value inside a futures prop-firm account. An end-of-day trailing drawdown, a daily loss limit, a 50 percent consistency cap, and reset fees turn position sizing into a boundary-crossing problem rather than a Sharpe maximization problem.

`prop-mc` simulates thousands of evaluation and funded-payout paths directly from your daily USD PnL series in vectorized NumPy and Polars. It reports pass rate at 30 days, 60 days, and full horizon, drawdown ruin rate, daily-loss-limit hits, consistency-cap delays, median days to pass, joint funded payout probability, and net expected value after fees.

The modeling details and sizing math are in [docs/paper.md](docs/paper.md).

## Install

```bash
pip install prop-mc
```

For development:

```bash
git clone https://github.com/hontie/prop-mc.git
cd prop-mc
uv sync --all-extras
uv run pytest -q --cov=prop_mc
```

## Quickstart

```python
import numpy as np
from prop_mc import PropRules, optimize_scale, preset_50k_eod, simulate_eval

rng = np.random.default_rng(7)
daily_pnl = rng.normal(65.0, 320.0, size=500)  # daily USD PnL from your backtest

rules = preset_50k_eod()  # $50K account, $3K target, $2K EOD trailing DD, $1.2K DLL, 50% cap
res = simulate_eval(daily_pnl, rules, n_trials=5_000, block_size=5, seed=7)
print(res.to_markdown())

# Find the contract-size multiplier that maximizes net EV after reset fees
frontier = optimize_scale(daily_pnl, rules, scales=(0.5, 1.0, 1.5, 2.0, 3.0), n_trials=5_000)
```

Run `python examples/quickstart.py` to print the sizing frontier table.

## Command line

Simulate any daily USD PnL `.csv` or `.parquet` export:

```bash
prop-mc run daily_pnl.csv --pnl-col pnl --trials 5000 --block-size 5 --html report.html
```

Sweep risk multipliers to see where oversizing breaks net EV:

```bash
prop-mc sweep daily_pnl.csv --pnl-col pnl --scales 0.25,0.5,0.75,1.0,1.25,1.5,2.0
```

All account parameters can be overridden from the command line (`--account`, `--target`, `--max-dd`, `--trailing eod|static`, `--dll`, `--dll-mode flatten|breach`, `--consistency`, `--eval-fee`, `--activation-fee`, `--payout-target`, `--split`, `--max-payouts`).

## What it models

- **EOD trailing vs. static drawdown:** in `eod` mode, the floor tracks `min(account_size, peak_equity - max_drawdown)`, locking at starting balance once you clear `max_drawdown` in profit.
- **Daily loss limits:** `flatten` caps any losing session at `-daily_loss_limit` (matching an intraday auto-liquidation lock); `breach` terminates the account on contact.
- **Consistency caps:** when `max_single_day_win > consistency_cap * total_profit`, passing is delayed until cumulative profit grows enough to bring the best day inside the cap.
- **Two-stage survival:** passing an evaluation earns zero dollars by itself. Stage 2 simulates up to `max_payouts` sequential funded payout cycles on independent resampled paths, reporting both conditional funded payout probability and joint `P(pass eval AND collect payout)`.
- **Block bootstrap:** `block_size > 1` resamples contiguous multi-day blocks so volatility clustering and losing streaks survive into the simulation instead of washing out under i.i.d. draws.

## Related projects

- **[clockbars](https://github.com/hontie/clockbars)**: nine activity and flow bar kinds in Polars, verified identical across batch, live, and chunked execution.
- **[tradesigns](https://github.com/hontie/tradesigns)**: trade classification rules scored against CME aggressor flags on 34.4 million prints.
- **[backtest-audit](https://github.com/hontie/backtest-audit)**: nine-check leakage, overfitting, decay, and cost-stress auditor for trading backtests.

## License

MIT. See [LICENSE](LICENSE).
