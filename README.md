# prop-mc

[![CI](https://github.com/hontie/prop-mc/actions/workflows/ci.yml/badge.svg)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/prop-mc.svg)](https://pypi.org/project/prop-mc/)
[![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/prop-mc/)
[![Typing](https://img.shields.io/badge/typing-mypy_strict-blue)](https://github.com/hontie/prop-mc/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A positive-Sharpe trading strategy can still have negative expected value inside a futures prop-firm account. An end-of-day trailing drawdown, a daily loss limit, a 50 percent consistency cap, and reset fees turn position sizing into a boundary-crossing problem rather than a Sharpe maximization problem.

`prop-mc` simulates thousands of evaluation and funded-payout paths directly from your daily USD PnL series in vectorized NumPy and Polars. It reports pass rate at 30 days, 60 days, and full horizon, drawdown ruin rate, daily-loss-limit hits, consistency-cap delays, median days to pass, joint funded payout probability, and net expected value after fees.

The modeling details and sizing math are in [docs/paper.md](docs/paper.md).

## Why Sharpe does not pick contract size

On a seeded positive-expectancy stream (`mean +$65/day`, `std $320/day`, 5,000 paths with 5-day block bootstrap) inside a standard `$50K` EOD-trailing account (`$3K` target, `$2K` trailing DD, `$1.2K` DLL, `50%` consistency cap, `$150` eval fee):

| Scale | Pass rate | Ruin rate | Median days | Joint payout | Net EV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `0.25x` | 13.0% | 1.2% | 213d | 1.7% | `-$98.70` |
| `0.50x` | 60.8% | 21.1% | 141d | 36.4% | `$1,761.06` |
| `0.75x` | 62.2% | 36.8% | 84d | 38.1% | `$1,898.76` |
| `1.00x` | 55.8% | 44.1% | 53d | 30.7% | `$1,371.72` |
| `1.50x` | 48.6% | 51.4% | 26d | 24.4% | `$967.80` |
| `2.00x` | 46.5% | 53.5% | 16d | 22.2% | `$848.46` |

![Net EV sizing frontier](docs/sizing_frontier.png)

Doubling size from `1.0x` to `2.0x` cuts median days to pass from 53 to 16 while cutting net EV by 38 percent. Cutting size too far (`0.25x`) eliminates ruin (`1.2%`) but stalls out below the profit target (`-$98.70` net EV).

![100 simulated prop evaluation paths](docs/equity_fan.png)

Both figures are regenerated from the same seed by `uv run python examples/make_figures.py`.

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
from prop_mc import optimize_scale, preset_50k_eod, simulate_eval

rng = np.random.default_rng(7)
daily_pnl = rng.normal(65.0, 320.0, size=500)  # daily USD PnL from your backtest

rules = preset_50k_eod()  # $50K account, $3K target, $2K EOD trailing DD, $1.2K DLL, 50% cap
res = simulate_eval(daily_pnl, rules, n_trials=5_000, block_size=5, seed=7)
print(res.to_markdown())

# Find the contract-size multiplier that maximizes net EV after reset fees
frontier = optimize_scale(daily_pnl, rules, scales=(0.5, 0.75, 1.0, 1.5, 2.0), n_trials=5_000)
```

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
- **[auditbacktest](https://github.com/hontie/auditbacktest)**: ten-check leakage, overfitting, decay, and cost-stress auditor for trading backtests.
- **[rollstitch](https://github.com/hontie/rollstitch)**: DST-safe CME futures session calendars, causal continuous contract stitching, and roll-distortion audits.

## License

MIT. See [LICENSE](LICENSE).
