# Changelog

All notable changes to prop-mc are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[SemVer](https://semver.org/).

## [1.0.0] - 2026-12-03

Initial public release.

- `PropRules` and `preset_50k_eod()` modeling EOD-trailing and static
  drawdown floors, daily loss limits (flatten or hard breach), consistency
  caps, minimum trading days, evaluation and activation fees, and multi-cycle
  funded payouts.
- Vectorized `sample_paths` (i.i.d. and circular block bootstrap),
  `simulate_eval`, `optimize_scale`, and `stress_cost_sensitivity`.
- Markdown, JSON, and dark-theme HTML reports plus `prop-mc run` and
  `prop-mc sweep` CLI subcommands.

[1.0.0]: https://github.com/hontie/prop-mc/releases/tag/v1.0.0
