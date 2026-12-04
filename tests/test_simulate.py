"""Tests for sampling, EOD/static trailing drawdown, DLL, consistency, and EV."""

from __future__ import annotations

import json

import numpy as np
import pytest

from prop_mc import (
    PropRules,
    optimize_scale,
    preset_50k_eod,
    sample_paths,
    simulate_eval,
    stress_cost_sensitivity,
)


def test_sample_paths_iid_and_block_bootstrap() -> None:
    pnl = np.arange(1.0, 21.0)
    iid = sample_paths(pnl, n_trials=50, n_days=15, block_size=1, seed=7)
    assert iid.shape == (50, 15)

    blk = sample_paths(pnl, n_trials=50, n_days=15, block_size=4, seed=7)
    assert blk.shape == (50, 15)
    # Within each 4-day block, consecutive entries step by +1 mod 20
    diffs = (blk[:, 1] - blk[:, 0]) % 20
    assert np.all(diffs == 1.0)

    with pytest.raises(ValueError, match="at least 5"):
        sample_paths([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="finite"):
        sample_paths([1.0, 2.0, 3.0, 4.0, float("nan")])
    with pytest.raises(ValueError, match="n_trials"):
        sample_paths(pnl, n_trials=0)
    with pytest.raises(ValueError, match="block_size"):
        sample_paths(pnl, block_size=25)


def test_deterministic_eval_rules_pass_ruin_dll_and_consistency() -> None:
    # 1. Pure winner: +$1,000/day -> target $3,000 hit on day 3 (max day = 1/3 <= 0.50 cap)
    win_pnl = np.full(10, 1_000.0)
    rules = PropRules(
        account_size=50_000.0,
        profit_target=3_000.0,
        max_drawdown=2_000.0,
        daily_loss_limit=None,
        consistency_cap=0.50,
        max_days=10,
        eval_fee=150.0,
        activation_fee=50.0,
        payout_target=3_000.0,
        payout_split=0.90,
        max_payouts=2,
    )
    res = simulate_eval(win_pnl, rules, n_trials=20, seed=1)
    assert res.pass_rate_horizon == 1.0
    assert res.ruin_rate == 0.0
    assert res.median_days_to_pass == 3.0
    assert res.funded_payout_rate == 1.0
    assert res.joint_payout_rate == 1.0
    assert res.expected_payout_usd == pytest.approx(2 * 3_000.0 * 0.90)
    assert res.net_ev_usd == pytest.approx(2 * 3_000.0 * 0.90 - 150.0 - 50.0)

    # 2. Consistency delay: +$3,000 every day -> day 1 hits $3,000 (100% > 50% cap),
    # must wait until day 2 ($6,000 total -> 3,000 / 6,000 == 50%)!
    big_day = np.full(10, 3_000.0)
    res_cons = simulate_eval(big_day, rules, n_trials=10, seed=1)
    assert res_cons.consistency_delay_rate == 1.0
    assert res_cons.median_days_to_pass == 2.0

    # 3. DLL breach mode terminates immediately on day 1
    loss_pnl = np.full(10, -1_500.0)
    breach_rules = PropRules(
        daily_loss_limit=1_200.0, dll_mode="breach", max_days=10, max_payouts=0
    )
    res_breach = simulate_eval(loss_pnl, breach_rules, n_trials=10, seed=1)
    assert res_breach.ruin_rate == 1.0
    assert res_breach.dll_hit_rate == 1.0
    assert res_breach.pass_rate_horizon == 0.0
    assert res_breach.median_days_to_pass is None

    # 4. DLL flatten mode clamps -$1,500 to -$1,200 so day 1 survives $2,000 DD, day 2 ruins
    flat_rules = PropRules(
        daily_loss_limit=1_200.0,
        dll_mode="flatten",
        trailing_mode="static",
        consistency_cap=None,
        max_days=10,
        max_payouts=0,
    )
    res_flat = simulate_eval(loss_pnl, flat_rules, n_trials=10, seed=1)
    assert res_flat.ruin_rate == 1.0
    assert res_flat.dll_hit_rate == 1.0

    # 5. Eval-only and funded cycle breaking early when stage 2 loses
    rng = np.random.default_rng(7)
    mixed = rng.normal(25.0, 450.0, size=200)
    r_mix = simulate_eval(mixed, preset_50k_eod(), n_trials=200, block_size=3, seed=7)
    assert 0.0 <= r_mix.pass_rate_30d <= r_mix.pass_rate_60d <= r_mix.pass_rate_horizon <= 1.0
    assert r_mix.pass_rate_horizon + r_mix.ruin_rate + r_mix.timeout_rate == pytest.approx(1.0)

    # Report renderers
    parsed = json.loads(r_mix.to_json())
    assert parsed["n_trials"] == 200
    assert "Net EV" in r_mix.to_markdown()
    html_text = r_mix.to_html(title="demo")
    assert "demo" in html_text and "Net EV" in html_text

    # Zero-passer stage 2 early exit when funded paths all fail
    # Construct eval that times out on small positive drift with short max_days
    slow = np.full(10, 5.0)
    short_rules = PropRules(max_days=5, max_payouts=2)
    res_timeout = simulate_eval(slow, short_rules, n_trials=10, seed=1)
    assert res_timeout.timeout_rate == 1.0 and res_timeout.funded_payout_rate == 0.0

    # Stage 2 early break: passes eval (target $100), fails funded cycle 1 (target $100,000)
    hard_funded = PropRules(
        profit_target=100.0,
        payout_target=100_000.0,
        max_drawdown=500.0,
        max_days=5,
        max_payouts=3,
        consistency_cap=None,
    )
    res_hf = simulate_eval(np.full(10, 50.0), hard_funded, n_trials=10, seed=1)
    assert res_hf.pass_rate_horizon == 1.0 and res_hf.funded_payout_rate == 0.0


def test_optimize_scale_and_cost_sensitivity_and_validation() -> None:
    rng = np.random.default_rng(7)
    gross = rng.normal(90.0, 300.0, size=200)
    costs = np.full(200, 15.0)
    rules = preset_50k_eod()

    sweep = optimize_scale(gross - costs, rules, scales=(0.5, 1.0, 2.0), n_trials=200, seed=7)
    assert [r.scale for r in sweep] == [0.5, 1.0, 2.0]

    stress = stress_cost_sensitivity(gross, costs, rules, multipliers=(1.0, 2.0), n_trials=200)
    assert set(stress.keys()) == {"1x", "2x"}
    assert stress["1x"].net_ev_usd >= stress["2x"].net_ev_usd

    with pytest.raises(ValueError, match="scale"):
        simulate_eval(gross, rules, scale=0.0)
    with pytest.raises(ValueError, match="cost_drag"):
        simulate_eval(gross, rules, cost_drag=-1.0)
    with pytest.raises(ValueError, match="scales"):
        optimize_scale(gross, rules, scales=())
    with pytest.raises(ValueError, match="equal 1-D length"):
        stress_cost_sensitivity(gross, costs[:10], rules)
    with pytest.raises(ValueError, match="non-negative"):
        stress_cost_sensitivity(gross, np.full(200, -1.0), rules)
    with pytest.raises(ValueError, match="multipliers"):
        stress_cost_sensitivity(gross, costs, rules, multipliers=())
