"""Validation tests for PropRules and presets."""

from __future__ import annotations

import pytest

from prop_mc import PropRules, preset_50k_eod


def test_preset_50k_eod_contract() -> None:
    rules = preset_50k_eod()
    assert rules.account_size == 50_000.0
    assert rules.profit_target == 3_000.0
    assert rules.max_drawdown == 2_000.0
    assert rules.trailing_mode == "eod"
    assert rules.daily_loss_limit == 1_200.0
    assert rules.consistency_cap == 0.50


def test_prop_rules_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="account_size"):
        PropRules(account_size=0.0)
    with pytest.raises(ValueError, match="max_drawdown must be smaller"):
        PropRules(account_size=50_000.0, max_drawdown=50_000.0)
    with pytest.raises(ValueError, match="trailing_mode"):
        PropRules(trailing_mode="intraday")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="daily_loss_limit"):
        PropRules(daily_loss_limit=-100.0)
    with pytest.raises(ValueError, match="dll_mode"):
        PropRules(dll_mode="halt")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="consistency_cap"):
        PropRules(consistency_cap=0.0)
    with pytest.raises(ValueError, match="min_trading_days"):
        PropRules(min_trading_days=10, max_days=5)
    with pytest.raises(ValueError, match="eval_fee"):
        PropRules(eval_fee=-10.0)
    with pytest.raises(ValueError, match="payout_split"):
        PropRules(payout_split=1.5)
    with pytest.raises(ValueError, match="max_payouts"):
        PropRules(max_payouts=-1)
