"""Prop-firm evaluation and funded-payout rule definitions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

TrailingMode = Literal["eod", "static"]
DllMode = Literal["flatten", "breach"]


def _pos_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")


def _nonneg_finite(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {value}")


@dataclass(frozen=True)
class PropRules:
    """Explicit contract for a two-stage (evaluation + funded) prop account.

    Parameters
    ----------
    account_size
        Nominal starting balance in USD (e.g. ``50_000.0``).
    profit_target
        Cumulative net profit in USD required to pass the evaluation.
    max_drawdown
        Maximum peak-to-valley drawdown in USD before account termination.
    trailing_mode
        ``"eod"`` raises the drawdown floor with end-of-day peak equity until
        the floor locks at ``account_size``; ``"static"`` keeps the floor fixed
        at ``account_size - max_drawdown``.
    daily_loss_limit
        Optional daily loss cap in USD. ``None`` disables daily limits.
    dll_mode
        ``"flatten"`` caps any losing day at ``-daily_loss_limit`` (simulating
        an intraday auto-liquidation lock); ``"breach"`` terminates the account
        immediately when a day loses at least ``daily_loss_limit``.
    consistency_cap
        Optional fraction in ``(0, 1]`` (e.g. ``0.50``): the largest single
        winning day cannot exceed ``consistency_cap * total_profit`` to pass.
    min_trading_days
        Minimum number of days before an evaluation can pass.
    max_days
        Maximum number of trading days per stage before an unfinished account
        expires without passing.
    eval_fee
        Upfront evaluation fee in USD.
    activation_fee
        Fee in USD paid only upon passing the evaluation.
    payout_target
        Net profit in USD required per funded payout cycle after passing.
    payout_split
        Trader's share of each funded payout in ``(0, 1]``.
    max_payouts
        Number of sequential funded payout cycles simulated (``0`` for eval only).
    """

    account_size: float = 50_000.0
    profit_target: float = 3_000.0
    max_drawdown: float = 2_000.0
    trailing_mode: TrailingMode = "eod"
    daily_loss_limit: float | None = 1_200.0
    dll_mode: DllMode = "flatten"
    consistency_cap: float | None = 0.50
    min_trading_days: int = 1
    max_days: int = 252
    eval_fee: float = 150.0
    activation_fee: float = 0.0
    payout_target: float = 3_000.0
    payout_split: float = 0.90
    max_payouts: int = 3

    def __post_init__(self) -> None:
        _pos_finite(self.account_size, "account_size")
        _pos_finite(self.profit_target, "profit_target")
        _pos_finite(self.max_drawdown, "max_drawdown")
        if self.max_drawdown >= self.account_size:
            raise ValueError("max_drawdown must be smaller than account_size")
        if self.trailing_mode not in ("eod", "static"):
            raise ValueError(f"trailing_mode must be 'eod' or 'static', got {self.trailing_mode!r}")
        if self.daily_loss_limit is not None:
            _pos_finite(self.daily_loss_limit, "daily_loss_limit")
        if self.dll_mode not in ("flatten", "breach"):
            raise ValueError(f"dll_mode must be 'flatten' or 'breach', got {self.dll_mode!r}")
        if self.consistency_cap is not None and not (0.0 < self.consistency_cap <= 1.0):
            raise ValueError(f"consistency_cap must lie in (0, 1], got {self.consistency_cap}")
        if self.min_trading_days < 1 or self.max_days < self.min_trading_days:
            raise ValueError("min_trading_days must be >= 1 and <= max_days")
        _nonneg_finite(self.eval_fee, "eval_fee")
        _nonneg_finite(self.activation_fee, "activation_fee")
        _pos_finite(self.payout_target, "payout_target")
        if not (0.0 < self.payout_split <= 1.0):
            raise ValueError(f"payout_split must lie in (0, 1], got {self.payout_split}")
        if self.max_payouts < 0:
            raise ValueError(f"max_payouts must be >= 0, got {self.max_payouts}")


def preset_50k_eod() -> PropRules:
    """Standard $50K EOD-trailing futures prop account with DLL flatten and 50% consistency."""
    return PropRules(
        account_size=50_000.0,
        profit_target=3_000.0,
        max_drawdown=2_000.0,
        trailing_mode="eod",
        daily_loss_limit=1_200.0,
        dll_mode="flatten",
        consistency_cap=0.50,
        min_trading_days=2,
        max_days=252,
        eval_fee=150.0,
        activation_fee=0.0,
        payout_target=3_000.0,
        payout_split=0.90,
        max_payouts=3,
    )
