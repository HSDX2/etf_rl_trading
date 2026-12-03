"""策略逻辑与信号生成包"""
from strategies.backtest import (
    PolicyFn,
    buy_hold_policy,
    ma_cross_policy,
    rsi_policy,
    make_rsi_policy,
    run_backtest,
    compare_strategies,
)

__all__ = [
    "PolicyFn",
    "buy_hold_policy",
    "ma_cross_policy",
    "rsi_policy",
    "make_rsi_policy",
    "run_backtest",
    "compare_strategies",
]
