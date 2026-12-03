"""统一技术指标工具库

消除散落在 data_loader / agents / strategies / analysis 各模块中的重复实现
（MA、RSI Wilder 平滑等）。各业务模块应优先调用本模块，保持指标口径一致。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int, min_periods: int = 1) -> pd.Series:
    """简单移动平均

    Parameters
    ----------
    series : pd.Series
        价格序列（通常为 close）。
    window : int
        窗口大小。
    min_periods : int, optional
        最少有效观测数，默认 1（从第一条起算）。

    Returns
    -------
    pd.Series
        与输入对齐的 MA 序列。
    """
    return series.rolling(window=window, min_periods=min_periods).mean()


def rsi(series: pd.Series, period: int = 14, fill_value: float = 50.0) -> pd.Series:
    """相对强弱指数（Wilder 平滑）

    Wilder 平滑等价于 alpha=1/period 的指数加权平均。

    Parameters
    ----------
    series : pd.Series
        价格序列（通常为 close）。
    period : int, optional
        回看周期，默认 14。
    fill_value : float, optional
        无法计算时的填充值，默认 50.0（中性）。

    Returns
    -------
    pd.Series
        RSI 序列，取值 [0, 100]。
    """
    if series is None or len(series) == 0:
        return pd.Series(index=getattr(series, "index", None), dtype=float).fillna(fill_value)

    delta = series.astype(float).diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(fill_value)


def add_indicators(
    df: pd.DataFrame,
    ma_windows: Optional[tuple] = (5, 20),
    rsi_period: int = 14,
    close_col: str = "close",
    copy: bool = True,
) -> pd.DataFrame:
    """为行情 DataFrame 追加 MA / RSI 技术指标列

    Parameters
    ----------
    df : pd.DataFrame
        至少含 `close_col` 列的行情数据。
    ma_windows : tuple, optional
        要计算的均线窗口，默认 (5, 20)；传 None 则不计算均线。
    rsi_period : int, optional
        RSI 周期，默认 14；传 0 或 None 则不计算 RSI。
    close_col : str, optional
        收盘价列名，默认 "close"。
    copy : bool, optional
        是否拷贝输入，避免原地修改，默认 True。

    Returns
    -------
    pd.DataFrame
        追加了 ma{window} 与 rsi 列的 DataFrame。
    """
    if copy:
        df = df.copy()

    if df is None or df.empty or close_col not in df.columns:
        return df

    if ma_windows:
        for w in ma_windows:
            df[f"ma{w}"] = sma(df[close_col], window=w)

    if rsi_period:
        df["rsi"] = rsi(df[close_col], period=rsi_period)

    return df


def make_synthetic_etf(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """生成带趋势 + 噪声的合成 ETF 行情（含 MA/RSI 指标）

    供测试、演示、冒烟使用，替代散落各模块的重复合成工厂。

    Parameters
    ----------
    n : int, optional
        数据行数，默认 300。
    seed : int, optional
        随机种子，默认 42。

    Returns
    -------
    pd.DataFrame
        含 date/open/high/low/close/volume/amount/ma5/ma20/rsi。
    """
    rng = np.random.default_rng(seed)
    drift = rng.normal(0, 1, n).cumsum()
    closes = 10 + drift * 0.15 + np.sin(np.arange(n) / 8) * 0.5
    closes = np.maximum(closes, 1.0)

    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "open": closes - rng.uniform(0, 0.1, n),
        "high": closes + rng.uniform(0, 0.2, n),
        "low": closes - rng.uniform(0, 0.2, n),
        "close": closes,
        "volume": rng.integers(1e6, 1e7, n).astype(float),
        "amount": rng.integers(1e7, 1e8, n).astype(float),
    })
    df["open"] = df["open"].clip(lower=0.01)
    df["low"] = df[["open", "low"]].min(axis=1)
    df["high"] = df[["close", "high"]].max(axis=1)

    return add_indicators(df, ma_windows=(5, 20), rsi_period=14)
