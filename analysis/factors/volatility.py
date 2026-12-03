"""波动率类因子

实现常用的波动率（Volatility）因子，用于衡量价格波动的幅度、方向和变化。

因子列表
--------
- **VolatilityNFactor**：近 N 日收益率标准差（年化）
- **Volatility5Factor / Volatility10Factor / Volatility20Factor / Volatility60Factor**：
  各周期波动率
- **ATRPercentFactor**：ATR 百分比（ATR / 收盘价）
- **DownsideVolatilityFactor**：下行波动率（只计算负收益的标准差）
- **MaxDrawdown20Factor / MaxDrawdown60Factor**：近 N 日最大回撤
- **VolatilityChangeFactor**：波动率变化率（当前20日波幅 / 前20日波幅 - 1）
- **TrueRangeMeanFactor**：真实波幅均值（TR 的 N 日均值 / 收盘价）
"""
from typing import List, Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)

# 直接运行本文件时，将项目根目录加入 sys.path，保证绝对导入可用
if __package__ in (None, ""):
    import os
    import sys
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

try:
    from .factor_base import FactorBase, register_factor
except ImportError:  # 直接运行本文件时退化为绝对导入
    from analysis.factors.factor_base import FactorBase, register_factor


# =========================================================================
# 1. 近 N 日波动率（年化）
# =========================================================================
@register_factor
class VolatilityNFactor(FactorBase):
    """近 N 日波动率因子

    计算过去 N 个交易日日收益率的标准差，并年化（乘以 sqrt(252)）。

    公式：``vol_N = std(daily_ret, N) * sqrt(252)``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "N日波动率"
    code: str = "vol_n"
    category: str = "volatility"
    description: str = (
        "过去 N 个交易日日收益率的标准差，年化后衡量价格波动幅度。"
        "值越大表示波动越剧烈。"
    )
    formula: str = "std(daily_ret, N) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self, period: int = 20):
        self.period: int = period
        if period != 20:
            self.name = f"{period}日波动率"
            self.code = f"vol_{period}"

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 N 日波动率

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            年化波动率序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        daily_ret = close.pct_change()
        vol = daily_ret.rolling(window=period, min_periods=max(1, period // 2)).std()
        vol_annual = vol * np.sqrt(252)
        return vol_annual.rename(self.code)


# =========================================================================
# 2. 各周期波动率因子（固定周期的便捷类）
# =========================================================================
@register_factor
class Volatility5Factor(VolatilityNFactor):
    """5日波动率因子"""

    name: str = "5日波动率"
    code: str = "vol_5"
    category: str = "volatility"
    description: str = "过去 5 个交易日的年化波动率，衡量短期波动。"
    formula: str = "std(daily_ret, 5) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self):
        super().__init__(period=5)
        self.name = "5日波动率"
        self.code = "vol_5"


@register_factor
class Volatility10Factor(VolatilityNFactor):
    """10日波动率因子"""

    name: str = "10日波动率"
    code: str = "vol_10"
    category: str = "volatility"
    description: str = "过去 10 个交易日的年化波动率。"
    formula: str = "std(daily_ret, 10) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self):
        super().__init__(period=10)
        self.name = "10日波动率"
        self.code = "vol_10"


@register_factor
class Volatility20Factor(VolatilityNFactor):
    """20日波动率因子"""

    name: str = "20日波动率"
    code: str = "vol_20"
    category: str = "volatility"
    description: str = "过去 20 个交易日的年化波动率，衡量中期波动。"
    formula: str = "std(daily_ret, 20) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self):
        super().__init__(period=20)
        self.name = "20日波动率"
        self.code = "vol_20"


@register_factor
class Volatility60Factor(VolatilityNFactor):
    """60日波动率因子"""

    name: str = "60日波动率"
    code: str = "vol_60"
    category: str = "volatility"
    description: str = "过去 60 个交易日的年化波动率，衡量长期波动。"
    formula: str = "std(daily_ret, 60) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self):
        super().__init__(period=60)
        self.name = "60日波动率"
        self.code = "vol_60"


# =========================================================================
# 3. ATR 百分比因子
# =========================================================================
@register_factor
class ATRPercentFactor(FactorBase):
    """ATR 百分比因子

    平均真实波幅（ATR）除以收盘价，得到相对波幅百分比，
    便于不同价格水平的标的之间比较波动。

    公式：``atr_pct = ATR_N / close``

    Parameters
    ----------
    period : int, default 14
        ATR 周期。
    """

    name: str = "ATR百分比"
    code: str = "atr_percent"
    category: str = "volatility"
    description: str = (
        "ATR 除以收盘价，得到相对波幅百分比。"
        "值越大表示波动越剧烈，便于不同价格标的间比较。"
    )
    formula: str = "ATR_N / close"
    data_requirements: List[str] = ["high", "low", "close"]
    value_range: Tuple[float, float] = (0.0, 0.2)
    higher_is_better: bool = False

    def __init__(self, period: int = 14):
        self.period: int = period

    def _compute_tr(self, df: pd.DataFrame) -> pd.Series:
        """计算 True Range"""
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = df["close"].astype(float).shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 ATR 百分比

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            ATR 百分比序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        tr = self._compute_tr(df)
        atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        atr_pct = atr / close.replace(0, np.nan)
        return atr_pct.rename(self.code)


# =========================================================================
# 4. 下行波动率因子
# =========================================================================
@register_factor
class DownsideVolatilityFactor(FactorBase):
    """下行波动率因子

    只计算负收益的标准差（年化），衡量下行风险。
    相比总波动率，下行波动率更关注亏损侧的波动。

    公式：``down_vol = std(min(daily_ret, 0), N) * sqrt(252)``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "下行波动率"
    code: str = "downside_vol"
    category: str = "volatility"
    description: str = (
        "只计算负收益的标准差并年化，衡量下行风险。"
        "值越大表示下跌时波动越剧烈。"
    )
    formula: str = "std(min(daily_ret, 0), N) * sqrt(252)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 0.8)
    higher_is_better: bool = False

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算下行波动率

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            年化下行波动率序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        daily_ret = close.pct_change()
        downside_ret = daily_ret.where(daily_ret < 0, 0.0)
        down_vol = downside_ret.rolling(
            window=period, min_periods=max(1, period // 2)
        ).std()
        down_vol_annual = down_vol * np.sqrt(252)
        return down_vol_annual.rename(self.code)


# =========================================================================
# 5. 最大回撤因子
# =========================================================================
@register_factor
class MaxDrawdownNFactor(FactorBase):
    """近 N 日最大回撤因子

    计算过去 N 个交易日内的最大回撤，衡量区间内的最大亏损幅度。
    最大回撤 = (区间峰值 - 谷值) / 区间峰值，结果为负值。

    公式：``max_dd_N = min( (close - cummax_close) / cummax_close, N )``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "N日最大回撤"
    code: str = "max_dd_n"
    category: str = "volatility"
    description: str = (
        "过去 N 个交易日内的最大回撤，衡量区间最大亏损幅度。"
        "值为负，绝对值越大表示回撤越深。"
    )
    formula: str = "min( (close - cummax(close)) / cummax(close), N )"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.0)
    higher_is_better: bool = True  # 越接近 0 越好（回撤越小）

    def __init__(self, period: int = 20):
        self.period: int = period
        if period != 20:
            self.name = f"{period}日最大回撤"
            self.code = f"max_dd_{period}"

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 N 日最大回撤

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            最大回撤序列（负值）。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)

        # 滚动窗口内的累计最高
        rolling_max = close.rolling(window=period, min_periods=1).max()
        # 每日回撤
        drawdown = (close - rolling_max) / rolling_max.replace(0, np.nan)
        # 滚动窗口内的最大回撤（最小值）
        max_dd = drawdown.rolling(window=period, min_periods=1).min()
        return max_dd.rename(self.code)


@register_factor
class MaxDrawdown20Factor(MaxDrawdownNFactor):
    """20日最大回撤因子"""

    name: str = "20日最大回撤"
    code: str = "max_dd_20"
    category: str = "volatility"
    description: str = "过去 20 个交易日内的最大回撤。"
    formula: str = "min( (close - cummax(close)) / cummax(close), 20 )"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.3, 0.0)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=20)
        self.name = "20日最大回撤"
        self.code = "max_dd_20"


@register_factor
class MaxDrawdown60Factor(MaxDrawdownNFactor):
    """60日最大回撤因子"""

    name: str = "60日最大回撤"
    code: str = "max_dd_60"
    category: str = "volatility"
    description: str = "过去 60 个交易日内的最大回撤。"
    formula: str = "min( (close - cummax(close)) / cummax(close), 60 )"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.0)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=60)
        self.name = "60日最大回撤"
        self.code = "max_dd_60"


# =========================================================================
# 6. 波动率变化率因子
# =========================================================================
@register_factor
class VolatilityChangeFactor(FactorBase):
    """波动率变化率因子

    衡量波动率的变化：当前 N 日波动率除以前 N 日波动率再减 1。
    正值表示波动率在上升，负值表示波动率在下降。

    公式：``vol_change = vol(current_N) / vol(prev_N) - 1``

    Parameters
    ----------
    period : int, default 20
        波动率计算周期。
    """

    name: str = "波动率变化率"
    code: str = "vol_change"
    category: str = "volatility"
    description: str = (
        "当前 N 日波动率除以前 N 日波动率再减 1，衡量波动率变化。"
        "正值表示波动率上升，负值表示波动率下降。"
    )
    formula: str = "vol(current_N) / vol(prev_N) - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.8, 2.0)
    higher_is_better: bool = False

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算波动率变化率

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            波动率变化率序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        daily_ret = close.pct_change()
        vol = daily_ret.rolling(window=period, min_periods=max(1, period // 2)).std()
        prev_vol = vol.shift(period)
        vol_change = vol / prev_vol.replace(0, np.nan) - 1.0
        return vol_change.rename(self.code)


# =========================================================================
# 7. 真实波幅均值因子
# =========================================================================
@register_factor
class TrueRangeMeanFactor(FactorBase):
    """真实波幅均值因子

    真实波幅（TR）的 N 日均值除以收盘价，衡量平均波动幅度的相对水平。
    与 ATR 类似，但使用简单移动平均而非 Wilder 平滑。

    公式：``tr_mean = mean(TR, N) / close``

    Parameters
    ----------
    period : int, default 14
        计算周期。
    """

    name: str = "真实波幅均值"
    code: str = "tr_mean"
    category: str = "volatility"
    description: str = (
        "真实波幅（TR）的 N 日简单均值除以收盘价。"
        "衡量平均波动幅度的相对水平。"
    )
    formula: str = "mean(TR, N) / close"
    data_requirements: List[str] = ["high", "low", "close"]
    value_range: Tuple[float, float] = (0.0, 0.2)
    higher_is_better: bool = False

    def __init__(self, period: int = 14):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算真实波幅均值

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            真实波幅均值（相对收盘价）序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        tr_mean = tr.rolling(window=period, min_periods=max(1, period // 2)).mean()
        tr_pct = tr_mean / close.replace(0, np.nan)
        return tr_pct.rename(self.code)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("volatility_test")

    from analysis.factors.factor_base import FactorRegistry

    # 手动注册（直接运行本文件时）
    if FactorRegistry.count() == 0:
        for cls in [
            VolatilityNFactor, Volatility5Factor, Volatility10Factor,
            Volatility20Factor, Volatility60Factor,
            ATRPercentFactor, DownsideVolatilityFactor,
            MaxDrawdownNFactor, MaxDrawdown20Factor, MaxDrawdown60Factor,
            VolatilityChangeFactor, TrueRangeMeanFactor,
        ]:
            FactorRegistry.register(cls)

    log.info(f"已注册波动率因子数量: {FactorRegistry.count()}")
    for f in FactorRegistry.list_all():
        log.info(f"  - {f['code']}: {f['name']}")

    # ---- 合成数据 ----
    np.random.seed(42)
    n = 252
    returns = np.random.randn(n) * 0.015 + 0.001
    close = np.cumprod(1 + returns) * 10
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close * (1 + np.random.randn(n) * 0.003),
        "high": close * (1 + np.abs(np.random.randn(n)) * 0.008),
        "low": close * (1 - np.abs(np.random.randn(n)) * 0.008),
        "close": close,
        "volume": np.random.randint(1e6, 1e7, n),
        "amount": np.random.randint(1e7, 1e8, n),
    })
    log.info(f"合成数据: {len(df)} 条, 收盘价范围 [{close.min():.2f}, {close.max():.2f}]")

    # ---- 各周期波动率 ----
    log.info("\n[各周期波动率]")
    for cls in [Volatility5Factor, Volatility10Factor, Volatility20Factor, Volatility60Factor]:
        f = cls()
        s = f.compute(df)
        log.info(f"  {f.code}: 最新值={f.current_value(df):.4%}, 非空={s.dropna().shape[0]}")
        assert len(s) == len(df), f"{f.code} 长度应一致"
        assert (s.dropna() >= 0).all(), f"{f.code} 波动率不应为负"

    # ---- ATR 百分比 ----
    log.info("\n[ATRPercent]")
    atr_factor = ATRPercentFactor(period=14)
    atr_series = atr_factor.compute(df)
    log.info(f"  最新值: {atr_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {atr_series.dropna().shape[0]}")
    assert len(atr_series) == len(df), "长度应一致"
    assert (atr_series.dropna() >= 0).all(), "ATR 百分比不应为负"

    # ---- 下行波动率 ----
    log.info("\n[DownsideVolatility]")
    down_factor = DownsideVolatilityFactor(period=20)
    down_series = down_factor.compute(df)
    log.info(f"  最新值: {down_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {down_series.dropna().shape[0]}")
    assert len(down_series) == len(df), "长度应一致"
    assert (down_series.dropna() >= 0).all(), "下行波动率不应为负"

    # ---- 最大回撤 ----
    log.info("\n[MaxDrawdown]")
    for cls in [MaxDrawdown20Factor, MaxDrawdown60Factor]:
        f = cls()
        s = f.compute(df)
        log.info(f"  {f.code}: 最新值={f.current_value(df):.4%}, 非空={s.dropna().shape[0]}")
        assert len(s) == len(df), f"{f.code} 长度应一致"
        assert (s.dropna() <= 0).all(), f"{f.code} 最大回撤应 <= 0"

    # ---- 波动率变化率 ----
    log.info("\n[VolatilityChange]")
    vc_factor = VolatilityChangeFactor(period=20)
    vc_series = vc_factor.compute(df)
    log.info(f"  最新值: {vc_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {vc_series.dropna().shape[0]}")
    assert len(vc_series) == len(df), "长度应一致"

    # ---- 真实波幅均值 ----
    log.info("\n[TrueRangeMean]")
    tr_factor = TrueRangeMeanFactor(period=14)
    tr_series = tr_factor.compute(df)
    log.info(f"  最新值: {tr_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {tr_series.dropna().shape[0]}")
    assert len(tr_series) == len(df), "长度应一致"
    assert (tr_series.dropna() >= 0).all(), "真实波幅均值不应为负"

    # ---- 注册表 ----
    vol_list = FactorRegistry.list_by_category("volatility")
    log.info(f"\nvolatility 类别因子数: {len(vol_list)}")
    assert len(vol_list) >= 12, f"波动率因子应不少于 12 个，实际 {len(vol_list)}"

    log.info("\n=== volatility.py 冒烟测试通过 ===")
