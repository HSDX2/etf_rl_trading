"""成交量/资金流类因子

实现常用的成交量（Volume）和资金流（Money Flow）因子，
用于衡量量能变化、资金流向和量价配合程度。

因子列表
--------
- **VolumeRatioFactor**：量比（当日成交量 / 5日均量）
- **VolumeMA20RatioFactor**：成交量 / 20日均量
- **VolumePriceCorrFactor**：量价相关性（20日收益率与成交量变化的相关系数）
- **OBVTrendFactor**：OBV 趋势（OBV 的 20 日斜率 / OBV 均值）
- **CMFFactor**：CMF 资金流量（20 日 Chaikin Money Flow）
- **WilliamsADFactor**：威廉累积派发指标趋势
- **VolumeZScoreFactor**：成交量 Z-Score（20 日）
- **TurnoverEstimateFactor**：换手率估算（成交量 / 流通股本估算）
- **FlowScoreFactor**：资金流向评分（0-10 分）
- **VolumeDivergenceFactor**：量价背离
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
# 1. 量比因子
# =========================================================================
@register_factor
class VolumeRatioFactor(FactorBase):
    """量比因子

    当日成交量与过去 N 日平均成交量的比值，衡量量能的相对放大/萎缩程度。
    值大于 1 表示放量，小于 1 表示缩量。

    公式：``vol_ratio = volume_t / mean(volume, N)``

    Parameters
    ----------
    period : int, default 5
        均量计算周期。
    """

    name: str = "量比"
    code: str = "volume_ratio"
    category: str = "volume"
    description: str = (
        "当日成交量与过去 N 日均量的比值。"
        "大于 1 表示放量，小于 1 表示缩量。"
    )
    formula: str = "volume_t / mean(volume, N)"
    data_requirements: List[str] = ["volume"]
    value_range: Tuple[float, float] = (0.0, 5.0)
    higher_is_better: bool = True  # 放量上涨通常更好

    def __init__(self, period: int = 5):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算量比

        Parameters
        ----------
        df : DataFrame
            需含 ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            量比序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        volume = df["volume"].astype(float)
        vol_ma = volume.rolling(window=period, min_periods=max(1, period // 2)).mean()
        ratio = volume / vol_ma.replace(0, np.nan)
        return ratio.rename(self.code)


# =========================================================================
# 2. 成交量 / 20 日均量
# =========================================================================
@register_factor
class VolumeMA20RatioFactor(FactorBase):
    """成交量/20日均量因子

    当日成交量与 20 日均量的比值，衡量中期量能变化。

    公式：``vol_ma20_ratio = volume / MA(volume, 20)``
    """

    name: str = "成交量20日均量比"
    code: str = "vol_ma20_ratio"
    category: str = "volume"
    description: str = "当日成交量与 20 日均量的比值，衡量中期量能变化。"
    formula: str = "volume / MA(volume, 20)"
    data_requirements: List[str] = ["volume"]
    value_range: Tuple[float, float] = (0.0, 5.0)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        volume = df["volume"].astype(float)
        vol_ma = volume.rolling(window=20, min_periods=10).mean()
        ratio = volume / vol_ma.replace(0, np.nan)
        return ratio.rename(self.code)


# =========================================================================
# 3. 量价相关性因子
# =========================================================================
@register_factor
class VolumePriceCorrFactor(FactorBase):
    """量价相关性因子

    计算过去 N 日收益率与成交量变化率的相关系数，衡量量价配合程度。
    正值表示价涨量增（健康上涨），负值表示量价背离。

    公式：``corr = corr(daily_ret, volume_change, N)``

    Parameters
    ----------
    period : int, default 20
        计算周期。
    """

    name: str = "量价相关性"
    code: str = "vol_price_corr"
    category: str = "volume"
    description: str = (
        "过去 N 日收益率与成交量变化率的相关系数。"
        "正值表示价涨量增（健康），负值表示量价背离。"
    )
    formula: str = "corr(daily_ret, pct_change(volume), N)"
    data_requirements: List[str] = ["close", "volume"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算量价相关性

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 和 ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            相关系数序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        daily_ret = close.pct_change()
        vol_change = volume.pct_change()

        corr = daily_ret.rolling(window=period, min_periods=max(5, period // 2)).corr(
            vol_change
        )
        return corr.rename(self.code)


# =========================================================================
# 4. OBV 趋势因子
# =========================================================================
@register_factor
class OBVTrendFactor(FactorBase):
    """OBV 趋势因子

    衡量 OBV（能量潮）的趋势强度：OBV 的 N 日线性回归斜率除以 OBV 均值。
    正值表示 OBV 上升（资金流入），负值表示下降（资金流出）。

    公式：``obv_trend = slope(OBV, N) / mean(OBV, N)``

    Parameters
    ----------
    period : int, default 20
        计算周期。
    """

    name: str = "OBV趋势"
    code: str = "obv_trend"
    category: str = "volume"
    description: str = (
        "OBV 的 N 日斜率除以 OBV 均值，衡量 OBV 趋势强度。"
        "正值表示资金流入，负值表示资金流出。"
    )
    formula: str = "slope(OBV, N) / mean(OBV, N)"
    data_requirements: List[str] = ["close", "volume"]
    value_range: Tuple[float, float] = (-0.5, 0.5)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def _compute_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """计算 OBV"""
        sign = np.sign(close.diff().fillna(0.0))
        obv = (sign * volume).cumsum()
        return obv

    def _rolling_slope(self, series: pd.Series, window: int) -> pd.Series:
        """滚动窗口线性回归斜率"""
        def slope_func(x):
            if len(x) < 3:
                return np.nan
            t = np.arange(len(x))
            return np.polyfit(t, x, 1)[0]

        return series.rolling(window=window, min_periods=max(5, window // 2)).apply(
            slope_func, raw=True
        )

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 OBV 趋势

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 和 ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            OBV 趋势序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        obv = self._compute_obv(close, volume)
        slope = self._rolling_slope(obv, period)
        obv_mean = obv.rolling(window=period, min_periods=max(5, period // 2)).mean()

        trend = slope / obv_mean.replace(0, np.nan)
        return trend.rename(self.code)


# =========================================================================
# 5. CMF 资金流量因子
# =========================================================================
@register_factor
class CMFFactor(FactorBase):
    """CMF 资金流量因子

    Chaikin Money Flow（佳庆资金流量），衡量过去 N 日的资金流入流出情况。
    正值表示资金净流入，负值表示净流出。

    公式：``CMF = sum( MFM * volume, N ) / sum( volume, N )``
    其中 ``MFM = ((close - low) - (high - close)) / (high - low)``

    Parameters
    ----------
    period : int, default 20
        计算周期。
    """

    name: str = "CMF资金流量"
    code: str = "cmf"
    category: str = "volume"
    description: str = (
        "Chaikin Money Flow，衡量过去 N 日资金流入流出。"
        "正值表示净流入，负值表示净流出。"
    )
    formula: str = "sum( MFM * volume, N ) / sum( volume, N )"
    data_requirements: List[str] = ["high", "low", "close", "volume"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 CMF

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` / ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            CMF 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        hl_range = (high - low).replace(0, np.nan)
        mfm = ((close - low) - (high - close)) / hl_range
        mfm = mfm.fillna(0.0)
        mfv = mfm * volume

        cmf = (
            mfv.rolling(window=period, min_periods=max(5, period // 2)).sum()
            / volume.rolling(window=period, min_periods=max(5, period // 2)).sum()
        )
        return cmf.rename(self.code)


# =========================================================================
# 6. 威廉累积派发指标趋势因子
# =========================================================================
@register_factor
class WilliamsADFactor(FactorBase):
    """威廉累积派发指标趋势因子

    Williams Accumulation/Distribution 的趋势强度。
    正值表示累积（买入压力），负值表示派发（卖出压力）。

    公式：``A/D = sum( (close - open) / (high - low) * volume )``
    趋势 = A/D 的 N 日斜率 / A/D 均值的绝对值

    Parameters
    ----------
    period : int, default 20
        计算周期。
    """

    name: str = "威廉AD趋势"
    code: str = "williams_ad_trend"
    category: str = "volume"
    description: str = (
        "Williams A/D 指标的趋势强度。"
        "正值表示累积（买入压力），负值表示派发（卖出压力）。"
    )
    formula: str = "slope(A/D, N) / abs(mean(A/D, N))"
    data_requirements: List[str] = ["open", "high", "low", "close", "volume"]
    value_range: Tuple[float, float] = (-0.5, 0.5)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def _compute_ad(self, df: pd.DataFrame) -> pd.Series:
        """计算 Williams A/D"""
        open_ = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        hl_range = (high - low).replace(0, np.nan)
        ad_single = (close - open_) / hl_range * volume
        ad_single = ad_single.fillna(0.0)
        ad = ad_single.cumsum()
        return ad

    def _rolling_slope(self, series: pd.Series, window: int) -> pd.Series:
        def slope_func(x):
            if len(x) < 3:
                return np.nan
            t = np.arange(len(x))
            return np.polyfit(t, x, 1)[0]

        return series.rolling(window=window, min_periods=max(5, window // 2)).apply(
            slope_func, raw=True
        )

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算威廉 A/D 趋势

        Parameters
        ----------
        df : DataFrame
            需含 ``open`` / ``high`` / ``low`` / ``close`` / ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            A/D 趋势序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        ad = self._compute_ad(df)
        slope = self._rolling_slope(ad, period)
        ad_mean_abs = ad.rolling(
            window=period, min_periods=max(5, period // 2)
        ).mean().abs()

        trend = slope / ad_mean_abs.replace(0, np.nan)
        return trend.rename(self.code)


# =========================================================================
# 7. 成交量 Z-Score 因子
# =========================================================================
@register_factor
class VolumeZScoreFactor(FactorBase):
    """成交量 Z-Score 因子

    成交量的 N 日 Z-Score 标准化值，衡量当前成交量偏离均值的标准差倍数。
    正值表示放量，负值表示缩量。

    公式：``vol_zscore = (volume - mean(volume, N)) / std(volume, N)``

    Parameters
    ----------
    period : int, default 20
        计算周期。
    """

    name: str = "成交量Z-Score"
    code: str = "vol_zscore"
    category: str = "volume"
    description: str = (
        "成交量的 N 日 Z-Score，衡量偏离均值的标准差倍数。"
        "正值表示放量，负值表示缩量。"
    )
    formula: str = "(volume - mean(volume, N)) / std(volume, N)"
    data_requirements: List[str] = ["volume"]
    value_range: Tuple[float, float] = (-3.0, 3.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算成交量 Z-Score

        Parameters
        ----------
        df : DataFrame
            需含 ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            Z-Score 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        volume = df["volume"].astype(float)
        vol_mean = volume.rolling(window=period, min_periods=max(5, period // 2)).mean()
        vol_std = volume.rolling(window=period, min_periods=max(5, period // 2)).std()
        zscore = (volume - vol_mean) / vol_std.replace(0, np.nan)
        return zscore.rename(self.code)


# =========================================================================
# 8. 换手率估算因子
# =========================================================================
@register_factor
class TurnoverEstimateFactor(FactorBase):
    """换手率估算因子

    估算换手率：成交量 / 流通股本估算。
    流通股本用历史成交量均值的倍数估算（默认 250 日均量 * 100）。

    公式：``turnover = volume / float_shares_est``

    Parameters
    ----------
    est_period : int, default 250
        用于估算流通股本的历史周期。
    multiplier : float, default 100.0
        日均量倍数，用于估算流通股本。
    """

    name: str = "换手率估算"
    code: str = "turnover_est"
    category: str = "volume"
    description: str = (
        "估算换手率：成交量 / 流通股本估算值。"
        "流通股本用历史均量的倍数近似。"
    )
    formula: str = "volume / (mean(volume, est_period) * multiplier)"
    data_requirements: List[str] = ["volume"]
    value_range: Tuple[float, float] = (0.0, 0.2)
    higher_is_better: bool = True

    def __init__(self, est_period: int = 250, multiplier: float = 100.0):
        self.est_period: int = est_period
        self.multiplier: float = multiplier

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算换手率估算

        Parameters
        ----------
        df : DataFrame
            需含 ``volume`` 列。
        **kwargs
            - ``est_period``: 覆盖估算周期。
            - ``multiplier``: 覆盖倍数。
            - ``float_shares``: 直接传入流通股本（股数），
              传入后使用精确值计算。

        Returns
        -------
        pd.Series
            换手率估算序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        volume = df["volume"].astype(float)
        float_shares = kwargs.get("float_shares", None)

        if float_shares is not None and float_shares > 0:
            turnover = volume / float_shares
            return turnover.rename(self.code)

        est_period = kwargs.get("est_period", self.est_period)
        multiplier = kwargs.get("multiplier", self.multiplier)

        # 用扩展窗口均值估算流通股本（更稳定）
        expanding_mean = volume.expanding(min_periods=min(20, len(volume))).mean()
        float_est = expanding_mean * multiplier
        turnover = volume / float_est.replace(0, np.nan)
        return turnover.rename(self.code)


# =========================================================================
# 9. 资金流向评分因子
# =========================================================================
@register_factor
class FlowScoreFactor(FactorBase):
    """资金流向评分因子

    综合 OBV、CMF、量价配合等维度，输出 0-10 分的资金流向评分。
    分数越高表示资金流入越强。

    评分维度：
    1. CMF 方向和强度（3 分）
    2. OBV 趋势（3 分）
    3. 量价配合（2 分）
    4. 量能水平（2 分）
    """

    name: str = "资金流向评分"
    code: str = "flow_score"
    category: str = "volume"
    description: str = (
        "综合 OBV、CMF、量价配合等维度的 0-10 分资金流向评分。"
        "分数越高表示资金流入越强。"
    )
    formula: str = "加权评分：CMF(3) + OBV趋势(3) + 量价相关(2) + 量比(2)"
    data_requirements: List[str] = ["open", "high", "low", "close", "volume"]
    value_range: Tuple[float, float] = (0.0, 10.0)
    higher_is_better: bool = True

    def _score_cmf(self, df: pd.DataFrame, period: int) -> pd.Series:
        """CMF 评分（0-3 分）"""
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        hl_range = (high - low).replace(0, np.nan)
        mfm = ((close - low) - (high - close)) / hl_range
        mfm = mfm.fillna(0.0)
        mfv = mfm * volume
        cmf = (
            mfv.rolling(window=period, min_periods=max(5, period // 2)).sum()
            / volume.rolling(window=period, min_periods=max(5, period // 2)).sum()
        )
        # CMF 范围 [-1, 1]，映射到 [0, 3]
        score = ((cmf + 1.0) / 2.0) * 3.0
        return score.clip(0.0, 3.0)

    def _score_obv_trend(self, df: pd.DataFrame, period: int) -> pd.Series:
        """OBV 趋势评分（0-3 分）"""
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        sign = np.sign(close.diff().fillna(0.0))
        obv = (sign * volume).cumsum()

        def slope_func(x):
            if len(x) < 3:
                return np.nan
            t = np.arange(len(x))
            return np.polyfit(t, x, 1)[0]

        slope = obv.rolling(window=period, min_periods=max(5, period // 2)).apply(
            slope_func, raw=True
        )
        obv_std = obv.rolling(window=period, min_periods=max(5, period // 2)).std()
        norm_slope = slope / obv_std.replace(0, np.nan)

        # 归一化到 [0, 3]，假设斜率/标准差在 [-0.5, 0.5] 范围内
        score = ((norm_slope + 0.5) / 1.0) * 3.0
        return score.clip(0.0, 3.0)

    def _score_vol_price(self, df: pd.DataFrame, period: int) -> pd.Series:
        """量价配合评分（0-2 分）"""
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        daily_ret = close.pct_change()
        vol_change = volume.pct_change()
        corr = daily_ret.rolling(
            window=period, min_periods=max(5, period // 2)
        ).corr(vol_change)
        # corr 范围 [-1, 1]，映射到 [0, 2]
        score = ((corr + 1.0) / 2.0) * 2.0
        return score.clip(0.0, 2.0)

    def _score_volume_level(self, df: pd.DataFrame, period: int) -> pd.Series:
        """量能水平评分（0-2 分）"""
        volume = df["volume"].astype(float)
        vol_ma = volume.rolling(window=period, min_periods=max(5, period // 2)).mean()
        vol_std = volume.rolling(window=period, min_periods=max(5, period // 2)).std()
        zscore = (volume - vol_ma) / vol_std.replace(0, np.nan)
        # Z-Score 范围 [-2, 2] 映射到 [0, 2]
        score = ((zscore + 2.0) / 4.0) * 2.0
        return score.clip(0.0, 2.0)

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算资金流向评分

        Parameters
        ----------
        df : DataFrame
            需含 ``open`` / ``high`` / ``low`` / ``close`` / ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期（默认 20）。

        Returns
        -------
        pd.Series
            0-10 分的资金流向评分序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", 20)

        s_cmf = self._score_cmf(df, period)
        s_obv = self._score_obv_trend(df, period)
        s_vp = self._score_vol_price(df, period)
        s_vol = self._score_volume_level(df, period)

        total = s_cmf + s_obv + s_vp + s_vol
        return total.clip(0.0, 10.0).rename(self.code)


# =========================================================================
# 10. 量价背离因子
# =========================================================================
@register_factor
class VolumeDivergenceFactor(FactorBase):
    """量价背离因子

    检测价格与成交量的背离：
    - 价格创新高但成交量未创新高 → -1（顶背离，看跌）
    - 价格创新低但成交量未创新低 → 1（底背离，看涨）
    - 无背离 → 0

    公式：基于 N 日滚动窗口的价格和成交量新高/新低判断。

    Parameters
    ----------
    period : int, default 20
        检测窗口。
    """

    name: str = "量价背离"
    code: str = "vol_divergence"
    category: str = "volume"
    description: str = (
        "检测量价背离：-1 表示顶背离（价新高量不新高，看跌），"
        "1 表示底背离（价新低量不新低，看涨），0 表示无背离。"
    )
    formula: str = "基于 N 日滚动窗口的价格/成交量新高新低判断"
    data_requirements: List[str] = ["close", "volume"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True  # 底背离为正，看涨

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算量价背离

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 和 ``volume`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认窗口。

        Returns
        -------
        pd.Series
            背离信号序列（-1 / 0 / 1）。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        # 滚动窗口内的最高/最低
        close_high = close.rolling(window=period, min_periods=period).max()
        close_low = close.rolling(window=period, min_periods=period).min()
        vol_high = volume.rolling(window=period, min_periods=period).max()
        vol_low = volume.rolling(window=period, min_periods=period).min()

        # 价格创新高
        price_new_high = close == close_high
        # 成交量未创新高
        vol_not_new_high = volume < vol_high
        # 顶背离：价新高 + 量不新高
        top_div = price_new_high & vol_not_new_high

        # 价格创新低
        price_new_low = close == close_low
        # 成交量未创新低
        vol_not_new_low = volume > vol_low
        # 底背离：价新低 + 量不新低
        bottom_div = price_new_low & vol_not_new_low

        divergence = pd.Series(0.0, index=df.index)
        divergence[top_div] = -1.0
        divergence[bottom_div] = 1.0
        return divergence.rename(self.code)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("volume_flow_test")

    from analysis.factors.factor_base import FactorRegistry

    if FactorRegistry.count() == 0:
        for cls in [
            VolumeRatioFactor, VolumeMA20RatioFactor, VolumePriceCorrFactor,
            OBVTrendFactor, CMFFactor, WilliamsADFactor,
            VolumeZScoreFactor, TurnoverEstimateFactor,
            FlowScoreFactor, VolumeDivergenceFactor,
        ]:
            FactorRegistry.register(cls)

    log.info(f"已注册成交量/资金流因子数量: {FactorRegistry.count()}")
    for f in FactorRegistry.list_all():
        log.info(f"  - {f['code']}: {f['name']}")

    # ---- 合成数据 ----
    np.random.seed(42)
    n = 252
    returns = np.random.randn(n) * 0.012 + 0.001
    close = np.cumprod(1 + returns) * 10
    # 成交量带趋势和噪声
    base_vol = 5e6
    volume = base_vol * (1 + np.cumsum(np.random.randn(n) * 0.02) + np.random.randn(n) * 0.1)
    volume = np.abs(volume)
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close * (1 + np.random.randn(n) * 0.003),
        "high": close * (1 + np.abs(np.random.randn(n)) * 0.008),
        "low": close * (1 - np.abs(np.random.randn(n)) * 0.008),
        "close": close,
        "volume": volume,
        "amount": volume * close,
    })
    log.info(f"合成数据: {len(df)} 条")

    # ---- 量比 ----
    log.info("\n[VolumeRatio]")
    vr_factor = VolumeRatioFactor(period=5)
    vr_series = vr_factor.compute(df)
    log.info(f"  最新值: {vr_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {vr_series.dropna().shape[0]}")
    assert len(vr_series) == len(df), "长度应一致"

    # ---- 成交量/20日均量 ----
    log.info("\n[VolumeMA20Ratio]")
    vma_factor = VolumeMA20RatioFactor()
    vma_series = vma_factor.compute(df)
    log.info(f"  最新值: {vma_factor.current_value(df):.4f}")
    assert len(vma_series) == len(df), "长度应一致"

    # ---- 量价相关性 ----
    log.info("\n[VolumePriceCorr]")
    vpc_factor = VolumePriceCorrFactor(period=20)
    vpc_series = vpc_factor.compute(df)
    log.info(f"  最新值: {vpc_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {vpc_series.dropna().shape[0]}")
    assert len(vpc_series) == len(df), "长度应一致"

    # ---- OBV 趋势 ----
    log.info("\n[OBVTrend]")
    obv_factor = OBVTrendFactor(period=20)
    obv_series = obv_factor.compute(df)
    log.info(f"  最新值: {obv_factor.current_value(df):.6f}")
    log.info(f"  非空值数: {obv_series.dropna().shape[0]}")
    assert len(obv_series) == len(df), "长度应一致"

    # ---- CMF ----
    log.info("\n[CMF]")
    cmf_factor = CMFFactor(period=20)
    cmf_series = cmf_factor.compute(df)
    log.info(f"  最新值: {cmf_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {cmf_series.dropna().shape[0]}")
    assert len(cmf_series) == len(df), "长度应一致"
    assert cmf_series.dropna().between(-1, 1).all(), "CMF 应在 [-1, 1] 内"

    # ---- 威廉 A/D 趋势 ----
    log.info("\n[WilliamsADTrend]")
    ad_factor = WilliamsADFactor(period=20)
    ad_series = ad_factor.compute(df)
    log.info(f"  最新值: {ad_factor.current_value(df):.6f}")
    log.info(f"  非空值数: {ad_series.dropna().shape[0]}")
    assert len(ad_series) == len(df), "长度应一致"

    # ---- 成交量 Z-Score ----
    log.info("\n[VolumeZScore]")
    vz_factor = VolumeZScoreFactor(period=20)
    vz_series = vz_factor.compute(df)
    log.info(f"  最新值: {vz_factor.current_value(df):.4f}")
    assert len(vz_series) == len(df), "长度应一致"

    # ---- 换手率估算 ----
    log.info("\n[TurnoverEstimate]")
    to_factor = TurnoverEstimateFactor()
    to_series = to_factor.compute(df)
    log.info(f"  最新值: {to_factor.current_value(df):.4%}")
    assert len(to_series) == len(df), "长度应一致"
    # 传入流通股本
    to_series2 = to_factor.compute(df, float_shares=1e9)
    log.info(f"  传入股本后最新值: {to_series2.iloc[-1]:.4%}")
    assert len(to_series2) == len(df), "长度应一致"

    # ---- 资金流向评分 ----
    log.info("\n[FlowScore]")
    fs_factor = FlowScoreFactor()
    fs_series = fs_factor.compute(df)
    log.info(f"  最新值: {fs_factor.current_value(df):.2f}")
    log.info(f"  非空值数: {fs_series.dropna().shape[0]}")
    assert len(fs_series) == len(df), "长度应一致"
    assert fs_series.dropna().between(0, 10).all(), "评分应在 [0, 10] 内"

    # ---- 量价背离 ----
    log.info("\n[VolumeDivergence]")
    vd_factor = VolumeDivergenceFactor(period=20)
    vd_series = vd_factor.compute(df)
    log.info(f"  最新值: {vd_factor.current_value(df):.0f}")
    log.info(f"  顶背离次数: {(vd_series == -1).sum()}")
    log.info(f"  底背离次数: {(vd_series == 1).sum()}")
    assert len(vd_series) == len(df), "长度应一致"

    # ---- 注册表 ----
    vol_list = FactorRegistry.list_by_category("volume")
    log.info(f"\nvolume 类别因子数: {len(vol_list)}")
    assert len(vol_list) >= 10, f"成交量因子应不少于 10 个，实际 {len(vol_list)}"

    log.info("\n=== volume_flow.py 冒烟测试通过 ===")
