"""趋势类因子

实现常用的趋势（Trend）因子，用于判断价格趋势的方向、强度和持续时间。

因子列表
--------
- **MACDFactor**：MACD 柱状图值（DIF - DEA）
- **RSIFactor**：RSI 因子
- **BollingerPositionFactor**：布林带位置 %b
- **ADXFactor**：ADX 趋势强度（14 日）
- **CCIFactor**：CCI 顺势指标（20 日）
- **MAAlignmentFactor**：均线排列评分
- **TrendDurationFactor**：趋势持续天数
- **SARFactor**：抛物线 SAR 位置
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
# 1. MACD 因子
# =========================================================================
@register_factor
class MACDFactor(FactorBase):
    """MACD 因子

    计算 MACD 柱状图值（DIF - DEA）。
    - DIF = EMA12 - EMA26
    - DEA = EMA9 of DIF
    - MACD = 2 * (DIF - DEA) （柱状图）

    正值表示多头趋势，负值表示空头趋势。

    Parameters
    ----------
    fast : int, default 12
        快线 EMA 周期。
    slow : int, default 26
        慢线 EMA 周期。
    signal : int, default 9
        信号线 EMA 周期。
    """

    name: str = "MACD柱状图"
    code: str = "macd"
    category: str = "trend"
    description: str = (
        "MACD 柱状图值（2*(DIF-DEA)）。"
        "正值表示多头趋势，负值表示空头趋势，绝对值越大趋势越强。"
    )
    formula: str = "MACD = 2 * (EMA12 - EMA26 - EMA9(EMA12-EMA26))"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.fast: int = fast
        self.slow: int = slow
        self.signal: int = signal

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 MACD 柱状图

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``fast`` / ``slow`` / ``signal`` 覆盖默认参数。

        Returns
        -------
        pd.Series
            MACD 柱状图序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        fast = kwargs.get("fast", self.fast)
        slow = kwargs.get("slow", self.slow)
        signal = kwargs.get("signal", self.signal)

        close = df["close"].astype(float)
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        dif = ema_fast - ema_slow
        dea = dif.ewm(span=signal, adjust=False).mean()
        macd = 2 * (dif - dea)
        return macd.rename(self.code)


# =========================================================================
# 2. RSI 因子
# =========================================================================
@register_factor
class RSIFactor(FactorBase):
    """RSI 因子

    相对强弱指数（Relative Strength Index），衡量价格涨跌的相对强度。
    范围 0-100，通常 >70 为超买，<30 为超卖。

    公式：``RSI = 100 - 100 / (1 + RS)``
    其中 ``RS = avg_gain / avg_loss``（Wilder 平滑）

    Parameters
    ----------
    period : int, default 14
        RSI 计算周期。
    """

    name: str = "RSI"
    code: str = "rsi"
    category: str = "trend"
    description: str = (
        "相对强弱指数，范围 0-100。"
        ">70 超买，<30 超卖，50 为多空平衡点。"
    )
    formula: str = "RSI = 100 - 100 / (1 + avg_gain / avg_loss)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 100.0)
    higher_is_better: bool = True  # 作为趋势因子，高值偏强

    def __init__(self, period: int = 14):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 RSI

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            RSI 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        delta = close.diff()

        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - 100.0 / (1.0 + rs)
        # 当 avg_loss 为 0 时，RSI = 100
        rsi = rsi.fillna(100.0)
        return rsi.rename(self.code)


# =========================================================================
# 3. 布林带位置因子
# =========================================================================
@register_factor
class BollingerPositionFactor(FactorBase):
    """布林带位置因子

    %b 指标：当前价格在布林带中的位置。
    %b = (close - lower) / (upper - lower)
    值为 0.5 表示在中轨，>1 表示突破上轨，<0 表示跌破下轨。

    Parameters
    ----------
    period : int, default 20
        布林带中轨周期。
    num_std : float, default 2.0
        上下轨标准差倍数。
    """

    name: str = "布林带位置"
    code: str = "bollinger_position"
    category: str = "trend"
    description: str = (
        "%b 指标：当前价格在布林带中的相对位置。"
        "0.5 为中轨，>1 突破上轨，<0 跌破下轨。"
    )
    formula: str = "%b = (close - lower) / (upper - lower)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 1.5)
    higher_is_better: bool = True

    def __init__(self, period: int = 20, num_std: float = 2.0):
        self.period: int = period
        self.num_std: float = num_std

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算布林带位置

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` / ``num_std`` 覆盖默认参数。

        Returns
        -------
        pd.Series
            %b 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        num_std = kwargs.get("num_std", self.num_std)

        close = df["close"].astype(float)
        mid = close.rolling(window=period, min_periods=max(5, period // 2)).mean()
        std = close.rolling(window=period, min_periods=max(5, period // 2)).std()
        upper = mid + num_std * std
        lower = mid - num_std * std

        bandwidth = (upper - lower).replace(0, np.nan)
        position = (close - lower) / bandwidth
        return position.rename(self.code)


# =========================================================================
# 4. ADX 趋势强度因子
# =========================================================================
@register_factor
class ADXFactor(FactorBase):
    """ADX 趋势强度因子

    平均趋向指数（Average Directional Index），衡量趋势的强度（不分方向）。
    ADX > 25 表示有明显趋势，<20 表示震荡。

    计算步骤：
    1. +DM, -DM（方向移动）
    2. TR（真实波幅）
    3. +DI = 100 * EMA(+DM) / EMA(TR)
    4. -DI = 100 * EMA(-DM) / EMA(TR)
    5. DX = 100 * |+DI - -DI| / ( +DI + -DI )
    6. ADX = EMA(DX)

    Parameters
    ----------
    period : int, default 14
        ADX 计算周期。
    """

    name: str = "ADX趋势强度"
    code: str = "adx"
    category: str = "trend"
    description: str = (
        "平均趋向指数，衡量趋势强度（不分方向）。"
        ">25 有明显趋势，<20 震荡，值越大趋势越强。"
    )
    formula: str = "ADX = EMA( DX ), DX = |+DI - -DI| / (+DI + -DI) * 100"
    data_requirements: List[str] = ["high", "low", "close"]
    value_range: Tuple[float, float] = (0.0, 100.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 14):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 ADX

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            ADX 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        # 计算 +DM, -DM
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = pd.Series(0.0, index=df.index)
        minus_dm = pd.Series(0.0, index=df.index)
        plus_dm[(up_move > down_move) & (up_move > 0)] = up_move[
            (up_move > down_move) & (up_move > 0)
        ]
        minus_dm[(down_move > up_move) & (down_move > 0)] = down_move[
            (down_move > up_move) & (down_move > 0)
        ]

        # 计算 TR
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Wilder 平滑
        alpha = 1.0 / period
        tr_smooth = tr.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        plus_dm_smooth = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        minus_dm_smooth = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

        # +DI, -DI
        plus_di = 100.0 * plus_dm_smooth / tr_smooth.replace(0, np.nan)
        minus_di = 100.0 * minus_dm_smooth / tr_smooth.replace(0, np.nan)

        # DX
        di_sum = (plus_di + minus_di).replace(0, np.nan)
        dx = 100.0 * (plus_di - minus_di).abs() / di_sum

        # ADX
        adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        return adx.rename(self.code)


# =========================================================================
# 5. CCI 顺势指标因子
# =========================================================================
@register_factor
class CCIFactor(FactorBase):
    """CCI 顺势指标因子

    商品通道指数（Commodity Channel Index），衡量价格偏离其平均价格的程度。
    CCI > 100 表示超买，< -100 表示超卖。

    公式：``CCI = (TP - MA) / (0.015 * MD)``
    其中 TP = (high + low + close) / 3，MD = mean(|TP - MA|)

    Parameters
    ----------
    period : int, default 20
        CCI 计算周期。
    """

    name: str = "CCI顺势指标"
    code: str = "cci"
    category: str = "trend"
    description: str = (
        "商品通道指数，衡量价格偏离平均价格的程度。"
        ">100 超买，<-100 超卖，0 附近为中性。"
    )
    formula: str = "CCI = (TP - MA) / (0.015 * MD)"
    data_requirements: List[str] = ["high", "low", "close"]
    value_range: Tuple[float, float] = (-200.0, 200.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 CCI

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            CCI 序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        tp = (high + low + close) / 3.0
        ma = tp.rolling(window=period, min_periods=max(5, period // 2)).mean()
        md = (tp - ma).abs().rolling(
            window=period, min_periods=max(5, period // 2)
        ).mean()

        cci = (tp - ma) / (0.015 * md.replace(0, np.nan))
        return cci.rename(self.code)


# =========================================================================
# 6. 均线排列评分因子
# =========================================================================
@register_factor
class MAAlignmentFactor(FactorBase):
    """均线排列评分因子

    衡量多条均线的排列状态：
    - MA5 > MA20 > MA60 → 完全多头排列，评分 = 1
    - MA5 < MA20 < MA60 → 完全空头排列，评分 = -1
    - 中间状态按满足条件的比例插值

    Parameters
    ----------
    periods : Tuple[int, ...], default (5, 20, 60)
        均线周期列表，按从短到长排列。
    """

    name: str = "均线排列评分"
    code: str = "ma_alignment"
    category: str = "trend"
    description: str = (
        "衡量均线排列状态：1 表示完全多头排列，"
        "-1 表示完全空头排列，中间值表示部分排列。"
    )
    formula: str = "基于 MA5/MA20/MA60 的相对位置评分"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self, periods: Tuple[int, ...] = (5, 20, 60)):
        self.periods: Tuple[int, ...] = periods

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算均线排列评分

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``periods`` 覆盖默认均线周期。

        Returns
        -------
        pd.Series
            均线排列评分序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        periods = kwargs.get("periods", self.periods)
        close = df["close"].astype(float)

        # 计算各条均线
        mas = []
        for p in periods:
            ma = close.rolling(window=p, min_periods=max(1, p // 2)).mean()
            mas.append(ma)

        # 比较相邻均线：短 > 长 记 +1，短 < 长 记 -1
        n_pairs = len(mas) - 1
        if n_pairs <= 0:
            return pd.Series(0.0, index=df.index, name=self.code)

        score = pd.Series(0.0, index=df.index)
        for i in range(n_pairs):
            diff = mas[i] - mas[i + 1]
            # 正的加 1，负的减 1
            score += np.sign(diff)

        # 归一化到 [-1, 1]
        score = score / n_pairs
        return score.rename(self.code)


# =========================================================================
# 7. 趋势持续天数因子
# =========================================================================
@register_factor
class TrendDurationFactor(FactorBase):
    """趋势持续天数因子

    计算当前连续上涨或下跌的天数。
    正值表示连续上涨天数，负值表示连续下跌天数。

    公式：基于日收益率的正负，统计连续同号的天数。
    """

    name: str = "趋势持续天数"
    code: str = "trend_duration"
    category: str = "trend"
    description: str = (
        "当前连续上涨或下跌的天数。"
        "正值表示连续上涨，负值表示连续下跌，绝对值为持续天数。"
    )
    formula: str = "基于日收益率正负统计连续同号天数"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-30.0, 30.0)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算趋势持续天数

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            无额外参数。

        Returns
        -------
        pd.Series
            趋势持续天数序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        close = df["close"].astype(float)
        daily_ret = close.pct_change()
        direction = np.sign(daily_ret)  # +1 涨, -1 跌, 0 平

        # 计算连续同号天数
        duration = pd.Series(0.0, index=df.index)
        current_streak = 0
        current_dir = 0

        for i in range(len(df)):
            d = direction.iloc[i]
            if pd.isna(d) or d == 0:
                current_streak = 0
                current_dir = 0
                duration.iloc[i] = 0.0
            elif d == current_dir:
                current_streak += 1
                duration.iloc[i] = current_streak * d
            else:
                current_streak = 1
                current_dir = d
                duration.iloc[i] = d

        return duration.rename(self.code)


# =========================================================================
# 8. 抛物线 SAR 因子
# =========================================================================
@register_factor
class SARFactor(FactorBase):
    """抛物线 SAR 因子

    计算价格相对 SAR（Stop and Reverse）的位置。
    正值表示价格在 SAR 上方（看涨），负值表示在下方（看跌）。
    用 (close - SAR) / close 归一化。

    Parameters
    ----------
    af_start : float, default 0.02
        初始加速因子。
    af_max : float, default 0.2
        最大加速因子。
    af_step : float, default 0.02
        加速因子步长。
    """

    name: str = "抛物线SAR位置"
    code: str = "sar_position"
    category: str = "trend"
    description: str = (
        "价格相对 SAR 的位置（归一化）。"
        "正值表示价格在 SAR 上方（看涨），负值表示下方（看跌）。"
    )
    formula: str = "(close - SAR) / close"
    data_requirements: List[str] = ["high", "low", "close"]
    value_range: Tuple[float, float] = (-0.2, 0.2)
    higher_is_better: bool = True

    def __init__(self, af_start: float = 0.02, af_max: float = 0.2, af_step: float = 0.02):
        self.af_start: float = af_start
        self.af_max: float = af_max
        self.af_step: float = af_step

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 SAR 位置

        Parameters
        ----------
        df : DataFrame
            需含 ``high`` / ``low`` / ``close`` 列。
        **kwargs
            可传入 ``af_start`` / ``af_max`` / ``af_step``。

        Returns
        -------
        pd.Series
            SAR 位置序列（归一化）。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        af_start = kwargs.get("af_start", self.af_start)
        af_max = kwargs.get("af_max", self.af_max)
        af_step = kwargs.get("af_step", self.af_step)

        high = df["high"].astype(float).values
        low = df["low"].astype(float).values
        close = df["close"].astype(float).values
        n = len(df)

        sar = np.full(n, np.nan)
        if n < 2:
            return pd.Series(sar, index=df.index, name=self.code)

        # 初始化
        is_long = True  # 初始假设多头
        af = af_start
        ep = high[0]  # 极值点
        sar[0] = low[0]

        for i in range(1, n):
            if is_long:
                sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
                # SAR 不能高于前两天的最低价
                if i >= 2:
                    sar[i] = min(sar[i], low[i - 1], low[i])
                # 检查是否反转
                if low[i] < sar[i]:
                    is_long = False
                    sar[i] = ep
                    af = af_start
                    ep = low[i]
                else:
                    if high[i] > ep:
                        ep = high[i]
                        af = min(af + af_step, af_max)
            else:
                sar[i] = sar[i - 1] - af * (sar[i - 1] - ep)
                # SAR 不能低于前两天的最高价
                if i >= 2:
                    sar[i] = max(sar[i], high[i - 1], high[i])
                # 检查是否反转
                if high[i] > sar[i]:
                    is_long = True
                    sar[i] = ep
                    af = af_start
                    ep = high[i]
                else:
                    if low[i] < ep:
                        ep = low[i]
                        af = min(af + af_step, af_max)

        position = (close - sar) / np.where(close == 0, np.nan, close)
        return pd.Series(position, index=df.index, name=self.code)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("trend_test")

    from analysis.factors.factor_base import FactorRegistry

    if FactorRegistry.count() == 0:
        for cls in [
            MACDFactor, RSIFactor, BollingerPositionFactor,
            ADXFactor, CCIFactor, MAAlignmentFactor,
            TrendDurationFactor, SARFactor,
        ]:
            FactorRegistry.register(cls)

    log.info(f"已注册趋势因子数量: {FactorRegistry.count()}")
    for f in FactorRegistry.list_all():
        log.info(f"  - {f['code']}: {f['name']}")

    # ---- 合成数据 ----
    np.random.seed(42)
    n = 252
    returns = np.random.randn(n) * 0.012 + 0.001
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
    log.info(f"合成数据: {len(df)} 条")

    # ---- MACD ----
    log.info("\n[MACD]")
    macd_factor = MACDFactor()
    macd_series = macd_factor.compute(df)
    log.info(f"  最新值: {macd_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {macd_series.dropna().shape[0]}")
    assert len(macd_series) == len(df), "长度应一致"

    # ---- RSI ----
    log.info("\n[RSI]")
    rsi_factor = RSIFactor(period=14)
    rsi_series = rsi_factor.compute(df)
    log.info(f"  最新值: {rsi_factor.current_value(df):.2f}")
    log.info(f"  非空值数: {rsi_series.dropna().shape[0]}")
    assert len(rsi_series) == len(df), "长度应一致"
    assert rsi_series.dropna().between(0, 100).all(), "RSI 应在 [0, 100]"

    # ---- 布林带位置 ----
    log.info("\n[BollingerPosition]")
    boll_factor = BollingerPositionFactor(period=20)
    boll_series = boll_factor.compute(df)
    log.info(f"  最新值: {boll_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {boll_series.dropna().shape[0]}")
    assert len(boll_series) == len(df), "长度应一致"

    # ---- ADX ----
    log.info("\n[ADX]")
    adx_factor = ADXFactor(period=14)
    adx_series = adx_factor.compute(df)
    log.info(f"  最新值: {adx_factor.current_value(df):.2f}")
    log.info(f"  非空值数: {adx_series.dropna().shape[0]}")
    assert len(adx_series) == len(df), "长度应一致"
    assert (adx_series.dropna() >= 0).all(), "ADX 不应为负"

    # ---- CCI ----
    log.info("\n[CCI]")
    cci_factor = CCIFactor(period=20)
    cci_series = cci_factor.compute(df)
    log.info(f"  最新值: {cci_factor.current_value(df):.2f}")
    log.info(f"  非空值数: {cci_series.dropna().shape[0]}")
    assert len(cci_series) == len(df), "长度应一致"

    # ---- 均线排列评分 ----
    log.info("\n[MAAlignment]")
    maa_factor = MAAlignmentFactor()
    maa_series = maa_factor.compute(df)
    log.info(f"  最新值: {maa_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {maa_series.dropna().shape[0]}")
    assert len(maa_series) == len(df), "长度应一致"
    assert maa_series.dropna().between(-1, 1).all(), "排列评分应在 [-1, 1]"

    # ---- 趋势持续天数 ----
    log.info("\n[TrendDuration]")
    td_factor = TrendDurationFactor()
    td_series = td_factor.compute(df)
    log.info(f"  最新值: {td_factor.current_value(df):.0f}")
    log.info(f"  最大连续上涨: {td_series.max():.0f} 天")
    log.info(f"  最大连续下跌: {td_series.min():.0f} 天")
    assert len(td_series) == len(df), "长度应一致"

    # ---- SAR ----
    log.info("\n[SAR]")
    sar_factor = SARFactor()
    sar_series = sar_factor.compute(df)
    log.info(f"  最新值: {sar_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {sar_series.dropna().shape[0]}")
    assert len(sar_series) == len(df), "长度应一致"

    # ---- 注册表 ----
    trend_list = FactorRegistry.list_by_category("trend")
    log.info(f"\ntrend 类别因子数: {len(trend_list)}")
    assert len(trend_list) >= 8, f"趋势因子应不少于 8 个，实际 {len(trend_list)}"

    log.info("\n=== trend.py 冒烟测试通过 ===")
