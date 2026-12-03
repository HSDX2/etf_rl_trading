"""动量类因子

实现常用的动量（Momentum）因子，用于衡量价格趋势的强弱和方向。

因子列表
--------
- **RetNFactor**：近 N 日收益率（默认 20 日）
- **Ret5Factor / Ret10Factor / Ret60Factor / Ret120Factor / Ret250Factor**：各周期收益率
- **MomAccelerationFactor**：动量加速度（20 日收益 - 60 日收益）
- **MADeviationFactor**：均线偏离度（(close - MA) / MA）
- **MA5DeviationFactor / MA60DeviationFactor**：MA5/MA60 均线偏离度
- **RelativeStrengthFactor**：相对强弱（ETF收益 - 基准收益）
- **MomentumStabilityFactor**：动量稳定性（收益 / 波动率）
- **FiftyTwoWeekHighFactor**：52周新高距离（当前价 / 250日最高价）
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
# 1. 近 N 日收益率
# =========================================================================
@register_factor
class RetNFactor(FactorBase):
    """近 N 日收益率因子

    计算过去 N 个交易日的累计收益率，是最经典的动量因子。

    公式：``ret_N = close_t / close_{t-N} - 1``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "N日收益率"
    code: str = "ret_n"
    category: str = "momentum"
    description: str = "过去 N 个交易日的累计收益率，衡量价格涨跌幅度。"
    formula: str = "close_t / close_{t-N} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period
        # 动态更新名称和代码中的周期信息
        if period != 20:
            self.name = f"{period}日收益率"
            self.code = f"ret_{period}"

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 N 日收益率序列

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            收益率序列，前 N-1 个值为 NaN。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        ret = close / close.shift(period) - 1.0
        return ret.rename(self.code)


# =========================================================================
# 2. 动量加速度
# =========================================================================
@register_factor
class MomAccelerationFactor(FactorBase):
    """动量加速度因子

    衡量动量的变化速率：短期收益减去长期收益。正值表示动量在增强，
    负值表示动量在衰减。

    公式：``accel = ret_short - ret_long``
    默认短期 = 20 日，长期 = 60 日。

    Parameters
    ----------
    short_period : int, default 20
        短期收益周期。
    long_period : int, default 60
        长期收益周期。
    """

    name: str = "动量加速度"
    code: str = "mom_acceleration"
    category: str = "momentum"
    description: str = (
        "短期收益减去长期收益，衡量动量的加速或减速。"
        "正值表示动量增强，负值表示动量衰减。"
    )
    formula: str = "ret(short) - ret(long)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.5)
    higher_is_better: bool = True

    def __init__(self, short_period: int = 20, long_period: int = 60):
        self.short_period: int = short_period
        self.long_period: int = long_period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算动量加速度

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``short_period`` / ``long_period`` 覆盖默认值。

        Returns
        -------
        pd.Series
            动量加速度序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        short_p = kwargs.get("short_period", self.short_period)
        long_p = kwargs.get("long_period", self.long_period)

        close = df["close"].astype(float)
        ret_short = close / close.shift(short_p) - 1.0
        ret_long = close / close.shift(long_p) - 1.0
        accel = ret_short - ret_long
        return accel.rename(self.code)


# =========================================================================
# 3. 均线偏离度
# =========================================================================
@register_factor
class MADeviationFactor(FactorBase):
    """均线偏离度因子

    衡量当前价格相对于移动平均线的偏离程度。正值表示价格在均线之上
    （强势），负值表示价格在均线之下（弱势）。

    公式：``deviation = (close - MA_N) / MA_N``

    Parameters
    ----------
    ma_period : int, default 20
        均线周期。
    """

    name: str = "均线偏离度"
    code: str = "ma_deviation"
    category: str = "momentum"
    description: str = (
        "收盘价相对于移动平均线的偏离百分比。"
        "正值表示价格在均线上方（强势），负值表示在下方（弱势）。"
    )
    formula: str = "(close - MA_N) / MA_N"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.3, 0.3)
    higher_is_better: bool = True

    def __init__(self, ma_period: int = 20):
        self.ma_period: int = ma_period
        if ma_period != 20:
            self.name = f"MA{ma_period}偏离度"
            self.code = f"ma{ma_period}_deviation"

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算均线偏离度

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``ma_period`` 覆盖默认均线周期。

        Returns
        -------
        pd.Series
            均线偏离度序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        ma_period = kwargs.get("ma_period", self.ma_period)
        close = df["close"].astype(float)
        ma = close.rolling(window=ma_period, min_periods=max(1, ma_period // 2)).mean()
        deviation = (close - ma) / ma.replace(0, np.nan)
        return deviation.rename(self.code)


# =========================================================================
# 4. 各周期收益率因子（固定周期的便捷类）
# =========================================================================
@register_factor
class Ret5Factor(RetNFactor):
    """5日收益率因子"""

    name: str = "5日收益率"
    code: str = "ret_5"
    category: str = "momentum"
    description: str = "过去 5 个交易日的累计收益率，衡量短期价格涨跌。"
    formula: str = "close_t / close_{t-5} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.3, 0.3)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=5)
        self.name = "5日收益率"
        self.code = "ret_5"


@register_factor
class Ret10Factor(RetNFactor):
    """10日收益率因子"""

    name: str = "10日收益率"
    code: str = "ret_10"
    category: str = "momentum"
    description: str = "过去 10 个交易日的累计收益率，衡量短期价格涨跌。"
    formula: str = "close_t / close_{t-10} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.5)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=10)
        self.name = "10日收益率"
        self.code = "ret_10"


@register_factor
class Ret60Factor(RetNFactor):
    """60日收益率因子"""

    name: str = "60日收益率"
    code: str = "ret_60"
    category: str = "momentum"
    description: str = "过去 60 个交易日的累计收益率，衡量中期价格涨跌。"
    formula: str = "close_t / close_{t-60} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 1.0)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=60)
        self.name = "60日收益率"
        self.code = "ret_60"


@register_factor
class Ret120Factor(RetNFactor):
    """120日收益率因子"""

    name: str = "120日收益率"
    code: str = "ret_120"
    category: str = "momentum"
    description: str = "过去 120 个交易日的累计收益率，衡量中长期价格涨跌。"
    formula: str = "close_t / close_{t-120} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 2.0)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=120)
        self.name = "120日收益率"
        self.code = "ret_120"


@register_factor
class Ret250Factor(RetNFactor):
    """250日收益率因子（年度收益）"""

    name: str = "250日收益率"
    code: str = "ret_250"
    category: str = "momentum"
    description: str = "过去 250 个交易日的累计收益率，衡量年度价格涨跌。"
    formula: str = "close_t / close_{t-250} - 1"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-1.0, 3.0)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(period=250)
        self.name = "250日收益率"
        self.code = "ret_250"


# =========================================================================
# 5. MA5 / MA60 均线偏离度
# =========================================================================
@register_factor
class MA5DeviationFactor(MADeviationFactor):
    """MA5 均线偏离度因子"""

    name: str = "MA5偏离度"
    code: str = "ma5_deviation"
    category: str = "momentum"
    description: str = "收盘价相对于 5 日均线的偏离百分比。"
    formula: str = "(close - MA5) / MA5"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.15, 0.15)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(ma_period=5)
        self.name = "MA5偏离度"
        self.code = "ma5_deviation"


@register_factor
class MA60DeviationFactor(MADeviationFactor):
    """MA60 均线偏离度因子"""

    name: str = "MA60偏离度"
    code: str = "ma60_deviation"
    category: str = "momentum"
    description: str = "收盘价相对于 60 日均线的偏离百分比。"
    formula: str = "(close - MA60) / MA60"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.4, 0.4)
    higher_is_better: bool = True

    def __init__(self):
        super().__init__(ma_period=60)
        self.name = "MA60偏离度"
        self.code = "ma60_deviation"


# =========================================================================
# 6. 相对强弱因子
# =========================================================================
@register_factor
class RelativeStrengthFactor(FactorBase):
    """相对强弱因子

    衡量 ETF 相对于基准指数的超额收益。正值表示跑赢基准，负值表示跑输。

    公式：``rs = ret_etf - ret_benchmark``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "相对强弱"
    code: str = "relative_strength"
    category: str = "momentum"
    description: str = (
        "ETF 收益率减去基准指数收益率，衡量相对强弱。"
        "正值表示跑赢基准，负值表示跑输。"
    )
    formula: str = "ret_etf(N) - ret_benchmark(N)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.5)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算相对强弱

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            - ``period``: 覆盖默认周期。
            - ``benchmark_df``: 基准指数 DataFrame，需含 close 列。
              未传入时返回全 NaN。

        Returns
        -------
        pd.Series
            相对强弱序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        benchmark_df = kwargs.get("benchmark_df", None)

        close = df["close"].astype(float)
        ret_etf = close / close.shift(period) - 1.0

        if benchmark_df is None or benchmark_df.empty:
            logger.warning(
                "RelativeStrengthFactor: 未传入 benchmark_df，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        if "close" not in benchmark_df.columns:
            logger.warning(
                "RelativeStrengthFactor: benchmark_df 缺少 close 列，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        bench_close = benchmark_df["close"].astype(float)
        ret_bench = bench_close / bench_close.shift(period) - 1.0

        # 对齐索引
        ret_bench_aligned = ret_bench.reindex(df.index)
        rs = ret_etf - ret_bench_aligned
        return rs.rename(self.code)


# =========================================================================
# 7. 动量稳定性因子
# =========================================================================
@register_factor
class MomentumStabilityFactor(FactorBase):
    """动量稳定性因子

    衡量动量的稳定性：收益除以波动率。高值表示稳定上涨（或下跌），
    低值表示波动剧烈但方向不明确。

    公式：``stability = ret_N / volatility_N``

    Parameters
    ----------
    period : int, default 20
        计算周期（交易日）。
    """

    name: str = "动量稳定性"
    code: str = "mom_stability"
    category: str = "momentum"
    description: str = (
        "N 日收益率除以 N 日收益率标准差，衡量动量的稳定性。"
        "正值越大表示上涨越稳定，负值越小表示下跌越稳定。"
    )
    formula: str = "ret_N / std(daily_ret, N)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-5.0, 5.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 20):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算动量稳定性

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            动量稳定性序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        daily_ret = close.pct_change()

        ret_n = close / close.shift(period) - 1.0
        vol_n = daily_ret.rolling(window=period, min_periods=max(1, period // 2)).std()

        stability = ret_n / vol_n.replace(0, np.nan)
        return stability.rename(self.code)


# =========================================================================
# 8. 52周新高距离因子
# =========================================================================
@register_factor
class FiftyTwoWeekHighFactor(FactorBase):
    """52周新高距离因子

    衡量当前价格距离过去 250 日（约 52 周）最高价的位置。
    值越接近 1 表示越接近历史高点，值越小表示距离高点越远。

    公式：``distance = close / highest_high(250)``

    Parameters
    ----------
    period : int, default 250
        计算周期（交易日），默认 250 日约等于 52 周。
    """

    name: str = "52周新高距离"
    code: str = "fifty_two_week_high"
    category: str = "momentum"
    description: str = (
        "当前收盘价与过去 N 日最高价的比值，衡量距离高点的位置。"
        "接近 1 表示接近新高，小于 1 表示距离高点有回撤。"
    )
    formula: str = "close / max(high, N)"
    data_requirements: List[str] = ["close", "high"]
    value_range: Tuple[float, float] = (0.5, 1.0)
    higher_is_better: bool = True

    def __init__(self, period: int = 250):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 52 周新高距离

        Parameters
        ----------
        df : DataFrame
            需含 ``close`` 和 ``high`` 列。
        **kwargs
            可传入 ``period`` 覆盖默认周期。

        Returns
        -------
        pd.Series
            新高距离序列。
        """
        if not self._validate_data(df):
            return pd.Series(dtype=float, index=df.index if df is not None else [])

        period = kwargs.get("period", self.period)
        close = df["close"].astype(float)
        high = df["high"].astype(float)

        highest = high.rolling(window=period, min_periods=max(1, period // 2)).max()
        distance = close / highest.replace(0, np.nan)
        return distance.rename(self.code)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("momentum_test")

    from analysis.factors.factor_base import FactorRegistry

    # 确保所有动量因子都已注册（模块加载时装饰器已执行）
    # 如果注册表为空（如直接运行本文件），手动注册
    if FactorRegistry.count() == 0:
        for cls in [
            RetNFactor, MomAccelerationFactor, MADeviationFactor,
            Ret5Factor, Ret10Factor, Ret60Factor, Ret120Factor, Ret250Factor,
            MA5DeviationFactor, MA60DeviationFactor,
            RelativeStrengthFactor, MomentumStabilityFactor,
            FiftyTwoWeekHighFactor,
        ]:
            FactorRegistry.register(cls)

    log.info(f"已注册动量因子数量: {FactorRegistry.count()}")
    for f in FactorRegistry.list_all():
        log.info(f"  - {f['code']}: {f['name']}")

    # ---- 合成数据 ----
    np.random.seed(42)
    n = 252
    # 构造一个有趋势的价格序列
    returns = np.random.randn(n) * 0.01 + 0.001
    close = np.cumprod(1 + returns) * 10
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close * (1 + np.random.randn(n) * 0.002),
        "high": close * (1 + np.abs(np.random.randn(n)) * 0.005),
        "low": close * (1 - np.abs(np.random.randn(n)) * 0.005),
        "close": close,
        "volume": np.random.randint(1e6, 1e7, n),
        "amount": np.random.randint(1e7, 1e8, n),
    })
    log.info(f"合成数据: {len(df)} 条, 收盘价范围 [{close.min():.2f}, {close.max():.2f}]")

    # ---- RetNFactor ----
    ret_factor = RetNFactor(period=20)
    ret_series = ret_factor.compute(df)
    log.info(f"\n[Ret20] 名称: {ret_factor.name}, 代码: {ret_factor.code}")
    log.info(f"  最新值: {ret_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {ret_series.dropna().shape[0]}")
    assert len(ret_series) == len(df), "长度应一致"
    assert ret_series.isna().sum() == 20, "前 20 个值应为 NaN"

    # 自定义周期
    ret10 = ret_factor.compute(df, period=10)
    log.info(f"  10日收益最新值: {ret10.iloc[-1]:.4%}")

    # ---- MomAccelerationFactor ----
    accel_factor = MomAccelerationFactor()
    accel_series = accel_factor.compute(df)
    log.info(f"\n[MomAcceleration] 名称: {accel_factor.name}")
    log.info(f"  最新值: {accel_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {accel_series.dropna().shape[0]}")
    assert len(accel_series) == len(df), "长度应一致"

    # ---- MADeviationFactor ----
    dev_factor = MADeviationFactor(ma_period=20)
    dev_series = dev_factor.compute(df)
    log.info(f"\n[MADeviation] 名称: {dev_factor.name}, 代码: {dev_factor.code}")
    log.info(f"  最新值: {dev_factor.current_value(df):.4%}")
    log.info(f"  非空值数: {dev_series.dropna().shape[0]}")
    assert len(dev_series) == len(df), "长度应一致"

    # 验证均线偏离度的符号：收盘价 > MA 时应为正
    last_close = df["close"].iloc[-1]
    last_ma = df["close"].rolling(20).mean().iloc[-1]
    expected_dev = (last_close - last_ma) / last_ma
    actual_dev = dev_series.iloc[-1]
    assert abs(actual_dev - expected_dev) < 1e-8, "均线偏离度计算错误"
    log.info(f"  验证通过: 预期 {expected_dev:.6f}, 实际 {actual_dev:.6f}")

    # ---- 各周期收益率 ----
    log.info("\n[各周期收益率]")
    for cls in [Ret5Factor, Ret10Factor, Ret60Factor, Ret120Factor, Ret250Factor]:
        f = cls()
        s = f.compute(df)
        log.info(f"  {f.code}: 最新值={f.current_value(df):.4%}, 非空={s.dropna().shape[0]}")
        assert len(s) == len(df), f"{f.code} 长度应一致"

    # ---- MA5/MA60 偏离度 ----
    log.info("\n[均线偏离度]")
    for cls in [MA5DeviationFactor, MA60DeviationFactor]:
        f = cls()
        s = f.compute(df)
        log.info(f"  {f.code}: 最新值={f.current_value(df):.4%}, 非空={s.dropna().shape[0]}")
        assert len(s) == len(df), f"{f.code} 长度应一致"

    # ---- 相对强弱 ----
    log.info("\n[RelativeStrength]")
    rs_factor = RelativeStrengthFactor(period=20)
    # 无基准时返回 NaN
    rs_nan = rs_factor.compute(df)
    log.info(f"  无基准: 全NaN={rs_nan.isna().all()}")
    assert rs_nan.isna().all(), "无基准时应全为 NaN"
    # 有基准时
    bench_close = close * (1 + np.random.randn(n) * 0.005)
    bench_df = pd.DataFrame({"close": bench_close}, index=df.index)
    rs_series = rs_factor.compute(df, benchmark_df=bench_df)
    log.info(f"  有基准: 最新值={rs_series.iloc[-1]:.4%}")
    assert len(rs_series) == len(df), "相对强弱长度应一致"

    # ---- 动量稳定性 ----
    log.info("\n[MomentumStability]")
    stab_factor = MomentumStabilityFactor(period=20)
    stab_series = stab_factor.compute(df)
    log.info(f"  最新值: {stab_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {stab_series.dropna().shape[0]}")
    assert len(stab_series) == len(df), "长度应一致"

    # ---- 52周新高距离 ----
    log.info("\n[FiftyTwoWeekHigh]")
    high_factor = FiftyTwoWeekHighFactor(period=60)  # 用60日测试数据够
    high_series = high_factor.compute(df)
    log.info(f"  最新值: {high_factor.current_value(df):.4f}")
    log.info(f"  非空值数: {high_series.dropna().shape[0]}")
    assert len(high_series) == len(df), "长度应一致"
    assert (high_series.dropna() <= 1.0 + 1e-8).all(), "新高距离不应大于 1"

    # ---- 注册表查询 ----
    log.info("\n注册表查询测试:")
    log.info(f"  has('ret_n') = {FactorRegistry.has('ret_n')}")
    log.info(f"  has('ret_5') = {FactorRegistry.has('ret_5')}")
    log.info(f"  has('nonexistent') = {FactorRegistry.has('nonexistent')}")
    log.info(f"  categories = {FactorRegistry.categories()}")
    mom_list = FactorRegistry.list_by_category("momentum")
    log.info(f"  momentum 类别因子数: {len(mom_list)}")
    assert len(mom_list) >= 13, f"动量因子应不少于 13 个，实际 {len(mom_list)}"

    # ---- to_dict ----
    log.info(f"\nRetNFactor 元数据:\n  {ret_factor.to_dict()}")

    log.info("\n=== momentum.py 冒烟测试通过 ===")
