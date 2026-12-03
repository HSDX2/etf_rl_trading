"""估值类和质量类因子

实现基于 ETF 持仓基本面数据的估值和质量因子。

设计说明
--------
这些因子依赖 ETF 持仓数据（成分股权重、PE、PB、ROE 等），
在实际使用中数据可能不可用，因此采用**优雅降级模式**：
- 数据可用时计算真实值
- 数据不可用时返回 NaN 并记录 warning
- 提供 mock 模式用于测试（生成随机持仓数据）

因子列表
--------
**估值类（5+）**：
- **PEPercentileFactor**：PE 估值历史分位
- **PBPercentileFactor**：PB 估值历史分位
- **DividendYieldFactor**：股息率
- **ValuationPercentileFactor**：综合估值分位
- **PEGFactor**：PEG 比率

**质量类（5+）**：
- **ROEMeanFactor**：持仓 ROE 均值（加权平均）
- **RevenueGrowthFactor**：持仓营收增长率均值
- **ProfitGrowthFactor**：持仓利润增长率均值
- **QualityScoreFactor**：质量综合评分
- **ConcentrationFactor**：持仓集中度
"""
from typing import Dict, List, Optional, Tuple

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
# 辅助函数：持仓数据校验与 mock
# =========================================================================
def _validate_holdings(holdings: Optional[pd.DataFrame],
                       required_cols: List[str]) -> bool:
    """校验持仓数据是否包含所需列

    Parameters
    ----------
    holdings : DataFrame or None
        持仓数据，每行为一只成分股，需含 weight 列及各基本面列。
    required_cols : list[str]
        所需列名。

    Returns
    -------
    bool
        数据是否有效。
    """
    if holdings is None or holdings.empty:
        return False
    cols = set(holdings.columns)
    return all(c in cols for c in required_cols)


def _generate_mock_holdings(n_stocks: int = 50, seed: int = 42) -> pd.DataFrame:
    """生成 mock 持仓数据（用于测试）

    Parameters
    ----------
    n_stocks : int
        成分股数量。
    seed : int
        随机种子。

    Returns
    -------
    DataFrame
        模拟持仓数据。
    """
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(n_stocks) * 2)  # 随机权重
    df = pd.DataFrame({
        "stock_code": [f"STOCK_{i:03d}" for i in range(n_stocks)],
        "weight": weights,
        "pe": rng.uniform(5, 80, n_stocks),
        "pb": rng.uniform(0.5, 10, n_stocks),
        "dividend_yield": rng.uniform(0, 0.08, n_stocks),
        "roe": rng.uniform(-0.1, 0.3, n_stocks),
        "revenue_growth": rng.uniform(-0.2, 0.5, n_stocks),
        "profit_growth": rng.uniform(-0.3, 0.6, n_stocks),
        "debt_ratio": rng.uniform(0.1, 0.8, n_stocks),
        "eps_growth": rng.uniform(-0.3, 0.5, n_stocks),
    })
    return df


def _weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """计算加权平均

    Parameters
    ----------
    values : Series
        指标值。
    weights : Series
        权重。

    Returns
    -------
    float
        加权平均值。
    """
    valid = values.notna() & weights.notna()
    if not valid.any():
        return np.nan
    v = values[valid]
    w = weights[valid]
    w_sum = w.sum()
    if w_sum == 0:
        return np.nan
    return float((v * w).sum() / w_sum)


# =========================================================================
# 估值类因子
# =========================================================================

# -------------------------------------------------------------------------
# 1. PE 估值历史分位
# -------------------------------------------------------------------------
@register_factor
class PEPercentileFactor(FactorBase):
    """PE 估值历史分位因子

    当前 PE 在历史 PE 序列中的分位数（0-1）。
    值越小表示估值越低（越便宜），值越大表示估值越高。

    优雅降级：
    - 传入 ``pe_history``（PE 历史序列）时计算真实分位
    - 传入 ``holdings`` 时用持仓加权 PE 作为当前 PE，仍需历史序列
    - 都没有时返回 NaN

    Parameters
    ----------
    period : int, default 250
        历史分位计算窗口。
    """

    name: str = "PE估值分位"
    code: str = "pe_percentile"
    category: str = "valuation"
    description: str = (
        "当前 PE 在历史 N 日 PE 序列中的分位数（0-1）。"
        "值越小估值越低，值越大估值越高。"
    )
    formula: str = "percentile(current_pe, pe_history, N)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False  # 估值低更好

    def __init__(self, period: int = 250):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 PE 估值分位

        Parameters
        ----------
        df : DataFrame
            行情数据（用于对齐索引）。
        **kwargs
            - ``pe_history``: PE 历史序列（Series，与 df 同索引）。
            - ``holdings``: 持仓 DataFrame（含 weight + pe 列），
              用于计算当前加权 PE（但仍需历史序列算分位）。
            - ``mock``: True 时生成 mock 数据用于测试。

        Returns
        -------
        pd.Series
            PE 分位序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        pe_history = kwargs.get("pe_history", None)
        holdings = kwargs.get("holdings", None)

        # Mock 模式
        if mock:
            rng = np.random.default_rng(42)
            pe_series = pd.Series(
                rng.uniform(10, 40, len(df)), index=df.index
            )
            percentile = pe_series.rolling(
                window=min(self.period, len(df)), min_periods=20
            ).rank(pct=True)
            return percentile.rename(self.code)

        # 需要 pe_history
        if pe_history is None:
            logger.warning(
                "PEPercentileFactor: 未传入 pe_history，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        period = kwargs.get("period", self.period)
        pe_series = pd.Series(pe_history).reindex(df.index).astype(float)
        percentile = pe_series.rolling(
            window=period, min_periods=max(20, period // 5)
        ).rank(pct=True)
        return percentile.rename(self.code)


# -------------------------------------------------------------------------
# 2. PB 估值历史分位
# -------------------------------------------------------------------------
@register_factor
class PBPercentileFactor(FactorBase):
    """PB 估值历史分位因子

    当前 PB 在历史 PB 序列中的分位数（0-1）。
    值越小表示估值越低。

    Parameters
    ----------
    period : int, default 250
        历史分位计算窗口。
    """

    name: str = "PB估值分位"
    code: str = "pb_percentile"
    category: str = "valuation"
    description: str = (
        "当前 PB 在历史 N 日 PB 序列中的分位数（0-1）。"
        "值越小估值越低。"
    )
    formula: str = "percentile(current_pb, pb_history, N)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def __init__(self, period: int = 250):
        self.period: int = period

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 PB 估值分位

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``pb_history``: PB 历史序列。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            PB 分位序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        pb_history = kwargs.get("pb_history", None)

        if mock:
            rng = np.random.default_rng(43)
            pb_series = pd.Series(
                rng.uniform(1, 5, len(df)), index=df.index
            )
            percentile = pb_series.rolling(
                window=min(self.period, len(df)), min_periods=20
            ).rank(pct=True)
            return percentile.rename(self.code)

        if pb_history is None:
            logger.warning(
                "PBPercentileFactor: 未传入 pb_history，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        period = kwargs.get("period", self.period)
        pb_series = pd.Series(pb_history).reindex(df.index).astype(float)
        percentile = pb_series.rolling(
            window=period, min_periods=max(20, period // 5)
        ).rank(pct=True)
        return percentile.rename(self.code)


# -------------------------------------------------------------------------
# 3. 股息率因子
# -------------------------------------------------------------------------
@register_factor
class DividendYieldFactor(FactorBase):
    """股息率因子

    ETF 持仓的加权平均股息率。

    优雅降级：
    - 传入 ``holdings``（含 weight + dividend_yield）时计算真实值
    - 传入 ``dividend_yield``（标量或序列）时直接使用
    - 都没有时返回 NaN
    """

    name: str = "股息率"
    code: str = "dividend_yield"
    category: str = "valuation"
    description: str = (
        "ETF 持仓的加权平均股息率。"
        "值越高表示分红收益越好。"
    )
    formula: str = "sum(weight_i * dividend_yield_i)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 0.1)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算股息率

        Parameters
        ----------
        df : DataFrame
            行情数据（用于对齐索引）。
        **kwargs
            - ``holdings``: 持仓 DataFrame（含 weight + dividend_yield）。
            - ``dividend_yield``: 直接传入股息率（标量或序列）。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            股息率序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)
        div_yield = kwargs.get("dividend_yield", None)

        if mock:
            rng = np.random.default_rng(44)
            dy = rng.uniform(0.01, 0.05)
            return pd.Series(dy, index=df.index, name=self.code)

        if div_yield is not None:
            if np.isscalar(div_yield):
                return pd.Series(float(div_yield), index=df.index, name=self.code)
            return pd.Series(div_yield, index=df.index, name=self.code).reindex(df.index)

        if not _validate_holdings(holdings, ["weight", "dividend_yield"]):
            logger.warning(
                "DividendYieldFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        dy_weighted = _weighted_mean(
            holdings["dividend_yield"].astype(float),
            holdings["weight"].astype(float),
        )
        return pd.Series(dy_weighted, index=df.index, name=self.code)


# -------------------------------------------------------------------------
# 4. 综合估值分位因子
# -------------------------------------------------------------------------
@register_factor
class ValuationPercentileFactor(FactorBase):
    """综合估值分位因子

    PE 分位和 PB 分位的等权平均，衡量综合估值水平。
    值越小表示综合估值越低。

    优雅降级：
    - 同时有 PE 和 PB 历史时取平均
    - 只有一个时用那个
    - 都没有时返回 NaN
    """

    name: str = "综合估值分位"
    code: str = "valuation_percentile"
    category: str = "valuation"
    description: str = (
        "PE 分位和 PB 分位的等权平均，衡量综合估值水平。"
        "值越小估值越低。"
    )
    formula: str = "(pe_percentile + pb_percentile) / 2"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算综合估值分位

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``pe_history``: PE 历史序列。
            - ``pb_history``: PB 历史序列。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            综合估值分位序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)

        if mock:
            pe_f = PEPercentileFactor()
            pb_f = PBPercentileFactor()
            pe_pct = pe_f.compute(df, mock=True)
            pb_pct = pb_f.compute(df, mock=True)
            combined = (pe_pct + pb_pct) / 2.0
            return combined.rename(self.code)

        pe_history = kwargs.get("pe_history", None)
        pb_history = kwargs.get("pb_history", None)

        pe_pct = None
        pb_pct = None

        if pe_history is not None:
            pe_f = PEPercentileFactor()
            pe_pct = pe_f.compute(df, pe_history=pe_history)
        if pb_history is not None:
            pb_f = PBPercentileFactor()
            pb_pct = pb_f.compute(df, pb_history=pb_history)

        if pe_pct is None and pb_pct is None:
            logger.warning(
                "ValuationPercentileFactor: PE 和 PB 数据均不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        if pe_pct is None:
            return pb_pct.rename(self.code)
        if pb_pct is None:
            return pe_pct.rename(self.code)

        combined = (pe_pct + pb_pct) / 2.0
        return combined.rename(self.code)


# -------------------------------------------------------------------------
# 5. PEG 比率因子
# -------------------------------------------------------------------------
@register_factor
class PEGFactor(FactorBase):
    """PEG 比率因子

    PE 除以盈利增长率，衡量估值相对盈利增长的合理性。
    PEG < 1 通常认为被低估，> 1 被高估。

    优雅降级：
    - 传入 ``holdings``（含 weight + pe + eps_growth）时计算加权 PEG
    - 传入 ``pe`` 和 ``growth`` 时直接计算
    - 都没有时返回 NaN

    Parameters
    ----------
    period : int, default 250
        历史参考周期。
    """

    name: str = "PEG比率"
    code: str = "peg"
    category: str = "valuation"
    description: str = (
        "PE 除以盈利增长率（百分比）。"
        "<1 可能被低估，>1 可能被高估。"
    )
    formula: str = "PEG = PE / earnings_growth(%)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 5.0)
    higher_is_better: bool = False  # PEG 低更好

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算 PEG

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``holdings``: 持仓 DataFrame（含 weight + pe + eps_growth）。
            - ``pe``: PE 值（标量）。
            - ``growth``: 盈利增长率（小数，如 0.2 表示 20%）。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            PEG 序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)
        pe = kwargs.get("pe", None)
        growth = kwargs.get("growth", None)

        if mock:
            rng = np.random.default_rng(45)
            peg_val = rng.uniform(0.5, 2.0)
            return pd.Series(peg_val, index=df.index, name=self.code)

        if pe is not None and growth is not None and growth > 0:
            peg_val = float(pe) / (float(growth) * 100)
            return pd.Series(peg_val, index=df.index, name=self.code)

        if not _validate_holdings(holdings, ["weight", "pe", "eps_growth"]):
            logger.warning(
                "PEGFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        pe_weighted = _weighted_mean(
            holdings["pe"].astype(float), holdings["weight"].astype(float)
        )
        growth_weighted = _weighted_mean(
            holdings["eps_growth"].astype(float), holdings["weight"].astype(float)
        )

        if np.isnan(pe_weighted) or np.isnan(growth_weighted) or growth_weighted <= 0:
            return pd.Series(np.nan, index=df.index, name=self.code)

        peg_val = pe_weighted / (growth_weighted * 100)
        return pd.Series(peg_val, index=df.index, name=self.code)


# =========================================================================
# 质量类因子
# =========================================================================

# -------------------------------------------------------------------------
# 6. 持仓 ROE 均值因子
# -------------------------------------------------------------------------
@register_factor
class ROEMeanFactor(FactorBase):
    """持仓 ROE 均值因子

    ETF 持仓股票的加权平均 ROE（净资产收益率）。
    值越高表示持仓盈利能力越强。

    优雅降级：
    - 传入 ``holdings``（含 weight + roe）时计算真实值
    - 否则返回 NaN
    """

    name: str = "持仓ROE均值"
    code: str = "roe_mean"
    category: str = "quality"
    description: str = (
        "ETF 持仓股票的加权平均 ROE。"
        "值越高表示持仓盈利能力越强。"
    )
    formula: str = "sum(weight_i * roe_i)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.2, 0.4)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算持仓 ROE 均值

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``holdings``: 持仓 DataFrame（含 weight + roe）。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            ROE 均值序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)

        if mock:
            rng = np.random.default_rng(46)
            roe_val = rng.uniform(0.08, 0.18)
            return pd.Series(roe_val, index=df.index, name=self.code)

        if not _validate_holdings(holdings, ["weight", "roe"]):
            logger.warning(
                "ROEMeanFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        roe_val = _weighted_mean(
            holdings["roe"].astype(float), holdings["weight"].astype(float)
        )
        return pd.Series(roe_val, index=df.index, name=self.code)


# -------------------------------------------------------------------------
# 7. 持仓营收增长率均值因子
# -------------------------------------------------------------------------
@register_factor
class RevenueGrowthFactor(FactorBase):
    """持仓营收增长率均值因子

    ETF 持仓股票的加权平均营收增长率。
    值越高表示持仓成长性越好。
    """

    name: str = "持仓营收增长率"
    code: str = "revenue_growth"
    category: str = "quality"
    description: str = (
        "ETF 持仓股票的加权平均营收增长率。"
        "值越高表示持仓成长性越好。"
    )
    formula: str = "sum(weight_i * revenue_growth_i)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.3, 0.5)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)

        if mock:
            rng = np.random.default_rng(47)
            val = rng.uniform(0.05, 0.25)
            return pd.Series(val, index=df.index, name=self.code)

        if not _validate_holdings(holdings, ["weight", "revenue_growth"]):
            logger.warning(
                "RevenueGrowthFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        val = _weighted_mean(
            holdings["revenue_growth"].astype(float),
            holdings["weight"].astype(float),
        )
        return pd.Series(val, index=df.index, name=self.code)


# -------------------------------------------------------------------------
# 8. 持仓利润增长率均值因子
# -------------------------------------------------------------------------
@register_factor
class ProfitGrowthFactor(FactorBase):
    """持仓利润增长率均值因子

    ETF 持仓股票的加权平均净利润增长率。
    值越高表示持仓盈利增长越好。
    """

    name: str = "持仓利润增长率"
    code: str = "profit_growth"
    category: str = "quality"
    description: str = (
        "ETF 持仓股票的加权平均净利润增长率。"
        "值越高表示持仓盈利增长越好。"
    )
    formula: str = "sum(weight_i * profit_growth_i)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (-0.5, 0.8)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)

        if mock:
            rng = np.random.default_rng(48)
            val = rng.uniform(0.05, 0.3)
            return pd.Series(val, index=df.index, name=self.code)

        if not _validate_holdings(holdings, ["weight", "profit_growth"]):
            logger.warning(
                "ProfitGrowthFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        val = _weighted_mean(
            holdings["profit_growth"].astype(float),
            holdings["weight"].astype(float),
        )
        return pd.Series(val, index=df.index, name=self.code)


# -------------------------------------------------------------------------
# 9. 质量综合评分因子
# -------------------------------------------------------------------------
@register_factor
class QualityScoreFactor(FactorBase):
    """质量综合评分因子

    综合 ROE、增长率、负债率等维度，输出 0-10 分的质量评分。
    分数越高表示持仓质量越好。

    评分维度：
    1. ROE 水平（3 分）
    2. 利润增长率（2 分）
    3. 营收增长率（2 分）
    4. 负债率（越低越好，3 分）
    """

    name: str = "质量综合评分"
    code: str = "quality_score"
    category: str = "quality"
    description: str = (
        "综合 ROE、增长率、负债率等维度的 0-10 分质量评分。"
        "分数越高表示持仓质量越好。"
    )
    formula: str = "加权评分：ROE(3) + 利润增长(2) + 营收增长(2) + 负债率(3)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 10.0)
    higher_is_better: bool = True

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算质量综合评分

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``holdings``: 持仓 DataFrame。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            质量评分序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)

        if mock:
            rng = np.random.default_rng(49)
            score = rng.uniform(4, 8)
            return pd.Series(score, index=df.index, name=self.code)

        required = ["weight", "roe", "profit_growth", "revenue_growth", "debt_ratio"]
        if not _validate_holdings(holdings, required):
            logger.warning(
                "QualityScoreFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        w = holdings["weight"].astype(float)
        roe = _weighted_mean(holdings["roe"].astype(float), w)
        profit_g = _weighted_mean(holdings["profit_growth"].astype(float), w)
        revenue_g = _weighted_mean(holdings["revenue_growth"].astype(float), w)
        debt = _weighted_mean(holdings["debt_ratio"].astype(float), w)

        # ROE 评分：[-0.1, 0.3] 映射到 [0, 3]
        s_roe = np.clip((roe + 0.1) / 0.4 * 3.0, 0.0, 3.0) if not np.isnan(roe) else 0.0
        # 利润增长：[-0.3, 0.5] 映射到 [0, 2]
        s_pg = np.clip((profit_g + 0.3) / 0.8 * 2.0, 0.0, 2.0) if not np.isnan(profit_g) else 0.0
        # 营收增长：[-0.2, 0.4] 映射到 [0, 2]
        s_rg = np.clip((revenue_g + 0.2) / 0.6 * 2.0, 0.0, 2.0) if not np.isnan(revenue_g) else 0.0
        # 负债率：[0.9, 0.1] 映射到 [0, 3]（越低越好）
        s_debt = np.clip((0.9 - debt) / 0.8 * 3.0, 0.0, 3.0) if not np.isnan(debt) else 0.0

        total = s_roe + s_pg + s_rg + s_debt
        return pd.Series(float(np.clip(total, 0.0, 10.0)), index=df.index, name=self.code)


# -------------------------------------------------------------------------
# 10. 持仓集中度因子
# -------------------------------------------------------------------------
@register_factor
class ConcentrationFactor(FactorBase):
    """持仓集中度因子

    前 N 大持仓的权重之和，衡量持仓集中程度。
    值越高表示持仓越集中（押注少数股票），越低表示越分散。

    Parameters
    ----------
    top_n : int, default 10
        前 N 大持仓。
    """

    name: str = "持仓集中度"
    code: str = "concentration"
    category: str = "quality"
    description: str = (
        "前 N 大持仓的权重之和，衡量持仓集中程度。"
        "值越高越集中，越低越分散。"
    )
    formula: str = "sum(top_N weights)"
    data_requirements: List[str] = ["close"]
    value_range: Tuple[float, float] = (0.0, 1.0)
    higher_is_better: bool = False  # 通常分散更好

    def __init__(self, top_n: int = 10):
        self.top_n: int = top_n

    def compute(self, df: pd.DataFrame, **kwargs) -> pd.Series:
        """计算持仓集中度

        Parameters
        ----------
        df : DataFrame
            行情数据。
        **kwargs
            - ``holdings``: 持仓 DataFrame（含 weight 列）。
            - ``top_n``: 覆盖前 N 大持仓数。
            - ``mock``: True 时生成 mock 数据。

        Returns
        -------
        pd.Series
            集中度序列。
        """
        if df is None or df.empty:
            return pd.Series(dtype=float)

        mock = kwargs.get("mock", False)
        holdings = kwargs.get("holdings", None)
        top_n = kwargs.get("top_n", self.top_n)

        if mock:
            rng = np.random.default_rng(50)
            # 前10大持仓通常占 30%-60%
            conc = rng.uniform(0.3, 0.6)
            return pd.Series(conc, index=df.index, name=self.code)

        if not _validate_holdings(holdings, ["weight"]):
            logger.warning(
                "ConcentrationFactor: 持仓数据不可用，返回全 NaN"
            )
            return pd.Series(np.nan, index=df.index, name=self.code)

        weights = holdings["weight"].astype(float).sort_values(ascending=False)
        top_sum = weights.head(top_n).sum()
        return pd.Series(float(top_sum), index=df.index, name=self.code)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("fundamental_test")

    from analysis.factors.factor_base import FactorRegistry

    if FactorRegistry.count() == 0:
        for cls in [
            PEPercentileFactor, PBPercentileFactor, DividendYieldFactor,
            ValuationPercentileFactor, PEGFactor,
            ROEMeanFactor, RevenueGrowthFactor, ProfitGrowthFactor,
            QualityScoreFactor, ConcentrationFactor,
        ]:
            FactorRegistry.register(cls)

    log.info(f"已注册估值/质量因子数量: {FactorRegistry.count()}")
    for f in FactorRegistry.list_all():
        log.info(f"  - {f['code']}: {f['name']} ({f['category']})")

    # ---- 合成行情数据 ----
    np.random.seed(42)
    n = 252
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "close": close,
        "volume": np.random.randint(1e6, 1e7, n),
    })
    log.info(f"合成行情数据: {len(df)} 条")

    # ---- Mock 模式测试 ----
    log.info("\n=== Mock 模式测试 ===")

    # 估值类
    log.info("\n[估值类 - Mock]")
    pe_f = PEPercentileFactor()
    pe_s = pe_f.compute(df, mock=True)
    log.info(f"  PE分位: 最新={pe_s.iloc[-1]:.4f}, 非空={pe_s.dropna().shape[0]}")
    assert len(pe_s) == len(df), "长度应一致"
    assert pe_s.dropna().between(0, 1).all(), "PE 分位应在 [0, 1]"

    pb_f = PBPercentileFactor()
    pb_s = pb_f.compute(df, mock=True)
    log.info(f"  PB分位: 最新={pb_s.iloc[-1]:.4f}")
    assert len(pb_s) == len(df), "长度应一致"

    dy_f = DividendYieldFactor()
    dy_s = dy_f.compute(df, mock=True)
    log.info(f"  股息率: 最新={dy_s.iloc[-1]:.4%}")
    assert len(dy_s) == len(df), "长度应一致"

    val_f = ValuationPercentileFactor()
    val_s = val_f.compute(df, mock=True)
    log.info(f"  综合估值分位: 最新={val_s.iloc[-1]:.4f}")
    assert len(val_s) == len(df), "长度应一致"
    assert val_s.dropna().between(0, 1).all(), "综合分位应在 [0, 1]"

    peg_f = PEGFactor()
    peg_s = peg_f.compute(df, mock=True)
    log.info(f"  PEG: 最新={peg_s.iloc[-1]:.4f}")
    assert len(peg_s) == len(df), "长度应一致"

    # 质量类
    log.info("\n[质量类 - Mock]")
    roe_f = ROEMeanFactor()
    roe_s = roe_f.compute(df, mock=True)
    log.info(f"  ROE均值: 最新={roe_s.iloc[-1]:.4%}")
    assert len(roe_s) == len(df), "长度应一致"

    rev_f = RevenueGrowthFactor()
    rev_s = rev_f.compute(df, mock=True)
    log.info(f"  营收增长: 最新={rev_s.iloc[-1]:.4%}")
    assert len(rev_s) == len(df), "长度应一致"

    prof_f = ProfitGrowthFactor()
    prof_s = prof_f.compute(df, mock=True)
    log.info(f"  利润增长: 最新={prof_s.iloc[-1]:.4%}")
    assert len(prof_s) == len(df), "长度应一致"

    qs_f = QualityScoreFactor()
    qs_s = qs_f.compute(df, mock=True)
    log.info(f"  质量评分: 最新={qs_s.iloc[-1]:.2f}")
    assert len(qs_s) == len(df), "长度应一致"
    assert 0 <= qs_s.iloc[-1] <= 10, "质量评分应在 [0, 10]"

    conc_f = ConcentrationFactor(top_n=10)
    conc_s = conc_f.compute(df, mock=True)
    log.info(f"  持仓集中度: 最新={conc_s.iloc[-1]:.4%}")
    assert len(conc_s) == len(df), "长度应一致"
    assert 0 <= conc_s.iloc[-1] <= 1, "集中度应在 [0, 1]"

    # ---- 真实持仓数据测试 ----
    log.info("\n=== 真实持仓数据测试 ===")
    holdings = _generate_mock_holdings(n_stocks=50)
    log.info(f"  持仓股票数: {len(holdings)}")
    log.info(f"  权重和: {holdings['weight'].sum():.4f}")

    log.info("\n[估值类 - 持仓数据]")
    dy_s2 = dy_f.compute(df, holdings=holdings)
    log.info(f"  股息率: {dy_s2.iloc[-1]:.4%}")
    assert not np.isnan(dy_s2.iloc[-1]), "有持仓数据时不应为 NaN"

    peg_s2 = peg_f.compute(df, holdings=holdings)
    log.info(f"  PEG: {peg_s2.iloc[-1]:.4f}")

    log.info("\n[质量类 - 持仓数据]")
    roe_s2 = roe_f.compute(df, holdings=holdings)
    log.info(f"  ROE均值: {roe_s2.iloc[-1]:.4%}")
    assert not np.isnan(roe_s2.iloc[-1]), "有持仓数据时不应为 NaN"

    rev_s2 = rev_f.compute(df, holdings=holdings)
    log.info(f"  营收增长: {rev_s2.iloc[-1]:.4%}")

    prof_s2 = prof_f.compute(df, holdings=holdings)
    log.info(f"  利润增长: {prof_s2.iloc[-1]:.4%}")

    qs_s2 = qs_f.compute(df, holdings=holdings)
    log.info(f"  质量评分: {qs_s2.iloc[-1]:.2f}")
    assert 0 <= qs_s2.iloc[-1] <= 10, "质量评分应在 [0, 10]"

    conc_s2 = conc_f.compute(df, holdings=holdings)
    log.info(f"  持仓集中度: {conc_s2.iloc[-1]:.4%}")
    assert 0 <= conc_s2.iloc[-1] <= 1, "集中度应在 [0, 1]"

    # ---- 无数据降级测试 ----
    log.info("\n=== 无数据降级测试 ===")
    pe_nan = pe_f.compute(df)
    log.info(f"  PE分位(无数据): 全NaN={pe_nan.isna().all()}")
    assert pe_nan.isna().all(), "无数据时应全为 NaN"

    roe_nan = roe_f.compute(df)
    log.info(f"  ROE(无数据): 全NaN={roe_nan.isna().all()}")
    assert roe_nan.isna().all(), "无数据时应全为 NaN"

    # ---- 历史 PE/PB 测试 ----
    log.info("\n=== 历史 PE/PB 测试 ===")
    rng = np.random.default_rng(51)
    pe_hist = pd.Series(rng.uniform(10, 40, n), index=df.index)
    pe_s3 = pe_f.compute(df, pe_history=pe_hist)
    log.info(f"  PE分位(有历史): 最新={pe_s3.iloc[-1]:.4f}")
    assert len(pe_s3) == len(df), "长度应一致"
    assert pe_s3.dropna().between(0, 1).all(), "PE 分位应在 [0, 1]"

    pb_hist = pd.Series(rng.uniform(1, 5, n), index=df.index)
    val_s3 = val_f.compute(df, pe_history=pe_hist, pb_history=pb_hist)
    log.info(f"  综合估值分位(有历史): 最新={val_s3.iloc[-1]:.4f}")
    assert val_s3.dropna().between(0, 1).all(), "综合分位应在 [0, 1]"

    # ---- 注册表 ----
    val_list = FactorRegistry.list_by_category("valuation")
    qual_list = FactorRegistry.list_by_category("quality")
    log.info(f"\nvaluation 类别因子数: {len(val_list)}")
    log.info(f"quality 类别因子数: {len(qual_list)}")
    assert len(val_list) >= 5, f"估值因子应不少于 5 个，实际 {len(val_list)}"
    assert len(qual_list) >= 5, f"质量因子应不少于 5 个，实际 {len(qual_list)}"

    log.info("\n=== fundamental.py 冒烟测试通过 ===")
