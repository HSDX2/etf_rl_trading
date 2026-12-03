"""因子分析模块

对因子库（``analysis.factors``）计算出的因子做系统性评估，回答"因子是否有效、
能否用于选股"这一问题。主要包括：

1. **IC/IR 分析**：截面 IC（Information Coefficient）序列、IC 均值/标准差、
   IR（IC 均值 / IC 标准差）、IC 胜率、IC 衰减，衡量因子的预测能力与稳定性。
2. **分层回测**：按因子值分 N 组等权回测，对比高低组的年化收益/夏普/最大回撤，
   并构造多空组合（Top 组 - Bottom 组）检验单调性。
3. **因子相关性分析**：因子间相关系数矩阵，找出高相关因子对，辅助去冗余。
4. **因子有效性综合评价**：对多个因子统一做 IC/IR 分析并汇总排名。

设计要点
--------
- 所有接口都面向 ``{etf_code: DataFrame}`` 的行情数据字典，与因子引擎
  （``FactorEngine``）无缝衔接。
- 统一处理数据不足、除零、全 NaN 等边界情况，保证不崩溃。
- 分层回测采用简化实现：用调仓日的因子截面分组 + 区间等权持有近似，
  不做完整撮合与手续费模拟。

返回结构
--------
- ``ic_series(...)``                  : IC 序列（每个时点的截面相关系数）
- ``ic_ir_analysis(...)``            : 单因子完整 IC/IR 分析 dict
- ``factor_quantile_backtest(...)``  : 分层回测结果 dict
- ``factor_correlation(...)``        : 因子相关系数矩阵
- ``high_correlation_pairs(...)``    : 高相关因子对列表
- ``factor_summary_report(...)``     : 多因子 IC/IR 汇总表
- ``rank_factors(...)``              : 按 |IR| 排序的因子排名表
"""
from typing import Any, Dict, List, Optional, Tuple

import warnings

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)

# 直接运行本文件时，将项目根目录加入 sys.path，保证绝对导入可用
if __package__ in (None, ""):
    import os
    import sys
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

try:
    from .factors import FactorEngine
except ImportError:  # 直接运行本文件时退化为绝对导入
    from analysis.factors import FactorEngine

# 截面相关性计算所需的最少 ETF 数量
_MIN_OBS_FOR_IC = 3
# 交易日数（用于年化）
_TRADING_DAYS = 252


# =========================================================================
# 内部辅助
# =========================================================================
_ENGINE: Optional[FactorEngine] = None


def _get_engine() -> FactorEngine:
    """获取全局共享的因子计算引擎（懒加载单例）"""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = FactorEngine()
    return _ENGINE


def _to_datetime_index(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """将行情 DataFrame 转为以日期为索引的 DataFrame

    优先使用 ``date`` 列作为索引；若无 ``date`` 列且 index 本身可转日期则直接转换；
    否则返回空 DataFrame（避免把 RangeIndex 误当成纳秒时间戳）。

    Parameters
    ----------
    df : DataFrame, optional
        原始行情数据。

    Returns
    -------
    DataFrame
        日期索引、升序排列的 DataFrame；数据无效时返回空 DataFrame。
    """
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    else:
        if isinstance(df.index, pd.RangeIndex) or pd.api.types.is_integer_dtype(df.index):
            logger.warning("行情数据缺少 date 列且 index 非日期类型，无法对齐")
            return pd.DataFrame()
        try:
            df.index = pd.to_datetime(df.index)
        except Exception as e:
            logger.warning(f"index 无法转换为日期: {e}")
            return pd.DataFrame()
    return df.sort_index()


def _forward_return(close: pd.Series, forward_days: int) -> pd.Series:
    """计算前瞻收益率：``close.shift(-forward_days) / close - 1``

    表示持有 ``forward_days`` 天（含当日买入）的区间收益率，
    最后 ``forward_days`` 个值为 NaN。

    Parameters
    ----------
    close : Series
        收盘价序列（日期索引）。
    forward_days : int
        前瞻期（交易日）。

    Returns
    -------
    Series
        前瞻收益率序列。
    """
    if forward_days <= 0:
        return pd.Series(np.nan, index=close.index)
    return close.shift(-int(forward_days)) / close - 1.0


def _compute_metrics(nav: pd.Series, daily_ret: pd.Series) -> Dict[str, float]:
    """计算净值曲线的核心绩效指标

    Parameters
    ----------
    nav : Series
        净值曲线（日期索引，首值 1.0）。
    daily_ret : Series
        日收益率序列（与 nav 对齐，可含 NaN）。

    Returns
    -------
    dict
        - ``total_return``   : 累计收益率
        - ``annual_return``  : 年化收益率（252 交易日复利）
        - ``sharpe``         : 夏普比率（日收益均值 / 标准差 × √252）
        - ``max_drawdown``   : 最大回撤（负值）
    """
    if nav is None or len(nav) < 2:
        return {"total_return": 0.0, "annual_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}

    final = float(nav.iloc[-1])
    total_return = final - 1.0
    years = len(nav) / float(_TRADING_DAYS)
    if years > 0 and final > 0:
        annual_return = final ** (1.0 / years) - 1.0
    else:
        annual_return = -1.0 if final <= 0 else 0.0

    r = daily_ret.dropna()
    std = float(r.std()) if len(r) > 1 else 0.0
    sharpe = (float(r.mean()) / std * np.sqrt(_TRADING_DAYS)) if std > 0 else 0.0

    dd = (nav / nav.cummax() - 1.0).min()
    max_drawdown = float(dd) if not (dd is None or np.isnan(dd)) else 0.0

    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def _assign_groups(values: pd.Series, n_groups: int) -> pd.Series:
    """按因子值升序排序后均分为 N 组

    基于排名位置分组（非 ``pd.qcut``），保证每组至少 1 个成员，
    避免出现空组或 qcut 边界异常。Group 1 = 因子值最低，Group N = 最高。

    Parameters
    ----------
    values : Series
        某时点的截面因子值（已去除 NaN）。
    n_groups : int
        分组数（≥ 2，且 ≤ len(values)）。

    Returns
    -------
    Series
        每个标的对应的组号（1 ~ n_groups）。
    """
    n = len(values)
    ranks = values.rank(method="first")  # 1 ~ n
    per = n / float(n_groups)
    group = ((ranks - 1.0) // per).astype(int) + 1
    return group.clip(lower=1, upper=n_groups)


def _build_ic_panel(
    dfs: Dict[str, pd.DataFrame],
    factor_code: str,
    forward_days: int,
) -> pd.DataFrame:
    """构建 IC 分析用的面板数据

    对每只 ETF 计算因子序列与前瞻收益率，纵向拼接为
    ``(date, etf)`` 双层索引的 DataFrame，列为 ``factor`` / ``forward``。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: 行情 DataFrame}``。
    factor_code : str
        因子代码（需已在 FactorRegistry 注册）。
    forward_days : int
        前瞻收益率天数。

    Returns
    -------
    DataFrame
        index = (date, etf)，columns = [factor, forward]；无有效数据时为空表。
    """
    engine = _get_engine()
    frames: List[pd.DataFrame] = []
    for code, df in dfs.items():
        fdf = _to_datetime_index(df)
        if fdf.empty or "close" not in fdf.columns:
            continue
        try:
            factor_series = engine.compute_factor(fdf, factor_code).astype(float)
        except Exception as e:
            logger.warning(f"计算因子 {factor_code} 失败 etf={code}: {e}")
            continue
        close = fdf["close"].astype(float)
        forward = _forward_return(close, forward_days)
        tmp = pd.DataFrame({"factor": factor_series, "forward": forward})
        tmp["etf"] = code
        tmp.index.name = "date"
        frames.append(tmp)

    if not frames:
        return pd.DataFrame(columns=["factor", "forward"])

    panel = pd.concat(frames)
    panel = panel.reset_index().set_index(["date", "etf"]).sort_index()
    return panel


def _empty_ic_analysis(factor_code: str, forward_days: int) -> Dict[str, Any]:
    """数据不足时返回的空 IC 分析结果"""
    return {
        "factor_code": factor_code,
        "ic_mean": float("nan"),
        "ic_std": float("nan"),
        "ir": float("nan"),
        "ic_positive_ratio": float("nan"),
        "ic_max": float("nan"),
        "ic_min": float("nan"),
        "ic_series": pd.Series(dtype=float, name="ic"),
        "ic_percentiles": {f"{p}%": float("nan") for p in (5, 25, 50, 75, 95)},
        "ic_histogram": {"bins": [], "counts": []},
        "ic_decay": {1: float("nan"), 3: float("nan"), 5: float("nan"),
                     10: float("nan"), 20: float("nan")},
        "summary": f"因子 {factor_code}（forward {forward_days} 日）：有效 IC 样本不足，无法评估。",
    }


def _compute_ic_distribution(ic_clean: pd.Series) -> Tuple[Dict[str, float], Dict[str, list]]:
    """计算 IC 分布的统计量（分位数）与直方图数据

    Parameters
    ----------
    ic_clean : pd.Series
        去除缺失值后的 IC 序列。

    Returns
    -------
    (percentiles, histogram) : tuple[dict, dict]
        - ``percentiles``: ``{分位数: 值}``，分位数为 5/25/50/75/95
        - ``histogram``  : ``{"bins": [...], "counts": [...]}``，供直方图绘制
    """
    if ic_clean is None or len(ic_clean) == 0:
        empty_pcts = {f"{p}%": float("nan") for p in (5, 25, 50, 75, 95)}
        return empty_pcts, {"bins": [], "counts": []}

    vals = np.asarray(ic_clean, dtype=float)
    percentiles = {f"{p}%": float(np.percentile(vals, p)) for p in (5, 25, 50, 75, 95)}

    # 直方图：以 IC 全距为界，固定 12 个分箱
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < 1e-12:
        hi = lo + 1.0
    bins = np.linspace(lo, hi, 13)
    counts, _ = np.histogram(vals, bins=bins)
    histogram = {
        "bins": [float(b) for b in bins],
        "counts": [int(c) for c in counts],
    }
    return percentiles, histogram


def _empty_backtest(factor_code: str, n_groups: int) -> Dict[str, Any]:
    """数据不足时返回的空分层回测结果"""
    return {
        "factor_code": factor_code,
        "n_groups": n_groups,
        "group_curves": {g: pd.Series(dtype=float) for g in range(1, n_groups + 1)},
        "group_metrics": pd.DataFrame(
            columns=["total_return", "annual_return", "sharpe", "max_drawdown"]
        ),
        "long_short_curve": pd.Series(dtype=float),
        "long_short_metrics": {
            "total_return": 0.0, "annual_return": 0.0,
            "sharpe": 0.0, "max_drawdown": 0.0,
        },
        "dates": [],
        "summary": f"因子 {factor_code} 分层回测：数据不足（ETF 过少或区间过短），无法执行。",
    }


# =========================================================================
# 1. IC 序列计算
# =========================================================================
def ic_series(
    factor_values: pd.Series,
    forward_returns: pd.Series,
    method: str = "spearman",
) -> pd.Series:
    """计算 IC 序列（每个时点的截面相关系数）

    支持三种输入形态：

    1. **双层索引面板**：index 为 ``(date, etf)`` 的 MultiIndex，按日期分组
       计算截面相关系数，返回以日期为索引的 IC 序列（推荐用法）。
    2. **长表格式**：单层 index 但存在重复值（同一时点多只 ETF），
       同样按 index 分组计算每个时点的截面相关系数。
    3. **单截面**：单层 index 且无重复（同一时点的多只 ETF），
       返回仅含一个 IC 值的序列。

    Parameters
    ----------
    factor_values : Series
        因子值序列（与 ``forward_returns`` 对齐）。
    forward_returns : Series
        前瞻收益率序列（与 ``factor_values`` 同 index）。
    method : str, default "spearman"
        相关系数方法：``spearman`` / ``pearson`` / ``kendall``。

    Returns
    -------
    pd.Series
        以时点为索引的 IC 序列；数据不足时返回空 Series。
    """
    if factor_values is None or forward_returns is None:
        return pd.Series(dtype=float, name="ic")

    s1 = pd.Series(factor_values).astype(float)
    s2 = pd.Series(forward_returns).astype(float)
    common = s1.index.intersection(s2.index)
    if len(common) == 0:
        return pd.Series(dtype=float, name="ic")
    s1 = s1.reindex(common)
    s2 = s2.reindex(common)

    panel = pd.DataFrame({"factor": s1, "forward": s2}).dropna()
    if panel.empty:
        return pd.Series(dtype=float, name="ic")

    def _cross_sectional_corr(g: pd.DataFrame) -> float:
        """单时点的截面相关系数；样本不足或常数序列时返回 NaN"""
        if len(g) < _MIN_OBS_FOR_IC:
            return float("nan")
        # 任一输入为常数时相关系数无定义（同时避免 pandas 的 ConstantInputWarning）
        if g["factor"].nunique() < 2 or g["forward"].nunique() < 2:
            return float("nan")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = g["factor"].corr(g["forward"], method=method)
        except Exception as e:
            logger.warning(f"因子相关系数计算失败: {e}")
            return float("nan")
        return float(r) if not pd.isna(r) else float("nan")

    if isinstance(panel.index, pd.MultiIndex):
        # 第一个 level 视为时点（date）
        grouped = panel.groupby(level=0)
    elif panel.index.duplicated().any():
        # 长表格式：index 存在重复（同一时点多标的）
        grouped = panel.groupby(level=0)
    else:
        # 单截面：仅一个时点
        r = _cross_sectional_corr(panel)
        if np.isnan(r):
            return pd.Series(dtype=float, name="ic")
        return pd.Series([r], index=[common[-1]], name="ic")

    ic = grouped.apply(_cross_sectional_corr)
    ic = ic.dropna()
    return ic.rename("ic")


# =========================================================================
# 2. 完整 IC/IR 分析
# =========================================================================
def ic_ir_analysis(
    dfs: Dict[str, pd.DataFrame],
    factor_code: str,
    forward_days: int = 5,
    method: str = "spearman",
) -> dict:
    """单因子完整 IC/IR 分析

    流程：
    1. 对每只 ETF 计算因子序列和 ``forward_days`` 日前瞻收益率；
    2. 对齐后按日期做截面相关系数，得到 IC 序列；
    3. 计算 IC 均值 / 标准差 / IR / 胜率 / 极值；
    4. 做 IC 衰减分析（持有期 1/3/5/10/20 日的 IC 均值）。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: 行情 DataFrame}``。
    factor_code : str
        因子代码。
    forward_days : int, default 5
        主分析的前瞻收益率天数。
    method : str, default "spearman"
        相关系数方法。

    Returns
    -------
    dict
        - ``factor_code``        : 因子代码
        - ``ic_mean``            : IC 均值
        - ``ic_std``             : IC 标准差
        - ``ir``                 : IR = IC 均值 / IC 标准差
        - ``ic_positive_ratio``  : IC 胜率（IC > 0 的时点占比）
        - ``ic_max`` / ``ic_min``: IC 最大值 / 最小值
        - ``ic_series``          : IC 序列（用于绘图）
        - ``ic_decay``           : ``{1: v, 3: v, 5: v, 10: v, 20: v}`` 各持有期 IC 均值
        - ``summary``            : 文字摘要
    """
    if not dfs or not factor_code:
        return _empty_ic_analysis(factor_code or "", forward_days)

    panel = _build_ic_panel(dfs, factor_code, forward_days)
    ic = ic_series(panel["factor"], panel["forward"], method=method)
    ic_clean = ic.dropna()

    if ic_clean.empty:
        # 仍有少量数据但不足以计算时，做一次衰减分析里的数据量判断
        result = _empty_ic_analysis(factor_code, forward_days)
        result["ic_series"] = ic
        result["ic_decay"] = _compute_ic_decay(dfs, factor_code, method)
        return result

    ic_mean = float(ic_clean.mean())
    ic_std = float(ic_clean.std(ddof=1)) if len(ic_clean) > 1 else 0.0
    ir = ic_mean / ic_std if ic_std and ic_std > 0 else 0.0
    ic_positive_ratio = float((ic_clean > 0).mean())
    ic_max = float(ic_clean.max())
    ic_min = float(ic_clean.min())
    ic_percentiles, ic_histogram = _compute_ic_distribution(ic_clean)

    summary = (
        f"因子 {factor_code}（forward {forward_days} 日）：IC 均值 {ic_mean:+.4f}，"
        f"IC 标准差 {ic_std:.4f}，IR {ir:+.3f}，IC 胜率 {ic_positive_ratio:.1%}，"
        f"IC 区间 [{ic_min:+.4f}, {ic_max:+.4f}]，共 {len(ic_clean)} 个截面。"
    )

    return {
        "factor_code": factor_code,
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ir": ir,
        "ic_positive_ratio": ic_positive_ratio,
        "ic_max": ic_max,
        "ic_min": ic_min,
        "ic_series": ic,
        "ic_percentiles": ic_percentiles,
        "ic_histogram": ic_histogram,
        "ic_decay": _compute_ic_decay(dfs, factor_code, method),
        "summary": summary,
    }


def _compute_ic_decay(
    dfs: Dict[str, pd.DataFrame],
    factor_code: str,
    method: str = "spearman",
) -> Dict[int, float]:
    """计算 IC 衰减：不同前瞻持有期的 IC 均值

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: 行情 DataFrame}``。
    factor_code : str
        因子代码。
    method : str
        相关系数方法。

    Returns
    -------
    dict
        ``{1: v, 3: v, 5: v, 10: v, 20: v}``，数据不足时为 NaN。
    """
    decay: Dict[int, float] = {}
    for days in (1, 3, 5, 10, 20):
        try:
            sub_panel = _build_ic_panel(dfs, factor_code, days)
            sub_ic = ic_series(sub_panel["factor"], sub_panel["forward"], method=method).dropna()
            decay[days] = float(sub_ic.mean()) if not sub_ic.empty else float("nan")
        except Exception as e:
            logger.debug(f"IC 衰减计算失败 days={days} factor={factor_code}: {e}")
            decay[days] = float("nan")
    return decay


# =========================================================================
# 3. 分层回测
# =========================================================================
def factor_quantile_backtest(
    dfs: Dict[str, pd.DataFrame],
    factor_code: str,
    n_groups: int = 5,
    rebalance_days: int = 5,
    benchmark_code: Optional[str] = None,
    start_date: Optional[str] = None,
) -> dict:
    """因子分层回测

    按因子值将 ETF 均分为 N 组（Group 1 = 因子值最低，Group N = 最高），
    每组等权持有至下一调仓日，滚动构造净值曲线，并对比高低组与多空组合表现。

    简化实现说明
    ------------
    - 分组基于调仓日的因子截面（rank 分组，保证每组非空）；
    - 组内等权持有，日收益 = 组内成员日收益均值（不做权重漂移与手续费模拟）；
    - 调仓日因子值缺失的 ETF 不参与当期分组。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: 行情 DataFrame}``。
    factor_code : str
        因子代码。
    n_groups : int, default 5
        分组数（≥ 2，超过 ETF 数量时自动收缩）。
    rebalance_days : int, default 5
        调仓间隔（交易日）。
    benchmark_code : str, optional
        基准 ETF 代码（须在 ``dfs`` 中），返回其净值曲线与指标用于对比。
    start_date : str, optional
        回测起始日期（YYYY-MM-DD）。

    Returns
    -------
    dict
        - ``factor_code``       : 因子代码
        - ``n_groups``          : 实际分组数
        - ``group_curves``      : ``{group: 净值 Series}``
        - ``group_metrics``     : 每组指标 DataFrame
        - ``long_short_curve``  : 多空组合净值（Top 组 - Bottom 组）
        - ``long_short_metrics``: 多空组合指标 dict
        - ``dates``             : 回测日期列表（ISO 字符串）
        - ``summary``           : 文字摘要
    """
    if not dfs or not factor_code:
        return _empty_backtest(factor_code or "", n_groups)

    n_groups = max(2, int(n_groups))
    engine = _get_engine()

    # ---- 构建因子面板与收盘价面板 ----
    factor_frames: List[pd.Series] = []
    close_frames: List[pd.Series] = []
    for code, df in dfs.items():
        fdf = _to_datetime_index(df)
        if fdf.empty or "close" not in fdf.columns:
            continue
        try:
            factor_series = engine.compute_factor(fdf, factor_code).astype(float)
        except Exception as e:
            logger.warning(f"分层回测：因子 {factor_code} 计算失败 etf={code}: {e}")
            continue
        factor_frames.append(factor_series.rename(code))
        close_frames.append(fdf["close"].astype(float).rename(code))

    if not factor_frames:
        return _empty_backtest(factor_code, n_groups)

    factor_panel = pd.concat(factor_frames, axis=1).sort_index()
    close_panel = pd.concat(close_frames, axis=1).sort_index()
    common = factor_panel.index.intersection(close_panel.index)
    factor_panel = factor_panel.loc[common]
    close_panel = close_panel.loc[common]

    if start_date:
        mask = factor_panel.index >= pd.Timestamp(start_date)
        factor_panel = factor_panel[mask]
        close_panel = close_panel.reindex(factor_panel.index)

    n_etfs = factor_panel.shape[1]
    if n_groups > n_etfs:
        logger.warning(
            f"分层回测：分组数 {n_groups} 超过 ETF 数量 {n_etfs}，自动调整为 {n_etfs}"
        )
        n_groups = max(2, n_etfs)

    dates = factor_panel.index
    if len(dates) < 2:
        return _empty_backtest(factor_code, n_groups)

    daily_ret_panel = close_panel.pct_change()

    # ---- 确定有效调仓日（当日有效因子 ETF 数 >= 分组数） ----
    valid_rebalance = [
        i for i in range(0, len(dates), max(1, int(rebalance_days)))
        if int(factor_panel.iloc[i].notna().sum()) >= n_groups
    ]
    if not valid_rebalance:
        return _empty_backtest(factor_code, n_groups)

    periods: List[Tuple[int, int]] = []
    for k, t0 in enumerate(valid_rebalance):
        t1 = valid_rebalance[k + 1] if k + 1 < len(valid_rebalance) else len(dates) - 1
        if t1 > t0:
            periods.append((t0, t1))
    if not periods:
        return _empty_backtest(factor_code, n_groups)

    start_idx = valid_rebalance[0]

    # ---- 逐调仓周期分组并累加组内日收益 ----
    group_daily: Dict[int, Dict[pd.Timestamp, float]] = {
        g: {} for g in range(1, n_groups + 1)
    }
    for t0, t1 in periods:
        values = factor_panel.iloc[t0].dropna()
        groups = _assign_groups(values, n_groups)
        period_dates = dates[t0 + 1:t1 + 1]
        if len(period_dates) == 0:
            continue
        sub_ret = daily_ret_panel.loc[period_dates]
        for g in range(1, n_groups + 1):
            members = groups[groups == g].index
            if len(members) == 0:
                continue
            g_ret = sub_ret[members].mean(axis=1, skipna=True)
            for d, r in g_ret.items():
                if not pd.isna(r):
                    group_daily[g][d] = float(r)

    # ---- 组装净值曲线 ----
    curve_dates = dates[start_idx:]
    group_curves: Dict[int, pd.Series] = {}
    daily_by_group: Dict[int, pd.Series] = {}
    for g in range(1, n_groups + 1):
        daily = pd.Series(group_daily[g]).sort_index().reindex(curve_dates)
        daily_by_group[g] = daily
        group_curves[g] = (1.0 + daily.fillna(0.0)).cumprod()

    # ---- 多空组合（Top 组 - Bottom 组） ----
    ls_daily = daily_by_group[n_groups] - daily_by_group[1]
    ls_curve = (1.0 + ls_daily.fillna(0.0)).cumprod()

    # ---- 各组指标 ----
    metrics_rows = {
        g: _compute_metrics(group_curves[g], daily_by_group[g])
        for g in range(1, n_groups + 1)
    }
    group_metrics = pd.DataFrame.from_dict(metrics_rows, orient="index")
    group_metrics.index.name = "group"
    group_metrics = group_metrics.round(4)
    group_metrics["group"] = group_metrics.index  # 保留组号列，便于展示
    group_metrics = group_metrics[["group", "total_return", "annual_return",
                                   "sharpe", "max_drawdown"]]

    long_short_metrics = _compute_metrics(ls_curve, ls_daily)

    # ---- 基准组合 ----
    benchmark_curve: Optional[pd.Series] = None
    benchmark_metrics: Optional[Dict[str, float]] = None
    if benchmark_code and benchmark_code in dfs:
        bdf = _to_datetime_index(dfs[benchmark_code])
        if not bdf.empty and "close" in bdf.columns:
            bclose = bdf["close"].astype(float)
            b_ret = bclose.pct_change().reindex(curve_dates)
            benchmark_curve = (1.0 + b_ret.fillna(0.0)).cumprod()
            benchmark_metrics = _compute_metrics(benchmark_curve, b_ret)

    # ---- 摘要 ----
    g1 = metrics_rows[1]
    gN = metrics_rows[n_groups]
    ls = long_short_metrics
    if n_groups == 2:
        group_desc = f"Low 组年化 {g1['annual_return']:+.2%}，High 组年化 {gN['annual_return']:+.2%}"
    else:
        group_desc = (
            f"Group1 年化 {g1['annual_return']:+.2%}（回撤 {g1['max_drawdown']:.2%}），"
            f"Group{n_groups} 年化 {gN['annual_return']:+.2%}（回撤 {gN['max_drawdown']:.2%}）"
        )
    summary = (
        f"因子 {factor_code} 分层回测：{n_groups} 组 / {rebalance_days} 日调仓，"
        f"覆盖 {len(curve_dates)} 个交易日。{group_desc}，"
        f"多空年化 {ls['annual_return']:+.2%}，夏普 {ls['sharpe']:+.2f}。"
    )

    result: Dict[str, Any] = {
        "factor_code": factor_code,
        "n_groups": n_groups,
        "group_curves": group_curves,
        "group_metrics": group_metrics,
        "long_short_curve": ls_curve,
        "long_short_metrics": long_short_metrics,
        "dates": [d.strftime("%Y-%m-%d") for d in curve_dates],
        "summary": summary,
    }
    if benchmark_curve is not None and benchmark_metrics is not None:
        result["benchmark_code"] = benchmark_code
        result["benchmark_curve"] = benchmark_curve
        result["benchmark_metrics"] = benchmark_metrics
    return result


# =========================================================================
# 4. 因子相关性分析
# =========================================================================
def factor_correlation(
    factor_matrix: pd.DataFrame,
    method: str = "spearman",
) -> pd.DataFrame:
    """计算因子间相关系数矩阵

    Parameters
    ----------
    factor_matrix : DataFrame
        因子矩阵，行为样本（ETF 或日期），列为因子代码。
    method : str, default "spearman"
        相关系数方法：``pearson`` / ``spearman`` / ``kendall``。

    Returns
    -------
    DataFrame
        对称的相关系数矩阵；输入无效时返回空 DataFrame。
    """
    if factor_matrix is None or factor_matrix.empty:
        logger.warning("因子相关性分析：输入因子矩阵为空")
        return pd.DataFrame()
    try:
        corr = factor_matrix.corr(method=method)
        return corr
    except Exception as e:
        logger.error(f"因子相关性计算失败: {e}")
        return pd.DataFrame()


def high_correlation_pairs(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.7,
) -> List[Tuple[str, str, float]]:
    """找出高相关因子对

    Parameters
    ----------
    corr_matrix : DataFrame
        因子相关系数矩阵（``factor_correlation`` 的输出）。
    threshold : float, default 0.7
        相关系数绝对值阈值。

    Returns
    -------
    list[tuple[str, str, float]]
        ``(因子A, 因子B, 相关系数)`` 列表，按 |r| 降序排列，不含对角线。
    """
    if corr_matrix is None or corr_matrix.empty:
        return []

    cols = list(corr_matrix.columns)
    pairs: List[Tuple[str, str, float]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            try:
                r = corr_matrix.loc[c1, c2]
            except KeyError:
                continue
            if pd.isna(r):
                continue
            r = float(r)
            if abs(r) > threshold:
                pairs.append((c1, c2, r))

    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    return pairs


# =========================================================================
# 5. 因子有效性综合评价
# =========================================================================
def factor_summary_report(
    dfs: Dict[str, pd.DataFrame],
    factor_codes: List[str],
    forward_days: int = 5,
) -> pd.DataFrame:
    """多因子统一 IC/IR 汇总报告

    对每个因子执行 ``ic_ir_analysis``，汇总为一张评估表，并按 |IR| 分级：

    - ``强有效``：|IR| > 0.3
    - ``有效``  ：|IR| > 0.1
    - ``无效``  ：其他（含数据不足）

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: 行情 DataFrame}``。
    factor_codes : list[str]
        待评估的因子代码列表。
    forward_days : int, default 5
        前瞻收益率天数。

    Returns
    -------
    DataFrame
        列为 ``factor_code / ic_mean / ir / ic_positive_ratio / ic_decay_5 / status``。
    """
    if not factor_codes:
        return pd.DataFrame(columns=["factor_code", "ic_mean", "ir",
                                     "ic_positive_ratio", "ic_decay_5", "status"])

    rows: List[Dict[str, Any]] = []
    for code in factor_codes:
        try:
            result = ic_ir_analysis(dfs, code, forward_days=forward_days)
            ic_mean = result["ic_mean"]
            ir = result["ir"]
            ic_positive_ratio = result["ic_positive_ratio"]
            ic_decay_5 = result.get("ic_decay", {}).get(5, float("nan"))
        except Exception as e:
            logger.error(f"因子 {code} 汇总分析失败: {e}")
            ic_mean, ir, ic_positive_ratio, ic_decay_5 = (
                float("nan"), float("nan"), float("nan"), float("nan")
            )

        ir_abs = abs(ir) if not pd.isna(ir) else 0.0
        if ir_abs > 0.3:
            status = "强有效"
        elif ir_abs > 0.1:
            status = "有效"
        else:
            status = "无效"

        rows.append({
            "factor_code": code,
            "ic_mean": ic_mean,
            "ir": ir,
            "ic_positive_ratio": ic_positive_ratio,
            "ic_decay_5": ic_decay_5,
            "status": status,
        })

    return pd.DataFrame(rows, columns=[
        "factor_code", "ic_mean", "ir", "ic_positive_ratio", "ic_decay_5", "status",
    ])


def rank_factors(report: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """按 |IR| 对因子汇总报告排序，返回 Top K 因子

    Parameters
    ----------
    report : DataFrame
        ``factor_summary_report`` 的输出。
    top_k : int, default 10
        返回前 K 名。

    Returns
    -------
    DataFrame
        按 |IR| 降序排列的前 K 行（重置索引）。
    """
    if report is None or report.empty:
        return pd.DataFrame()

    df = report.copy()
    df["_ir_abs"] = df["ir"].abs().fillna(0.0)
    df = df.sort_values("_ir_abs", ascending=False).head(int(top_k))
    df = df.drop(columns="_ir_abs")
    return df.reset_index(drop=True)


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("factor_analysis_test")

    # 导入因子库（触发所有因子注册）
    from analysis.factors import FactorEngine, FactorRegistry
    from analysis.factor_analysis import (
        ic_series, ic_ir_analysis, factor_quantile_backtest,
        factor_correlation, high_correlation_pairs,
        factor_summary_report, rank_factors,
    )

    log.info(f"已注册因子数量: {FactorRegistry.count()}")

    # ---- 构造 5 只 ETF 的合成数据（含动量效应） ----
    # 每只 ETF 的日收益 = 持久趋势信号 s（AR(1)，自相关 0.9）+ 噪声 e。
    # 信号 s 的高持续性使"过去收益"（动量因子）能预测"未来收益"，产生正 IC。
    np.random.seed(42)
    n = 300
    codes = ["510300", "159915", "588000", "512880", "515220"]
    dfs_syn = {}
    for i, code in enumerate(codes):
        phi_s = 0.90  # 趋势信号的持久性（动量来源）
        u = np.random.randn(n) * 0.005   # 信号扰动
        e = np.random.randn(n) * 0.010   # 收益噪声
        s = np.zeros(n)
        for t in range(1, n):
            s[t] = phi_s * s[t - 1] + u[t]
        ret = s + e
        close = 10.0 * np.cumprod(1.0 + ret)
        dfs_syn[code] = pd.DataFrame({
            "date": pd.date_range("2023-01-02", periods=n, freq="B"),
            "open": close * (1 + np.random.randn(n) * 0.002),
            "high": close * (1 + np.abs(np.random.randn(n)) * 0.004),
            "low": close * (1 - np.abs(np.random.randn(n)) * 0.004),
            "close": close,
            "volume": np.random.randint(1_000_000, 10_000_000, n),
            "amount": np.random.randint(10_000_000, 100_000_000, n),
        })
    log.info(f"合成数据: {len(codes)} 只 ETF × {n} 个交易日")

    # ---- 1. IC/IR 分析 ----
    log.info("\n[1] IC/IR 分析 (ret_n, forward=5)")
    ic_result = ic_ir_analysis(dfs_syn, "ret_n", forward_days=5)
    log.info(f"  IC 均值={ic_result['ic_mean']:+.4f}, IC 标准差={ic_result['ic_std']:.4f}, "
             f"IR={ic_result['ir']:+.3f}, 胜率={ic_result['ic_positive_ratio']:.1%}")
    log.info(f"  IC 区间=[{ic_result['ic_min']:+.4f}, {ic_result['ic_max']:+.4f}], "
             f"IC 样本数={len(ic_result['ic_series'])}")
    log.info(f"  IC 衰减: { {k: round(v, 4) if not pd.isna(v) else None for k, v in ic_result['ic_decay'].items()} }")
    log.info(f"  {ic_result['summary']}")
    # 动量因子在构造的数据上应产生非零 IC
    assert not pd.isna(ic_result["ic_mean"]), "IC 均值不应为 NaN"
    assert abs(ic_result["ic_mean"]) > 0.01, (
        f"动量因子应产生显著非零 IC，实际 {ic_result['ic_mean']:.4f}"
    )
    assert len(ic_result["ic_series"]) > 50, "IC 序列样本数过少"

    # 直接调用 ic_series（双层索引面板）
    panel = _build_ic_panel(dfs_syn, "ret_n", 5)
    ic_direct = ic_series(panel["factor"], panel["forward"], method="spearman")
    assert len(ic_direct) == len(ic_result["ic_series"]), "ic_series 与 ic_ir_analysis 结果不一致"
    log.info(f"  ic_series 直接调用通过: {len(ic_direct)} 个时点")

    # ---- 2. 分层回测 ----
    log.info("\n[2] 分层回测 (ret_n, 5 组, 10 日调仓, 基准=510300)")
    bt = factor_quantile_backtest(dfs_syn, "ret_n", n_groups=5,
                                  rebalance_days=10, benchmark_code="510300")
    log.info(f"  {bt['summary']}")
    log.info(f"  分组指标:\n{bt['group_metrics'].to_string(index=False)}")
    ls = bt["long_short_metrics"]
    log.info(f"  多空组合: 年化 {ls['annual_return']:+.2%}, 夏普 {ls['sharpe']:+.2f}, "
             f"最大回撤 {ls['max_drawdown']:.2%}")
    assert len(bt["group_curves"]) == 5, "应有 5 组净值曲线"
    assert len(bt["group_curves"][1]) == len(bt["dates"]), "净值曲线与日期列表长度不一致"
    assert bt["benchmark_curve"] is not None, "基准曲线应存在"
    log.info(f"  基准({bt.get('benchmark_code')}) 年化 "
             f"{bt['benchmark_metrics']['annual_return']:+.2%}")

    # ---- 3. 因子相关性分析 ----
    log.info("\n[3] 因子相关性分析")
    engine = FactorEngine()
    factor_codes_list = ["ret_n", "ret_10", "ma_deviation", "vol_20", "rsi", "volume_ratio"]
    factor_matrix = engine.compute_cross_section(dfs_syn, factor_codes_list)
    corr_matrix = factor_correlation(factor_matrix, method="spearman")
    log.info(f"  相关系数矩阵 shape={corr_matrix.shape}")
    log.info(f"\n{corr_matrix.round(3).to_string()}")
    pairs = high_correlation_pairs(corr_matrix, threshold=0.5)
    log.info(f"  高相关因子对 (|r|>0.5): {len(pairs)} 对")
    for a, b, r in pairs:
        log.info(f"    {a} ~ {b}: {r:+.3f}")
    assert corr_matrix.shape == (6, 6), "相关系数矩阵应为 6x6"
    assert len(pairs) >= 1, "高相关因子对不应为空（ret_n 与 ret_10 高度相关）"
    # 阈值更高时应过滤掉部分组合
    pairs_strict = high_correlation_pairs(corr_matrix, threshold=0.95)
    assert len(pairs_strict) <= len(pairs), "高阈值应返回更少或相等的因子对"

    # ---- 4. 汇总报告与排名 ----
    log.info("\n[4] 因子有效性汇总报告 (forward=5)")
    report = factor_summary_report(dfs_syn, factor_codes_list, forward_days=5)
    log.info(f"\n{report.to_string(index=False)}")
    ranked = rank_factors(report, top_k=3)
    log.info(f"\nTop 3 因子:\n{ranked.to_string(index=False)}")
    assert len(report) == len(factor_codes_list), "报告行数应与因子数一致"
    assert list(report.columns) == [
        "factor_code", "ic_mean", "ir", "ic_positive_ratio", "ic_decay_5", "status"
    ], "报告列名不符合规范"
    assert len(ranked) <= 3, "Top K 不应超过 K"
    assert ranked.iloc[0]["status"] in ("强有效", "有效"), "动量因子应至少为有效"

    # ---- 边界情况：空数据 / 未知因子 ----
    log.info("\n[5] 边界情况")
    empty_ic = ic_ir_analysis({}, "ret_n")
    assert pd.isna(empty_ic["ic_mean"]), "空数据应返回 NaN IC"
    log.info(f"  空数据 IC 分析: {empty_ic['summary']}")
    empty_bt = factor_quantile_backtest({"510300": pd.DataFrame()}, "ret_n")
    log.info(f"  空数据分层回测: {empty_bt['summary']}")
    log.info(f"  相关系数矩阵(空): shape={factor_correlation(pd.DataFrame()).shape}")
    log.info(f"  高相关对(空): {high_correlation_pairs(pd.DataFrame())}")

    log.info("\n=== factor_analysis.py 冒烟测试通过 ===")
