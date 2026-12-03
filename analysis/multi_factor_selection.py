"""多因子选股模块（Multi-Factor Selection）

基于因子库（FactorEngine / FactorRegistry / 预处理工具）实现多因子选股的
核心逻辑，覆盖：因子打分、加权方式、定期调仓回测、Walk-Forward 滚动验证
以及结果可视化数据准备。

设计要点
--------
1. **多因子打分**：对截面因子矩阵做缺失值处理、缩尾、标准化（Z-Score /
   Rank / Min-Max），并按因子方向（``higher_is_better``）取负后加权求和，
   得到每只 ETF 的综合得分。
2. **四种加权方式**：
   - 等权（``equal_weights``）
   - 自定义权重（``custom_weights``，自动归一化）
   - 风险平价（``risk_parity_weights``，协方差迭代法，退化到逆标准差/等权）
   - optuna 权重优化（``optimize_weights_optuna``，最大化组合夏普，
     optuna 不可用时自动回退到风险平价）
3. **定期调仓回测**：每隔 N 个交易日用最新截面因子得分选 Top N，等权持有
   至下一调仓日，计算净值曲线与风险收益指标，并与基准（默认沪深300 = 510300）
   对比。
4. **Walk-Forward 滚动验证**：训练期用历史数据学习因子权重（风险平价或
   optuna），验证期用该权重做样本外选股回测，滚动窗口推进，汇总整体表现
   与权重稳定性。
5. **可视化数据准备**：雷达图数据（``{etf: {factor: score}}``）与选股配置
   对比表。

主要接口
--------
- :func:`score_factors`               多因子加权打分（综合得分 Series）
- :func:`score_factors_detailed`      详细打分结果（各因子标准化得分 + 综合得分）
- :func:`select_top_n`                按得分选 Top N（排名 / 得分 / 累计占比）
- :func:`equal_weights` / :func:`custom_weights` / :func:`risk_parity_weights`
- :func:`optimize_weights_optuna`     optuna 权重优化
- :func:`factor_selection_backtest`   多因子选股历史回测
- :func:`walk_forward_selection`      Walk-Forward 滚动验证
- :func:`radar_chart_data` / :func:`selection_compare_table`
"""
from typing import Any, Dict, List, Optional, Tuple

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
    from .factors import FactorEngine, FactorRegistry
    from .factors.preprocessing import (
        standardize_zscore,
        standardize_rank,
        standardize_minmax,
        winsorize,
    )
except ImportError:  # 直接运行本文件时退化为绝对导入
    from analysis.factors import FactorEngine, FactorRegistry
    from analysis.factors.preprocessing import (
        standardize_zscore,
        standardize_rank,
        standardize_minmax,
        winsorize,
    )

# optuna 懒加载：缺失时优雅降级
try:
    import optuna  # noqa: F401
    _HAS_OPTUNA = True
except ImportError:
    _HAS_OPTUNA = False

# 回测参数
TRANSACTION_COST: float = 3e-4   # 单边手续费率
TRADING_DAYS: int = 252          # 年化交易日数
_BENCHMARK_DEFAULT: str = "510300"  # 默认基准：沪深300ETF

# 行情对齐时保留的列
_PRICE_COLS: List[str] = ["open", "high", "low", "close", "volume", "amount"]


# =========================================================================
# 1. 多因子打分
# =========================================================================
def _factor_direction(code: str) -> float:
    """返回因子方向乘数

    因子元数据 ``higher_is_better=True`` → +1，``False`` → -1。
    因子未注册（如自定义因子）时默认按"越高越好"处理。

    Parameters
    ----------
    code : str
        因子代码。

    Returns
    -------
    float
        +1.0 或 -1.0。
    """
    try:
        if FactorRegistry.has(code):
            return 1.0 if FactorRegistry.get(code).higher_is_better else -1.0
    except Exception as e:
        logger.warning(f"查询因子方向失败 {code}: {e}")
    return 1.0


def _preprocess_scores(factor_matrix: pd.DataFrame,
                       weights: Optional[Dict[str, float]],
                       method: str = "zscore") -> Tuple[pd.DataFrame, Dict[str, float]]:
    """内部工具：因子矩阵预处理 + 权重归一化 + 方向调整

    处理流水线：缺失值（按列均值填充）→ 缩尾（上下 1%）→ 标准化 →
    方向取负 → 权重归一化（weights 为 None 时等权）。

    Parameters
    ----------
    factor_matrix : DataFrame
        截面因子矩阵，index = ETF 代码，columns = 因子代码。
    weights : dict[str, float], optional
        因子权重，None 表示等权；未出现在矩阵中的因子权重忽略。
    method : str, default "zscore"
        标准化方法：``"zscore"`` / ``"rank"`` / ``"minmax"`` / ``"none"``。

    Returns
    -------
    (clean, w) : tuple
        - clean：预处理后的因子矩阵（方向已调整，负向因子取负）
        - w：归一化后的权重字典（按绝对值归一化，支持负权重）
    """
    if factor_matrix is None or factor_matrix.empty:
        return pd.DataFrame(), {}

    clean = factor_matrix.astype(float).copy()

    # 1. 缺失值填充：按列均值（截面数据跨标的填充），仍为空填 0
    clean = clean.fillna(clean.mean(numeric_only=True))
    clean = clean.fillna(0.0)

    # 2. 缩尾（默认上下 1%），削弱极端值影响
    clean = clean.apply(lambda s: winsorize(s, limits=(0.01, 0.01)), axis=0)

    # 3. 标准化
    method = (method or "zscore").lower()
    if method == "zscore":
        clean = clean.apply(standardize_zscore, axis=0)
    elif method == "rank":
        clean = clean.apply(standardize_rank, axis=0)
    elif method == "minmax":
        clean = clean.apply(standardize_minmax, axis=0)
    elif method != "none":
        logger.warning(f"未知标准化方法 '{method}'，跳过标准化")

    # 4. 方向处理：higher_is_better=False 的因子取负（越小越好 → 取负后越大越好）
    for col in clean.columns:
        if _factor_direction(col) < 0:
            clean[col] = -clean[col]

    # 5. 权重归一化（None → 等权；按绝对值归一化，支持负权重）
    if weights is None:
        w: Dict[str, float] = {c: 1.0 for c in clean.columns}
    else:
        w = {c: float(weights.get(c, 0.0)) for c in clean.columns}
    total = sum(abs(v) for v in w.values())
    if total <= 0 or not np.isfinite(total):
        w = {c: 1.0 for c in clean.columns}
        total = len(w)
    w = {c: v / total for c, v in w.items()}

    return clean, w


def score_factors(factor_matrix: pd.DataFrame,
                  weights: Optional[Dict[str, float]] = None,
                  method: str = "zscore") -> pd.Series:
    """多因子加权打分：返回每只 ETF 的综合得分

    Parameters
    ----------
    factor_matrix : DataFrame
        截面因子矩阵（``FactorEngine.compute_cross_section`` 的输出），
        index = ETF 代码，columns = 因子代码。
    weights : dict[str, float], optional
        因子权重。None 时等权；未显式给出的因子权重视为 0。
    method : str, default "zscore"
        标准化方法：``"zscore"`` / ``"rank"`` / ``"minmax"`` / ``"none"``。

    Returns
    -------
    pd.Series
        index = ETF 代码，值为综合得分（越高越好），name = "total_score"。
    """
    clean, w = _preprocess_scores(factor_matrix, weights, method)
    if clean.empty:
        return pd.Series(dtype=float, name="total_score")

    total_score = sum(w[col] * clean[col] for col in clean.columns)
    return total_score.rename("total_score")


def score_factors_detailed(factor_matrix: pd.DataFrame,
                           weights: Optional[Dict[str, float]] = None,
                           method: str = "zscore") -> pd.DataFrame:
    """详细打分结果：每只 ETF 各因子标准化得分 + 综合得分

    与 :func:`score_factors` 使用同一预处理流水线（缺失值填充、缩尾、
    标准化、方向调整），额外保留每个因子的标准化得分列。

    Parameters
    ----------
    factor_matrix : DataFrame
        截面因子矩阵。
    weights : dict[str, float], optional
        因子权重，None 时等权。
    method : str, default "zscore"
        标准化方法。

    Returns
    -------
    pd.DataFrame
        index = ETF 代码；列 = 各因子标准化得分 + "total_score" 综合得分。
    """
    clean, w = _preprocess_scores(factor_matrix, weights, method)
    if clean.empty:
        return pd.DataFrame(columns=["total_score"])

    result = clean.copy()
    result["total_score"] = sum(w[col] * clean[col] for col in clean.columns)
    return result


def select_top_n(scores: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """按得分降序返回 Top N，附带排名、得分、累计得分占比

    Parameters
    ----------
    scores : pd.Series
        :func:`score_factors` 的输出（index = ETF 代码，值为得分）。
    top_n : int, default 5
        选中数量。

    Returns
    -------
    DataFrame
        列：``etf_code`` / ``score`` / ``rank`` / ``cum_ratio``。
        ``cum_ratio`` 为截至当前排名的累计得分（绝对值）占全部得分
        绝对值之和的比例，衡量得分集中度，取值 [0, 1]。
    """
    if scores is None or len(scores) == 0 or top_n <= 0:
        return pd.DataFrame(columns=["etf_code", "score", "rank", "cum_ratio"])

    s = scores.dropna().sort_values(ascending=False)
    top = s.head(int(top_n))
    total = float(s.abs().sum())
    cum = top.abs().cumsum()

    rows = []
    for i, (code, score) in enumerate(top.items(), start=1):
        rows.append({
            "etf_code": code,
            "score": round(float(score), 4),
            "rank": i,
            "cum_ratio": round(float(cum.iloc[i - 1] / total), 4) if total != 0 else 0.0,
        })
    return pd.DataFrame(rows)


# =========================================================================
# 2. 加权方式
# =========================================================================
def equal_weights(factor_codes: List[str]) -> Dict[str, float]:
    """等权：每个因子权重相同，权重和 = 1

    Parameters
    ----------
    factor_codes : list[str]
        因子代码列表。

    Returns
    -------
    dict[str, float]
        ``{factor_code: 1/N}``。
    """
    if not factor_codes:
        return {}
    w = 1.0 / len(factor_codes)
    return {code: w for code in factor_codes}


def custom_weights(factor_codes: List[str],
                   weights: Dict[str, float]) -> Dict[str, float]:
    """自定义权重（自动归一化，权重和 = 1）

    按绝对值归一化，支持传入负权重（用于反向因子）；缺失因子权重按 0 计；
    全部为 0 或无效时回退到等权。

    Parameters
    ----------
    factor_codes : list[str]
        因子代码列表。
    weights : dict[str, float]
        原始权重，如 ``{"ret_n": 0.4, "vol_20": 0.3}``。

    Returns
    -------
    dict[str, float]
        归一化后的权重。
    """
    if not factor_codes:
        return {}
    w = {c: float(weights.get(c, 0.0)) for c in factor_codes}
    total = sum(abs(v) for v in w.values())
    if total <= 0 or not np.isfinite(total):
        return equal_weights(factor_codes)
    return {c: v / total for c, v in w.items()}


def risk_parity_weights(factor_matrix: pd.DataFrame) -> Dict[str, float]:
    """风险平价加权

    思路：基于因子协方差矩阵，用迭代法求解"各因子边际风险贡献相等"的权重
    （权重与因子标准差成反比、与边际风险贡献成反比）。协方差矩阵不适定
    （奇异/零方差/NaN）时逐级退化为逆标准差、等权。

    Parameters
    ----------
    factor_matrix : DataFrame
        因子矩阵（多个样本），index = 样本（ETF 代码或日期），
        columns = 因子代码。

    Returns
    -------
    dict[str, float]
        ``{factor_code: weight}``，权重非负且和为 1。
    """
    if factor_matrix is None or factor_matrix.empty:
        return {}
    codes = list(factor_matrix.columns)
    if len(codes) == 1:
        return {codes[0]: 1.0}

    mat = factor_matrix.astype(float).copy()
    mat = mat.fillna(mat.mean(numeric_only=True)).fillna(0.0)

    # 简化方案：权重与因子标准差成反比
    std = mat.std(ddof=0)
    if std.isna().all():
        return equal_weights(codes)
    safe_std = std.where(std > 0)
    if safe_std.isna().all():
        return equal_weights(codes)
    fill_val = float(std[std > 0].max())
    inv_std = 1.0 / safe_std.fillna(fill_val)
    inv_std_sum = float(inv_std.sum())

    def _inv_std_weights() -> Dict[str, float]:
        if inv_std_sum <= 0:
            return equal_weights(codes)
        return {c: float(v / inv_std_sum) for c, v in zip(codes, inv_std.values)}

    # 完整方案：协方差矩阵迭代法（Maillard 风险平价迭代：w_i = σ_i / (Σw)_i）
    cov = mat.cov().values
    diag = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    if np.any(diag <= 1e-12) or np.any(np.isnan(diag)):
        return _inv_std_weights()

    n = len(codes)
    w = np.ones(n) / n
    converged = False
    for _ in range(500):
        sigma_w = cov @ w
        if np.any(sigma_w <= 1e-12) or not np.all(np.isfinite(sigma_w)):
            break
        w_new = diag / sigma_w
        w_new = w_new / w_new.sum()
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            converged = True
            break
        w = w_new

    if not converged or not np.all(np.isfinite(w)) or float(w.sum()) <= 0:
        return _inv_std_weights()

    return {c: float(v) for c, v in zip(codes, w)}


def optimize_weights_optuna(factor_matrix: pd.DataFrame,
                            returns: pd.DataFrame,
                            n_trials: int = 50) -> Dict[str, float]:
    """用 optuna 优化因子权重（最大化组合夏普）

    优化目标：给定一组因子权重 → 计算每只 ETF 的综合得分（方向已调整）→
    将得分映射为非负组合权重（长仓组合）→ 用 ``returns`` 计算组合日收益 →
    最大化年化夏普比率。optuna 不可用或优化失败时自动回退到
    :func:`risk_parity_weights`。

    Parameters
    ----------
    factor_matrix : DataFrame
        截面因子矩阵，index = ETF 代码，columns = 因子代码。
    returns : DataFrame
        ETF 日收益率矩阵，index = 日期，columns = ETF 代码
        （需与 factor_matrix 的 index 有交集）。
    n_trials : int, default 50
        optuna 采样次数。

    Returns
    -------
    dict[str, float]
        ``{factor_code: weight}``，权重非负且和为 1。
    """
    if factor_matrix is None or factor_matrix.empty:
        return {}
    codes = list(factor_matrix.columns)
    if len(codes) < 2:
        return equal_weights(codes)

    if not _HAS_OPTUNA:
        logger.warning("optuna 未安装，回退到风险平价加权")
        return risk_parity_weights(factor_matrix)
    if returns is None or returns.empty:
        logger.warning("未提供收益数据，无法用 optuna 优化，回退到风险平价加权")
        return risk_parity_weights(factor_matrix)

    etfs = [c for c in factor_matrix.index if c in returns.columns]
    if len(etfs) < 2:
        logger.warning("收益数据与因子矩阵的 ETF 交集不足，回退到风险平价加权")
        return risk_parity_weights(factor_matrix)

    ret_sub = returns[etfs].apply(pd.to_numeric, errors="coerce").dropna()
    if len(ret_sub) < 20:
        logger.warning("收益序列过短，无法稳定估计夏普，回退到风险平价加权")
        return risk_parity_weights(factor_matrix)

    # 预计算方向调整后的标准化得分（加速每次 trial）
    clean, _ = _preprocess_scores(factor_matrix, None, "zscore")
    clean_etfs = clean.reindex(etfs)

    def _portfolio_weights(weight_dict: Dict[str, float]) -> Optional[pd.Series]:
        """得分 → 非负归一化组合权重"""
        score = sum(weight_dict[c] * clean_etfs[c]
                    for c in codes if c in clean_etfs.columns)
        score = score.dropna()
        if score.empty:
            return None
        if score.max() > score.min():
            pw = score - score.min()
        else:
            pw = pd.Series(1.0, index=score.index)
        if float(pw.sum()) <= 0:
            return None
        return pw / pw.sum()

    def _objective(trial) -> float:
        raw = {c: trial.suggest_float(f"w_{c}", 0.0, 1.0) for c in codes}
        total = sum(raw.values())
        w = {c: v / total for c, v in raw.items()} if total > 0 \
            else {c: 1.0 / len(codes) for c in codes}
        pw = _portfolio_weights(w)
        if pw is None:
            return -1e9
        port_ret = (ret_sub * pw).sum(axis=1)
        std = float(port_ret.std(ddof=1))
        if std <= 0 or not np.isfinite(std):
            return -1e9
        return float(port_ret.mean() / std * np.sqrt(TRADING_DAYS))

    try:
        # 抑制 optuna 逐次 trial 的 INFO 日志
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(_objective, n_trials=max(2, int(n_trials)), show_progress_bar=False)
        best = study.best_params
        # best_params 的键为 "w_<factor_code>"，还原为因子代码
        best_clean = {c: float(best[f"w_{c}"]) for c in codes}
        total = sum(best_clean.values())
        if total <= 0:
            return equal_weights(codes)
        return {c: v / total for c, v in best_clean.items()}
    except Exception as e:
        logger.warning(f"optuna 权重优化失败: {e}，回退到风险平价加权")
        return risk_parity_weights(factor_matrix)


# =========================================================================
# 3. 内部工具：数据对齐与指标
# =========================================================================
def _align_dfs(dfs: Dict[str, pd.DataFrame]):
    """对齐所有 ETF 数据到公共日期轴

    以所有 ETF 日期并集为公共轴，逐只 reindex + ffill，
    再裁剪到公共起始日（所有标的都有数据的最早日期）。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: df}``。

    Returns
    -------
    (date_index, aligned_dfs, aligned_prices)
        - date_index : DatetimeIndex，公共日期轴
        - aligned_dfs : {code: 对齐后的 DataFrame（含 date 列）}
        - aligned_prices : {code: 对齐后的 close Series}
    """
    if not dfs:
        return None, {}, {}

    all_dates: List[pd.Timestamp] = []
    for d in dfs.values():
        if d is not None and not d.empty and "date" in d.columns:
            all_dates.extend(pd.to_datetime(d["date"]).tolist())
    if not all_dates:
        return None, {}, {}
    date_index = pd.DatetimeIndex(sorted(set(all_dates)))

    aligned_dfs: Dict[str, pd.DataFrame] = {}
    aligned_prices: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty or "date" not in d.columns:
            continue
        cols = ["date"] + [c for c in _PRICE_COLS if c in d.columns]
        tmp = d[cols].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")
        tmp = tmp.reindex(date_index).ffill()
        tmp.index.name = "date"  # reindex 会丢失索引名，reset_index 前恢复
        aligned_dfs[code] = tmp.reset_index()
        if "close" in tmp.columns:
            aligned_prices[code] = tmp["close"].astype(float)
        else:
            aligned_prices[code] = pd.Series(np.nan, index=date_index)

    if not aligned_dfs:
        return None, {}, {}

    # 公共起始日（所有标的都有数据的最早日期）
    first_dates = [s.first_valid_index() for s in aligned_prices.values()
                   if s.first_valid_index() is not None]
    if not first_dates:
        return None, {}, {}
    common_start = max(first_dates)
    mask = date_index >= common_start
    date_index = date_index[mask]
    for code in aligned_dfs:
        aligned_dfs[code] = aligned_dfs[code][
            aligned_dfs[code]["date"] >= common_start
        ].reset_index(drop=True)
    for code in aligned_prices:
        aligned_prices[code] = aligned_prices[code].reindex(date_index)

    return date_index, aligned_dfs, aligned_prices


def _slice_aligned(aligned_dfs: Dict[str, pd.DataFrame],
                   d0: pd.Timestamp,
                   d1: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    """按日期区间裁剪对齐后的数据（闭区间）"""
    return {
        code: df[(df["date"] >= d0) & (df["date"] <= d1)].reset_index(drop=True)
        for code, df in aligned_dfs.items()
    }


def _empty_metrics() -> Dict[str, float]:
    """空的指标字典"""
    return {
        "total_return": 0.0, "annualized": 0.0, "sharpe": 0.0,
        "max_drawdown": 0.0, "turnover": 0.0, "volatility": 0.0,
    }


def _compute_selection_metrics(net_values) -> Dict[str, float]:
    """计算净值序列的风险收益指标

    Parameters
    ----------
    net_values : list or array
        净值序列（首值为初始资金，如 1.0）。

    Returns
    -------
    dict
        total_return / annualized / sharpe / max_drawdown / volatility。
        （turnover 由调用方补充）
    """
    curve = np.asarray(net_values, dtype=float)
    if len(curve) < 2 or curve[-1] <= 0 or curve[0] <= 0:
        return _empty_metrics()

    total_return = float(curve[-1] / curve[0] - 1.0)
    n_days = max(len(curve) - 1, 1)
    annualized = float((1.0 + total_return) ** (TRADING_DAYS / n_days) - 1.0)

    log_rets = np.diff(np.log(np.maximum(curve, 1e-8)))
    std = float(np.std(log_rets, ddof=1)) if len(log_rets) > 1 else 0.0
    volatility = std * np.sqrt(TRADING_DAYS)
    sharpe = float(np.mean(log_rets) / std * np.sqrt(TRADING_DAYS)) if std > 0 else 0.0

    cummax = np.maximum.accumulate(curve)
    drawdown = curve / cummax - 1.0
    max_drawdown = float(drawdown.min())

    return {
        "total_return": total_return,
        "annualized": annualized,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "volatility": volatility,
        "turnover": 0.0,
    }


# =========================================================================
# 4. 选股回测
# =========================================================================
def _empty_selection_result(reason: str = "") -> dict:
    """数据不足时返回的空回测结果"""
    return {
        "net_curve": pd.Series(dtype=float),
        "benchmark_curve": pd.Series(dtype=float),
        "metrics": _empty_metrics(),
        "benchmark_metrics": {},
        "holdings_history": [],
        "dates": [],
        "summary": f"数据不足，无法回测{('：' + reason) if reason else ''}",
        "top_n": 0,
        "rebalance_days": 0,
        "factor_codes": [],
        "weights": None,
        "benchmark_code": _BENCHMARK_DEFAULT,
    }


def factor_selection_backtest(dfs: Dict[str, pd.DataFrame],
                              factor_codes: List[str],
                              weights: Optional[Dict[str, float]] = None,
                              top_n: int = 3,
                              rebalance_days: int = 5,
                              benchmark_code: Optional[str] = None,
                              start_date: Optional[str] = None) -> dict:
    """多因子选股策略历史回测

    策略逻辑：
    1. 每隔 ``rebalance_days`` 个交易日调仓一次；
    2. 调仓日用最新截面因子数据计算综合得分（:func:`score_factors`），选 Top N；
    3. 等权持有至下一调仓日（换仓时扣除单边手续费）；
    4. 计算净值曲线、年化收益、夏普、最大回撤、换手率；
    5. 与基准（默认沪深300 = 510300）对比；基准数据不可用（未在 dfs 中且
       拉取失败）时，benchmark_curve 为空、benchmark_metrics 为空字典。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: K线 DataFrame}``，需含 date / close（最好含 OHLCV）。
    factor_codes : list[str]
        参与打分的因子代码列表。
    weights : dict[str, float], optional
        因子权重，None 时等权。
    top_n : int, default 3
        每次持有的 ETF 数量。
    rebalance_days : int, default 5
        调仓周期（交易日）。
    benchmark_code : str, optional
        基准 ETF 代码，默认 "510300"（沪深300ETF）。
    start_date : str, optional
        回测起始日期（YYYY-MM-DD），None 表示从公共数据起点开始。

    Returns
    -------
    dict
        - ``net_curve``: 策略净值 Series（index = 日期）
        - ``benchmark_curve``: 基准净值 Series（从基准首个有效值归一化）
        - ``metrics``: {total_return, annualized, sharpe, max_drawdown, turnover, ...}
        - ``benchmark_metrics``: 基准同口径指标
        - ``holdings_history``: 每期持仓 [{date, codes, weights}]
        - ``dates``: 日期列表
        - ``summary``: 文字摘要
    """
    if not dfs or not factor_codes:
        return _empty_selection_result("ETF 或因子列表为空")
    top_n = max(1, int(top_n))
    rebalance_days = max(1, int(rebalance_days))

    date_index, aligned_dfs, aligned_prices = _align_dfs(dfs)
    if date_index is None or len(date_index) < rebalance_days + 10:
        return _empty_selection_result("数据不足")

    # start_date 过滤
    if start_date is not None:
        ts = pd.Timestamp(start_date)
        mask = date_index >= ts
        if int(mask.sum()) < rebalance_days + 10:
            return _empty_selection_result(f"{start_date} 之后数据不足")
        date_index = date_index[mask]
        for code in aligned_dfs:
            aligned_dfs[code] = aligned_dfs[code][
                aligned_dfs[code]["date"] >= ts
            ].reset_index(drop=True)
        for code in aligned_prices:
            aligned_prices[code] = aligned_prices[code].reindex(date_index)

    n_days = len(date_index)
    engine = FactorEngine()

    cash = 1.0                       # 初始资金归一化
    holdings: Dict[str, float] = {}  # {code: shares}
    net_curve: List[float] = []
    date_list: List[str] = []
    holdings_history: List[Dict[str, Any]] = []
    traded_value = 0.0               # 累计单边成交额（换手率）

    for t in range(n_days):
        d = date_index[t]
        date_str = d.strftime("%Y-%m-%d")
        date_list.append(date_str)

        # ---- 调仓日：选股换仓 ----
        if t % rebalance_days == 0:
            selected: List[str] = []
            try:
                cross = engine.compute_cross_section(
                    aligned_dfs, factor_codes, date=date_str
                )
                if not cross.empty:
                    scores = score_factors(cross, weights=weights, method="zscore")
                    scores = scores.dropna()
                    if len(scores) > 0:
                        selected = list(
                            scores.nlargest(min(top_n, len(scores))).index
                        )
            except Exception as e:
                logger.error(f"调仓日 {date_str} 因子打分失败: {e}")

            # 卖出全部持仓
            for code, shares in list(holdings.items()):
                px = aligned_prices[code].iloc[t]
                if pd.notna(px) and px > 0:
                    proceeds = shares * px
                    fee = proceeds * TRANSACTION_COST
                    cash += proceeds - fee
                    traded_value += proceeds
                holdings.pop(code, None)

            # 等权买入选中的标的（过滤无效价格）
            if selected:
                valid = [c for c in selected
                         if pd.notna(aligned_prices[c].iloc[t])
                         and aligned_prices[c].iloc[t] > 0]
                if valid:
                    budget = cash / len(valid)
                    for code in valid:
                        px = aligned_prices[code].iloc[t]
                        holdings[code] = budget * (1.0 - TRANSACTION_COST) / px
                        traded_value += budget
                    cash = 0.0

            holdings_history.append({
                "date": date_str,
                "codes": list(holdings.keys()),
                "weights": {c: 1.0 / len(holdings) for c in holdings} if holdings else {},
            })

        # ---- 当日净值 ----
        value = cash
        for code, shares in holdings.items():
            px = aligned_prices[code].iloc[t]
            if pd.notna(px):
                value += shares * px
        net_curve.append(float(value))

    net_series = pd.Series(net_curve, index=date_index, name="net_value")
    metrics = _compute_selection_metrics(net_curve)
    mean_value = float(np.mean(net_curve)) if net_curve else 1.0
    metrics["turnover"] = traded_value / mean_value if mean_value > 0 else 0.0

    # ---- 基准对比 ----
    benchmark_curve = pd.Series(dtype=float)
    benchmark_metrics: Dict[str, Any] = {}
    bench_code = benchmark_code or _BENCHMARK_DEFAULT
    bench_df = dfs.get(bench_code)
    if bench_df is None or bench_df.empty:
        # 尝试从数据源拉取（失败不影响回测主体）
        try:
            from data.data_loader import ETFDataProvider
            provider = ETFDataProvider()
            bench_df = provider.get_history_data(
                bench_code, start_date=str(date_index[0].date())
            )
        except Exception as e:
            logger.warning(f"基准 {bench_code} 数据获取失败: {e}")
            bench_df = None

    if bench_df is not None and not bench_df.empty and "close" in bench_df.columns:
        bench_prices = bench_df[["date", "close"]].copy()
        bench_prices["date"] = pd.to_datetime(bench_prices["date"])
        bench_prices = bench_prices.set_index("date")["close"].astype(float)
        aligned_bench = bench_prices.reindex(date_index).ffill()
        valid_bench = aligned_bench.dropna()
        if len(valid_bench) >= 10 and float(valid_bench.iloc[0]) > 0:
            base = float(valid_bench.iloc[0])
            bench_curve_vals = aligned_bench / base
            benchmark_curve = bench_curve_vals
            benchmark_metrics = _compute_selection_metrics(
                bench_curve_vals.dropna().values
            )

    # ---- 文字摘要 ----
    excess = metrics["total_return"] - benchmark_metrics.get("total_return", 0.0)
    parts = [
        f"多因子选股回测（{len(factor_codes)} 因子 × 持有 {top_n} 只 × "
        f"{rebalance_days} 天调仓）：",
        f"累计收益 {metrics['total_return']:+.2%}，年化 {metrics['annualized']:+.2%}，"
        f"夏普 {metrics['sharpe']:.2f}，最大回撤 {metrics['max_drawdown']:.2%}，"
        f"换手 {metrics['turnover']:.2f}",
    ]
    if not benchmark_curve.empty:
        parts.append(
            f"基准 {bench_code}：{benchmark_metrics.get('total_return', 0.0):+.2%}，"
            f"超额 {excess:+.2%}"
        )

    return {
        "net_curve": net_series,
        "benchmark_curve": benchmark_curve,
        "metrics": metrics,
        "benchmark_metrics": benchmark_metrics,
        "holdings_history": holdings_history,
        "dates": date_list,
        "summary": "；".join(parts),
        "top_n": top_n,
        "rebalance_days": rebalance_days,
        "factor_codes": list(factor_codes),
        "weights": weights,
        "benchmark_code": bench_code,
    }


# =========================================================================
# 5. Walk-Forward 滚动验证
# =========================================================================
def _train_weights(aligned_dfs: Dict[str, pd.DataFrame],
                   aligned_prices: Dict[str, pd.Series],
                   factor_codes: List[str],
                   date_index: pd.DatetimeIndex,
                   train_start: int,
                   train_end: int,
                   weight_method: str = "risk_parity",
                   n_trials: int = 30,
                   seed: int = 42) -> Dict[str, float]:
    """训练期学习因子权重

    用训练窗口最后一个交易日的截面因子矩阵计算权重：
    - ``weight_method="optuna"``：先尝试 optuna 优化（最大化组合夏普）
    - 默认/兜底：风险平价；再失败回退到等权。

    Parameters
    ----------
    aligned_dfs / aligned_prices / date_index
        对齐后的数据（:func:`_align_dfs` 的输出）。
    train_start / train_end : int
        训练窗口在 date_index 上的起止下标（含起点，不含终点）。
    weight_method : str, default "risk_parity"
        ``"risk_parity"`` 或 ``"optuna"``。
    n_trials : int, default 30
        optuna 采样次数。
    seed : int
        随机种子（透传给 optuna）。

    Returns
    -------
    dict[str, float]
        因子权重。
    """
    train_idx = date_index[train_start:train_end]
    last_date = train_idx[-1]
    engine = FactorEngine()

    cross = pd.DataFrame()
    try:
        cross = engine.compute_cross_section(
            aligned_dfs, factor_codes, date=last_date.strftime("%Y-%m-%d")
        )
    except Exception as e:
        logger.error(f"训练期截面计算失败: {e}")
    if cross is None or cross.empty or cross.shape[1] < 1:
        return equal_weights(factor_codes)

    if weight_method.lower() in ("optuna", "optimize"):
        # 训练窗口内各 ETF 日收益
        returns = pd.DataFrame({
            code: aligned_prices[code].reindex(train_idx).pct_change()
            for code in aligned_prices
        }).dropna()
        try:
            return optimize_weights_optuna(cross, returns, n_trials=n_trials)
        except Exception as e:
            logger.warning(f"训练期 optuna 权重优化失败: {e}，回退到风险平价")

    try:
        return risk_parity_weights(cross)
    except Exception as e:
        logger.warning(f"训练期风险平价权重计算失败: {e}，回退到等权")
        return equal_weights(factor_codes)


def _weight_stability(weights_list: List[Dict[str, float]]) -> float:
    """权重稳定性：相邻窗口权重平均绝对变化量（越小越稳定）"""
    if not weights_list or len(weights_list) < 2:
        return 0.0
    diffs: List[float] = []
    for a, b in zip(weights_list[:-1], weights_list[1:]):
        codes = set(a) | set(b)
        avg_diff = sum(abs(a.get(c, 0.0) - b.get(c, 0.0)) for c in codes)
        diffs.append(avg_diff / max(len(codes), 1))
    return float(np.mean(diffs))


def _empty_walk_forward_result(reason: str = "") -> dict:
    """数据不足时返回的空 Walk-Forward 结果"""
    return {
        "windows": [],
        "overall_net_curve": pd.Series(dtype=float),
        "overall_metrics": _empty_metrics(),
        "weight_stability": 0.0,
        "summary": reason or "数据不足，无法完成 Walk-Forward 验证",
    }


def walk_forward_selection(dfs: Dict[str, pd.DataFrame],
                           factor_codes: List[str],
                           train_days: int = 120,
                           test_days: int = 30,
                           top_n: int = 3,
                           rebalance_days: int = 5,
                           weight_method: str = "risk_parity",
                           n_trials: int = 30,
                           seed: int = 42) -> dict:
    """Walk-Forward 滚动验证

    流程：
    1. 训练期（前 ``train_days`` 天）：用历史截面数据学习因子权重
       （风险平价或 optuna）；
    2. 验证期（后 ``test_days`` 天）：用训练期权重做样本外选股回测
       （:func:`factor_selection_backtest`）；
    3. 窗口按 ``test_days`` 步长向前滚动推进；
    4. 拼接所有验证期的净值得到整体曲线，并计算整体指标与权重稳定性。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: K线 DataFrame}``。
    factor_codes : list[str]
        因子代码列表。
    train_days : int, default 120
        训练期长度（交易日）。
    test_days : int, default 30
        验证期长度（交易日），同时是窗口滚动步长。
    top_n : int, default 3
        每次持有的 ETF 数量。
    rebalance_days : int, default 5
        调仓周期（交易日）。
    weight_method : str, default "risk_parity"
        训练期权重学习方式：``"risk_parity"`` 或 ``"optuna"``。
    n_trials : int, default 30
        optuna 采样次数（仅 weight_method="optuna" 时生效）。
    seed : int
        随机种子。

    Returns
    -------
    dict
        - ``windows``: [{window_idx, train_range, test_range, weights, test_metrics}]
        - ``overall_net_curve``: 所有验证期拼接的净值 Series
        - ``overall_metrics``: 整体指标
        - ``weight_stability``: 权重稳定性（相邻窗口权重平均绝对变化）
        - ``summary``: 文字摘要
    """
    date_index, aligned_dfs, aligned_prices = _align_dfs(dfs)
    if date_index is None:
        return _empty_walk_forward_result("数据不足，无法进行 Walk-Forward 验证")

    train_days = max(20, int(train_days))
    test_days = max(10, int(test_days))
    if len(date_index) < train_days + test_days:
        return _empty_walk_forward_result(
            f"数据不足：至少需要 {train_days + test_days} 个交易日"
        )

    windows: List[Dict[str, Any]] = []
    overall_curves: List[float] = []
    overall_dates: List[str] = []
    prev_end = 1.0

    start = 0
    while start + train_days + test_days <= len(date_index):
        train_s, train_e = start, start + train_days
        test_s, test_e = train_e, train_e + test_days
        train_range = (date_index[train_s], date_index[train_e - 1])
        test_range = (date_index[test_s], date_index[test_e - 1])

        # 1. 训练期学习权重
        weights = _train_weights(
            aligned_dfs, aligned_prices, factor_codes, date_index,
            train_s, train_e,
            weight_method=weight_method, n_trials=n_trials, seed=seed,
        )

        # 2. 验证期选股回测
        test_dfs = _slice_aligned(aligned_dfs, test_range[0], test_range[1])
        test_result = factor_selection_backtest(
            test_dfs, factor_codes, weights=weights,
            top_n=top_n, rebalance_days=rebalance_days,
        )
        test_curve = test_result["net_curve"]
        test_dates = test_result["dates"]
        if test_curve is None or len(test_curve) < 2:
            start += test_days
            continue
        values = np.asarray(test_curve.values, dtype=float)
        if values[0] <= 0:
            start += test_days
            continue

        # 3. 归一化拼接（以验证期首值为基准，衔接上一段末尾）
        scaled = values * prev_end / values[0]
        if overall_dates and test_dates and test_dates[0] == overall_dates[-1]:
            overall_curves[-1] = float(scaled[0])
            seg, seg_dates = scaled[1:].tolist(), test_dates[1:]
        else:
            seg, seg_dates = scaled.tolist(), list(test_dates)
        overall_curves.extend(seg)
        overall_dates.extend(seg_dates)
        prev_end = float(scaled[-1])

        windows.append({
            "window_idx": len(windows) + 1,
            "train_range": f"{train_range[0].date()} ~ {train_range[1].date()}",
            "test_range": f"{test_range[0].date()} ~ {test_range[1].date()}",
            "train_days": train_days,
            "test_days": test_days,
            "weights": weights,
            "test_metrics": test_result["metrics"],
        })
        start += test_days

    if not windows:
        return _empty_walk_forward_result("所有窗口均无效，无法完成验证")

    overall_metrics = _compute_selection_metrics(overall_curves)
    stability = _weight_stability([w["weights"] for w in windows])
    overall_curve_series = pd.Series(
        overall_curves, index=pd.DatetimeIndex(overall_dates), name="net_value"
    )

    summary = (
        f"Walk-Forward 滚动验证：{len(windows)} 个窗口"
        f"（训练 {train_days} 天 + 验证 {test_days} 天，权重方式 {weight_method}），"
        f"样本外累计收益 {overall_metrics['total_return']:+.2%}，"
        f"年化 {overall_metrics['annualized']:+.2%}，"
        f"夏普 {overall_metrics['sharpe']:.2f}，"
        f"最大回撤 {overall_metrics['max_drawdown']:.2%}，"
        f"权重稳定性 {stability:.4f}"
    )

    return {
        "windows": windows,
        "overall_net_curve": overall_curve_series,
        "overall_metrics": overall_metrics,
        "weight_stability": float(stability),
        "summary": summary,
    }


# =========================================================================
# 6. 结果可视化数据准备
# =========================================================================
def radar_chart_data(scores_df: pd.DataFrame, top_n: int = 5) -> dict:
    """雷达图数据：{etf_code: {factor_code: score}}

    取 ``scores_df`` 中综合得分 Top N 的 ETF，返回每个 ETF 的各因子
    标准化得分，供 Plotly 雷达图（scatterpolar）绘制。

    Parameters
    ----------
    scores_df : DataFrame
        :func:`score_factors_detailed` 的输出（含 total_score 列）。
    top_n : int, default 5
        取综合得分前 N 名。

    Returns
    -------
    dict
        ``{etf_code: {factor_code: score}}``。
    """
    if scores_df is None or scores_df.empty:
        return {}

    if "total_score" in scores_df.columns:
        ranked = scores_df.sort_values("total_score", ascending=False).head(top_n)
        factor_cols = [c for c in scores_df.columns if c != "total_score"]
    else:
        ranked = scores_df.head(top_n)
        factor_cols = list(scores_df.columns)

    result: Dict[str, Dict[str, float]] = {}
    for code in ranked.index:
        result[str(code)] = {
            str(c): round(float(ranked.loc[code, c]), 4) for c in factor_cols
        }
    return result


def selection_compare_table(dfs: Dict[str, pd.DataFrame],
                            factor_codes: List[str],
                            configs: Optional[List[Dict[str, Any]]] = None,
                            benchmark_code: Optional[str] = None,
                            start_date: Optional[str] = None) -> pd.DataFrame:
    """对比不同选股配置的回测结果

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{etf_code: K线 DataFrame}``。
    factor_codes : list[str]
        因子代码列表。
    configs : list[dict], optional
        配置列表，每项含 ``name`` / ``weights`` / ``top_n`` / ``rebalance_days``。
        None 时默认对比 Top 2 / Top 3 / Top 5（等权、5 天调仓）。
    benchmark_code : str, optional
        基准代码，透传给 :func:`factor_selection_backtest`。
    start_date : str, optional
        回测起始日期，透传给 :func:`factor_selection_backtest`。

    Returns
    -------
    DataFrame
        各配置的指标对比表（按累计收益降序），含超额收益（相对基准）。
    """
    if not dfs or not factor_codes:
        return pd.DataFrame()

    if configs is None:
        configs = [{"name": f"Top{tn}", "top_n": tn} for tn in (2, 3, 5)]

    rows: List[Dict[str, Any]] = []
    bench_ret: Optional[float] = None
    for cfg in configs:
        name = cfg.get("name", "未命名")
        try:
            res = factor_selection_backtest(
                dfs, factor_codes,
                weights=cfg.get("weights"),
                top_n=cfg.get("top_n", 3),
                rebalance_days=cfg.get("rebalance_days", 5),
                benchmark_code=benchmark_code,
                start_date=start_date,
            )
            m = res["metrics"]
            if bench_ret is None and not res["benchmark_curve"].empty:
                bench_ret = res["benchmark_metrics"].get("total_return", 0.0)
            rows.append({
                "配置": name,
                "TopN": cfg.get("top_n", 3),
                "调仓周期": cfg.get("rebalance_days", 5),
                "累计收益": f"{m['total_return']:+.2%}",
                "年化收益": f"{m['annualized']:+.2%}",
                "夏普": f"{m['sharpe']:.3f}",
                "最大回撤": f"{m['max_drawdown']:+.2%}",
                "换手率": f"{m['turnover']:.2f}x",
                "超额收益": f"{m['total_return'] - bench_ret:+.2%}"
                if bench_ret is not None else "-",
            })
        except Exception as e:
            logger.warning(f"配置 {name} 回测失败: {e}")
            rows.append({
                "配置": name, "TopN": cfg.get("top_n", 3),
                "调仓周期": cfg.get("rebalance_days", 5),
                "累计收益": "失败", "年化收益": "-", "夏普": "-",
                "最大回撤": "-", "换手率": "-", "超额收益": "-",
            })

    table = pd.DataFrame(rows)
    if not table.empty:
        table["_sort"] = table["累计收益"].map(
            lambda x: float(x.rstrip("%")) if isinstance(x, str) and x.endswith("%")
            else -1e9
        )
        table = (table.sort_values("_sort", ascending=False)
                     .drop(columns=["_sort"]).reset_index(drop=True))
    return table


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("multi_factor_selection_test")

    # ---- 合成数据：6 只 ETF（510300 兼作基准） ----
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n)

    def _make_etf(seed: int, drift: float, vol: float = 0.015) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        returns = rng.normal(drift, vol, n)
        close = 10.0 * np.cumprod(1 + returns)
        return pd.DataFrame({
            "date": dates,
            "open": close * (1 + rng.normal(0, 0.003, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.006, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.006, n))),
            "close": close,
            "volume": rng.integers(1_000_000, 10_000_000, n),
            "amount": rng.integers(10_000_000, 100_000_000, n),
        })

    etf_codes = ["510300", "159915", "512880", "510500", "588000", "512760"]
    drifts = {"510300": 0.0003, "159915": 0.0009, "512880": -0.0002,
              "510500": 0.0005, "588000": 0.0011, "512760": 0.0007}
    vols = {"510300": 0.012, "159915": 0.018, "512880": 0.016,
            "510500": 0.014, "588000": 0.020, "512760": 0.015}
    dfs = {c: _make_etf(i, drifts[c], vols[c]) for i, c in enumerate(etf_codes)}

    factor_codes = ["ret_n", "ma_deviation", "vol_20", "macd", "volume_ratio"]
    log.info(f"ETF 池: {etf_codes}")
    log.info(f"因子: {factor_codes}")

    # ---- 1. 因子打分 ----
    engine = FactorEngine()
    cross = engine.compute_cross_section(dfs, factor_codes)
    log.info(f"\n[打分] 截面因子矩阵 shape={cross.shape}")
    log.info(f"  截面数据:\n{cross.round(4)}")

    scores = score_factors(cross, method="zscore")
    log.info(f"  综合得分: {scores.round(4).to_dict()}")
    assert isinstance(scores, pd.Series), "得分应为 Series"
    assert list(scores.index) == etf_codes, "得分索引应为 ETF 代码"

    detailed = score_factors_detailed(cross, method="zscore")
    log.info(f"\n[打分] 详细结果:\n{detailed.round(3)}")
    assert "total_score" in detailed.columns, "应包含 total_score 列"
    assert np.allclose(detailed["total_score"].values, scores.values), "综合得分应一致"

    # 方向处理验证：vol_20 为负向因子，标准化后应被取负
    if "vol_20" in cross.columns:
        corr_vol = detailed["vol_20"].corr(cross["vol_20"])
        assert corr_vol < -0.99, f"vol_20 应被取负，corr={corr_vol}"
        log.info(f"  方向处理验证: vol_20（负向因子）与原始值相关系数 {corr_vol:.3f}（应≈-1）")

    top3 = select_top_n(scores, top_n=3)
    log.info(f"\n[TopN] Top 3:\n{top3.to_string(index=False)}")
    assert len(top3) == 3 and list(top3["rank"]) == [1, 2, 3], "TopN 排名错误"
    assert top3["score"].is_monotonic_decreasing, "得分应降序"

    # ---- 2. 加权方式 ----
    ew = equal_weights(factor_codes)
    cw = custom_weights(factor_codes, {"ret_n": 0.4, "ma_deviation": 0.3, "macd": 0.3})
    rp = risk_parity_weights(cross)
    log.info(f"\n[加权] 等权: {ew}")
    log.info(f"  自定义权重: {cw}")
    log.info(f"  风险平价: {dict((k, round(v, 4)) for k, v in rp.items())}")
    assert abs(sum(ew.values()) - 1.0) < 1e-9, "等权应归一化"
    assert abs(sum(cw.values()) - 1.0) < 1e-9, "自定义权重应归一化"
    assert abs(sum(rp.values()) - 1.0) < 1e-9, "风险平价应归一化"
    assert all(v >= 0 for v in rp.values()), "风险平价权重应非负"

    # optuna 优化（小规模验证）
    returns_df = pd.DataFrame({c: dfs[c]["close"].pct_change() for c in etf_codes}).dropna()
    ow = optimize_weights_optuna(cross, returns_df, n_trials=20)
    log.info(f"  optuna 最优权重: {dict((k, round(v, 3)) for k, v in ow.items())}")
    assert abs(sum(ow.values()) - 1.0) < 1e-9, "optuna 权重应归一化"

    # ---- 3. 选股回测 ----
    log.info("\n[回测] 多因子选股回测（Top3，5 天调仓，基准 510300）")
    bt = factor_selection_backtest(dfs, factor_codes, weights=ew, top_n=3,
                                   rebalance_days=5, benchmark_code="510300")
    log.info(f"  {bt['summary']}")
    log.info(f"  metrics: {dict((k, round(v, 4) if isinstance(v, float) else v) for k, v in bt['metrics'].items())}")
    log.info(f"  benchmark_metrics: {dict((k, round(v, 4) if isinstance(v, float) else v) for k, v in bt['benchmark_metrics'].items())}")
    log.info(f"  净值曲线长度: {len(bt['net_curve'])}，持仓记录: {len(bt['holdings_history'])} 期")
    log.info(f"  最近一期持仓: {bt['holdings_history'][-1] if bt['holdings_history'] else '无'}")
    assert len(bt["net_curve"]) == len(bt["dates"]), "净值与日期长度应一致"
    assert len(bt["net_curve"]) > 0, "净值曲线不应为空"
    assert np.isfinite(bt["metrics"]["sharpe"]), "夏普应为有限值"
    assert not bt["benchmark_curve"].empty, "基准曲线不应为空（510300 在池内）"

    # ---- 4. Walk-Forward ----
    log.info("\n[Walk-Forward] 训练 100 天 + 验证 40 天，风险平价权重")
    wf = walk_forward_selection(dfs, factor_codes, train_days=100, test_days=40,
                                top_n=3, rebalance_days=5)
    log.info(f"  {wf['summary']}")
    for w in wf["windows"]:
        log.info(f"  窗口{w['window_idx']}: 训练 {w['train_range']} → 验证 {w['test_range']}, "
                 f"权重 {dict((k, round(v, 3)) for k, v in w['weights'].items())}, "
                 f"验证收益 {w['test_metrics']['total_return']:+.2%}")
    log.info(f"  整体净值长度: {len(wf['overall_net_curve'])}，权重稳定性: {wf['weight_stability']:.4f}")
    assert len(wf["windows"]) >= 1, "应至少有一个有效窗口"
    assert len(wf["overall_net_curve"]) > 0, "整体净值不应为空"
    assert wf["weight_stability"] >= 0.0, "权重稳定性不应为负"

    # ---- 5. 可视化数据准备 ----
    radar = radar_chart_data(detailed, top_n=3)
    log.info(f"\n[可视化] 雷达图数据（Top3）: keys={list(radar.keys())}")
    assert len(radar) == 3 and all(f in radar[list(radar.keys())[0]] for f in factor_codes), "雷达图数据不完整"

    comp = selection_compare_table(dfs, factor_codes, benchmark_code="510300")
    log.info(f"[可视化] 配置对比表:\n{comp.to_string(index=False)}")
    assert len(comp) == 3, "应有 3 行配置对比"

    log.info("\n=== multi_factor_selection.py 冒烟测试通过 ===")
