"""因子预处理工具

提供因子研究中常用的数据预处理函数，包括标准化、极端值处理、缺失值填充、
中性化等，支持单因子 Series 和多因子 DataFrame 批量处理。

设计要点
--------
1. **标准化**：Z-Score / Rank / Min-Max 三种常用方式。
2. **极端值处理**：Winsorize（缩尾）和 MAD（中位数绝对偏差）法。
3. **缺失值处理**：前向填充 / 均值 / 中位数 / 插值。
4. **中性化**：分组中性化（去均值）和线性回归中性化（取残差）。
5. **批量预处理**：对因子矩阵 DataFrame 做统一的预处理流水线。
"""
from typing import Tuple

import numpy as np
import pandas as pd

import logging
logger = logging.getLogger(__name__)


# =========================================================================
# 1. 标准化
# =========================================================================
def standardize_zscore(series: pd.Series) -> pd.Series:
    """Z-Score 标准化（零均值、单位方差）

    公式：``z = (x - mean) / std``

    Parameters
    ----------
    series : pd.Series
        原始因子序列。

    Returns
    -------
    pd.Series
        标准化后的序列，均值≈0，标准差≈1。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    mu = s.mean()
    sigma = s.std(ddof=0)
    if sigma == 0 or np.isnan(sigma):
        logger.debug("Z-Score 标准化：标准差为 0 或 NaN，返回全 0")
        return pd.Series(0.0, index=s.index, name=series.name)
    return (s - mu) / sigma


def standardize_rank(series: pd.Series) -> pd.Series:
    """Rank 标准化（排名百分比）

    将因子值转换为 [0, 1] 区间的排名百分比，1 表示最大，0 表示最小。
    对异常值不敏感，常用于截面因子比较。

    Parameters
    ----------
    series : pd.Series
        原始因子序列。

    Returns
    -------
    pd.Series
        排名百分比序列，取值范围 [0, 1]。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    ranked = s.rank(method="average", pct=True)
    return ranked


def standardize_minmax(series: pd.Series) -> pd.Series:
    """Min-Max 标准化到 [0, 1]

    公式：``x_norm = (x - min) / (max - min)``

    Parameters
    ----------
    series : pd.Series
        原始因子序列。

    Returns
    -------
    pd.Series
        标准化后的序列，取值范围 [0, 1]。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    s_min = s.min()
    s_max = s.max()
    rng = s_max - s_min
    if rng == 0 or np.isnan(rng):
        logger.debug("Min-Max 标准化：极差为 0 或 NaN，返回全 0.5")
        return pd.Series(0.5, index=s.index, name=series.name)
    return (s - s_min) / rng


# =========================================================================
# 2. 极端值处理
# =========================================================================
def winsorize(series: pd.Series,
              limits: Tuple[float, float] = (0.01, 0.01)) -> pd.Series:
    """缩尾处理（Winsorize）

    将上下限之外的极端值截断到对应分位数。

    Parameters
    ----------
    series : pd.Series
        原始因子序列。
    limits : tuple[float, float], default (0.01, 0.01)
        上下缩尾比例，(lower, upper)，如 (0.01, 0.01) 表示
        上下各 1% 的数据被缩尾。

    Returns
    -------
    pd.Series
        缩尾后的序列。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    lower_pct = limits[0] * 100
    upper_pct = (1.0 - limits[1]) * 100
    lower_val = np.nanpercentile(s, lower_pct)
    upper_val = np.nanpercentile(s, upper_pct)
    result = s.clip(lower=lower_val, upper=upper_val)
    logger.debug(
        f"Winsorize: 下限 {lower_val:.4f} ({limits[0]:.1%}), "
        f"上限 {upper_val:.4f} ({limits[1]:.1%})"
    )
    return result


def mad_outlier(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """MAD 法处理异常值

    使用中位数绝对偏差（Median Absolute Deviation）识别异常值，
    并用中位数 ± threshold × MAD 替换。相比标准差法，MAD 对
    极端值更稳健。

    公式：
    - MAD = median(|x - median(x)|)
    - 上下界 = median ± threshold × 1.4826 × MAD

    Parameters
    ----------
    series : pd.Series
        原始因子序列。
    threshold : float, default 3.0
        MAD 倍数阈值，默认 3.0（约等于正态分布 3σ）。

    Returns
    -------
    pd.Series
        处理后的序列，异常值被替换为边界值。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0 or np.isnan(mad):
        logger.debug("MAD 为 0 或 NaN，无法识别异常值，返回原序列")
        return s
    # 1.4826 是正态分布下 MAD 与 σ 的比例系数
    scale = threshold * 1.4826 * mad
    lower = med - scale
    upper = med + scale
    result = s.clip(lower=lower, upper=upper)
    n_outliers = int(((s < lower) | (s > upper)).sum())
    logger.debug(f"MAD 异常值处理: 中位数={med:.4f}, MAD={mad:.4f}, "
                 f"阈值=[{lower:.4f}, {upper:.4f}], 异常值数={n_outliers}")
    return result


# =========================================================================
# 3. 缺失值处理
# =========================================================================
def fill_na(series: pd.Series, method: str = "ffill") -> pd.Series:
    """缺失值填充

    Parameters
    ----------
    series : pd.Series
        含缺失值的序列。
    method : str, default "ffill"
        填充方式：
        - ``"ffill"``：前向填充（用上一个有效值填充）
        - ``"bfill"``：后向填充
        - ``"mean"``：均值填充
        - ``"median"``：中位数填充
        - ``"interpolate"``：线性插值

    Returns
    -------
    pd.Series
        填充后的序列。
    """
    if series is None or len(series) == 0:
        return pd.Series(dtype=float)
    s = series.astype(float)
    method = method.lower()

    if method == "ffill":
        result = s.ffill()
    elif method == "bfill":
        result = s.bfill()
    elif method == "mean":
        mean_val = s.mean()
        result = s.fillna(mean_val)
    elif method == "median":
        median_val = s.median()
        result = s.fillna(median_val)
    elif method == "interpolate":
        result = s.interpolate(method="linear")
    else:
        logger.warning(f"未知填充方法 '{method}'，使用 ffill")
        result = s.ffill()

    # 首尾仍可能有 NaN（如 ffill 时第一个值为 NaN），再兜底
    if result.isna().any():
        result = result.bfill().ffill()

    return result


# =========================================================================
# 4. 中性化
# =========================================================================
def neutralize_by_group(factor_values: pd.Series, groups: pd.Series) -> pd.Series:
    """分组中性化（组内去均值）

    对每个分组内的因子值减去组均值，消除组间差异的影响。
    常用于行业中性化、市值中性化等。

    Parameters
    ----------
    factor_values : pd.Series
        原始因子值。
    groups : pd.Series
        分组标签，与 factor_values 等长、同索引。

    Returns
    -------
    pd.Series
        中性化后的因子值（组内残差）。
    """
    if factor_values is None or groups is None:
        return pd.Series(dtype=float)
    if len(factor_values) != len(groups):
        raise ValueError("factor_values 和 groups 长度必须一致")

    s = factor_values.astype(float)
    g = pd.Series(groups.values, index=s.index)
    group_means = s.groupby(g).transform("mean")
    result = s - group_means
    return result


def neutralize_linear(factor_values: pd.Series,
                      control_vars: pd.DataFrame) -> pd.Series:
    """线性回归中性化

    将因子值对控制变量做线性回归，取残差作为中性化后的因子值。
    消除控制变量对因子的线性影响。

    Parameters
    ----------
    factor_values : pd.Series
        原始因子值。
    control_vars : DataFrame
        控制变量矩阵，每行对应一个样本，每列对应一个控制变量。

    Returns
    -------
    pd.Series
        中性化后的因子值（回归残差）。
    """
    if factor_values is None or control_vars is None:
        return pd.Series(dtype=float)
    if len(factor_values) != len(control_vars):
        raise ValueError("factor_values 和 control_vars 长度必须一致")

    y = factor_values.astype(float).values
    X = control_vars.astype(float).values

    # 添加截距项
    X_with_intercept = np.column_stack([np.ones(len(X)), X])

    # 处理 NaN：仅使用完整样本
    valid_mask = ~(np.isnan(y) | np.isnan(X_with_intercept).any(axis=1))
    if valid_mask.sum() < X_with_intercept.shape[1] + 1:
        logger.warning("线性中性化：有效样本不足，返回原序列")
        return factor_values.astype(float)

    y_valid = y[valid_mask]
    X_valid = X_with_intercept[valid_mask]

    # 最小二乘求解
    try:
        beta, _, _, _ = np.linalg.lstsq(X_valid, y_valid, rcond=None)
    except np.linalg.LinAlgError as e:
        logger.warning(f"线性中性化：最小二乘求解失败: {e}")
        return factor_values.astype(float)

    # 计算全部样本的残差
    residuals = np.full(len(y), np.nan)
    residuals[valid_mask] = y_valid - X_valid @ beta

    # 对无效样本也做预测（如果控制变量有效）
    invalid_mask = ~valid_mask
    if invalid_mask.any():
        X_invalid = X_with_intercept[invalid_mask]
        nan_invalid = np.isnan(X_invalid).any(axis=1)
        predict_mask = ~nan_invalid
        if predict_mask.any():
            pred_idx = np.where(invalid_mask)[0][predict_mask]
            residuals[pred_idx] = y[pred_idx] - X_invalid[predict_mask] @ beta

    return pd.Series(residuals, index=factor_values.index, name=factor_values.name)


# =========================================================================
# 5. 批量预处理
# =========================================================================
def preprocess_factor_matrix(df: pd.DataFrame,
                             method: str = "zscore",
                             winsorize_limits: Tuple[float, float] = None,
                             fill_method: str = "ffill") -> pd.DataFrame:
    """对因子矩阵 DataFrame 做批量预处理

    处理流水线：缺失值填充 → 缩尾（可选） → 标准化。

    Parameters
    ----------
    df : DataFrame
        因子矩阵，每列为一个因子，每行一个样本。
    method : str, default "zscore"
        标准化方法：``"zscore"`` / ``"rank"`` / ``"minmax"`` / ``"none"``。
    winsorize_limits : tuple[float, float], optional
        缩尾比例，如 (0.01, 0.01)。None 表示不缩尾。
    fill_method : str, default "ffill"
        缺失值填充方法，参见 :func:`fill_na`。

    Returns
    -------
    DataFrame
        预处理后的因子矩阵，与输入同形状、同索引同列名。
    """
    if df is None or df.empty:
        return pd.DataFrame()

    result = df.copy()

    # 1. 缺失值填充
    for col in result.columns:
        result[col] = fill_na(result[col], method=fill_method)

    # 2. 缩尾
    if winsorize_limits is not None:
        for col in result.columns:
            result[col] = winsorize(result[col], limits=winsorize_limits)

    # 3. 标准化
    method = method.lower()
    if method == "zscore":
        for col in result.columns:
            result[col] = standardize_zscore(result[col])
    elif method == "rank":
        for col in result.columns:
            result[col] = standardize_rank(result[col])
    elif method == "minmax":
        for col in result.columns:
            result[col] = standardize_minmax(result[col])
    elif method == "none":
        pass
    else:
        logger.warning(f"未知标准化方法 '{method}'，跳过标准化")

    return result


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("preprocessing_test")

    np.random.seed(42)
    n = 200
    # 构造带异常值和缺失值的测试数据
    raw = np.random.randn(n) * 0.02 + 0.001
    raw[10] = 0.5   # 异常大值
    raw[50] = -0.5  # 异常小值
    raw[30:35] = np.nan  # 缺失值
    s = pd.Series(raw, name="test_factor")

    log.info(f"原始序列: 长度={len(s)}, 均值={s.mean():.4f}, 标准差={s.std():.4f}")
    log.info(f"  缺失值数: {s.isna().sum()}, 最小值={s.min():.4f}, 最大值={s.max():.4f}")

    # ---- 缺失值填充 ----
    filled = fill_na(s, method="ffill")
    log.info(f"ffill 填充后缺失值数: {filled.isna().sum()}")
    assert filled.isna().sum() == 0, "ffill 后不应有缺失值"

    filled_mean = fill_na(s, method="mean")
    log.info(f"mean 填充后均值: {filled_mean.mean():.4f}")

    filled_interp = fill_na(s, method="interpolate")
    log.info(f"interpolate 填充后缺失值数: {filled_interp.isna().sum()}")

    # ---- 缩尾 ----
    winsored = winsorize(s, limits=(0.02, 0.02))
    log.info(f"缩尾后: min={winsored.min():.4f}, max={winsored.max():.4f}")
    assert winsored.max() <= s.quantile(0.98) + 1e-8, "缩尾后最大值不应超过 98 分位"

    # ---- MAD 异常值 ----
    mad_clean = mad_outlier(s, threshold=3.0)
    log.info(f"MAD 处理后: min={mad_clean.min():.4f}, max={mad_clean.max():.4f}")

    # ---- 标准化 ----
    z = standardize_zscore(filled)
    log.info(f"Z-Score: 均值={z.mean():.4f}, 标准差={z.std(ddof=0):.4f}")
    assert abs(z.mean()) < 1e-8, "Z-Score 均值应接近 0"
    assert abs(z.std(ddof=0) - 1.0) < 1e-8, "Z-Score 标准差应接近 1"

    rank_s = standardize_rank(filled)
    log.info(f"Rank: min={rank_s.min():.4f}, max={rank_s.max():.4f}")
    assert rank_s.min() >= 0 and rank_s.max() <= 1, "Rank 应在 [0, 1]"

    mm = standardize_minmax(filled)
    log.info(f"Min-Max: min={mm.min():.4f}, max={mm.max():.4f}")
    assert abs(mm.min()) < 1e-8 and abs(mm.max() - 1.0) < 1e-8, "Min-Max 应在 [0, 1]"

    # ---- 分组中性化 ----
    groups = pd.Series(np.random.choice(["A", "B", "C"], n), name="group")
    neutralized = neutralize_by_group(filled, groups)
    group_means = neutralized.groupby(groups).mean()
    log.info(f"分组中性化后各组均值: {dict(group_means.round(6))}")
    # 各组均值应接近 0
    for gm in group_means:
        assert abs(gm) < 1e-8, f"组均值应接近 0，实际 {gm}"

    # ---- 线性中性化 ----
    control = pd.DataFrame({
        "size": np.random.randn(n) * 0.5 + 1.0,
        "beta": np.random.randn(n) * 0.3 + 0.8,
    })
    lin_neutral = neutralize_linear(filled, control)
    log.info(f"线性中性化后均值: {lin_neutral.mean():.4f}")

    # ---- 批量预处理 ----
    factor_df = pd.DataFrame({
        "factor_a": raw,
        "factor_b": raw * 2 + 0.01,
        "factor_c": np.random.randn(n) * 0.01,
    })
    processed = preprocess_factor_matrix(
        factor_df, method="zscore",
        winsorize_limits=(0.01, 0.01),
        fill_method="ffill"
    )
    log.info(f"批量预处理后 shape: {processed.shape}")
    log.info(f"  各列均值: {dict(processed.mean().round(4))}")
    log.info(f"  各列标准差: {dict(processed.std().round(4))}")
    assert processed.shape == factor_df.shape, "形状应保持一致"
    assert processed.isna().sum().sum() == 0, "预处理后不应有缺失值"

    log.info("\n=== preprocessing.py 冒烟测试通过 ===")
