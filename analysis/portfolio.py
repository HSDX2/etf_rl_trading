"""组合优化器模块 (Portfolio Optimizer)

提供 4 种经典的组合优化方法，帮助用户在给定 ETF 池中构建最优资产配置。

方法
----
1. **均值-方差优化 (Mean-Variance)**：Markowitz 经典框架，
   在给定目标收益下最小化组合方差（或最大化夏普比率）。
2. **风险平价 (Risk Parity)**：使各资产对组合总风险的贡献相等，
   无需估计预期收益，稳健性更强。
3. **Black-Litterman 模型**：融合市场均衡收益与用户主观观点，
   输出后验最优权重，适合有明确市场看法的投资者。
4. **最大分散化 (Maximum Diversification)**：最大化分散化比率
   （加权平均波动率 / 组合波动率），在风险分散层面最优化。

依赖
----
``scipy`` 用于数值优化。未安装时调用优化函数会抛出明确错误。

主要接口
--------
- :func:`mean_variance_optimize`        均值-方差优化
- :func:`risk_parity_optimize`          风险平价优化
- :func:`black_litterman_optimize`      Black-Litterman 模型
- :func:`max_diversification_optimize`  最大分散化优化
- :func:`compare_optimization_methods`  四种方法横向对比
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# scipy 懒加载
try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _ensure_scipy() -> None:
    if not _HAS_SCIPY:
        raise ImportError("未安装 scipy，请执行: pip install scipy")


# =========================================================================
# 工具函数
# =========================================================================
def _compute_cov_mean(returns_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """计算协方差矩阵与均值向量（年化）"""
    cov = returns_df.cov().values * 252
    mean = returns_df.mean().values * 252
    return cov, mean


def _portfolio_stats(weights: np.ndarray, cov: np.ndarray,
                     mean: np.ndarray) -> Dict[str, float]:
    """给定权重，计算组合预期收益、波动率、夏普"""
    port_ret = float(weights @ mean)
    port_vol = float(np.sqrt(weights @ cov @ weights))
    sharpe = port_ret / port_vol if port_vol > 1e-8 else 0.0
    return {"return": port_ret, "volatility": port_vol, "sharpe": sharpe}


def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """各资产的风险贡献（边际风险 × 权重）"""
    port_vol = float(np.sqrt(weights @ cov @ weights))
    if port_vol < 1e-8:
        return np.zeros_like(weights)
    marginal = cov @ weights
    rc = weights * marginal / port_vol
    return rc


# =========================================================================
# 1. 均值-方差优化
# =========================================================================
def mean_variance_optimize(
    returns_df: pd.DataFrame,
    target_return: Optional[float] = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    allow_short: bool = False,
    risk_free_rate: float = 0.03,
) -> Dict[str, Any]:
    """均值-方差优化（Markowitz）

    两种模式：
    - 指定 ``target_return``：在该收益约束下最小化方差。
    - 不指定：最大化夏普比率（最常用）。

    Parameters
    ----------
    returns_df : DataFrame
        各 ETF 的日收益率序列（列 = ETF 代码）。
    target_return : float, optional
        目标年化收益率（如 0.10 = 10%）。None 时最大化夏普。
    min_weight, max_weight : float
        单资产权重上下界。
    allow_short : bool
        是否允许做空（min_weight < 0）。
    risk_free_rate : float
        无风险利率（年化），用于夏普计算。

    Returns
    -------
    dict
        - weights: {代码: 权重}
        - return, volatility, sharpe
        - method: "mean_variance"
    """
    _ensure_scipy()
    codes = list(returns_df.columns)
    n = len(codes)
    cov, mean = _compute_cov_mean(returns_df)

    if target_return is not None:
        # 模式 A：给定目标收益，最小化方差
        def objective(w):
            return float(w @ cov @ w)

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w: float(w @ mean) - target_return},
        ]
    else:
        # 模式 B：最大化夏普比率（最小化负夏普）
        def objective(w):
            port_ret = float(w @ mean)
            port_vol = float(np.sqrt(w @ cov @ w))
            if port_vol < 1e-8:
                return 1e6
            return -(port_ret - risk_free_rate) / port_vol

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        ]

    if allow_short:
        bounds = tuple((max(min_weight, -1.0), max_weight) for _ in range(n))
    else:
        bounds = tuple((max(min_weight, 0.0), max_weight) for _ in range(n))

    w0 = np.ones(n) / n
    result = minimize(objective, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})

    if not result.success:
        logger.warning(f"均值-方差优化未收敛: {result.message}")

    weights = np.maximum(result.x, 0) if not allow_short else result.x
    weights = weights / np.sum(weights) if np.sum(weights) > 0 else np.ones(n) / n

    stats = _portfolio_stats(weights, cov, mean)
    weight_dict = {codes[i]: round(float(weights[i]), 6) for i in range(n)}

    return {
        "weights": weight_dict,
        "return": round(stats["return"], 6),
        "volatility": round(stats["volatility"], 6),
        "sharpe": round(stats["sharpe"], 4),
        "method": "mean_variance",
        "target_return": target_return,
        "message": result.message,
    }


# =========================================================================
# 2. 风险平价优化
# =========================================================================
def risk_parity_optimize(
    returns_df: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Dict[str, Any]:
    """风险平价优化 (Risk Parity)

    目标：各资产对组合总风险的贡献相等。
    使用对数偏差最小化来求解。

    Parameters
    ----------
    returns_df : DataFrame
        各 ETF 日收益率。
    min_weight, max_weight : float
        权重上下界。

    Returns
    -------
    dict
        同 mean_variance_optimize 格式。
    """
    _ensure_scipy()
    codes = list(returns_df.columns)
    n = len(codes)
    cov, mean = _compute_cov_mean(returns_df)

    def objective(w):
        """最小化风险贡献的对数偏差"""
        w = np.maximum(w, 1e-8)
        rc = _risk_contributions(w, cov)
        total_rc = np.sum(rc)
        if total_rc < 1e-8:
            return 1e6
        target_rc = total_rc / n
        return float(np.sum((rc - target_rc) ** 2))

    bounds = tuple((max(min_weight, 1e-6), max_weight) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n

    result = minimize(objective, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 2000, "ftol": 1e-14})

    if not result.success:
        logger.warning(f"风险平价优化未收敛: {result.message}")

    weights = np.maximum(result.x, 0)
    weights = weights / np.sum(weights) if np.sum(weights) > 0 else np.ones(n) / n

    stats = _portfolio_stats(weights, cov, mean)
    rc = _risk_contributions(weights, cov)
    weight_dict = {codes[i]: round(float(weights[i]), 6) for i in range(n)}
    risk_contrib_dict = {codes[i]: round(float(rc[i]), 6) for i in range(n)}

    return {
        "weights": weight_dict,
        "return": round(stats["return"], 6),
        "volatility": round(stats["volatility"], 6),
        "sharpe": round(stats["sharpe"], 4),
        "risk_contributions": risk_contrib_dict,
        "method": "risk_parity",
        "message": result.message,
    }


# =========================================================================
# 3. Black-Litterman 模型
# =========================================================================
def black_litterman_optimize(
    market_caps: Dict[str, float],
    returns_df: pd.DataFrame,
    views: List[Dict[str, Any]],
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    risk_free_rate: float = 0.03,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Dict[str, Any]:
    """Black-Litterman 组合优化

    融合市场均衡收益与用户主观观点，输出后验最优权重。

    Parameters
    ----------
    market_caps : dict
        {ETF代码: 市值}，用于计算市场均衡权重。
    returns_df : DataFrame
        各 ETF 日收益率。
    views : list[dict]
        观点列表。每条格式：
        ``{"left": "510300", "right": "510500", "expect_return": 0.05, "confidence": 0.7}``
        表示 "510300 跑赢 510500 约 5%，信心 70%"。
        也支持绝对观点：``{"left": "510300", "right": None, "expect_return": 0.08, "confidence": 0.6}``
    risk_aversion : float
        风险厌恶系数（默认 2.5）。
    tau : float
        不确定性标量（默认 0.05，越小越信任市场均衡）。
    risk_free_rate : float
        无风险利率。
    min_weight, max_weight : float
        权重上下界。

    Returns
    -------
    dict
        同 mean_variance_optimize 格式，额外含 equilibrium_weights。
    """
    _ensure_scipy()
    codes = list(returns_df.columns)
    n = len(codes)
    cov, _ = _compute_cov_mean(returns_df)

    # 1. 市场均衡权重
    cap_values = np.array([market_caps.get(c, 1.0) for c in codes], dtype=float)
    w_mkt = cap_values / cap_values.sum()

    # 2. 隐含均衡收益: Pi = delta * Sigma * w_mkt
    pi = risk_aversion * cov @ w_mkt

    # 3. 构建观点矩阵 P 和观点收益 Q
    if not views:
        # 无观点 → 退化为市场均衡
        posterior_mean = pi
        posterior_cov = tau * cov
    else:
        k = len(views)
        P = np.zeros((k, n))
        Q = np.zeros(k)
        omega_diag = np.zeros(k)

        for i, v in enumerate(views):
            left_idx = codes.index(v["left"]) if v["left"] in codes else -1
            right = v.get("right")
            conf = v.get("confidence", 0.5)

            if left_idx < 0:
                logger.warning(f"观点中 ETF {v['left']} 不在 ETF 池中，跳过")
                continue

            if right and right in codes:
                right_idx = codes.index(right)
                P[i, left_idx] = 1.0
                P[i, right_idx] = -1.0
            else:
                P[i, left_idx] = 1.0

            Q[i] = v.get("expect_return", 0.0)
            # Omega: 与信心成反比，信心越高不确定性越低
            # 使用 Idzorek 方法的简化版
            omega_diag[i] = (1.0 - conf) / conf if conf > 0 else 1.0

        Omega = np.diag(omega_diag)

        # 后验均值和协方差
        # mu_BL = [(tau*Sigma)^-1 + P^T Omega^-1 P]^-1 * [(tau*Sigma)^-1 Pi + P^T Omega^-1 Q]
        tau_sigma = tau * cov
        try:
            tau_sigma_inv = np.linalg.inv(tau_sigma)
        except np.linalg.LinAlgError:
            tau_sigma_inv = np.linalg.pinv(tau_sigma)

        try:
            omega_inv = np.linalg.inv(Omega)
        except np.linalg.LinAlgError:
            omega_inv = np.linalg.pinv(Omega)

        posterior_cov_inv = tau_sigma_inv + P.T @ omega_inv @ P
        try:
            posterior_cov = np.linalg.inv(posterior_cov_inv)
        except np.linalg.LinAlgError:
            posterior_cov = np.linalg.pinv(posterior_cov_inv)

        posterior_mean = posterior_cov @ (tau_sigma_inv @ pi + P.T @ omega_inv @ Q)

    # 4. 用后验参数做均值-方差优化
    def objective(w):
        port_ret = float(w @ posterior_mean)
        port_vol = float(np.sqrt(w @ posterior_cov @ w))
        if port_vol < 1e-8:
            return 1e6
        return -(port_ret - risk_free_rate) / port_vol

    bounds = tuple((max(min_weight, 0.0), max_weight) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n

    result = minimize(objective, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})

    weights = np.maximum(result.x, 0)
    weights = weights / np.sum(weights) if np.sum(weights) > 0 else np.ones(n) / n

    stats = _portfolio_stats(weights, cov, mean=_compute_cov_mean(returns_df)[1])
    weight_dict = {codes[i]: round(float(weights[i]), 6) for i in range(n)}
    eq_dict = {codes[i]: round(float(w_mkt[i]), 6) for i in range(n)}

    return {
        "weights": weight_dict,
        "equilibrium_weights": eq_dict,
        "return": round(stats["return"], 6),
        "volatility": round(stats["volatility"], 6),
        "sharpe": round(stats["sharpe"], 4),
        "n_views": len(views),
        "method": "black_litterman",
        "message": result.message,
    }


# =========================================================================
# 4. 最大分散化优化
# =========================================================================
def max_diversification_optimize(
    returns_df: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Dict[str, Any]:
    """最大分散化优化 (Maximum Diversification)

    最大化分散化比率 DR = (w^T sigma) / sqrt(w^T Sigma w)
    其中 sigma 为各资产波动率向量。

    Parameters
    ----------
    returns_df : DataFrame
        各 ETF 日收益率。
    min_weight, max_weight : float
        权重上下界。

    Returns
    -------
    dict
        同 mean_variance_optimize 格式，额外含 diversification_ratio。
    """
    _ensure_scipy()
    codes = list(returns_df.columns)
    n = len(codes)
    cov, mean = _compute_cov_mean(returns_df)
    vols = np.sqrt(np.diag(cov))

    def objective(w):
        """最小化负分散化比率"""
        port_vol = float(np.sqrt(w @ cov @ w))
        if port_vol < 1e-8:
            return 1e6
        dr = float(w @ vols) / port_vol
        return -dr

    bounds = tuple((max(min_weight, 0.0), max_weight) for _ in range(n))
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    w0 = np.ones(n) / n

    result = minimize(objective, w0, method="SLSQP", bounds=bounds,
                      constraints=constraints, options={"maxiter": 1000, "ftol": 1e-12})

    if not result.success:
        logger.warning(f"最大分散化优化未收敛: {result.message}")

    weights = np.maximum(result.x, 0)
    weights = weights / np.sum(weights) if np.sum(weights) > 0 else np.ones(n) / n

    stats = _portfolio_stats(weights, cov, mean)
    port_vol = stats["volatility"]
    dr = float(weights @ vols) / port_vol if port_vol > 1e-8 else 1.0
    weight_dict = {codes[i]: round(float(weights[i]), 6) for i in range(n)}

    return {
        "weights": weight_dict,
        "return": round(stats["return"], 6),
        "volatility": round(stats["volatility"], 6),
        "sharpe": round(stats["sharpe"], 4),
        "diversification_ratio": round(dr, 4),
        "method": "max_diversification",
        "message": result.message,
    }


# =========================================================================
# 5. 横向对比
# =========================================================================
def compare_optimization_methods(
    returns_df: pd.DataFrame,
    market_caps: Optional[Dict[str, float]] = None,
    views: Optional[List[Dict[str, Any]]] = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> Dict[str, Any]:
    """四种优化方法横向对比

    Parameters
    ----------
    returns_df : DataFrame
        各 ETF 日收益率。
    market_caps : dict, optional
        市值数据（Black-Litterman 需要）。None 时用等权代替。
    views : list[dict], optional
        观点列表（Black-Litterman 用）。
    min_weight, max_weight : float
        权重上下界。

    Returns
    -------
    dict
        - methods: {方法名: 各方法结果 dict}
        - comparison: DataFrame 格式的对比表
    """
    results = {}

    # 1. 均值-方差
    results["mean_variance"] = mean_variance_optimize(
        returns_df, min_weight=min_weight, max_weight=max_weight)

    # 2. 风险平价
    results["risk_parity"] = risk_parity_optimize(
        returns_df, min_weight=min_weight, max_weight=max_weight)

    # 3. 最大分散化
    results["max_diversification"] = max_diversification_optimize(
        returns_df, min_weight=min_weight, max_weight=max_weight)

    # 4. Black-Litterman
    if market_caps is None:
        market_caps = {c: 1.0 for c in returns_df.columns}
    results["black_litterman"] = black_litterman_optimize(
        market_caps, returns_df, views=views or [],
        min_weight=min_weight, max_weight=max_weight)

    # 构建对比表
    rows = []
    for name, r in results.items():
        rows.append({
            "method": name,
            "return": f"{r['return']:+.2%}",
            "volatility": f"{r['volatility']:.2%}",
            "sharpe": f"{r['sharpe']:.3f}",
            "weights": r["weights"],
        })
    comparison = pd.DataFrame(rows)

    return {
        "methods": results,
        "comparison": comparison,
    }


# =========================================================================
# 6. 辅助：从历史数据计算收益率
# =========================================================================
def compute_returns(dfs: Dict[str, pd.DataFrame], col: str = "close") -> pd.DataFrame:
    """从多只 ETF 的历史数据计算日收益率矩阵

    Parameters
    ----------
    dfs : dict
        {ETF代码: DataFrame}，每个 DataFrame 需含 ``col`` 列。
    col : str
        价格列名。

    Returns
    -------
    DataFrame
        日收益率矩阵（列 = ETF 代码），已对齐日期（取交集）。
    """
    rets = {}
    for code, df in dfs.items():
        if df is None or df.empty or col not in df.columns:
            continue
        prices = df[col].astype(float)
        rets[code] = prices.pct_change().dropna()

    if not rets:
        return pd.DataFrame()

    returns_df = pd.DataFrame(rets).dropna()
    return returns_df


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("portfolio_test")

    # 合成多 ETF 收益率
    np.random.seed(42)
    n_days = 500
    n_etfs = 5
    codes = ["510300", "510500", "159915", "588000", "512880"]

    # 模拟不同特征的 ETF
    mus = [0.0003, 0.0002, 0.0004, 0.0005, 0.0001]
    sigmas = [0.012, 0.010, 0.015, 0.020, 0.008]

    data = {}
    for i, code in enumerate(codes):
        rets = np.random.normal(mus[i], sigmas[i], n_days)
        data[code] = rets

    returns_df = pd.DataFrame(data)
    log.info(f"合成收益率: {returns_df.shape}")

    # 1. 均值-方差
    mv = mean_variance_optimize(returns_df)
    log.info(f"\n均值-方差: 收益={mv['return']:+.2%} 波动={mv['volatility']:.2%} 夏普={mv['sharpe']:.3f}")
    log.info(f"  权重: {mv['weights']}")

    # 2. 均值-方差（目标收益）
    mv2 = mean_variance_optimize(returns_df, target_return=0.10)
    log.info(f"\n均值-方差(目标10%): 收益={mv2['return']:+.2%} 波动={mv2['volatility']:.2%}")
    log.info(f"  权重: {mv2['weights']}")

    # 3. 风险平价
    rp = risk_parity_optimize(returns_df)
    log.info(f"\n风险平价: 收益={rp['return']:+.2%} 波动={rp['volatility']:.2%} 夏普={rp['sharpe']:.3f}")
    log.info(f"  权重: {rp['weights']}")
    log.info(f"  风险贡献: {rp['risk_contributions']}")

    # 4. Black-Litterman
    caps = {"510300": 5000, "510500": 3000, "159915": 2000, "588000": 1500, "512880": 1000}
    views = [
        {"left": "510300", "right": "510500", "expect_return": 0.05, "confidence": 0.7},
        {"left": "588000", "right": None, "expect_return": 0.15, "confidence": 0.6},
    ]
    bl = black_litterman_optimize(caps, returns_df, views=views)
    log.info(f"\nBlack-Litterman: 收益={bl['return']:+.2%} 波动={bl['volatility']:.2%} 夏普={bl['sharpe']:.3f}")
    log.info(f"  权重: {bl['weights']}")
    log.info(f"  均衡权重: {bl['equilibrium_weights']}")

    # 5. 最大分散化
    md = max_diversification_optimize(returns_df)
    log.info(f"\n最大分散化: 收益={md['return']:+.2%} 波动={md['volatility']:.2%} 夏普={md['sharpe']:.3f}")
    log.info(f"  分散化比率: {md['diversification_ratio']}")
    log.info(f"  权重: {md['weights']}")

    # 6. 横向对比
    comp = compare_optimization_methods(returns_df, market_caps=caps, views=views)
    log.info(f"\n横向对比:\n{comp['comparison'].to_string(index=False)}")

    log.info("\n=== portfolio.py 冒烟测试通过 ===")
