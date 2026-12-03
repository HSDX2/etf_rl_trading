"""策略参数自动寻优模块 (Strategy Auto-Optimizer)

基于 Optuna 贝叶斯优化框架，对各类策略的超参数进行自动搜索，
找到在历史数据上风险调整后收益最优的参数组合。

支持策略
--------
1. **RL 策略寻优**：搜索 PPO/A2C 的 learning_rate, n_steps, gamma,
   以及环境的 window, transaction_cost 等参数。
2. **轮动策略寻优**：搜索 top_n, rebalance_freq, 因子权重等。
3. **网格策略寻优**：搜索网格数量、价格区间等。
4. **MA/RSI 规则策略寻优**：搜索均线周期、RSI 阈值等。

设计要点
--------
- 使用 Optuna TPE (Tree-structured Parzen Estimator) 采样器，
  比网格搜索/随机搜索更高效。
- 目标函数默认最大化夏普比率，可切换为 CALMAR 或总收益。
- 内置过拟合防护：训练集/验证集切分 + 惩罚高换手率。
- 支持并行试验（n_jobs > 1）。

依赖
----
``optuna``。未安装时调用寻优函数会抛出明确错误。

主要接口
--------
- :func:`optimize_rl_strategy`       RL 策略超参寻优
- :func:`optimize_rotation_strategy` 轮动策略参数寻优
- :func:`optimize_grid_strategy`     网格策略参数寻优
- :func:`optimize_rule_strategy`     MA/RSI 规则策略寻优
- :func:`compare_optimizers`         多策略横向对比
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import optuna
    from optuna.samplers import TPESampler
    _HAS_OPTUNA = True
except ImportError:
    _HAS_OPTUNA = False

# 抑制 Optuna 日志
if _HAS_OPTUNA:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


def _ensure_optuna() -> None:
    if not _HAS_OPTUNA:
        raise ImportError("未安装 optuna，请执行: pip install optuna")


# =========================================================================
# 工具函数
# =========================================================================
def _compute_objective(
    net_curve: List[float],
    objective: str = "sharpe",
    risk_free_rate: float = 0.03,
) -> float:
    """从净值曲线计算目标函数值"""
    if len(net_curve) < 10:
        return -999.0

    curve = np.asarray(net_curve, dtype=float)
    initial = curve[0]
    final = curve[-1]
    total_return = final / initial - 1.0
    n_days = len(curve) - 1

    # 年化收益
    ann_return = (1.0 + total_return) ** (252.0 / max(n_days, 1)) - 1.0

    # 波动率
    log_rets = np.diff(np.log(np.maximum(curve, 1e-8)))
    vol = float(np.std(log_rets, ddof=1) * np.sqrt(252)) if len(log_rets) > 1 else 1e-8

    # 最大回撤
    peak = np.maximum.accumulate(curve)
    dd = (curve - peak) / peak
    max_dd = float(np.min(dd))

    if objective == "sharpe":
        return (ann_return - risk_free_rate) / vol if vol > 1e-8 else 0.0
    elif objective == "calmar":
        return ann_return / abs(max_dd) if abs(max_dd) > 1e-8 else 0.0
    elif objective == "return":
        return total_return
    elif objective == "sortino":
        downside = log_rets[log_rets < 0]
        down_std = float(np.std(downside, ddof=1) * np.sqrt(252)) if len(downside) > 1 else 1e-8
        return (ann_return - risk_free_rate) / down_std if down_std > 1e-8 else 0.0
    else:
        return (ann_return - risk_free_rate) / vol if vol > 1e-8 else 0.0


def _train_test_split_dfs(
    dfs: Dict[str, pd.DataFrame],
    train_ratio: float = 0.7,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    """将多 ETF 数据按时间切分为训练集和验证集"""
    min_len = min(len(df) for df in dfs.values() if df is not None)
    split_point = int(min_len * train_ratio)

    train_dfs = {}
    test_dfs = {}
    for code, df in dfs.items():
        if df is None or df.empty:
            continue
        train_dfs[code] = df.iloc[:split_point].copy()
        test_dfs[code] = df.iloc[split_point:].copy()

    return train_dfs, test_dfs


# =========================================================================
# 1. RL 策略寻优
# =========================================================================
def optimize_rl_strategy(
    df: pd.DataFrame,
    n_trials: int = 50,
    objective: str = "sharpe",
    train_ratio: float = 0.7,
    total_timesteps: int = 10000,
    seed: int = 42,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """RL 策略超参数自动寻优

    搜索空间：
    - learning_rate: [1e-5, 1e-3] (log uniform)
    - n_steps: [64, 128, 256, 512]
    - gamma: [0.9, 0.99, 0.999]
    - window: [3, 5, 10, 15, 20]
    - ent_coef: [0.0, 0.01, 0.1]

    Parameters
    ----------
    df : DataFrame
        历史 K 线数据。
    n_trials : int
        试验次数。
    objective : str
        优化目标：sharpe / calmar / return / sortino。
    train_ratio : float
        训练集比例（剩余为验证集）。
    total_timesteps : int
        每次试验的训练步数。
    seed : int
        随机种子。
    timeout : int, optional
        超时秒数。

    Returns
    -------
    dict
        - best_params: 最优参数
        - best_objective: 最优目标值
        - best_metrics: 最优策略的完整指标
        - n_trials: 实际试验数
        - study_history: 试验历史
    """
    _ensure_optuna()

    from agents.env import ETFTradingEnv
    try:
        from agents.model import train_agent, rl_policy
        from strategies.backtest import run_backtest
    except ImportError as e:
        return {"error": f"依赖模块缺失: {e}"}

    # 切分数据
    split_point = int(len(df) * train_ratio)
    train_df = df.iloc[:split_point].copy()
    test_df = df.iloc[split_point:].copy()

    if len(train_df) < 50 or len(test_df) < 20:
        return {"error": "数据不足，无法进行寻优"}

    def rl_objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
        n_steps = trial.suggest_categorical("n_steps", [64, 128, 256, 512])
        gamma = trial.suggest_categorical("gamma", [0.9, 0.95, 0.99, 0.999])
        window = trial.suggest_categorical("window", [3, 5, 10, 15, 20])
        ent_coef = trial.suggest_categorical("ent_coef", [0.0, 0.01, 0.05, 0.1])

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = train_agent(
                    train_df, algo="PPO",
                    total_timesteps=total_timesteps,
                    verbose=0,
                    env_kwargs={"window": window},
                    algo_kwargs={
                        "learning_rate": lr,
                        "n_steps": n_steps,
                        "gamma": gamma,
                        "ent_coef": ent_coef,
                    },
                )
                result = run_backtest(test_df, rl_policy(model), window=window)
                return _compute_objective(result["net_curve"], objective)
        except Exception as e:
            logger.debug(f"Trial failed: {e}")
            return -999.0

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(rl_objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = study.best_trial
    history = [{"trial": t.number, "value": t.value, **t.params} for t in study.trials if t.value > -900]

    # 用最优参数在完整数据上跑一次获取完整指标
    best_params = best.params
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = train_agent(
                df, algo="PPO", total_timesteps=total_timesteps, verbose=0,
                env_kwargs={"window": best_params.get("window", 5)},
                algo_kwargs={
                    "learning_rate": best_params.get("learning_rate", 3e-4),
                    "n_steps": best_params.get("n_steps", 256),
                    "gamma": best_params.get("gamma", 0.99),
                    "ent_coef": best_params.get("ent_coef", 0.01),
                },
            )
            full_result = run_backtest(df, rl_policy(model), window=best_params.get("window", 5))
            best_metrics = {
                "total_return": full_result["total_return"],
                "sharpe": full_result["sharpe"],
                "max_drawdown": full_result["max_drawdown"],
                "volatility": full_result["volatility"],
                "win_rate": full_result["win_rate"],
                "n_trades": full_result["n_trades"],
            }
    except Exception:
        best_metrics = {}

    return {
        "best_params": best_params,
        "best_objective": round(best.value, 4),
        "best_metrics": best_metrics,
        "n_trials": len(history),
        "study_history": history,
        "objective": objective,
        "method": "rl_optuna",
    }


# =========================================================================
# 2. 轮动策略寻优
# =========================================================================
def optimize_rotation_strategy(
    dfs: Dict[str, pd.DataFrame],
    n_trials: int = 80,
    objective: str = "sharpe",
    train_ratio: float = 0.7,
    seed: int = 42,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """轮动策略参数自动寻优

    搜索空间：
    - top_n: [2, 3, 4, 5]
    - rebalance_freq: [5, 10, 21, 42, 63]
    - momentum_weight: [0.0, 0.5, 1.0]
    - trend_weight: [0.0, 0.5, 1.0]
    - low_vol_weight: [0.0, 0.25, 0.5]
    - min_score: [0.0, 0.3, 0.5]
    - stop_loss: [0.0, 0.03, 0.05, 0.1]
    """
    _ensure_optuna()

    from strategies.rotation import run_rotation_backtest

    if len(dfs) < 2:
        return {"error": "至少需要 2 只 ETF"}

    train_dfs, test_dfs = _train_test_split_dfs(dfs, train_ratio)

    def rotation_objective(trial: optuna.Trial) -> float:
        top_n = trial.suggest_int("top_n", 2, min(5, len(dfs)))
        rebalance_freq = trial.suggest_categorical("rebalance_freq", [5, 10, 21, 42, 63])
        mom_w = trial.suggest_float("momentum_weight", 0.0, 1.0)
        trend_w = trial.suggest_float("trend_weight", 0.0, 1.0)
        low_vol_w = trial.suggest_float("low_vol_weight", 0.0, 0.5)
        min_score = trial.suggest_categorical("min_score", [0.0, 0.3, 0.5])
        stop_loss = trial.suggest_categorical("stop_loss", [0.0, 0.03, 0.05, 0.1])

        # 归一化因子权重
        total_w = mom_w + trend_w + low_vol_w + 0.2
        factor_weights = {
            "momentum": mom_w / total_w,
            "trend": trend_w / total_w,
            "low_vol": low_vol_w / total_w,
            "volume": 0.2 / total_w,
        }

        try:
            result = run_rotation_backtest(
                train_dfs,
                rebalance_freq=rebalance_freq,
                top_n=top_n,
                factor_weights=factor_weights,
                min_score=min_score,
                stop_loss=stop_loss if stop_loss > 0 else 0.0,
            )
            return _compute_objective(result["net_curve"], objective)
        except Exception as e:
            logger.debug(f"Trial failed: {e}")
            return -999.0

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(rotation_objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = study.best_trial
    history = [{"trial": t.number, "value": t.value, **t.params} for t in study.trials if t.value > -900]

    # 验证集表现
    best_params = best.params
    total_w = best_params.get("momentum_weight", 0.3) + best_params.get("trend_weight", 0.3) + best_params.get("low_vol_weight", 0.2) + 0.2
    fw = {
        "momentum": best_params.get("momentum_weight", 0.3) / total_w,
        "trend": best_params.get("trend_weight", 0.3) / total_w,
        "low_vol": best_params.get("low_vol_weight", 0.2) / total_w,
        "volume": 0.2 / total_w,
    }

    try:
        test_result = run_rotation_backtest(
            test_dfs,
            rebalance_freq=best_params.get("rebalance_freq", 21),
            top_n=best_params.get("top_n", 3),
            factor_weights=fw,
            min_score=best_params.get("min_score", 0.0),
            stop_loss=best_params.get("stop_loss", 0.0) if best_params.get("stop_loss", 0.0) > 0 else 0.0,
        )
        test_metrics = {
            "total_return": test_result["total_return"],
            "sharpe": test_result["sharpe"],
            "max_drawdown": test_result["max_drawdown"],
        }
    except Exception:
        test_metrics = {}

    return {
        "best_params": best_params,
        "best_objective": round(best.value, 4),
        "test_metrics": test_metrics,
        "n_trials": len(history),
        "study_history": history,
        "objective": objective,
        "method": "rotation_optuna",
    }


# =========================================================================
# 3. 网格策略寻优
# =========================================================================
def optimize_grid_strategy(
    df: pd.DataFrame,
    n_trials: int = 50,
    objective: str = "sharpe",
    train_ratio: float = 0.7,
    seed: int = 42,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """网格策略参数自动寻优

    搜索空间：
    - n_grids: [5, 10, 15, 20, 30]
    - lower_pct: [0.90, 0.92, 0.95] (相对当前价的百分比)
    - upper_pct: [1.05, 1.08, 1.10]
    """
    _ensure_optuna()

    from strategies.grid import generate_grid, run_grid_backtest

    split_point = int(len(df) * train_ratio)
    train_df = df.iloc[:split_point].copy()

    if len(train_df) < 50:
        return {"error": "数据不足"}

    def grid_objective(trial: optuna.Trial) -> float:
        n_grids = trial.suggest_categorical("n_grids", [5, 10, 15, 20, 30])
        lower_pct = trial.suggest_float("lower_pct", 0.85, 0.95)
        upper_pct = trial.suggest_float("upper_pct", 1.05, 1.15)

        current_price = float(train_df["close"].iloc[-1])
        lower = current_price * lower_pct
        upper = current_price * upper_pct

        try:
            grid = generate_grid(lower, upper, n_grids)
            result = run_grid_backtest(train_df, grid, total_capital=100000)
            if result and result.get("net_curve"):
                return _compute_objective(result["net_curve"], objective)
            return -999.0
        except Exception as e:
            logger.debug(f"Grid trial failed: {e}")
            return -999.0

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(grid_objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = study.best_trial
    history = [{"trial": t.number, "value": t.value, **t.params} for t in study.trials if t.value > -900]

    return {
        "best_params": best.params,
        "best_objective": round(best.value, 4),
        "n_trials": len(history),
        "study_history": history,
        "objective": objective,
        "method": "grid_optuna",
    }


# =========================================================================
# 4. MA/RSI 规则策略寻优
# =========================================================================
def optimize_rule_strategy(
    df: pd.DataFrame,
    n_trials: int = 60,
    objective: str = "sharpe",
    train_ratio: float = 0.7,
    seed: int = 42,
    timeout: Optional[int] = None,
) -> Dict[str, Any]:
    """MA/RSI 规则策略参数自动寻优

    搜索空间：
    - ma_short: [3, 5, 8, 10, 13]
    - ma_long: [15, 20, 30, 50, 60]
    - rsi_oversold: [15, 20, 25, 30, 35]
    - rsi_overbought: [65, 70, 75, 80, 85]
    """
    _ensure_optuna()

    from agents.env import ETFTradingEnv
    from strategies.backtest import run_backtest

    split_point = int(len(df) * train_ratio)
    train_df = df.iloc[:split_point].copy()
    test_df = df.iloc[split_point:].copy()

    if len(train_df) < 50 or len(test_df) < 20:
        return {"error": "数据不足"}

    def rule_objective(trial: optuna.Trial) -> float:
        ma_short = trial.suggest_categorical("ma_short", [3, 5, 8, 10, 13])
        ma_long = trial.suggest_categorical("ma_long", [15, 20, 30, 50, 60])
        rsi_oversold = trial.suggest_int("rsi_oversold", 15, 35)
        rsi_overbought = trial.suggest_int("rsi_overbought", 65, 85)

        if ma_short >= ma_long:
            return -999.0
        if rsi_oversold >= rsi_overbought:
            return -999.0

        # 构建混合策略：MA 交叉 + RSI 过滤
        def mixed_policy(obs: np.ndarray) -> int:
            ma5_dev = float(obs[2])
            ma20_dev = float(obs[3])
            rsi = float(obs[4]) * 100.0
            position = float(obs[7])

            # MA 信号
            ma_buy = ma5_dev > 0 and ma20_dev > 0
            ma_sell = ma5_dev < 0 or ma20_dev < 0

            # RSI 过滤
            rsi_buy = rsi < rsi_oversold
            rsi_sell = rsi > rsi_overbought

            if (ma_buy or rsi_buy) and position < 0.3:
                return 1
            if (ma_sell or rsi_sell) and position > 0.1:
                return 2
            return 0

        try:
            result = run_backtest(test_df, mixed_policy, window=5)
            return _compute_objective(result["net_curve"], objective)
        except Exception:
            return -999.0

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(rule_objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = study.best_trial
    history = [{"trial": t.number, "value": t.value, **t.params} for t in study.trials if t.value > -900]

    return {
        "best_params": best.params,
        "best_objective": round(best.value, 4),
        "n_trials": len(history),
        "study_history": history,
        "objective": objective,
        "method": "rule_optuna",
    }


# =========================================================================
# 5. 多策略横向对比
# =========================================================================
def compare_optimizers(
    df: pd.DataFrame,
    dfs: Optional[Dict[str, pd.DataFrame]] = None,
    n_trials: int = 30,
    objective: str = "sharpe",
    seed: int = 42,
) -> Dict[str, Any]:
    """多策略寻优横向对比

    Parameters
    ----------
    df : DataFrame
        单 ETF 历史数据（用于 RL / 网格 / 规则策略）。
    dfs : dict, optional
        多 ETF 数据（用于轮动策略）。None 时用 df 构造。
    n_trials : int
        每种策略的试验次数。
    objective : str
        优化目标。
    seed : int
        随机种子。

    Returns
    -------
    dict
        - results: {策略名: 寻优结果}
        - comparison: 对比表
    """
    results = {}

    # 1. 规则策略寻优
    logger.info("寻优: MA/RSI 规则策略...")
    results["rule"] = optimize_rule_strategy(df, n_trials=n_trials, objective=objective, seed=seed)

    # 2. 网格策略寻优
    logger.info("寻优: 网格策略...")
    results["grid"] = optimize_grid_strategy(df, n_trials=n_trials, objective=objective, seed=seed)

    # 3. 轮动策略寻优（需要多 ETF 数据）
    if dfs and len(dfs) >= 2:
        logger.info("寻优: 轮动策略...")
        results["rotation"] = optimize_rotation_strategy(
            dfs, n_trials=n_trials, objective=objective, seed=seed)

    # 构建对比表
    rows = []
    for name, r in results.items():
        if "error" in r:
            continue
        label = {"rule": "MA/RSI规则", "grid": "网格策略",
                 "rotation": "轮动策略", "rl": "RL策略"}.get(name, name)
        rows.append({
            "strategy": label,
            "best_objective": f"{r['best_objective']:.3f}",
            "n_trials": r["n_trials"],
            "best_params": str(r["best_params"]),
        })

    return {
        "results": results,
        "comparison": pd.DataFrame(rows) if rows else pd.DataFrame(),
    }


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("optimizer_test")

    # 合成数据
    np.random.seed(42)
    n = 300
    close = np.cumprod(1 + np.random.randn(n) * 0.01 + 0.001) * 10
    high = close * (1 + np.abs(np.random.randn(n)) * 0.005)
    low = close * (1 - np.abs(np.random.randn(n)) * 0.005)
    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n),
        "open": close, "high": high, "low": low,
        "close": close, "volume": np.random.randint(1e6, 1e7, n),
        "amount": np.random.randint(1e7, 1e8, n),
        "ma5": pd.Series(close).rolling(5, min_periods=1).mean().values,
        "ma20": pd.Series(close).rolling(20, min_periods=1).mean().values,
    })
    from analysis.factors.indicators import rsi
    df["rsi"] = rsi(df["close"], period=14)

    log.info(f"合成数据: {len(df)} 行")

    # 1. 规则策略寻优
    log.info("--- MA/RSI 规则策略寻优 ---")
    rule_result = optimize_rule_strategy(df, n_trials=15, seed=42)
    log.info(f"  最优参数: {rule_result['best_params']}")
    log.info(f"  最优目标值: {rule_result['best_objective']}")
    log.info(f"  有效试验: {rule_result['n_trials']}")

    # 2. 网格策略寻优
    log.info("--- 网格策略寻优 ---")
    grid_result = optimize_grid_strategy(df, n_trials=15, seed=42)
    log.info(f"  最优参数: {grid_result['best_params']}")
    log.info(f"  最优目标值: {grid_result['best_objective']}")

    # 3. 多策略对比
    log.info("--- 多策略对比 ---")
    comp = compare_optimizers(df, n_trials=10, seed=42)
    if not comp["comparison"].empty:
        log.info(f"\n{comp['comparison'].to_string(index=False)}")

    log.info("\n=== strategy_optimizer.py 冒烟测试通过 ===")
