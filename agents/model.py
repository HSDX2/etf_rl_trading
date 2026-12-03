"""强化学习模型训练模块

基于 Stable-Baselines3 封装 PPO / A2C 训练流程，适配 :class:`agents.env.ETFTradingEnv`。
提供 ``rl_policy`` 适配器，使训练好的模型可作为 :mod:`strategies.backtest` 的策略函数使用。

依赖
----
``stable-baselines3`` 与 ``torch``。未安装时调用 ``train_agent`` 会抛出明确错误。
安装：``pip install stable-baselines3 torch``

示例
----
>>> from data.data_loader import ETFDataProvider
>>> from agents.env import ETFTradingEnv
>>> from agents.model import train_agent, rl_policy
>>> from strategies.backtest import run_backtest
>>> df = ETFDataProvider().get_history_data("510300", "2023-01-01")
>>> model = train_agent(df, algo="PPO", total_timesteps=20000, save_path="models/ppo_510300")
>>> m = run_backtest(df, rl_policy(model))
>>> print(m["sharpe"], m["total_return"])
"""
import logging
import os
from typing import Any, Callable, Dict, Optional

import numpy as np

from agents.env import ETFTradingEnv

try:
    from stable_baselines3 import PPO, A2C
    _HAS_SB3 = True
    _ALGO_REGISTRY: Dict[str, Any] = {"ppo": PPO, "a2c": A2C}
except ImportError:
    _HAS_SB3 = False
    _ALGO_REGISTRY = {}

logger = logging.getLogger(__name__)


def is_available() -> bool:
    """是否安装了 stable-baselines3"""
    return _HAS_SB3


def _ensure_sb3() -> None:
    if not _HAS_SB3:
        raise ImportError(
            "未安装 stable-baselines3，请执行: pip install stable-baselines3 torch"
        )


# =========================================================================
# 训练
# =========================================================================
def train_agent(df,
                algo: str = "PPO",
                total_timesteps: int = 20000,
                save_path: Optional[str] = None,
                policy: str = "MlpPolicy",
                verbose: int = 1,
                env_kwargs: Optional[Dict[str, Any]] = None,
                algo_kwargs: Optional[Dict[str, Any]] = None) -> Any:
    """训练 RL 智能体

    Parameters
    ----------
    df : DataFrame
        训练用历史数据。
    algo : str, default "PPO"
        算法：``PPO`` 或 ``A2C``。
    total_timesteps : int, default 20000
        训练总步数。
    save_path : str, optional
        模型保存路径（不含扩展名，SB3 会自动加 .zip）。
    policy : str, default "MlpPolicy"
        SB3 策略网络类型。
    verbose : int, default 1
        SB3 日志级别（0=静默, 1=info, 2=debug）。
    env_kwargs : dict, optional
        传给 ETFTradingEnv 的额外参数（如 window、transaction_cost）。
    algo_kwargs : dict, optional
        传给 SB3 算法的超参（如 learning_rate、gamma）。

    Returns
    -------
    model
        训练好的 SB3 模型实例。
    """
    _ensure_sb3()
    algo_lower = algo.lower()
    if algo_lower not in _ALGO_REGISTRY:
        raise ValueError(f"未知算法: {algo}（可选: {list(_ALGO_REGISTRY.keys())}）")

    env_kwargs = env_kwargs or {}
    algo_kwargs = algo_kwargs or {}
    env = ETFTradingEnv(df, **env_kwargs)

    model_cls = _ALGO_REGISTRY[algo_lower]
    model = model_cls(policy, env, verbose=verbose, **algo_kwargs)
    logger.info(f"开始训练 {algo} | timesteps={total_timesteps} | env_kwargs={env_kwargs}")
    model.learn(total_timesteps=total_timesteps)
    logger.info(f"训练完成 | algo={algo}")

    if save_path:
        save_dir = os.path.dirname(save_path) or "."
        os.makedirs(save_dir, exist_ok=True)
        model.save(save_path)
        logger.info(f"模型已保存: {save_path}.zip")
    return model


def load_agent(path: str, algo: str = "PPO",
               env: Optional[ETFTradingEnv] = None) -> Any:
    """加载已训练的 SB3 模型

    Parameters
    ----------
    path : str
        模型路径（不含 .zip 后缀也可）。
    algo : str, default "PPO"
        算法类型。
    env : ETFTradingEnv, optional
        关联环境（用于继续训练或确定性预测）。
    """
    _ensure_sb3()
    algo_lower = algo.lower()
    if algo_lower not in _ALGO_REGISTRY:
        raise ValueError(f"未知算法: {algo}")
    model_cls = _ALGO_REGISTRY[algo_lower]
    return model_cls.load(path, env=env)


# =========================================================================
# 策略适配：RL 模型 -> backtest 的 policy_fn
# =========================================================================
def rl_policy(model, deterministic: bool = True) -> Callable[[np.ndarray], int]:
    """将训练好的 SB3 模型包装为 backtest 可用的策略函数

    Parameters
    ----------
    model : SB3 模型
        已训练的 PPO/A2C 模型。
    deterministic : bool, default True
        预测时是否确定性（取 argmax），回测通常用 True。

    Returns
    -------
    callable
        ``obs -> action``，动作取值 0/1/2。
    """
    def _policy(obs: np.ndarray) -> int:
        # SB3 predict 接受单个 obs 时需保持维度一致
        action, _ = model.predict(obs, deterministic=deterministic)
        return int(np.asarray(action).item())
    return _policy


# =========================================================================
# 冒烟测试（需安装 SB3）
# =========================================================================
if __name__ == "__main__":
    if not _HAS_SB3:
        raise ImportError("未安装 stable-baselines3，请执行: pip install stable-baselines3 torch")

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("model_test")

    from agents.env import make_synthetic_df
    from strategies.backtest import run_backtest, buy_hold_policy

    df = make_synthetic_df(n=300, seed=42)
    log.info(f"合成数据: {len(df)} 行")

    # 短训练仅验证流程可跑通；window 需与回测保持一致
    model = train_agent(df, algo="PPO", total_timesteps=3000,
                        save_path="models/ppo_smoke", verbose=0,
                        env_kwargs={"window": 5},
                        algo_kwargs={"learning_rate": 3e-4, "n_steps": 256})
    log.info("RL 模型训练完成")

    # 回测对比（window=5 与训练一致）
    m_rl = run_backtest(df, rl_policy(model), window=5, seed=0)
    m_bh = run_backtest(df, buy_hold_policy, window=5, seed=0)
    log.info(f"RL策略:  收益={m_rl['total_return']:+.4f} 夏普={m_rl['sharpe']:.3f} 回撤={m_rl['max_drawdown']:+.4f} 交易={m_rl['n_buys']+m_rl['n_sells']}")
    log.info(f"买入持有: 收益={m_bh['total_return']:+.4f} 夏普={m_bh['sharpe']:.3f} 回撤={m_bh['max_drawdown']:+.4f}")
    log.info("=== model.py 冒烟测试通过 ===")
