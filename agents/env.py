"""基于强化学习的 ETF 交易环境

定义 `ETFTradingEnv`，遵循 `gymnasium.Env` 标准接口，可直接对接
Stable-Baselines3 / FinRL 等主流 RL 框架。

设计要点
--------
1. **状态空间**（Box, 连续向量）：每步 9 维特征 × ``window`` 时间窗口堆叠
   - 收益类：日收益率、对数收益率、MA5 偏离、MA20 偏离
   - 技术类：RSI 归一化、20 日成交量 z-score、当日振幅
   - 持仓类：仓位占比、现金占比
2. **动作空间**（Discrete, 离散）：0=持有 / 1=买入 / 2=卖出
   - 每次交易用账户价值的 ``trade_unit_pct`` 比例，避免全仓冲击
3. **奖励函数**：默认使用 **微分夏普比率**（Moody & Saffell, 2001），
   以风险调整后收益为导向；可切换为对数收益 / 简单收益。
4. **交易成本**：单边手续费 ``transaction_cost``，贴近真实市场摩擦。
5. **终止条件**：数据耗尽 或 净值跌破 ``min_balance_ratio``（默认 50%）。

输入数据约定
------------
``df`` 需包含以下列（由 :class:`ETFDataProvider.get_history_data` 提供）：
``date, open, high, low, close, volume, amount, ma5, ma20, rsi``。
"""
import logging
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False
    gym = None  # type: ignore
    spaces = None  # type: ignore

logger = logging.getLogger(__name__)


# 每步原始特征数（window=1 时的观测维度）
N_FEATURES_PER_STEP = 9

# 必需列
REQUIRED_COLUMNS = [
    "date", "open", "high", "low", "close",
    "volume", "amount", "ma5", "ma20", "rsi",
]


# =========================================================================
# 环境定义
# =========================================================================
if _HAS_GYM:

    class ETFTradingEnv(gym.Env):
        """单 ETF 强化学习交易环境

        Parameters
        ----------
        df : pandas.DataFrame
            历史 K 线数据，需包含 :data:`REQUIRED_COLUMNS`。
        initial_balance : float, default 1e5
            初始现金。
        trade_unit_pct : float, default 0.5
            每次买卖使用的资金比例（占当前账户总价值），取值 (0, 1]。
        transaction_cost : float, default 3e-4
            单边交易成本率（手续费+滑点），如万三 = 0.0003。
        window : int, default 1
            观测时间窗口长度，将最近 ``window`` 步特征堆叠成扁平向量。
        reward_type : str, default "differential_sharpe"
            奖励函数：``differential_sharpe`` / ``log_return`` / ``return``。
        risk_free : float, default 0.0
            无风险日收益率（用于夏普计算）。
        min_balance_ratio : float, default 0.5
            净值低于 ``initial_balance * min_balance_ratio`` 时提前终止（破产保护）。
        render_mode : str, optional
            渲染模式，目前仅支持 ``"human"``（打印关键指标）。

        Examples
        --------
        >>> from data.data_loader import ETFDataProvider
        >>> from agents.env import ETFTradingEnv
        >>> df = ETFDataProvider().get_history_data("510300", "2024-01-01")
        >>> env = ETFTradingEnv(df)
        >>> obs, info = env.reset()
        >>> action = env.action_space.sample()
        >>> obs, reward, terminated, truncated, info = env.step(action)
        """

        metadata = {"render_modes": ["human"]}

        def __init__(self,
                     df: pd.DataFrame,
                     initial_balance: float = 1e5,
                     trade_unit_pct: float = 0.5,
                     transaction_cost: float = 3e-4,
                     window: int = 1,
                     reward_type: str = "differential_sharpe",
                     risk_free: float = 0.0,
                     min_balance_ratio: float = 0.5,
                     render_mode: Optional[str] = None):
            super().__init__()
            # ---------- 参数校验 ----------
            if not 0 < trade_unit_pct <= 1:
                raise ValueError(f"trade_unit_pct 必须在 (0, 1]，当前 {trade_unit_pct}")
            if not 0 < min_balance_ratio <= 1:
                raise ValueError(f"min_balance_ratio 必须在 (0, 1]，当前 {min_balance_ratio}")
            if reward_type not in ("differential_sharpe", "log_return", "return"):
                raise ValueError(f"未知 reward_type: {reward_type}")

            # ---------- 数据预处理 ----------
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                raise ValueError(f"df 缺少必需列: {missing}")
            df = df.copy().reset_index(drop=True)
            # 丢弃关键列仍为 NaN 的行（前若干日指标可能未就绪）
            df = df.dropna(subset=["close", "ma5", "ma20", "rsi"]).reset_index(drop=True)
            if len(df) < max(window + 1, 20):
                raise ValueError(
                    f"有效数据不足：需要 ≥ {max(window + 1, 20)} 行，实际 {len(df)} 行"
                )
            # 预计算成交量的 20 日滚动统计（用于 z-score）
            df["_vol_mean_20"] = df["volume"].rolling(window=20, min_periods=1).mean()
            df["_vol_std_20"] = df["volume"].rolling(window=20, min_periods=1).std(ddof=0).fillna(0)
            self.df = df

            # ---------- 配置 ----------
            self.initial_balance = float(initial_balance)
            self.trade_unit_pct = float(trade_unit_pct)
            self.transaction_cost = float(transaction_cost)
            self.window = int(window)
            self.reward_type = reward_type
            self.risk_free = float(risk_free)
            self.min_balance_ratio = float(min_balance_ratio)
            self.render_mode = render_mode

            # ---------- 动作/观测空间 ----------
            # 动作：0=持有，1=买入，2=卖出
            self.action_space = spaces.Discrete(3)
            obs_dim = N_FEATURES_PER_STEP * self.window
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
            )

            # 微分夏普的 EMA 状态（在 reset 中初始化）
            self._A: float = 0.0
            self._B: float = 0.0
            self._ds_eta: float = 0.01  # 微分夏普平滑系数

        # =================================================================
        # Gymnasium 标准接口
        # =================================================================
        def reset(self, *, seed: Optional[int] = None,
                  options: Optional[Dict[str, Any]] = None):
            super().reset(seed=seed)
            # 账户状态
            self.balance: float = self.initial_balance
            self.shares_held: float = 0.0
            self.net_worth: float = self.initial_balance
            self.prev_net_worth: float = self.initial_balance
            # 微分夏普状态归零
            self._A = 0.0
            self._B = 0.0
            # 统计
            self.current_step: int = self.window - 1 if self.window > 1 else 0
            self.history_returns: list = []
            self.total_cost: float = 0.0
            self.n_buys: int = 0
            self.n_sells: int = 0
            obs = self._get_obs()
            info = self._get_info()
            return obs, info

        def step(self, action: int):
            # 1) 执行交易动作（基于当前价）
            self._take_action(int(action))

            # 2) 推进时间
            self.prev_net_worth = self.net_worth
            self.current_step += 1

            terminated = self.current_step >= len(self.df) - 1
            truncated = False

            # 3) 按新价更新净值
            close = float(self.df.iloc[self.current_step]["close"])
            self.net_worth = self.balance + self.shares_held * close
            ret = (self.net_worth - self.prev_net_worth) / max(self.prev_net_worth, 1e-8)
            ret = float(np.clip(ret, -0.99, 5.0))  # 防止极端值
            self.history_returns.append(ret)

            # 4) 计算奖励
            reward = self._compute_reward(ret)

            # 5) 破产保护：净值过低提前终止
            if self.net_worth < self.initial_balance * self.min_balance_ratio:
                terminated = True

            obs = self._get_obs()
            info = self._get_info()

            # 6) 终止时补充汇总指标
            if terminated:
                info["final_net_worth"] = self.net_worth
                info["total_return"] = self.net_worth / self.initial_balance - 1.0
                info["n_trades"] = self.n_buys + self.n_sells
                info["sharpe"] = self._sharpe()
                info["max_drawdown"] = self._max_drawdown()

            if self.render_mode == "human":
                self._render_human(reward, ret)

            return obs, reward, terminated, truncated, info

        def render(self):
            if self.render_mode == "human":
                info = self._get_info()
                print(f"[step {self.current_step}] "
                      f"net={info['net_worth']:.2f} "
                      f"shares={info['shares_held']:.2f} "
                      f"cash={info['balance']:.2f}")

        # =================================================================
        # 动作执行
        # =================================================================
        def _take_action(self, action: int) -> None:
            """根据动作调整持仓

            - 0 (持有)：无操作
            - 1 (买入)：用账户价值 trade_unit_pct 比例的资金买入
            - 2 (卖出)：卖出持仓的 trade_unit_pct 比例
            """
            close = float(self.df.iloc[self.current_step]["close"])
            if close <= 0:
                return

            if action == 1:  # 买入
                invest = self.net_worth * self.trade_unit_pct
                # 不超过可用现金
                invest = min(invest, self.balance)
                if invest <= 0:
                    return
                shares = invest / close
                cost = shares * close * self.transaction_cost
                self.balance -= (shares * close + cost)
                self.shares_held += shares
                self.total_cost += cost
                self.n_buys += 1
            elif action == 2:  # 卖出
                shares = self.shares_held * self.trade_unit_pct
                if shares <= 0:
                    return
                proceeds = shares * close
                cost = shares * close * self.transaction_cost
                self.balance += (proceeds - cost)
                self.shares_held -= shares
                self.total_cost += cost
                self.n_sells += 1
            # action == 0: 持有

        # =================================================================
        # 观测构建
        # =================================================================
        def _get_obs(self) -> np.ndarray:
            """构建观测向量：window 步特征堆叠"""
            obs = np.zeros((self.window, N_FEATURES_PER_STEP), dtype=np.float32)
            for i in range(self.window):
                # 反射式填充：窗口起始不足时用最早可用步
                t = self.current_step - (self.window - 1 - i)
                t = max(t, 0)
                obs[i] = self._extract_features(t)
            return obs.flatten()

        def _extract_features(self, t: int) -> np.ndarray:
            """提取第 t 步的 9 维特征

            特征工程说明
            ------------
            1. daily_return : close[t]/close[t-1] - 1
            2. log_return   : log(1 + daily_return)，对收益更稳定
            3. ma5_dev      : (close - ma5) / ma5，短期动量
            4. ma20_dev     : (close - ma20) / ma20，中期趋势
            5. rsi_norm     : rsi / 100，归一化到 [0, 1]
            6. vol_z        : 20 日成交量 z-score
            7. intraday_range : (high - low) / close，波动
            8. position_ratio : shares*close / net_worth，当前仓位
            9. cash_ratio     : balance / net_worth，现金占比
            """
            row = self.df.iloc[t]
            close = float(row["close"])
            ma5 = float(row["ma5"])
            ma20 = float(row["ma20"])
            rsi = float(row["rsi"])
            high = float(row["high"])
            low = float(row["low"])
            vol = float(row["volume"])
            vol_mean = float(row["_vol_mean_20"])
            vol_std = float(row["_vol_std_20"])

            # 收益
            if t > 0:
                prev_close = float(self.df.iloc[t - 1]["close"])
                daily_ret = close / prev_close - 1.0 if prev_close > 0 else 0.0
            else:
                daily_ret = 0.0
            daily_ret = np.clip(daily_ret, -0.99, 5.0)
            log_ret = float(np.log1p(daily_ret))

            # 指标偏离
            ma5_dev = (close - ma5) / ma5 if ma5 > 0 else 0.0
            ma20_dev = (close - ma20) / ma20 if ma20 > 0 else 0.0
            rsi_norm = rsi / 100.0

            # 成交量 z-score
            vol_z = (vol - vol_mean) / (vol_std + 1e-8) if vol_std > 0 else 0.0
            vol_z = float(np.clip(vol_z, -10.0, 10.0))

            # 振幅
            intraday_range = (high - low) / close if close > 0 else 0.0

            # 持仓 / 现金占比
            net = self.net_worth if self.net_worth > 0 else 1.0
            position_ratio = (self.shares_held * close) / net
            cash_ratio = self.balance / net

            return np.array([
                daily_ret,
                log_ret,
                ma5_dev,
                ma20_dev,
                rsi_norm,
                vol_z,
                intraday_range,
                position_ratio,
                cash_ratio,
            ], dtype=np.float32)

        # =================================================================
        # 奖励函数
        # =================================================================
        def _compute_reward(self, ret: float) -> float:
            """根据 reward_type 计算奖励"""
            if self.reward_type == "log_return":
                return float(np.log1p(ret))
            if self.reward_type == "return":
                return float(ret)
            # 默认：微分夏普
            return self._differential_sharpe(ret)

        def _differential_sharpe(self, ret: float) -> float:
            """微分夏普比率奖励（Moody & Saffell, 2001）

            对 EMA 维护的一阶/二阶矩做增量更新，得到即时风险调整收益信号，
            避免按整段窗口重算夏普的高方差问题。

            Notes
            -----
            S = A / sqrt(B - A²)
            dS ≈ [B·ΔR - 0.5·A·ΔR²] / (B - A²)^(3/2)
            其中 ΔR = R_t - A_{t-1}, ΔR² = R_t² - B_{t-1}

            冷启动处理：训练初期方差尚未建立（B-A²≈0）时，
            退化用收益的符号幅度作为奖励，避免前若干步零信号导致学习启动慢。
            """
            eta = self._ds_eta
            A_old, B_old = self._A, self._B
            delta_R = ret - A_old
            delta_R2 = ret * ret - B_old
            # 更新 EMA
            A_new = A_old + eta * delta_R
            B_new = B_old + eta * delta_R2
            self._A, self._B = A_new, B_new

            var = B_old - A_old * A_old
            # 冷启动：方差未建立时，直接用收益作为奖励。
            # 注意：不再用 ret*50 放大——放大后冷启动奖励量级远超正常 dS（通常
            # 在 [-1,1]），会导致 PPO 价值函数估计失稳、策略在「冷启动期学到的
            # 强信号」与「正常期 dS 弱信号」之间反复震荡，表现为买入点杂乱。
            # 持仓时奖励 = 市场收益；空仓时 ret=0 奖励为 0（市场长期上涨时空仓
            # 会跑输均值，正常阶段 dS 自然惩罚空仓，无需在此额外加偏置）。
            if var < 1e-6:
                return float(np.clip(ret, -1.0, 1.0))
            denom = var ** 1.5
            dS = (B_old * delta_R - 0.5 * A_old * delta_R2) / denom
            # 数值保护
            return float(np.clip(dS, -10.0, 10.0))

        # =================================================================
        # 评估指标
        # =================================================================
        def _sharpe(self) -> float:
            """整段收益的年化夏普比率"""
            if len(self.history_returns) < 2:
                return 0.0
            r = np.asarray(self.history_returns, dtype=np.float64)
            std = r.std(ddof=1)
            if std < 1e-8:
                return 0.0
            return float((r.mean() - self.risk_free) / std * np.sqrt(252))

        def _max_drawdown(self) -> float:
            """最大回撤"""
            if not self.history_returns:
                return 0.0
            cum = np.cumprod(1.0 + np.asarray(self.history_returns))
            peak = np.maximum.accumulate(cum)
            dd = (cum - peak) / peak
            return float(dd.min())

        # =================================================================
        # 信息 / 渲染
        # =================================================================
        def _get_info(self) -> Dict[str, Any]:
            return {
                "step": self.current_step,
                "balance": float(self.balance),
                "shares_held": float(self.shares_held),
                "net_worth": float(self.net_worth),
                "n_buys": self.n_buys,
                "n_sells": self.n_sells,
                "total_cost": float(self.total_cost),
            }

        def _render_human(self, reward: float, ret: float) -> None:
            print(f"[step {self.current_step:4d}] "
                  f"net={self.net_worth:10.2f} "
                  f"ret={ret:+.4f} reward={reward:+.4f} "
                  f"pos={self.shares_held:.2f} cash={self.balance:.2f}")


# =========================================================================
# 工具函数：合成数据（用于测试 / 快速启动）
# =========================================================================
def make_synthetic_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """生成带技术指标的合成 ETF 日线数据，便于离线测试环境

    生成 close 后回填 open/high/low/volume，并就地计算 MA5/MA20/RSI，
    字段与 :class:`ETFDataProvider.get_history_data` 输出一致。
    """
    rng = np.random.default_rng(seed)
    # 带趋势 + 噪声的随机游走
    drift = rng.normal(0, 1, n).cumsum()
    closes = 10 + drift * 0.15 + np.sin(np.arange(n) / 8) * 0.5
    closes = np.maximum(closes, 1.0)

    df = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=n, freq="B"),
        "open": closes - rng.uniform(0, 0.1, n),
        "high": closes + rng.uniform(0, 0.2, n),
        "low": closes - rng.uniform(0, 0.2, n),
        "close": closes,
        "volume": rng.integers(1e6, 1e7, n).astype(float),
        "amount": rng.integers(1e7, 1e8, n).astype(float),
    })
    df["open"] = df["open"].clip(lower=0.01)
    df["low"] = df[["open", "low"]].min(axis=1)
    df["high"] = df[["close", "high"]].max(axis=1)

    # 技术指标：MA5 / MA20 / RSI（Wilder），复用统一指标库
    from analysis.factors.indicators import add_indicators
    df = add_indicators(df, ma_windows=(5, 20), rsi_period=14)
    return df


# =========================================================================
# 冒烟测试入口
# =========================================================================
if __name__ == "__main__":
    if not _HAS_GYM:
        raise ImportError("未安装 gymnasium，请执行: pip install gymnasium")

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("env_test")

    df = make_synthetic_df(n=300, seed=42)
    log.info(f"合成数据: {len(df)} 行, 价格区间 [{df.close.min():.2f}, {df.close.max():.2f}]")

    # ---------- 1. 构造环境 ----------
    env = ETFTradingEnv(df, window=5, render_mode=None)
    log.info(f"动作空间: {env.action_space}")
    log.info(f"观测空间: {env.observation_space}, 维度={env.observation_space.shape[0]}")

    # ---------- 2. gymnasium 标准校验 ----------
    try:
        from gymnasium.utils.env_checker import check_env
        check_env(env, skip_render_check=True)
        log.info("gymnasium.utils.env_checker.check_env: PASS")
    except Exception as e:
        log.error(f"check_env 失败: {e}")
        raise

    # ---------- 3. 跑一个随机策略 episode ----------
    obs, info = env.reset(seed=0)
    log.info(f"reset obs shape={obs.shape}, info={info}")
    total_reward = 0.0
    n_steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        n_steps += 1
    log.info(f"episode 结束: steps={n_steps}, 累计奖励={total_reward:.4f}")
    log.info(f"  最终净值={info.get('final_net_worth', 0):.2f}, "
             f"总收益={info.get('total_return', 0):+.4f}, "
             f"交易次数={info.get('n_trades', 0)}, "
             f"夏普={info.get('sharpe', 0):.4f}, "
             f"最大回撤={info.get('max_drawdown', 0):+.4f}")
    log.info("=== env.py 冒烟测试通过 ===")
