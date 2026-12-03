"""ETF 轮动策略引擎（Rotation Strategy Engine）

借鉴果仁网多因子轮动 + 广发金工研报思路，对 ETF 池进行因子打分，
定期选 Top N 持有，与等权/买入持有做对比。

引擎能力
--------
1. **因子库**（7 大因子，权重可配）：
   - 动量因子（Momentum）：过去 N 日涨跌幅，强者恒强
   - 趋势因子（Trend）：均线多头排列得分
   - 低波动因子（Low Vol）：低波动加分（风险调整收益）
   - 成交量因子（Volume）：量价配合度
   - RSI 因子（RSI）：相对强弱，高 RSI 反映强势
   - MACD 因子（MACD）：趋势动能，柱状图强度
   - 乖离率因子（BIAS）：适度正乖离 = 强势，极端乖离预警

2. **组合构建**：
   - 等权（equal）：Top N 平均分配资金
   - 得分加权（score_weighted）：按因子得分比例分配资金

3. **风险控制**：
   - 空仓保护（min_score）：候选得分低于阈值时空仓持现金
   - 止损（stop_loss）：单标的从买入价回撤超阈值时离场

4. **回测输出**：
   - 组合净值曲线、调仓记录、持仓权重序列
   - 月度收益热力图矩阵
   - 换手率统计、止损事件
   - 风险指标：年化/夏普/索提诺/最大回撤/CALMAR/波动率

主要接口
--------
- :func:`calculate_factor_scores`  计算 ETF 池因子得分
- :func:`select_top_n`             选 Top N 标的
- :func:`run_rotation_backtest`    轮动策略回测
- :func:`rotation_summary`         汇总统计
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# 因子权重默认值（未显式传入时使用）
DEFAULT_FACTOR_WEIGHTS: Dict[str, float] = {
    "momentum": 0.3, "trend": 0.3, "low_vol": 0.2, "volume": 0.2,
}
# 引擎支持的全部因子（新因子默认权重 0，需在 UI 中开启）
ALL_FACTORS: List[str] = ["momentum", "trend", "low_vol", "volume", "rsi", "macd", "bias"]
FACTOR_LABELS: Dict[str, str] = {
    "momentum": "动量因子", "trend": "趋势因子", "low_vol": "低波动因子",
    "volume": "成交量因子", "rsi": "RSI 因子", "macd": "MACD 因子", "bias": "乖离率因子",
}


# =========================================================================
# 1. 因子计算
# =========================================================================
def _tanh_norm(x: float, k: float = 8.0) -> float:
    """用 tanh 将无界值映射到 (0,1)，k 控制敏感度"""
    return float((np.tanh(x * k) + 1.0) / 2.0)


def _momentum_factor(df: pd.DataFrame, window: int = 20, col: str = "close") -> float:
    """动量因子：过去 window 日涨跌幅，tanh 归一化到 (0,1)"""
    if df is None or df.empty or len(df) < window + 1:
        return 0.5
    prices = df[col].astype(float)
    if prices.iloc[-window - 1] <= 0:
        return 0.5
    ret = float(prices.iloc[-1] / prices.iloc[-window - 1] - 1.0)
    return _tanh_norm(ret, k=8.0)


def _trend_factor(df: pd.DataFrame, col: str = "close") -> float:
    """趋势因子：均线多头排列得分

    规则：
    - 价格 > MA5 > MA10 > MA20 → 4 分（强势多头）
    - 价格 > MA5 > MA10 → 3 分
    - 价格 > MA5 → 2 分
    - 价格 < MA5 < MA10 < MA20 → 0 分（空头排列）
    - 其他 → 1 分
    输出归一化到 [0,1]。
    """
    if df is None or df.empty or len(df) < 20:
        return 0.25
    prices = df[col].astype(float)
    ma5 = prices.rolling(5).mean().iloc[-1]
    ma10 = prices.rolling(10).mean().iloc[-1]
    ma20 = prices.rolling(20).mean().iloc[-1]
    price = prices.iloc[-1]

    if pd.isna(ma5) or pd.isna(ma10) or pd.isna(ma20):
        return 0.25

    if price > ma5 > ma10 > ma20:
        return 1.0
    elif price > ma5 > ma10:
        return 0.75
    elif price > ma5:
        return 0.5
    elif price < ma5 < ma10 < ma20:
        return 0.0
    else:
        return 0.25


def _low_vol_factor(df: pd.DataFrame, window: int = 20, col: str = "close") -> float:
    """低波动因子：收益率标准差的负值（低波动 = 高得分），映射到 (0,1)"""
    if df is None or df.empty or len(df) < window:
        return 0.5
    prices = df[col].astype(float)
    rets = prices.pct_change().dropna().tail(window)
    if len(rets) < 5:
        return 0.5
    vol = float(rets.std())
    return 1.0 / (1.0 + vol * 100.0)


def _volume_factor(df: pd.DataFrame, window: int = 10) -> float:
    """成交量因子：量价配合度，归一化到 [0,1]

    规则：
    - 价格上涨 + 成交量放大 → +1（量价齐升）
    - 价格下跌 + 成交量萎缩 → +0.5（缩量调整）
    - 价格上涨 + 成交量萎缩 → -0.5（量价背离）
    - 价格下跌 + 成交量放大 → -1（放量下跌）
    """
    if df is None or df.empty or len(df) < window + 5:
        return 0.5

    prices = df["close"].astype(float)
    volumes = df["volume"].astype(float)

    price_ret = float(prices.iloc[-1] / prices.iloc[-window - 1] - 1.0)
    vol_avg = volumes.iloc[-2 * window:-window].mean()
    vol_recent = volumes.iloc[-window:].mean()
    if vol_avg <= 0:
        return 0.5
    vol_ratio = vol_recent / vol_avg  # >1 表示放量

    if price_ret > 0 and vol_ratio > 1.1:
        raw = 1.0      # 量价齐升
    elif price_ret > 0 and vol_ratio < 0.9:
        raw = -0.5     # 量价背离（上涨缩量）
    elif price_ret < 0 and vol_ratio < 0.9:
        raw = 0.5      # 缩量调整
    elif price_ret < 0 and vol_ratio > 1.1:
        raw = -1.0     # 放量下跌
    else:
        raw = 0.0
    return float((raw + 1.0) / 2.0)


def _rsi_factor(df: pd.DataFrame, window: int = 14, col: str = "close") -> float:
    """RSI 因子：相对强弱指标归一化到 [0,1]（高 RSI = 强势动量）"""
    if df is None or df.empty or len(df) < window + 2:
        return 0.5
    prices = df[col].astype(float)
    delta = prices.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    last = rsi.dropna()
    if last.empty:
        return 0.5
    return float(np.clip(last.iloc[-1] / 100.0, 0.0, 1.0))


def _macd_factor(df: pd.DataFrame, col: str = "close") -> float:
    """MACD 因子：MACD 柱状图强度，tanh 归一化到 (0,1)"""
    if df is None or df.empty or len(df) < 35:
        return 0.5
    prices = df[col].astype(float)
    ema12 = prices.ewm(span=12, adjust=False).mean()
    ema26 = prices.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = dif - dea
    last = hist.dropna()
    if last.empty:
        return 0.5
    return _tanh_norm(float(last.iloc[-1] / prices.iloc[-1]), k=30.0)


def _bias_factor(df: pd.DataFrame, window: int = 20, col: str = "close") -> float:
    """乖离率因子：BIAS = (价格 - MA20) / MA20，适度正乖离 = 强势

    映射规则：正乖离适度（0~8%）随乖离增大得分上升，
    极端乖离（>12%）视为超买风险，得分回落。
    """
    if df is None or df.empty or len(df) < window + 1:
        return 0.5
    prices = df[col].astype(float)
    ma = prices.rolling(window).mean().iloc[-1]
    price = prices.iloc[-1]
    if pd.isna(ma) or ma <= 0:
        return 0.5
    bias = float(price / ma - 1.0)
    # 目标形态：bias=0 → 0.5；bias=+5% → 接近 0.85；bias>12% → 回落
    if bias <= 0:
        score = 0.5 + bias * 10.0
    else:
        score = 0.5 + 7.0 * bias - 25.0 * bias * bias
    return float(np.clip(score, 0.05, 1.0))


_FACTOR_FUNCS = {
    "momentum": lambda df: _momentum_factor(df),
    "trend": lambda df: _trend_factor(df),
    "low_vol": lambda df: _low_vol_factor(df),
    "volume": lambda df: _volume_factor(df),
    "rsi": lambda df: _rsi_factor(df),
    "macd": lambda df: _macd_factor(df),
    "bias": lambda df: _bias_factor(df),
}


def calculate_factor_scores(
    dfs: Dict[str, pd.DataFrame],
    factor_weights: Optional[Dict[str, float]] = None,
    col: str = "close",
) -> pd.DataFrame:
    """计算 ETF 池中每个标的的因子得分

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{代码: K线 DataFrame}`` 字典。
    factor_weights : dict, optional
        因子权重（权重缺失的因子按 0 计）。默认见 :data:`DEFAULT_FACTOR_WEIGHTS`。
        新增因子（rsi/macd/bias）默认权重 0，传入后启用。
    col : str, default "close"
        价格列。

    Returns
    -------
    pandas.DataFrame
        行=代码，列=各因子得分 + 综合得分，按综合得分降序。
    """
    weights = DEFAULT_FACTOR_WEIGHTS if factor_weights is None else factor_weights
    # 只计算权重 > 0 的因子
    active_factors = [f for f in ALL_FACTORS if weights.get(f, 0) > 0]

    rows = []
    for code, df in dfs.items():
        if df is None or df.empty or len(df) < 30:
            continue

        factor_values: Dict[str, float] = {}
        for f in active_factors:
            try:
                factor_values[f] = _FACTOR_FUNCS[f](df)
            except Exception as e:  # 单因子失败不阻塞整体
                logger.warning("因子 %s 计算失败 %s: %s", f, code, e)
                factor_values[f] = 0.5

        score = sum(weights.get(f, 0) * factor_values.get(f, 0.5) for f in active_factors)
        if sum(weights.get(f, 0) for f in active_factors) > 0:
            score = score / sum(weights.get(f, 0) for f in active_factors)

        rows.append({
            "code": code,
            **{f: factor_values.get(f, 0.5) for f in ALL_FACTORS},
            "score": score,
        })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows).set_index("code")
    result = result.sort_values("score", ascending=False)
    return result


def select_top_n(scores: pd.DataFrame, n: int = 3) -> List[str]:
    """从因子得分表中选出 Top N 标的

    Parameters
    ----------
    scores : DataFrame
        :func:`calculate_factor_scores` 的输出。
    n : int, default 3
        选中数量。

    Returns
    -------
    list[str]
        选中的 ETF 代码列表（按得分降序）。
    """
    if scores is None or scores.empty or n <= 0:
        return []
    n = min(n, len(scores))
    return list(scores.index[:n])


# =========================================================================
# 2. 轮动策略回测
# =========================================================================
def run_rotation_backtest(
    dfs: Dict[str, pd.DataFrame],
    rebalance_freq: int = 21,
    top_n: int = 3,
    factor_weights: Optional[Dict[str, float]] = None,
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    col: str = "close",
    construction: str = "equal",
    min_score: float = 0.0,
    stop_loss: float = 0.0,
) -> Dict[str, Any]:
    """轮动策略回测（引擎核心）

    策略逻辑
    --------
    1. 每隔 ``rebalance_freq`` 天调仓一次
    2. 调仓日计算所有标的的因子得分，选 Top N
    3. ``min_score > 0`` 时做空仓保护：得分低于阈值的标的不买入
    4. 组合构建：等权 / 按得分加权
    5. 换仓时扣除手续费；``stop_loss > 0`` 时触发单标的止损

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{代码: K线 DataFrame}`` 字典。
    rebalance_freq : int, default 21
        调仓频率（交易日）。21 ≈ 月度，10 ≈ 双周，5 ≈ 周度。
    top_n : int, default 3
        每次持有 ETF 数量。
    factor_weights : dict, optional
        因子权重。
    total_capital : float
        总资金。
    transaction_cost : float
        单边手续费率。
    col : str, default "close"
        价格列。
    construction : str, default "equal"
        ``"equal"`` 等权分配；``"score_weighted"`` 按得分加权分配。
    min_score : float, default 0.0
        空仓保护阈值（0~1）：候选标的得分低于该值则不买入；
        全部低于该值时空仓持现金。
    stop_loss : float, default 0.0
        止损线（0~1，如 0.08 = 8%）：单标的从买入价回撤超过该比例即卖出。

    Returns
    -------
    dict
        - ``net_curve`` / ``dates``: 组合净值曲线
        - ``rebalance_log``: 调仓记录
        - ``factor_history``: 每次调仓的因子得分快照
        - ``positions``: 每次调仓的持仓权重（堆叠图用）
        - ``monthly_returns``: 月度收益矩阵（热力图用）
        - ``turnover``: 累计单边换手率
        - ``n_stop_loss``: 止损触发次数
        - ``final_net_worth`` / ``total_return`` / ``annualized_return``
        - ``max_drawdown`` / ``sharpe`` / ``sortino`` / ``calmar`` / ``volatility``
        - ``equal_weight_result``: 等权持有对比结果
    """
    if not dfs:
        return _empty_rotation_result()

    # 1) 构建公共日期轴
    all_dates: List[pd.Timestamp] = []
    for c, d in dfs.items():
        if d is not None and not d.empty:
            all_dates.extend(pd.to_datetime(d["date"]).tolist())
    if not all_dates:
        return _empty_rotation_result()

    date_index = pd.DatetimeIndex(sorted(set(all_dates)))

    # 2) 对齐所有价格序列到公共日期轴
    aligned_prices: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty:
            continue
        tmp = d[["date", col]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")[col]
        aligned_prices[code] = tmp.reindex(date_index).ffill()

    if not aligned_prices:
        return _empty_rotation_result()

    # 3) 找公共起始日（所有标的都有数据的最早日期）
    first_dates = []
    for code, s in aligned_prices.items():
        fv = s.first_valid_index()
        if fv is not None:
            first_dates.append(fv)
    if not first_dates:
        return _empty_rotation_result()
    common_start = max(first_dates)

    mask = date_index >= common_start
    date_index = date_index[mask]
    for code in aligned_prices:
        aligned_prices[code] = aligned_prices[code].reindex(date_index).ffill()

    n_days = len(date_index)
    if n_days < rebalance_freq + 10:
        return _empty_rotation_result()

    # 4) 初始化账户
    cash = total_capital
    holdings: Dict[str, float] = {}            # {code: shares}
    buy_prices: Dict[str, float] = {}          # {code: 平均买入价}（用于止损）
    net_curve: List[float] = []
    date_list: List[str] = []
    rebalance_log: List[Dict[str, Any]] = []
    factor_history: List[Dict[str, Any]] = []
    positions: List[Dict[str, Any]] = []
    stop_loss_events: List[Dict[str, Any]] = []
    traded_value = 0.0                          # 单边成交额（换手率）

    def _portfolio_value(t: int) -> float:
        value = cash
        for code, shares in holdings.items():
            if code in aligned_prices:
                value += shares * aligned_prices[code].iloc[t]
        return value

    def _record_positions(t: int, value: float) -> None:
        weights = {}
        if value > 0:
            for code, shares in holdings.items():
                if code in aligned_prices:
                    weights[code] = round(shares * aligned_prices[code].iloc[t] / value, 6)
        positions.append({"date": str(date_index[t].date()), "weights": weights})

    # 5) 逐日回测
    for t in range(n_days):
        current_date = date_index[t]
        price_date = str(current_date.date())

        portfolio_value = _portfolio_value(t)
        net_curve.append(portfolio_value)
        date_list.append(price_date)

        # ---- 止损检查（每日） ----
        if stop_loss > 0:
            for code in list(holdings.keys()):
                price = aligned_prices[code].iloc[t]
                cost_price = buy_prices.get(code, price)
                if cost_price > 0 and price < cost_price * (1 - stop_loss):
                    shares = holdings[code]
                    proceeds = shares * price
                    fee = proceeds * transaction_cost
                    cash += (proceeds - fee)
                    traded_value += proceeds
                    del holdings[code]
                    buy_prices.pop(code, None)
                    stop_loss_events.append({
                        "date": price_date, "code": code,
                        "loss_pct": price / cost_price - 1.0,
                        "price": float(price),
                    })

        # ---- 调仓日 ----
        if t % rebalance_freq == 0 and t > 0:
            scores = calculate_factor_scores(dfs, factor_weights, col)
            if scores.empty:
                continue

            # 空仓保护：过滤低于 min_score 的标的
            candidates = scores
            if min_score > 0:
                candidates = scores[scores["score"] >= min_score]
            selected = select_top_n(candidates, top_n)

            # 全部低于阈值 → 清仓持现金
            if not selected:
                for code in list(holdings.keys()):
                    price = aligned_prices[code].iloc[t]
                    shares = holdings[code]
                    proceeds = shares * price
                    fee = proceeds * transaction_cost
                    cash += (proceeds - fee)
                    traded_value += proceeds
                    del holdings[code]
                buy_prices.clear()
                _record_positions(t, _portfolio_value(t))
                rebalance_log.append({
                    "date": price_date, "selected": [], "prices": {},
                    "portfolio_value": _portfolio_value(t), "cash_after": cash,
                    "reason": "空仓保护",
                })
                factor_history.append({"date": price_date, "scores": {}})
                continue

            # 卖出不在选择列表中的标的
            for code in list(holdings.keys()):
                if code not in selected:
                    price = aligned_prices[code].iloc[t]
                    shares = holdings[code]
                    proceeds = shares * price
                    fee = proceeds * transaction_cost
                    cash += (proceeds - fee)
                    traded_value += proceeds
                    del holdings[code]
                    buy_prices.pop(code, None)

            # 分配资金
            cur_value = _portfolio_value(t)
            if construction == "score_weighted":
                score_series = scores.loc[selected, "score"].astype(float)
                total_s = float(score_series.sum())
                alloc_map = {code: cur_value * (float(score_series[code]) / total_s)
                             for code in selected} if total_s > 0 else \
                    {code: cur_value / len(selected) for code in selected}
            else:
                alloc_map = {code: cur_value / len(selected) for code in selected}

            # 买入/调整仓位
            for code in selected:
                price = aligned_prices[code].iloc[t]
                if price <= 0 or pd.isna(price):   # 跳过无效价格（未上市/停牌）
                    continue
                target_shares = alloc_map[code] / price

                if code in holdings:
                    current_shares = holdings[code]
                    diff_shares = target_shares - current_shares
                    diff_value = diff_shares * price
                    if abs(diff_value) > total_capital * 0.001:  # 交易阈值
                        fee = abs(diff_value) * transaction_cost
                        if diff_value > 0:  # 加仓
                            if cash >= diff_value + fee:
                                cash -= (diff_value + fee)
                                traded_value += diff_value
                                holdings[code] = target_shares
                                cost_price = buy_prices.get(code, price)
                                buy_prices[code] = (cost_price * current_shares + price * diff_shares) / target_shares
                        else:  # 减仓
                            cash += (-diff_value - fee)
                            traded_value += abs(diff_value)
                            holdings[code] = target_shares
                else:
                    fee = alloc_map[code] * transaction_cost
                    if cash >= alloc_map[code] + fee:
                        cash -= (alloc_map[code] + fee)
                        traded_value += alloc_map[code]
                        holdings[code] = target_shares
                        buy_prices[code] = price

            # 记录调仓
            _record_positions(t, _portfolio_value(t))
            rebalance_log.append({
                "date": price_date,
                "selected": selected,
                "prices": {code: float(aligned_prices[code].iloc[t]) for code in selected},
                "portfolio_value": _portfolio_value(t),
                "cash_after": cash,
                "reason": "正常调仓",
            })
            factor_history.append({
                "date": price_date,
                "scores": {code: float(s) for code, s in scores["score"].items()},
            })

    # 期末记录最终持仓权重
    _record_positions(n_days - 1, _portfolio_value(n_days - 1))

    # 6) 期末清仓估值
    final_value = _portfolio_value(n_days - 1)

    # 7) 统计指标
    metrics = _compute_metrics(net_curve, total_capital)
    turnover = traded_value / total_capital if total_capital > 0 else 0.0

    # 8) 月度收益矩阵
    monthly = _monthly_returns(date_list, net_curve)

    # 9) 等权持有对比
    equal_weight_result = _calc_equal_weight(aligned_prices, total_capital, col)

    return {
        "net_curve": net_curve,
        "dates": date_list,
        "rebalance_log": rebalance_log,
        "factor_history": factor_history,
        "positions": positions,
        "monthly_returns": monthly,
        "turnover": turnover,
        "n_stop_loss": len(stop_loss_events),
        "stop_loss_events": stop_loss_events,
        "holdings": holdings,
        "construction": construction,
        "min_score": min_score,
        "stop_loss": stop_loss,
        "final_net_worth": final_value,
        "total_return": metrics["total_return"],
        "annualized_return": metrics["cagr"],
        "max_drawdown": metrics["max_drawdown"],
        "sharpe": metrics["sharpe"],
        "sortino": metrics["sortino"],
        "calmar": metrics["calmar"],
        "volatility": metrics["volatility"],
        "n_rebalances": len(rebalance_log),
        "equal_weight": equal_weight_result,
    }


def _compute_metrics(net_curve: List[float], total_capital: float) -> Dict[str, float]:
    """计算净值曲线的风险收益指标"""
    curve = np.array(net_curve, dtype=float)
    if len(curve) < 2 or curve[-1] <= 0:
        return {"total_return": 0.0, "cagr": 0.0, "volatility": 0.0,
                "sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "calmar": 0.0}

    total_return = float(curve[-1] / total_capital - 1.0)
    n_days = len(curve) - 1
    cagr = (1.0 + total_return) ** (252.0 / n_days) - 1.0 if n_days > 0 else 0.0

    log_rets = np.diff(np.log(np.maximum(curve, 1e-8)))
    std = float(np.std(log_rets, ddof=1)) if len(log_rets) > 1 else 0.0
    vol = std * np.sqrt(252.0)
    sharpe = float(np.mean(log_rets) / std * np.sqrt(252.0)) if std > 0 else 0.0

    downside = log_rets[log_rets < 0]
    dstd = float(np.std(downside, ddof=1)) if len(downside) > 1 else 0.0
    sortino = float(np.mean(log_rets) / dstd * np.sqrt(252.0)) if dstd > 0 else 0.0

    cummax = np.maximum.accumulate(curve)
    drawdown = curve / cummax - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return {
        "total_return": total_return, "cagr": cagr, "volatility": vol,
        "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_dd, "calmar": calmar,
    }


def _monthly_returns(dates: List[str], net_curve: List[float]) -> pd.DataFrame:
    """月度收益矩阵：行=年份，列=月份，值=当月收益率"""
    if not dates or len(dates) != len(net_curve) or len(dates) < 2:
        return pd.DataFrame()
    try:
        s = pd.Series(net_curve, index=pd.to_datetime(dates), dtype=float)
    except Exception as e:
        logger.warning(f"构建净值序列失败: {e}")
        return pd.DataFrame()
    # 处理缺失净值：前值填充，避免月度聚合产生 NaN
    s = s.ffill().replace([np.inf, -np.inf], np.nan)
    rets = s.pct_change().dropna()
    if rets.empty:
        return pd.DataFrame()
    rets.index = pd.to_datetime(rets.index)
    monthly = (1.0 + rets).groupby([rets.index.year, rets.index.month]).prod() - 1.0
    pivot = monthly.reset_index()
    pivot.columns = ["year", "month", "ret"]
    return pivot.pivot(index="year", columns="month", values="ret")


def _calc_equal_weight(
    aligned_prices: Dict[str, pd.Series],
    total_capital: float,
    col: str = "close",
) -> Dict[str, Any]:
    """计算等权持有所有标的的净值曲线（作为对比基准）"""
    if not aligned_prices:
        return {"net_curve": [], "total_return": 0.0}

    n_etfs = len(aligned_prices)
    alloc = total_capital / n_etfs

    shares_map: Dict[str, float] = {}
    for code, prices in aligned_prices.items():
        if prices.iloc[0] > 0:
            shares_map[code] = alloc / prices.iloc[0]
        else:
            shares_map[code] = 0.0

    n_days = len(next(iter(aligned_prices.values())))
    net_curve = []
    for t in range(n_days):
        value = 0.0
        for code, shares in shares_map.items():
            if code in aligned_prices:
                value += shares * aligned_prices[code].iloc[t]
        net_curve.append(value)

    total_return = net_curve[-1] / total_capital - 1.0 if net_curve else 0.0
    metrics = _compute_metrics(net_curve, total_capital)

    return {
        "net_curve": net_curve,
        "total_return": total_return,
        "annualized_return": metrics["cagr"],
        "sharpe": metrics["sharpe"],
        "max_drawdown": metrics["max_drawdown"],
    }


def _empty_rotation_result() -> Dict[str, Any]:
    """空轮动结果"""
    return {
        "net_curve": [], "dates": [], "rebalance_log": [], "factor_history": [],
        "positions": [], "monthly_returns": pd.DataFrame(), "turnover": 0.0,
        "n_stop_loss": 0, "stop_loss_events": [], "holdings": {},
        "construction": "equal", "min_score": 0.0, "stop_loss": 0.0,
        "final_net_worth": 0.0, "total_return": 0.0, "annualized_return": 0.0,
        "max_drawdown": 0.0, "sharpe": 0.0, "sortino": 0.0, "calmar": 0.0,
        "volatility": 0.0, "n_rebalances": 0,
        "equal_weight": {"net_curve": [], "total_return": 0.0},
    }


# =========================================================================
# 3. 汇总统计
# =========================================================================
def rotation_summary(rotation_result: Dict[str, Any]) -> Dict[str, Any]:
    """轮动策略汇总

    Parameters
    ----------
    rotation_result : dict
        :func:`run_rotation_backtest` 的输出。

    Returns
    -------
    dict
        - ``headline``: 一句话摘要
        - ``excess_return``: 超额收益（相对等权）
        - ``latest_holding``: 最近一次持仓
        - ``best_period`` / ``worst_period``: 最佳/最差调仓期
    """
    total_ret = rotation_result.get("total_return", 0.0)
    n_reb = rotation_result.get("n_rebalances", 0)
    ew = rotation_result.get("equal_weight", {})
    ew_ret = ew.get("total_return", 0.0)

    excess = total_ret - ew_ret

    rebalance_log = rotation_result.get("rebalance_log", [])
    latest_holding = rebalance_log[-1] if rebalance_log else None

    if total_ret > 0:
        headline = f"轮动策略累计收益 {total_ret:+.2%}，共 {n_reb} 次调仓"
    else:
        headline = f"轮动策略亏损 {total_ret:+.2%}，共 {n_reb} 次调仓"

    if excess > 0:
        headline += f"，跑赢等权 {excess:+.2%}"
    elif excess < 0:
        headline += f"，跑输等权 {excess:+.2%}"

    stop_cnt = rotation_result.get("n_stop_loss", 0)
    if stop_cnt > 0:
        headline += f"，止损 {stop_cnt} 次"

    return {
        "headline": headline,
        "excess_return": excess,
        "latest_holding": latest_holding,
        "equal_weight_return": ew_ret,
        "total_return": total_ret,
        "n_rebalances": n_reb,
    }


# =========================================================================
# 4. 因子权重自动寻优
# =========================================================================
OBJECTIVE_KEYS = {
    "sharpe": ("sharpe", "夏普比率"),
    "return": ("total_return", "累计收益"),
    "calmar": ("calmar", "CALMAR 比率"),
}

# 寻优时默认启用的因子（可在 UI 中限定）
OPTIMIZE_FACTORS: List[str] = ["momentum", "trend", "low_vol", "volume", "rsi", "macd", "bias"]


def _random_weights(rng: np.random.Generator, n: int, step: float) -> np.ndarray:
    """生成一组权重（长度 n），每个权重是 step 的整数倍且和为 1

    用 Dirichlet 采样后按单位数取整：总单位数 = 1/step，
    权重 = 单位数 × step，保证可解释、可直接回填 UI 滑块。
    """
    total_units = int(round(1.0 / step))
    # alpha < 1 鼓励稀疏解（少数因子主导），符合因子寻优先验
    w = rng.dirichlet(np.full(n, 0.9)) * total_units
    w = np.floor(w)
    # 把余下单位随机分配到各因子，保证总数 = total_units
    remainder = int(total_units - w.sum())
    for _ in range(remainder):
        w[rng.integers(0, n)] += 1
    if w.sum() <= 0:
        w[rng.integers(0, n)] = total_units
    return w / total_units


def optimize_weights(
    dfs: Dict[str, pd.DataFrame],
    rebalance_freq: int = 21,
    top_n: int = 3,
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    objective: str = "sharpe",
    n_iterations: int = 60,
    step: float = 0.05,
    seed: int = 42,
    baseline_weights: Optional[Dict[str, float]] = None,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """因子权重自动寻优：随机搜索最优权重组合

    思路
    ----
    权重空间在 7 维下组合爆炸，网格搜索不可行。采用**随机搜索**：
    1. 以基准权重（默认或用户当前配置）跑一次回测，作为对照
    2. 随机采样 ``n_iterations`` 组权重（每个权重为 ``step`` 的整数倍，归一化和为 1）
    3. 每组权重跑一次轮动回测，按目标指标评估
    4. 返回最优权重、Top 组合与完整搜索历史

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ``{代码: K线 DataFrame}`` 字典。
    rebalance_freq / top_n / total_capital / transaction_cost
        与 :func:`run_rotation_backtest` 相同的回测参数。
    objective : str, default "sharpe"
        优化目标：``"sharpe"`` 夏普比率 / ``"return"`` 累计收益 / ``"calmar"`` 收益回撤比。
    n_iterations : int, default 60
        随机搜索次数。越大覆盖越充分但越慢（每次约 0.2~0.5 秒）。
    step : float, default 0.05
        权重离散化步长（如 0.05 = 5% 一档），结果可直接回填 UI 滑块。
    seed : int
        随机种子，保证结果可复现。
    baseline_weights : dict, optional
        基准权重（用于对照）。默认使用 :data:`DEFAULT_FACTOR_WEIGHTS`；
        UI 调用时可传入当前滑块配置，让「提升幅度」相对用户当前设置。
    progress_cb : callable, optional
        进度回调 ``progress_cb(done, total, text)``，用于 UI 进度条。

    Returns
    -------
    dict
        - ``best_weights``: 最优权重 ``{factor: weight}``
        - ``best_metrics``: 最优权重下的完整回测指标
        - ``best_objective``: 最优目标指标值
        - ``baseline_weights`` / ``baseline_metrics``: 基准权重对照
        - ``improvement``: 目标指标相对基准的提升幅度
        - ``objective_label``: 优化目标中文名
        - ``top_combinations``: Top 10 权重组合（含各自指标）
        - ``search_history``: 全部搜索记录（调试/展示用）
    """
    if objective not in OBJECTIVE_KEYS:
        objective = "sharpe"
    obj_key, obj_label = OBJECTIVE_KEYS[objective]

    # 基准：用户当前配置或默认权重
    baseline_weights = dict(baseline_weights) if baseline_weights else dict(DEFAULT_FACTOR_WEIGHTS)
    # 补全缺失因子权重（0）
    for f in ALL_FACTORS:
        baseline_weights.setdefault(f, 0.0)
    baseline_result = run_rotation_backtest(
        dfs, rebalance_freq=rebalance_freq, top_n=top_n,
        factor_weights=baseline_weights, total_capital=total_capital,
        transaction_cost=transaction_cost,
    )
    baseline_obj = float(baseline_result.get(obj_key, 0.0))

    n_factors = len(OPTIMIZE_FACTORS)
    rng = np.random.default_rng(seed)

    # 采样：保证覆盖度 —— 每轮随机采样 + 少量围绕基准的局部扰动
    history: List[Dict[str, Any]] = []
    n_local = max(3, int(n_iterations * 0.2))   # 20% 局部扰动
    base_arr = np.array([baseline_weights.get(f, 0.0) for f in OPTIMIZE_FACTORS], dtype=float)
    for i in range(n_iterations):
        if i < n_iterations - n_local:
            w = _random_weights(rng, n_factors, step)
        else:
            # 局部扰动：围绕基准权重加噪声后按单位取整归一化
            total_units = int(round(1.0 / step))
            w = np.round((base_arr + rng.normal(0, 0.10, n_factors)) * total_units)
            w = np.maximum(w, 0.0)
            if w.sum() <= 0:
                w[0] = total_units
            w = w / w.sum()

        weights = {f: float(wi) for f, wi in zip(OPTIMIZE_FACTORS, w)}
        # 全零权重（无有效因子）跳过
        if max(weights.values()) <= 0:
            continue

        result = run_rotation_backtest(
            dfs, rebalance_freq=rebalance_freq, top_n=top_n,
            factor_weights=weights, total_capital=total_capital,
            transaction_cost=transaction_cost,
        )
        obj_val = float(result.get(obj_key, 0.0))
        history.append({
            "weights": weights,
            "objective": obj_val,
            "total_return": result.get("total_return", 0.0),
            "sharpe": result.get("sharpe", 0.0),
            "calmar": result.get("calmar", 0.0),
            "max_drawdown": result.get("max_drawdown", 0.0),
            "volatility": result.get("volatility", 0.0),
            "turnover": result.get("turnover", 0.0),
        })
        if progress_cb is not None:
            progress_cb(i + 1, n_iterations,
                        f"搜索 {i+1}/{n_iterations} | 当前最优 {obj_label} {max(h['objective'] for h in history):.3f}")

    if not history:
        return {"best_weights": baseline_weights, "best_metrics": baseline_result,
                "best_objective": baseline_obj, "baseline_weights": baseline_weights,
                "baseline_metrics": baseline_result, "improvement": 0.0,
                "objective_label": obj_label, "top_combinations": [], "search_history": []}

    # 按目标指标降序排序
    history.sort(key=lambda h: h["objective"], reverse=True)
    best = history[0]
    best_weights = best["weights"]
    best_metrics = {k: best[k] for k in ("total_return", "sharpe", "calmar",
                                          "max_drawdown", "volatility", "turnover")}
    best_obj = best["objective"]

    improvement = best_obj - baseline_obj
    if abs(baseline_obj) > 1e-9:
        rel_improve = improvement / abs(baseline_obj)
    else:
        rel_improve = improvement if best_obj != baseline_obj else 0.0

    return {
        "best_weights": best_weights,
        "best_metrics": best_metrics,
        "best_objective": best_obj,
        "baseline_weights": baseline_weights,
        "baseline_metrics": {
            "total_return": baseline_result.get("total_return", 0.0),
            "sharpe": baseline_result.get("sharpe", 0.0),
            "calmar": baseline_result.get("calmar", 0.0),
            "max_drawdown": baseline_result.get("max_drawdown", 0.0),
            "volatility": baseline_result.get("volatility", 0.0),
            "turnover": baseline_result.get("turnover", 0.0),
        },
        "baseline_objective": baseline_obj,
        "improvement": improvement,
        "relative_improvement": rel_improve,
        "objective_label": obj_label,
        "objective_key": obj_key,
        "top_combinations": history[:10],
        "search_history": history,
        "n_trials": len(history),
    }


# =========================================================================
# 5. Walk-Forward 样本外验证
# =========================================================================
def walk_forward_validation(
    dfs: Dict[str, pd.DataFrame],
    rebalance_freq: int = 21,
    top_n: int = 3,
    factor_weights: Optional[Dict[str, float]] = None,
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    col: str = "close",
    construction: str = "equal",
    min_score: float = 0.0,
    stop_loss: float = 0.0,
    train_ratio: float = 0.6,
    n_splits: int = 4,
    objective: str = "sharpe",
    n_iterations: int = 30,
    seed: int = 42,
    progress_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Walk-Forward 样本外验证：滚动窗口检验策略泛化能力

    原理：将历史数据按时间切成 n_splits 段，每段用前 train_ratio 做训练集
    （寻优权重），后 (1-train_ratio) 做验证集（样本外测试），
    最终汇总所有样本外窗口的表现，评估策略是否存在过拟合。

    Parameters
    ----------
    dfs / rebalance_freq / top_n / factor_weights / total_capital / ...
        与 :func:`run_rotation_backtest` / :func:`optimize_weights` 相同参数。
    train_ratio : float, default 0.6
        每个窗口中用于训练（优化）的比例，剩余比例用于验证。
    n_splits : int, default 4
        滚动窗口数量。越大越稳健但越慢。
    objective : str, default "sharpe"
        优化目标。
    n_iterations : int, default 30
        每个训练窗口的搜索次数。
    seed : int
        随机种子。
    progress_cb : callable, optional
        进度回调。

    Returns
    -------
    dict
        - ``oos_metrics``: 汇总样本外指标
        - ``is_metrics``: 样本内指标（供对比）
        - ``windows``: 每个窗口的详细结果
        - ``best_oos_weights``: 样本外表现最好的权重
        - ``warning``: 过拟合警告信息
    """
    if not dfs or len(dfs) < 2:
        return _empty_walk_forward()

    # 构建公共日期轴
    all_dates: List[pd.Timestamp] = []
    for c, d in dfs.items():
        if d is not None and not d.empty:
            all_dates.extend(pd.to_datetime(d["date"]).tolist())
    if not all_dates:
        return _empty_walk_forward()

    date_index = pd.DatetimeIndex(sorted(set(all_dates)))

    # 对齐价格
    aligned_prices: Dict[str, pd.Series] = {}
    for code, d in dfs.items():
        if d is None or d.empty:
            continue
        tmp = d[["date", col]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp = tmp.set_index("date")[col]
        aligned_prices[code] = tmp.reindex(date_index).ffill()

    if not aligned_prices:
        return _empty_walk_forward()

    # 找公共起始日
    first_dates = [s.first_valid_index() for s in aligned_prices.values() if s.first_valid_index() is not None]
    if not first_dates:
        return _empty_walk_forward()
    common_start = max(first_dates)
    mask = date_index >= common_start
    date_index = date_index[mask]
    for code in aligned_prices:
        aligned_prices[code] = aligned_prices[code].reindex(date_index).ffill()

    n_days = len(date_index)
    if n_days < 60:
        return _empty_walk_forward({"warning": "数据不足，至少需要 60 个交易日"})

    # 切分滚动窗口
    min_window = max(30, n_days // (n_splits + 1))
    n_splits = min(n_splits, n_days // min_window)
    if n_splits < 2:
        return _empty_walk_forward({"warning": "数据不足以切分多个窗口"})

    windows: List[Dict[str, Any]] = []
    all_oos_curves: List[float] = []
    all_is_curves: List[float] = []

    for i in range(n_splits):
        # 滚动窗口：起点逐步前移
        start_idx = i * min_window
        end_idx = min(start_idx + min_window * 2, n_days)
        if end_idx - start_idx < 30:
            break

        window_dates = date_index[start_idx:end_idx]
        split_point = int(len(window_dates) * train_ratio)
        train_dates = window_dates[:split_point]
        test_dates = window_dates[split_point:]

        if len(train_dates) < 20 or len(test_dates) < 10:
            continue

        # 切分训练/测试数据集
        train_dfs: Dict[str, pd.DataFrame] = {}
        test_dfs: Dict[str, pd.DataFrame] = {}
        for code, full_df in dfs.items():
            if full_df is None or full_df.empty:
                continue
            tmp = full_df.copy()
            tmp["date"] = pd.to_datetime(tmp["date"])
            train_mask = (tmp["date"] >= train_dates[0]) & (tmp["date"] <= train_dates[-1])
            test_mask = (tmp["date"] >= test_dates[0]) & (tmp["date"] <= test_dates[-1])
            train_part = tmp[train_mask].copy()
            test_part = tmp[test_mask].copy()
            if len(train_part) >= 20:
                train_dfs[code] = train_part
            if len(test_part) >= 10:
                test_dfs[code] = test_part

        if len(train_dfs) < 2 or len(test_dfs) < 2:
            continue

        # 训练集寻优
        n_train_iter = max(10, n_iterations // 2)
        opt_result = optimize_weights(
            train_dfs,
            rebalance_freq=rebalance_freq,
            top_n=top_n,
            total_capital=total_capital,
            objective=objective,
            n_iterations=n_train_iter,
            seed=seed + i * 1000,
        )
        train_weights = opt_result["best_weights"]

        # 验证集测试
        oos_result = run_rotation_backtest(
            test_dfs,
            rebalance_freq=rebalance_freq,
            top_n=top_n,
            factor_weights=train_weights,
            total_capital=total_capital,
            construction=construction,
            min_score=min_score,
            stop_loss=stop_loss,
        )

        # 样本内（用训练集同一组权重跑）
        is_result = run_rotation_backtest(
            train_dfs,
            rebalance_freq=rebalance_freq,
            top_n=top_n,
            factor_weights=train_weights,
            total_capital=total_capital,
            construction=construction,
            min_score=min_score,
            stop_loss=stop_loss,
        )

        window_data = {
            "window_idx": i + 1,
            "train_period": f"{train_dates[0].date()} ~ {train_dates[-1].date()}",
            "test_period": f"{test_dates[0].date()} ~ {test_dates[-1].date()}",
            "train_days": len(train_dates),
            "test_days": len(test_dates),
            "weights": train_weights,
            "oos_metrics": {
                "total_return": oos_result["total_return"],
                "annualized_return": oos_result["annualized_return"],
                "sharpe": oos_result["sharpe"],
                "max_drawdown": oos_result["max_drawdown"],
                "calmar": oos_result["calmar"],
                "volatility": oos_result["volatility"],
                "n_rebalances": oos_result["n_rebalances"],
            },
            "is_metrics": {
                "total_return": is_result["total_return"],
                "annualized_return": is_result["annualized_return"],
                "sharpe": is_result["sharpe"],
                "max_drawdown": is_result["max_drawdown"],
            },
        }
        windows.append(window_data)
        all_oos_curves.append(oos_result["total_return"])
        all_is_curves.append(is_result["total_return"])

        if progress_cb is not None:
            progress_cb(i + 1, n_splits,
                        f"Walk-Forward 窗口 {i+1}/{n_splits} | "
                        f"OOS 收益 {oos_result['total_return']:+.2%} | "
                        f"IS 收益 {is_result['total_return']:+.2%}")

    if not windows:
        return _empty_walk_forward({"warning": "所有窗口均无效，无法完成验证"})

    # 汇总指标
    oos_returns = np.array([w["oos_metrics"]["total_return"] for w in windows])
    oos_sharpes = np.array([w["oos_metrics"]["sharpe"] for w in windows])
    oos_drawdowns = np.array([w["oos_metrics"]["max_drawdown"] for w in windows])
    is_returns = np.array([w["is_metrics"]["total_return"] for w in windows])
    is_sharpes = np.array([w["is_metrics"]["sharpe"] for w in windows])

    avg_oos_return = float(np.mean(oos_returns))
    avg_oos_sharpe = float(np.mean(oos_sharpes))
    avg_oos_drawdown = float(np.mean(oos_drawdowns))
    avg_is_return = float(np.mean(is_returns))
    avg_is_sharpe = float(np.mean(is_sharpes))

    # 过拟合检测
    is_oos_gap = avg_is_sharpe - avg_oos_sharpe
    oos_positive_ratio = float(np.mean(oos_sharpes > 0))
    warning = ""

    if is_oos_gap > 1.0:
        warning = "⚠️ 严重过拟合：样本内夏普远高于样本外，策略泛化能力差"
    elif is_oos_gap > 0.5:
        warning = "⚡ 轻度过拟合：样本内与样本外存在一定差距"
    elif oos_positive_ratio < 0.5:
        warning = "⚠️ 样本外表现不稳定：不足半数窗口获得正收益"
    elif avg_oos_sharpe < 0:
        warning = "🚨 样本外亏损：策略在未见数据上表现为负"
    elif not warning:
        warning = "✅ 策略稳健：样本内外表现一致，无明显过拟合"

    # 找出 OOS 最优权重
    best_window = max(windows, key=lambda w: w["oos_metrics"]["sharpe"])
    best_oos_weights = best_window["weights"]

    return {
        "n_windows": len(windows),
        "windows": windows,
        "oos_metrics": {
            "avg_total_return": avg_oos_return,
            "avg_sharpe": avg_oos_sharpe,
            "avg_max_drawdown": avg_oos_drawdown,
            "positive_ratio": oos_positive_ratio,
            "std_return": float(np.std(oos_returns)),
        },
        "is_metrics": {
            "avg_total_return": avg_is_return,
            "avg_sharpe": avg_is_sharpe,
        },
        "is_oos_gap": is_oos_gap,
        "best_oos_weights": best_oos_weights,
        "best_oos_window_idx": best_window["window_idx"],
        "warning": warning,
    }


def _empty_walk_forward(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """空 Walk-Forward 结果"""
    result = {
        "n_windows": 0,
        "windows": [],
        "oos_metrics": {
            "avg_total_return": 0.0, "avg_sharpe": 0.0,
            "avg_max_drawdown": 0.0, "positive_ratio": 0.0,
            "std_return": 0.0,
        },
        "is_metrics": {"avg_total_return": 0.0, "avg_sharpe": 0.0},
        "is_oos_gap": 0.0,
        "best_oos_weights": {},
        "best_oos_window_idx": 0,
        "warning": "数据不足，无法完成 Walk-Forward 验证",
    }
    if extra:
        result.update(extra)
    return result


# =========================================================================
# 6. ETF 池相关性过滤
# =========================================================================
def filter_by_correlation(
    dfs: Dict[str, pd.DataFrame],
    max_corr: float = 0.80,
    col: str = "close",
) -> Dict[str, Any]:
    """根据收益率相关性过滤 ETF 池，去除同质化标的

    原理：计算 ETF 池的日收益率相关系数矩阵，
    当两只 ETF 相关系数超过 max_corr 时，保留夏普比率更高的那只，
    避免"伪分散"（高相关资产组合不真正分散风险）。

    Parameters
    ----------
    dfs : dict[str, DataFrame]
        ETF 历史数据字典。
    max_corr : float, default 0.80
        相关性阈值（0~1）。超过此值视为同质化。
    col : str, default "close"
        价格列名。

    Returns
    -------
    dict
        - ``filtered_codes``: 过滤后保留的代码列表
        - ``removed_codes``: 被移除的代码列表
        - ``correlation_matrix``: 完整相关系数矩阵
        - ``pairs_above_threshold``: 超过阈值的同质化配对
        - ``sharpe_scores``: 每只 ETF 的夏普比率
    """
    if len(dfs) < 2:
        return {
            "filtered_codes": list(dfs.keys()),
            "removed_codes": [],
            "correlation_matrix": pd.DataFrame(),
            "pairs_above_threshold": [],
            "sharpe_scores": {},
        }

    # 构建收益率矩阵
    returns_dict: Dict[str, pd.Series] = {}
    for code, df in dfs.items():
        if df is None or df.empty or len(df) < 30:
            continue
        prices = df[col].astype(float)
        rets = prices.pct_change().dropna()
        if len(rets) >= 20:
            returns_dict[code] = rets

    if len(returns_dict) < 2:
        return {
            "filtered_codes": list(dfs.keys()),
            "removed_codes": [],
            "correlation_matrix": pd.DataFrame(),
            "pairs_above_threshold": [],
            "sharpe_scores": {},
        }

    returns_df = pd.DataFrame(returns_dict)
    corr_matrix = returns_df.corr()

    # 计算每只 ETF 的夏普比率（用于决定保留哪只）
    sharpe_scores: Dict[str, float] = {}
    for code in returns_dict:
        rets = returns_dict[code]
        if len(rets) > 1 and rets.std() > 0:
            sharpe_scores[code] = float(rets.mean() / rets.std() * np.sqrt(252))
        else:
            sharpe_scores[code] = 0.0

    # 贪心过滤：按夏普从高到低遍历，剔除与已保留标的高相关的
    sorted_codes = sorted(sharpe_scores.keys(), key=lambda c: sharpe_scores[c], reverse=True)
    kept: List[str] = []
    removed: List[str] = []
    pairs_above: List[Dict[str, Any]] = []

    for code in sorted_codes:
        is_duplicate = False
        for k in kept:
            if code in corr_matrix.columns and k in corr_matrix.columns:
                corr_val = abs(float(corr_matrix.loc[code, k]))
                if corr_val > max_corr:
                    is_duplicate = True
                    pairs_above.append({
                        "etf_1": k,
                        "etf_2": code,
                        "correlation": round(corr_val, 3),
                        "kept": k,
                        "removed": code,
                        "sharpe_kept": round(sharpe_scores[k], 3),
                        "sharpe_removed": round(sharpe_scores[code], 3),
                    })
                    break
        if is_duplicate:
            removed.append(code)
        else:
            kept.append(code)

    return {
        "filtered_codes": kept,
        "removed_codes": removed,
        "correlation_matrix": corr_matrix,
        "pairs_above_threshold": pairs_above,
        "sharpe_scores": {c: round(s, 3) for c, s in sharpe_scores.items()},
    }


# =========================================================================
# 7. 策略基准对比扩展
# =========================================================================
# 基准 ETF 映射（用于对比）
BENCHMARK_ETFS: Dict[str, Tuple[str, str]] = {
    "hs300": ("510300", "沪深300ETF"),
    "zz500": ("510500", "中证500ETF"),
    "cyb": ("159915", "创业板ETF"),
    "kc50": ("588000", "科创50ETF"),
    "sse50": ("510050", "上证50ETF"),
    "zyb": ("159985", "双创50ETF"),
}


def compute_benchmark_comparison(
    strategy_net_curve: List[float],
    strategy_dates: List[str],
    benchmark_dfs: Dict[str, pd.DataFrame],
    col: str = "close",
) -> Dict[str, Any]:
    """将策略净值与多个基准做对比

    Parameters
    ----------
    strategy_net_curve : list[float]
        策略净值曲线。
    strategy_dates : list[str]
        策略日期列表。
    benchmark_dfs : dict[str, DataFrame]
        ``{基准代码: K线DataFrame}``。
    col : str, default "close"
        价格列。

    Returns
    -------
    dict
        - ``comparisons``: 各基准对比结果列表
        - ``best_benchmark``: 最强基准
        - ``worst_benchmark``: 最弱基准
    """
    if not strategy_net_curve or not strategy_dates:
        return {"comparisons": [], "best_benchmark": None, "worst_benchmark": None}

    initial_capital = strategy_net_curve[0]
    comparisons: List[Dict[str, Any]] = []

    for bench_code, bench_df in benchmark_dfs.items():
        if bench_df is None or bench_df.empty or len(bench_df) < 30:
            continue

        # 计算基准的净值曲线（从策略起点开始）
        bench_prices = bench_df[["date", col]].copy()
        bench_prices["date"] = pd.to_datetime(bench_prices["date"])
        bench_prices = bench_prices.set_index("date")[col].astype(float)

        # 对齐到策略日期
        strategy_date_idx = pd.to_datetime(strategy_dates)
        aligned_bench = bench_prices.reindex(strategy_date_idx).ffill()

        if aligned_bench.isna().all() or len(aligned_bench.dropna()) < 10:
            continue

        # 计算基准净值
        first_valid = aligned_bench.first_valid_index()
        if first_valid is None or aligned_bench[first_valid] <= 0:
            continue

        bench_net = aligned_bench / aligned_bench[first_valid] * initial_capital
        bench_total_return = float(bench_net.iloc[-1] / initial_capital - 1.0)

        # 年化收益
        n_days = len(strategy_net_curve) - 1
        bench_cagr = (1.0 + bench_total_return) ** (252.0 / max(n_days, 1)) - 1.0

        # 夏普比率
        bench_rets = bench_net.pct_change().dropna()
        if len(bench_rets) > 1 and bench_rets.std() > 0:
            bench_sharpe = float(bench_rets.mean() / bench_rets.std() * np.sqrt(252))
        else:
            bench_sharpe = 0.0

        # 最大回撤
        bench_curve = bench_net.values
        cummax = np.maximum.accumulate(bench_curve)
        bench_dd = bench_curve / cummax - 1.0
        bench_max_dd = float(bench_dd.min())

        # 超额收益（相对基准）
        strategy_total = strategy_net_curve[-1] / initial_capital - 1.0
        excess_vs_bench = strategy_total - bench_total_return

        comparisons.append({
            "benchmark_code": bench_code,
            "benchmark_name": BENCHMARK_ETFS.get(bench_code, (bench_code, bench_code))[1],
            "total_return": bench_total_return,
            "annualized_return": bench_cagr,
            "sharpe": bench_sharpe,
            "max_drawdown": bench_max_dd,
            "excess_return": excess_vs_bench,
            "net_curve": bench_net.tolist(),
        })

    if not comparisons:
        return {"comparisons": [], "best_benchmark": None, "worst_benchmark": None}

    # 找出最强/最弱基准
    sorted_by_excess = sorted(comparisons, key=lambda c: c["excess_return"], reverse=True)
    best = sorted_by_excess[0] if sorted_by_excess[0]["excess_return"] > 0 else None
    worst = sorted_by_excess[-1] if sorted_by_excess[-1]["excess_return"] < 0 else None

    return {
        "comparisons": comparisons,
        "best_benchmark": best,
        "worst_benchmark": worst,
    }


# =========================================================================
# 8. Markowitz 组合优化器
# =========================================================================
def markowitz_optimize(
    dfs: Dict[str, pd.DataFrame],
    target_return: Optional[float] = None,
    target_risk: Optional[float] = None,
    risk_free_rate: float = 0.02,
    max_weight: float = 0.5,
    min_weight: float = 0.0,
    col: str = "close",
) -> Dict[str, Any]:
    """Markowitz 均值-方差组合优化

    基于 ETF 历史收益率构建协方差矩阵，求解有效前沿上的最优配置。
    支持三种目标：
    1. 最大夏普比率（市场组合）
    2. 给定目标收益下最小方差
    3. 给定目标风险下最大收益

    Args:
        dfs: ETF 代码 -> DataFrame 映射
        target_return: 目标年化收益（可选）
        target_risk: 目标年化波动率（可选）
        risk_free_rate: 无风险利率
        max_weight: 单只 ETF 最大权重
        min_weight: 单只 ETF 最小权重
        col: 价格列名

    Returns:
        优化结果字典
    """
    codes = list(dfs.keys())
    if len(codes) < 2:
        return {
            "error": "ETF 数量不足",
            "message": "至少需要 2 只 ETF 才能进行组合优化",
        }

    returns_dict = {}
    for code in codes:
        df = dfs[code]
        if df is None or df.empty or len(df) < 60:
            return {
                "error": f"ETF {code} 数据不足",
                "message": f"每只 ETF 至少需要 60 个交易日数据",
            }
        prices = df[col].astype(float)
        returns_dict[code] = prices.pct_change().dropna()

    returns_df = pd.DataFrame(returns_dict)
    returns_df = returns_df.dropna()

    mu_daily = returns_df.mean()
    sigma_daily = returns_df.cov()

    n_days = 252
    mu_annual = mu_daily * n_days
    sigma_annual = sigma_daily * n_days

    n_assets = len(codes)
    target = "max_sharpe"
    if target_return is not None:
        target = "min_variance"
    elif target_risk is not None:
        target = "max_return"

    try:
        weights = _solve_markowitz(mu_annual.values, sigma_annual.values,
                                    target, target_return, target_risk,
                                    risk_free_rate, max_weight, min_weight)
    except Exception as e:
        return {
            "error": "优化失败",
            "message": str(e),
        }

    portfolio_return = float(np.dot(weights, mu_annual.values))
    portfolio_risk = float(np.sqrt(np.dot(weights, np.dot(sigma_annual.values, weights))))
    portfolio_sharpe = (portfolio_return - risk_free_rate) / portfolio_risk if portfolio_risk > 0 else 0

    weights_dict = {}
    for i, code in enumerate(codes):
        weights_dict[code] = {
            "weight": float(weights[i]),
            "name": code,
            "expected_return": float(mu_annual.values[i]),
            "individual_risk": float(np.sqrt(sigma_annual.values[i, i])),
        }

    sorted_weights = sorted(weights_dict.items(), key=lambda x: x[1]["weight"], reverse=True)

    return {
        "target": target,
        "weights": weights_dict,
        "sorted_weights": sorted_weights,
        "portfolio_return": portfolio_return,
        "portfolio_risk": portfolio_risk,
        "portfolio_sharpe": portfolio_sharpe,
        "risk_free_rate": risk_free_rate,
        "n_assets": n_assets,
        "efficient_frontier": _compute_efficient_frontier(mu_annual.values, sigma_annual.values,
                                                          risk_free_rate, n_points=50),
        "summary": (
            "Markowitz 优化 (" + target + ")\n"
            f"  预期收益: {portfolio_return:.2%} | 波动率: {portfolio_risk:.2%}\n"
            f"  夏普比率: {portfolio_sharpe:.3f} (无风险利率 {risk_free_rate:.1%})\n"
            + "  最优配置: " + "; ".join([f"{code}={w['weight']:.0%}" for code, w in sorted_weights if w['weight'] > 0.01])
        ),
    }


def _solve_markowitz(
    mu: np.ndarray,
    sigma: np.ndarray,
    target: str,
    target_return: Optional[float],
    target_risk: Optional[float],
    rf: float,
    max_weight: float,
    min_weight: float,
) -> np.ndarray:
    """求解 Markowitz 优化问题"""
    n = len(mu)
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ]
    bounds = [(min_weight, max_weight)] * n

    x0 = np.ones(n) / n

    if target == "max_sharpe":
        def objective(w):
            port_return = np.dot(w, mu)
            port_risk = np.sqrt(np.dot(w, np.dot(sigma, w)))
            return -(port_return - rf) / port_risk if port_risk > 0 else 0
    elif target == "min_variance":
        def objective(w):
            return float(np.dot(w, np.dot(sigma, w)))
        if target_return is not None:
            constraints.append({
                "type": "eq",
                "fun": lambda w: np.dot(w, mu) - target_return,
            })
    elif target == "max_return":
        def objective(w):
            return -float(np.dot(w, mu))
        if target_risk is not None:
            constraints.append({
                "type": "eq",
                "fun": lambda w: np.sqrt(np.dot(w, np.dot(sigma, w))) - target_risk,
            })
    else:
        def objective(w):
            return float(np.dot(w, np.dot(sigma, w)))

    from scipy.optimize import minimize

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        return x0

    weights = result.x
    weights = np.clip(weights, 0, None)
    weights = weights / weights.sum()

    return weights


def _compute_efficient_frontier(
    mu: np.ndarray,
    sigma: np.ndarray,
    rf: float,
    n_points: int = 50,
) -> List[Dict[str, float]]:
    """计算有效前沿"""
    min_ret = float(np.min(mu))
    max_ret = float(np.max(mu))
    target_returns = np.linspace(min_ret, max_ret, n_points)

    frontier = []
    for tr in target_returns:
        try:
            weights = _solve_markowitz(mu, sigma, "min_variance", tr, None, rf, 0.5, 0.0)
            port_return = float(np.dot(weights, mu))
            port_risk = float(np.sqrt(np.dot(weights, np.dot(sigma, weights))))
            if port_risk > 0:
                frontier.append({
                    "return": port_return,
                    "risk": port_risk,
                    "sharpe": (port_return - rf) / port_risk,
                })
        except Exception as e:
            logger.warning(f"前沿组合计算跳过: {e}")
            continue

    return frontier


# =========================================================================
# 9. 策略衰减分析
# =========================================================================
def strategy_decay_analysis(
    net_curve: List[float],
    window_size: int = 60,
    step_size: int = 20,
    col: str = "close",
) -> Dict[str, Any]:
    """策略衰减分析：检验 Alpha 是否随时间衰减

    将净值曲线切分为多个滚动窗口，计算每个窗口的夏普比率和收益率，
    观察策略表现是否随时间推移而下降。

    Args:
        net_curve: 净值曲线
        window_size: 窗口大小（交易日）
        step_size: 滚动步长

    Returns:
        衰减分析结果字典
    """
    if len(net_curve) < window_size * 2:
        return {
            "error": "数据不足",
            "message": f"净值曲线至少需要 {window_size * 2} 个数据点",
        }

    windows = []
    n_windows = (len(net_curve) - window_size) // step_size + 1

    for i in range(n_windows):
        start = i * step_size
        end = start + window_size
        if end > len(net_curve):
            break

        window_prices = np.array(net_curve[start:end])
        window_returns = np.diff(window_prices) / window_prices[:-1]

        total_return = float(window_prices[-1] / window_prices[0] - 1)
        annual_return = (1 + total_return) ** (252 / len(window_returns)) - 1
        annual_vol = float(np.std(window_returns) * np.sqrt(252))
        sharpe = annual_return / annual_vol if annual_vol > 0 else 0
        max_dd = _calc_max_drawdown(window_prices)

        windows.append({
            "window_idx": i,
            "start_idx": start,
            "end_idx": end,
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_vol": annual_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
        })

    if len(windows) < 2:
        return {
            "error": "窗口不足",
            "message": "有效窗口数量不足，无法进行衰减分析",
        }

    sharpe_series = [w["sharpe"] for w in windows]
    return_series = [w["annual_return"] for w in windows]

    x = np.arange(len(windows))
    sharpe_trend = np.polyfit(x, sharpe_series, 1)
    return_trend = np.polyfit(x, return_series, 1)

    sharpe_slope = float(sharpe_trend[0])
    return_slope = float(return_trend[0])

    first_half_sharpe = np.mean(sharpe_series[:len(sharpe_series)//2])
    second_half_sharpe = np.mean(sharpe_series[len(sharpe_series)//2:])
    sharpe_decay = (first_half_sharpe - second_half_sharpe) / abs(first_half_sharpe) if first_half_sharpe != 0 else 0

    if sharpe_slope < -0.01:
        decay_level = "严重衰减"
    elif sharpe_slope < -0.005:
        decay_level = "轻微衰减"
    elif sharpe_slope < 0.005:
        decay_level = "稳定"
    else:
        decay_level = "改善中"

    return {
        "n_windows": len(windows),
        "window_size": window_size,
        "windows": windows,
        "sharpe_trend": {
            "slope": sharpe_slope,
            "intercept": float(sharpe_trend[1]),
        },
        "return_trend": {
            "slope": return_slope,
            "intercept": float(return_trend[1]),
        },
        "sharpe_decay_pct": sharpe_decay,
        "decay_level": decay_level,
        "first_half_sharpe": float(first_half_sharpe),
        "second_half_sharpe": float(second_half_sharpe),
        "summary": (
            f"策略衰减分析 ({len(windows)} 窗口, {window_size}天/窗口)\n"
            f"  夏普趋势斜率: {sharpe_slope:.4f} ({decay_level})\n"
            f"  前半段夏普: {first_half_sharpe:.3f} | 后半段夏普: {second_half_sharpe:.3f}\n"
            f"  衰减幅度: {sharpe_decay:.1%}\n"
            f"  年化收益趋势: {return_slope:.4f}"
        ),
    }


def _calc_max_drawdown(prices: np.ndarray) -> float:
    """计算最大回撤"""
    cummax = np.maximum.accumulate(prices)
    drawdowns = (prices - cummax) / cummax
    return float(np.min(drawdowns))


# =========================================================================
# 10. 动态因子相关性监控
# =========================================================================
def factor_correlation_monitor(
    dfs: Dict[str, pd.DataFrame],
    factor_weights: Dict[str, float],
    window_size: int = 60,
    col: str = "close",
) -> Dict[str, Any]:
    """动态因子相关性监控：实时预警因子共线性

    计算各 ETF 之间的因子得分相关性，识别高度共线的因子组合，
    提示需要调整因子权重或剔除冗余因子。

    Args:
        dfs: ETF 代码 -> DataFrame 映射
        factor_weights: 因子权重配置
        window_size: 计算窗口
        col: 价格列名

    Returns:
        相关性监控结果
    """
    codes = list(dfs.keys())
    if len(codes) < 3:
        return {
            "error": "ETF 数量不足",
            "message": "至少需要 3 只 ETF 才能进行因子相关性监控",
        }

    try:
        scores = calculate_factor_scores(dfs, factor_weights, col=col)
    except Exception as e:
        return {
            "error": "因子得分计算失败",
            "message": str(e),
        }

    if scores.empty or len(scores) < 3:
        return {
            "error": "ETF 数量不足",
            "message": f"至少需要 3 只 ETF 才能计算因子相关性（当前 {len(scores)} 只）",
        }

    factor_cols = [c for c in scores.columns if c != "score"]
    if len(factor_cols) < 2:
        return {
            "error": "因子数量不足",
            "message": "至少需要 2 个有效因子才能计算相关性",
        }

    factor_scores_df = scores[factor_cols]
    corr_matrix = factor_scores_df.corr()

    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_val = float(corr_matrix.iloc[i, j])
            if abs(corr_val) > 0.7:
                high_corr_pairs.append({
                    "factor_1": corr_matrix.columns[i],
                    "factor_2": corr_matrix.columns[j],
                    "correlation": corr_val,
                    "warning_level": "高" if abs(corr_val) > 0.9 else "中",
                })

    eigenvalue, eigenvectors = np.linalg.eigh(corr_matrix.values)
    condition_number = float(eigenvalue[-1] / eigenvalue[0]) if eigenvalue[0] > 0 else float("inf")

    if condition_number > 100:
        collinearity_level = "严重共线性"
    elif condition_number > 30:
        collinearity_level = "中度共线性"
    else:
        collinearity_level = "良好"

    vif_scores = {}
    factors = list(corr_matrix.columns)
    for i, factor in enumerate(factors):
        other_factors = [f for j, f in enumerate(factors) if j != i]
        if len(other_factors) > 0:
            subset_corr = corr_matrix.loc[[factor] + other_factors, [factor] + other_factors]
            try:
                inv_corr = np.linalg.inv(subset_corr.values)
                vif = float(inv_corr[i, i]) if inv_corr[i, i] > 0 else 1.0
            except np.linalg.LinAlgError:
                vif = float("inf")
        else:
            vif = 1.0
        vif_scores[factor] = {
            "vif": vif,
            "level": "严重" if vif > 10 else "中等" if vif > 5 else "良好",
        }

    return {
        "factors": factors,
        "correlation_matrix": corr_matrix,
        "high_corr_pairs": high_corr_pairs,
        "condition_number": condition_number,
        "collinearity_level": collinearity_level,
        "vif_scores": vif_scores,
        "eigenvalues": eigenvalue.tolist(),
        "summary": (
            f"因子相关性监控\n"
            f"  因子数量: {len(factors)} | 条件数: {condition_number:.1f} ({collinearity_level})\n"
            f"  高相关因子对: {len(high_corr_pairs)} 个\n"
            f"  VIF 检测: {sum(1 for v in vif_scores.values() if v['vif'] > 5)} 个因子存在多重共线性"
        ),
    }


# =========================================================================
# 11. 多周期共振因子
# =========================================================================
def multi_period_resonance(
    dfs: Dict[str, pd.DataFrame],
    short_period: int = 20,
    medium_period: int = 60,
    long_period: int = 120,
    col: str = "close",
) -> Dict[str, Any]:
    """多周期共振因子：分析不同时间周期的信号一致性

    核心思想：当短、中、长三个周期的趋势信号一致时，信号可靠度最高。
    计算每个 ETF 在不同周期下的动量和趋势得分，并评估共振程度。

    Args:
        dfs: ETF 代码 -> DataFrame 映射
        short_period: 短周期（交易日）
        medium_period: 中周期（交易日）
        long_period: 长周期（交易日）
        col: 价格列名

    Returns:
        共振分析结果字典
    """
    codes = list(dfs.keys())
    if len(codes) < 2:
        return {
            "error": "ETF 数量不足",
            "message": "至少需要 2 只 ETF 进行多周期共振分析",
        }

    resonance_results = {}
    for code in codes:
        df = dfs[code]
        if df is None or df.empty or len(df) < long_period + 10:
            continue

        prices = df[col].astype(float)

        short_ret = float(prices.iloc[-1] / prices.iloc[-short_period - 1] - 1) if len(prices) > short_period else 0
        medium_ret = float(prices.iloc[-1] / prices.iloc[-medium_period - 1] - 1) if len(prices) > medium_period else 0
        long_ret = float(prices.iloc[-1] / prices.iloc[-long_period - 1] - 1) if len(prices) > long_period else 0

        short_trend = _classify_trend(short_ret, short_period)
        medium_trend = _classify_trend(medium_ret, medium_period)
        long_trend = _classify_trend(long_ret, long_period)

        resonance_score = _compute_resonance_score(short_trend, medium_trend, long_trend)

        is_confirmed = (short_trend == medium_trend) and (medium_trend == long_trend)
        is_partial = (short_trend == medium_trend) or (medium_trend == long_trend)

        if is_confirmed and short_trend == "上涨":
            signal = "强烈买入"
        elif is_confirmed and short_trend == "下跌":
            signal = "强烈卖出"
        elif is_partial and short_trend == "上涨":
            signal = "买入"
        elif is_partial and short_trend == "下跌":
            signal = "卖出"
        elif short_trend == "上涨":
            signal = "观察"
        elif short_trend == "下跌":
            signal = "谨慎"
        else:
            signal = "观望"

        resonance_results[code] = {
            "short_period": short_period,
            "medium_period": medium_period,
            "long_period": long_period,
            "short_return": short_ret,
            "medium_return": medium_ret,
            "long_return": long_ret,
            "short_trend": short_trend,
            "medium_trend": medium_trend,
            "long_trend": long_trend,
            "resonance_score": resonance_score,
            "is_confirmed": is_confirmed,
            "is_partial": is_partial,
            "signal": signal,
        }

    if not resonance_results:
        return {
            "error": "数据不足",
            "message": "没有足够的 ETF 数据进行共振分析",
        }

    sorted_results = sorted(resonance_results.items(),
                            key=lambda x: x[1]["resonance_score"], reverse=True)

    bullish_count = sum(1 for r in resonance_results.values() if "买入" in r["signal"])
    bearish_count = sum(1 for r in resonance_results.values() if "卖出" in r["signal"])

    return {
        "short_period": short_period,
        "medium_period": medium_period,
        "long_period": long_period,
        "etf_results": resonance_results,
        "sorted_results": sorted_results,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "market_breadth": bullish_count / (bullish_count + bearish_count) if (bullish_count + bearish_count) > 0 else 0.5,
        "summary": (
            f"多周期共振分析 ({short_period}D/{medium_period}D/{long_period}D)\n"
            f"  看多: {bullish_count} 只 | 看空: {bearish_count} 只\n"
            f"  市场广度: {bullish_count / max(bullish_count + bearish_count, 1):.0%}\n"
            f"  最强信号: {sorted_results[0][0]} ({sorted_results[0][1]['signal']}, 得分 {sorted_results[0][1]['resonance_score']:.2f})"
        ),
    }


def _classify_trend(return_pct: float, period: int) -> str:
    """根据收益率和周期分类趋势"""
    annualized = (1 + return_pct) ** (252 / period) - 1

    if annualized > 0.20:
        return "强势上涨"
    elif annualized > 0.05:
        return "上涨"
    elif annualized > -0.05:
        return "震荡"
    elif annualized > -0.20:
        return "下跌"
    else:
        return "强势下跌"


def _compute_resonance_score(short_trend: str, medium_trend: str, long_trend: str) -> float:
    """计算共振得分"""
    trend_scores = {
        "强势上涨": 1.0,
        "上涨": 0.75,
        "震荡": 0.5,
        "下跌": 0.25,
        "强势下跌": 0.0,
    }

    s_score = trend_scores.get(short_trend, 0.5)
    m_score = trend_scores.get(medium_trend, 0.5)
    l_score = trend_scores.get(long_trend, 0.5)

    weighted_score = s_score * 0.5 + m_score * 0.3 + l_score * 0.2

    if short_trend == medium_trend == long_trend:
        weighted_score += 0.2
    elif short_trend == medium_trend or medium_trend == long_trend:
        weighted_score += 0.1

    return min(weighted_score, 1.0)


# =========================================================================
# 12. 市场状态自适应识别
# =========================================================================
def detect_market_state(
    dfs: Dict[str, pd.DataFrame],
    benchmark_code: str = "510300",
    window_short: int = 20,
    window_long: int = 60,
    col: str = "close",
) -> Dict[str, Any]:
    """市场状态识别：判断当前市场处于趋势/震荡/危机状态

    基于以下指标综合判断：
    1. 趋势强度（ADX 替代方案）
    2. 波动率水平
    3. 市场宽度（上涨 ETF 占比）

    Args:
        dfs: ETF 代码 -> DataFrame 映射
        benchmark_code: 基准指数代码
        window_short: 短窗口
        window_long: 长窗口
        col: 价格列名

    Returns:
        市场状态识别结果
    """
    codes = list(dfs.keys())
    if len(codes) < 3:
        return {
            "error": "ETF 数量不足",
            "message": "至少需要 3 只 ETF 进行市场状态分析",
        }

    returns_data = {}
    for code in codes:
        df = dfs[code]
        if df is None or df.empty or len(df) < window_long + 10:
            continue
        prices = df[col].astype(float)
        returns = prices.pct_change().dropna()
        returns_data[code] = returns

    if not returns_data:
        return {
            "error": "数据不足",
            "message": "没有足够的 ETF 数据",
        }

    returns_df = pd.DataFrame(returns_data)

    short_vol = returns_df.tail(window_short).std().mean() * np.sqrt(252)
    long_vol = returns_df.tail(window_long).std().mean() * np.sqrt(252)
    vol_ratio = short_vol / long_vol if long_vol > 0 else 1.0

    recent_returns = returns_df.tail(window_short)
    up_count = (recent_returns.iloc[-1] > 0).sum()
    total_count = len(returns_data)
    market_breadth = up_count / total_count if total_count > 0 else 0.5

    if benchmark_code in returns_data:
        bench_returns = returns_data[benchmark_code]
        trend_strength = abs(float(bench_returns.tail(window_short).mean() * 252))
    else:
        mean_returns = returns_df.tail(window_short).mean()
        trend_strength = float(np.abs(mean_returns.mean()) * 252)

    if trend_strength > 0.15 and market_breadth > 0.65:
        market_state = "牛市"
        state_desc = "趋势明确向上，可考虑加仓"
        adaptive_params = {"max_position_add": 0.2, "stop_loss_tight": False}
    elif trend_strength > 0.10 and market_breadth > 0.55:
        market_state = "温和上涨"
        state_desc = "趋势向上但力度有限，保持中性仓位"
        adaptive_params = {"max_position_add": 0.1, "stop_loss_tight": False}
    elif vol_ratio > 1.5 and market_breadth < 0.4:
        market_state = "危机模式"
        state_desc = "波动率急剧上升且下跌家数多，降低仓位"
        adaptive_params = {"max_position_add": -0.3, "stop_loss_tight": True}
    elif vol_ratio > 1.2:
        market_state = "高波动震荡"
        state_desc = "波动率偏高，控制仓位"
        adaptive_params = {"max_position_add": -0.1, "stop_loss_tight": True}
    elif market_breadth < 0.35 and trend_strength > 0.10:
        market_state = "熊市"
        state_desc = "趋势向下且广度差，减仓防守"
        adaptive_params = {"max_position_add": -0.25, "stop_loss_tight": True}
    else:
        market_state = "震荡市"
        state_desc = "无明确趋势，保持中性仓位"
        adaptive_params = {"max_position_add": 0.0, "stop_loss_tight": False}

    return {
        "market_state": market_state,
        "state_description": state_desc,
        "trend_strength": trend_strength,
        "short_vol": short_vol,
        "long_vol": long_vol,
        "vol_ratio": vol_ratio,
        "market_breadth": market_breadth,
        "adaptive_params": adaptive_params,
        "benchmark_code": benchmark_code,
        "summary": (
            f"市场状态识别: {market_state}\n"
            f"  趋势强度: {trend_strength:.1%} | 波动率比率: {vol_ratio:.2f}\n"
            f"  市场广度: {market_breadth:.0%} | 基准: {benchmark_code}\n"
            f"  建议: {state_desc}"
        ),
    }


def _empty_market_state() -> Dict[str, Any]:
    return {
        "market_state": "未知",
        "state_description": "数据不足",
        "trend_strength": 0.0,
        "vol_ratio": 1.0,
        "market_breadth": 0.5,
        "adaptive_params": {"max_position_add": 0.0, "stop_loss_tight": False},
        "error": "未执行市场状态分析",
    }


# =========================================================================
# 13. Walk-Forward 增强
# =========================================================================
def multi_strategy_walk_forward(
    dfs: Dict[str, pd.DataFrame],
    strategies: Optional[Dict[str, Dict[str, Any]]] = None,
    n_splits: int = 4,
    train_ratio: float = 0.6,
    rebalance_freq: int = 21,
    top_n: int = 3,
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    col: str = "close",
    seed: int = 42,
) -> Dict[str, Any]:
    """多策略 Walk-Forward 对比

    同时跑轮动策略、等权基准、买入持有，在样本外对比表现。

    Parameters
    ----------
    dfs : dict
        {ETF代码: DataFrame}。
    strategies : dict, optional
        策略配置字典。None 时使用默认配置。
    n_splits : int
        分割数。
    train_ratio : float
        训练集比例。

    Returns
    -------
    dict
        - splits: 每个 split 的详细结果
        - strategy_comparison: 策略横向对比
        - oos_net_curves: 样本外净值曲线
    """
    codes = list(dfs.keys())
    if len(codes) < 2:
        return {"error": "至少需要 2 只 ETF"}

    # 确定数据长度（取最短）
    min_len = min(len(df) for df in dfs.values() if df is not None)
    if min_len < n_splits * 20:
        return {"error": f"数据不足: 最短 {min_len}，需至少 {n_splits * 20}"}

    # 默认策略配置
    if strategies is None:
        strategies = {
            "rotation": {"top_n": top_n, "rebalance_freq": rebalance_freq},
            "equal_weight": {},
            "buy_hold": {},
        }

    # 切分数据
    split_size = min_len // n_splits
    splits_result = []
    oos_curves = {}

    for split_idx in range(n_splits):
        start = split_idx * split_size
        end = min(start + split_size, min_len)
        train_end = start + int((end - start) * train_ratio)

        if train_end >= end or train_end - start < 20:
            continue

        # 切分数据
        train_dfs = {}
        test_dfs = {}
        for code in codes:
            df = dfs[code]
            train_dfs[code] = df.iloc[start:train_end].copy()
            test_dfs[code] = df.iloc[train_end:end].copy()

        split_info = {
            "split": split_idx,
            "train_start": start,
            "train_end": train_end,
            "test_start": train_end,
            "test_end": end,
            "strategies": {},
        }

        # 跑各策略
        for strat_name, strat_config in strategies.items():
            if strat_name == "rotation":
                try:
                    result = run_rotation_backtest(
                        test_dfs,
                        rebalance_freq=strat_config.get("rebalance_freq", 21),
                        top_n=strat_config.get("top_n", 3),
                        total_capital=total_capital,
                        transaction_cost=transaction_cost,
                        col=col,
                    )
                    split_info["strategies"][strat_name] = {
                        "total_return": result.get("total_return", 0),
                        "sharpe": result.get("sharpe", 0),
                        "max_drawdown": result.get("max_drawdown", 0),
                    }
                    if strat_name not in oos_curves:
                        oos_curves[strat_name] = []
                    oos_curves[strat_name].extend(result.get("net_curve", []))
                except Exception as e:
                    logger.warning(f"Split {split_idx} rotation 失败: {e}")
                    split_info["strategies"][strat_name] = {"error": str(e)}
            elif strat_name == "equal_weight":
                # 等权基准
                test_returns = []
                for code in codes[:strat_config.get("top_n", 3)]:
                    if code in test_dfs and not test_dfs[code].empty:
                        ret = test_dfs[code][col].iloc[-1] / test_dfs[code][col].iloc[0] - 1
                        test_returns.append(ret)
                avg_ret = np.mean(test_returns) if test_returns else 0
                split_info["strategies"][strat_name] = {
                    "total_return": avg_ret,
                    "sharpe": 0,
                    "max_drawdown": 0,
                }
            elif strat_name == "buy_hold":
                # 买入持有基准（用第一个 ETF）
                first_code = codes[0]
                if first_code in test_dfs and not test_dfs[first_code].empty:
                    bh_ret = test_dfs[first_code][col].iloc[-1] / test_dfs[first_code][col].iloc[0] - 1
                else:
                    bh_ret = 0
                split_info["strategies"][strat_name] = {
                    "total_return": bh_ret,
                    "sharpe": 0,
                    "max_drawdown": 0,
                }

        splits_result.append(split_info)

    # 策略横向对比
    strategy_comparison = {}
    for strat_name in strategies:
        returns_list = []
        sharpes = []
        for s in splits_result:
            if strat_name in s["strategies"] and "error" not in s["strategies"][strat_name]:
                returns_list.append(s["strategies"][strat_name]["total_return"])
                sharpes.append(s["strategies"][strat_name]["sharpe"])
        if returns_list:
            strategy_comparison[strat_name] = {
                "avg_return": round(np.mean(returns_list), 4),
                "avg_sharpe": round(np.mean(sharpes), 3) if sharpes else 0,
                "win_rate": round(sum(1 for r in returns_list if r > 0) / len(returns_list), 3),
                "n_splits": len(returns_list),
            }

    return {
        "splits": splits_result,
        "strategy_comparison": strategy_comparison,
        "oos_net_curves": oos_curves,
        "n_splits": n_splits,
        "train_ratio": train_ratio,
    }


def adaptive_walk_forward(
    dfs: Dict[str, pd.DataFrame],
    param_grid: Optional[Dict[str, list]] = None,
    n_splits: int = 4,
    train_ratio: float = 0.6,
    objective: str = "sharpe",
    total_capital: float = 100_000.0,
    transaction_cost: float = 3e-4,
    col: str = "close",
    seed: int = 42,
) -> Dict[str, Any]:
    """自适应 Walk-Forward：每个 split 自动搜索最优参数

    Parameters
    ----------
    dfs : dict
        {ETF代码: DataFrame}。
    param_grid : dict, optional
        参数搜索空间，如 {"top_n": [2,3,4], "rebalance_freq": [10,21,42]}。
    objective : str
        优化目标："sharpe" / "return" / "calmar"。

    Returns
    -------
    dict
        - best_params_per_split: 每个 split 的最优参数
        - oos_performance: 样本外表现
        - avg_oos_sharpe: 平均样本外夏普
    """
    codes = list(dfs.keys())
    if len(codes) < 2:
        return {"error": "至少需要 2 只 ETF"}

    if param_grid is None:
        param_grid = {"top_n": [2, 3, 4], "rebalance_freq": [10, 21, 42]}

    min_len = min(len(df) for df in dfs.values() if df is not None)
    split_size = min_len // n_splits

    best_params_per_split = []
    oos_returns = []

    for split_idx in range(n_splits):
        start = split_idx * split_size
        end = min(start + split_size, min_len)
        train_end = start + int((end - start) * train_ratio)

        if train_end >= end or train_end - start < 20:
            continue

        # 训练集
        train_dfs = {code: dfs[code].iloc[start:train_end].copy() for code in codes}
        # 测试集
        test_dfs = {code: dfs[code].iloc[train_end:end].copy() for code in codes}

        # 在训练集上搜索最优参数
        best_score = -np.inf
        best_params = {}

        top_n_options = param_grid.get("top_n", [3])
        freq_options = param_grid.get("rebalance_freq", [21])

        for top_n in top_n_options:
            if top_n > len(codes):
                continue
            for freq in freq_options:
                try:
                    result = run_rotation_backtest(
                        train_dfs, rebalance_freq=freq, top_n=top_n,
                        total_capital=total_capital, transaction_cost=transaction_cost, col=col,
                    )
                    if objective == "sharpe":
                        score = result.get("sharpe", 0)
                    elif objective == "return":
                        score = result.get("total_return", 0)
                    elif objective == "calmar":
                        ret = result.get("total_return", 0)
                        dd = abs(result.get("max_drawdown", 0.01))
                        score = ret / dd if dd > 0 else 0
                    else:
                        score = result.get("sharpe", 0)

                    if score > best_score:
                        best_score = score
                        best_params = {"top_n": top_n, "rebalance_freq": freq}
                except Exception as e:
                    logger.warning(f"Walk-Forward 参数寻优跳过: {e}")
                    continue

        best_params_per_split.append({
            "split": split_idx,
            "best_params": best_params,
            "train_score": round(best_score, 4),
        })

        # 用最优参数在测试集上验证
        if best_params:
            try:
                oos_result = run_rotation_backtest(
                    test_dfs,
                    rebalance_freq=best_params.get("rebalance_freq", 21),
                    top_n=best_params.get("top_n", 3),
                    total_capital=total_capital, transaction_cost=transaction_cost, col=col,
                )
                oos_returns.append(oos_result.get("total_return", 0))
                best_params_per_split[-1]["oos_return"] = round(oos_result.get("total_return", 0), 4)
                best_params_per_split[-1]["oos_sharpe"] = round(oos_result.get("sharpe", 0), 3)
            except Exception as e:
                logger.warning(f"Split {split_idx} OOS 失败: {e}")

    avg_oos_sharpe = np.mean([s.get("oos_sharpe", 0) for s in best_params_per_split]) if best_params_per_split else 0

    return {
        "best_params_per_split": best_params_per_split,
        "avg_oos_sharpe": round(float(avg_oos_sharpe), 3),
        "avg_oos_return": round(float(np.mean(oos_returns)), 4) if oos_returns else 0,
        "n_splits": n_splits,
        "objective": objective,
    }


def walk_forward_significance(
    wf_result: Dict[str, Any],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Walk-Forward 结果的统计显著性检验

    对样本外超额收益做 t 检验和 bootstrap 置信区间。

    Parameters
    ----------
    wf_result : dict
        multi_strategy_walk_forward 或 adaptive_walk_forward 的输出。
    n_bootstrap : int
        Bootstrap 采样次数。

    Returns
    -------
    dict
        - t_statistic: t 统计量
        - p_value: p 值
        - bootstrap_ci: bootstrap 置信区间 [lower, upper]
        - is_significant: 是否统计显著（p < 0.05）
    """
    # 提取样本外收益
    oos_returns = []
    if "splits" in wf_result:
        for s in wf_result["splits"]:
            for strat_name, metrics in s.get("strategies", {}).items():
                if strat_name == "rotation" and "error" not in metrics:
                    oos_returns.append(metrics.get("total_return", 0))
    elif "best_params_per_split" in wf_result:
        for s in wf_result["best_params_per_split"]:
            if "oos_return" in s:
                oos_returns.append(s["oos_return"])

    if len(oos_returns) < 3:
        return {
            "t_statistic": 0, "p_value": 1.0,
            "bootstrap_ci": [0, 0], "is_significant": False,
            "message": "样本量不足（需至少 3 个 split）",
        }

    returns = np.array(oos_returns)
    n = len(returns)
    mean_ret = np.mean(returns)
    std_ret = np.std(returns, ddof=1)

    # t 检验（H0: 均值 = 0）
    if std_ret > 0:
        t_stat = mean_ret / (std_ret / np.sqrt(n))
        # 近似 p 值（使用正态近似）
        from math import erf
        p_value = 2 * (1 - erf(abs(t_stat) / np.sqrt(2)))
    else:
        t_stat = 0
        p_value = 1.0

    # Bootstrap 置信区间
    rng = np.random.RandomState(seed)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(returns, size=n, replace=True)
        bootstrap_means.append(np.mean(sample))

    ci_lower = float(np.percentile(bootstrap_means, 2.5))
    ci_upper = float(np.percentile(bootstrap_means, 97.5))

    return {
        "t_statistic": round(float(t_stat), 3),
        "p_value": round(float(p_value), 4),
        "bootstrap_ci": [round(ci_lower, 4), round(ci_upper, 4)],
        "is_significant": p_value < 0.05,
        "n_samples": n,
        "mean_return": round(float(mean_ret), 4),
        "std_return": round(float(std_ret), 4),
    }


# =========================================================================
# 14. 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("rotation_test")

    np.random.seed(42)
    n = 300
    dates = pd.date_range("2024-01-01", periods=n)

    def _make_etf(seed: int, drift: float, vol: float = 0.015) -> pd.DataFrame:
        """模拟 ETF 数据"""
        returns = np.random.randn(n) * vol + drift
        close = 1.0 * np.cumprod(1 + returns)
        return pd.DataFrame({
            "date": dates,
            "open": close * (1 + np.random.randn(n) * 0.005),
            "high": close * (1 + abs(np.random.randn(n) * 0.01)),
            "low": close * (1 - abs(np.random.randn(n) * 0.01)),
            "close": close,
            "volume": np.random.randint(100000, 1000000, n),
            "amount": close * 500000,
        })

    dfs = {
        "510300": _make_etf(0, 0.0003),   # 沪深300：温和上涨
        "159915": _make_etf(1, 0.0008),   # 创业板：较强上涨
        "512880": _make_etf(2, -0.0002),  # 证券：下跌
        "510500": _make_etf(3, 0.0005),   # 中证500：中等上涨
        "588000": _make_etf(4, 0.0010),   # 科创50：强上涨
    }

    log.info("=== ETF 轮动策略引擎 冒烟测试 ===")

    # 全因子打分
    full_weights = {"momentum": 0.2, "trend": 0.2, "low_vol": 0.1, "volume": 0.1,
                    "rsi": 0.15, "macd": 0.15, "bias": 0.1}
    scores = calculate_factor_scores(dfs, full_weights)
    log.info(f"全因子得分表:\n{scores.round(3)}")

    top3 = select_top_n(scores, n=3)
    log.info(f"Top 3 ETF: {top3}")

    # 基础回测
    result = run_rotation_backtest(
        dfs, rebalance_freq=21, top_n=3,
        factor_weights=full_weights, total_capital=100_000.0,
    )
    summary = rotation_summary(result)
    log.info(f"基础回测: {summary['headline']}")
    log.info(f"  累计 {result['total_return']:+.2%} | 年化 {result['annualized_return']:+.2%} | "
             f"夏普 {result['sharpe']:.2f} | 索提诺 {result['sortino']:.2f} | "
             f"最大回撤 {result['max_drawdown']:.2%} | CALMAR {result['calmar']:.2f}")
    log.info(f"  换手率 {result['turnover']:.2f}x | 调仓 {result['n_rebalances']} 次")
    log.info(f"  等权收益 {result['equal_weight']['total_return']:+.2%} | 超额 {summary['excess_return']:+.2%}")

    # 得分加权 + 空仓保护 + 止损
    result2 = run_rotation_backtest(
        dfs, rebalance_freq=21, top_n=3,
        factor_weights=full_weights, total_capital=100_000.0,
        construction="score_weighted", min_score=0.45, stop_loss=0.08,
    )
    log.info(f"加权+风控回测: 累计 {result2['total_return']:+.2%} | 止损 {result2['n_stop_loss']} 次 | "
             f"换手 {result2['turnover']:.2f}x")

    monthly = result["monthly_returns"]
    log.info(f"月度收益矩阵形状: {monthly.shape if not monthly.empty else '空'}")
    log.info(f"持仓权重记录: {len(result['positions'])} 条")

    # 因子权重自动寻优（小规模验证）
    log.info("--- 因子权重自动寻优 ---")
    opt = optimize_weights(
        dfs, rebalance_freq=21, top_n=3,
        objective="sharpe", n_iterations=25, seed=42,
    )
    log.info(f"  基准权重: {opt['baseline_weights']}")
    log.info(f"  基准 {opt['objective_label']}: {opt['baseline_objective']:.3f}")
    log.info(f"  最优权重: {opt['best_weights']}")
    log.info(f"  最优 {opt['objective_label']}: {opt['best_objective']:.3f} "
             f"(提升 {opt['improvement']:+.3f}, 相对 {opt['relative_improvement']:+.1%})")
    log.info(f"  最优组合指标: 收益 {opt['best_metrics']['total_return']:+.2%} | "
             f"夏普 {opt['best_metrics']['sharpe']:.2f} | 回撤 {opt['best_metrics']['max_drawdown']:.2%}")
    log.info(f"  搜索次数: {opt['n_trials']} | Top 组合数: {len(opt['top_combinations'])}")

    # 多目标寻优验证
    opt2 = optimize_weights(dfs, rebalance_freq=21, top_n=3,
                            objective="calmar", n_iterations=15, seed=7)
    log.info(f"  CALMAR 目标寻优: 最优 {opt2['best_objective']:.3f} "
             f"(基准 {opt2['baseline_objective']:.3f})")

    assert opt["best_objective"] >= opt["baseline_objective"], "寻优结果不应差于基准"
    assert len(opt["top_combinations"]) > 0, "Top 组合不应为空"
    assert abs(sum(opt["best_weights"].values()) - 1.0) < 1e-6, "最优权重应归一化"
    log.info("✅ 寻优验证通过")

    assert result["total_return"] != 0, "收益率不应为 0"
    assert len(result["net_curve"]) > 0, "净值曲线不应为空"
    assert not result["monthly_returns"].empty, "月度收益矩阵不应为空"
    assert result["turnover"] >= 0, "换手率不应为负"
    log.info("✅ 冒烟测试通过")
