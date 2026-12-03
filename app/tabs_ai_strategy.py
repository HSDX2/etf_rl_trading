"""AI 策略生成 Tab 渲染模块

在「✨ AI 策略」Tab 中提供基于 LLM / 关键词匹配的自然语言策略生成体验：

- 左侧列：历史策略列表（当前会话版本 + 本地已保存策略，可切换 / 删除 / 重新生成）
- 右侧：聊天式对话界面（st.chat_message 消息流 + 输入框 + 发送按钮）
- 生成结果：策略代码（语法高亮）+ 结构化解释卡片 + 一键回测 + 保存到本地 JSON

设计要点
--------
1. **状态管理**：ConversationManager 实例与消息历史全部存于 ``st.session_state``，
   切换 Tab / rerun 不丢失对话。
2. **LLM 优雅降级**：未配置 LLM API Key 时展示提示信息，策略生成回退到
   关键词匹配模式（``parse_intent`` 的 fallback 逻辑），核心功能仍可用。
3. **三类策略回测**：规则策略（``run_backtest``）、网格（``run_grid_backtest``）、
   轮动（``run_rotation_backtest``），统一输出净值曲线 + 指标表格。
4. **本地持久化**：保存策略到 ``data/ai_strategies/`` 目录（自动创建）。

依赖模块
--------
- ``analysis.ai_strategy_generator`` : LLM 策略生成器（ConversationManager 等）
- ``strategies.backtest / grid / rotation`` : 三类策略回测引擎
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# 将项目根目录加入 sys.path（直接运行本文件时也能导入项目模块）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from analysis.ai_strategy_generator import (
    ConversationManager,
    LLMClient,
    StrategyGenerator,
    StrategyValidator,
)
from strategies.backtest import run_backtest
from strategies.grid import generate_grid, run_grid_backtest
from strategies.rotation import run_rotation_backtest

logger = logging.getLogger("tabs_ai_strategy")

# 策略保存目录（自动创建）
AI_STRATEGIES_DIR = os.path.join(_PROJECT_ROOT, "data", "ai_strategies")

# 主题色（与 dashboard.py 保持一致：涨红跌绿 + 强调蓝）
COLOR_UP = "#e5484d"
COLOR_DOWN = "#0f9d8a"
COLOR_ACCENT = "#2563eb"
COLOR_NEUTRAL = "#9ca3af"

# 会话状态 key 前缀（避免与 dashboard 其他 key 冲突）
_SS_CONV = "ai_strategy_conv"
_SS_MESSAGES = "ai_strategy_messages"
_SS_CURRENT = "ai_strategy_current"
_SS_BACKTEST = "ai_strategy_backtest"
_SS_BT_KEY = "ai_strategy_bt_key"

# 示例提示词
EXAMPLE_PROMPTS: List[str] = [
    "帮我做一个 MA 金叉死叉策略，短周期 10，长周期 30",
    "RSI 超买超卖策略，超卖 25，超买 75",
    "我要一个网格交易策略，区间 1.0~1.2，10 格",
    "ETF 轮动策略，Top 2，每周调仓",
    "动量突破策略，加上成交量放大过滤",
]


# =========================================================================
# 内部辅助
# =========================================================================
def _llm_available() -> bool:
    """判断 LLM 是否可用（配置了 API Key 且 requests 可用）"""
    try:
        from config.settings import get_settings
        settings = get_settings()
        if not getattr(settings, "LLM_API_KEY", ""):
            return False
        return LLMClient().available
    except Exception:
        return False


def _json_safe(obj: Any) -> Any:
    """将 numpy 标量等转成 JSON 可序列化的 Python 原生类型"""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _init_state() -> None:
    """初始化会话状态：ConversationManager + 消息历史 + 当前策略"""
    if _SS_CONV not in st.session_state:
        st.session_state[_SS_CONV] = ConversationManager()
    if _SS_MESSAGES not in st.session_state:
        st.session_state[_SS_MESSAGES] = [{
            "role": "assistant",
            "content": (
                "您好！我是 **AI 策略助手** 👋\n\n"
                "用自然语言描述您想要的交易策略即可，例如：\n"
                "- 「MA 金叉死叉策略，短周期 10，长周期 30」\n"
                "- 「RSI 超买超卖，超卖 25 超买 75」\n"
                "- 「网格交易策略」 / 「ETF 轮动策略」\n\n"
                "生成后可以继续对话调参（如「把超卖改成 20」）、加条件"
                "（如「加上止损」）、查看或回退版本。"
            ),
            "action": None,
        }]
    if _SS_CURRENT not in st.session_state:
        st.session_state[_SS_CURRENT] = None
    if _SS_BACKTEST not in st.session_state:
        st.session_state[_SS_BACKTEST] = None


def _send_user_message(text: str) -> None:
    """处理用户消息：调用 ConversationManager 并更新会话状态"""
    if not text or not text.strip():
        return
    conv: ConversationManager = st.session_state[_SS_CONV]
    result = conv.send_message(text.strip())

    st.session_state[_SS_MESSAGES].append(
        {"role": "user", "content": text.strip(), "action": None}
    )
    st.session_state[_SS_MESSAGES].append(
        {"role": "assistant", "content": result.get("reply", ""),
         "action": result.get("action")}
    )
    strategy = result.get("strategy")
    if strategy:
        # 记录触发该策略的用户输入（用于「重新生成」）
        strategy["user_input"] = text.strip()
    st.session_state[_SS_CURRENT] = strategy
    st.session_state[_SS_BACKTEST] = None


def _load_saved_strategies() -> List[Dict[str, Any]]:
    """读取本地已保存的策略列表（按保存时间倒序）"""
    os.makedirs(AI_STRATEGIES_DIR, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for fn in sorted(os.listdir(AI_STRATEGIES_DIR)):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(AI_STRATEGIES_DIR, fn), "r", encoding="utf-8") as f:
                data = json.load(f)
            data["_file"] = fn
            items.append(data)
        except Exception as e:
            logger.warning(f"读取已保存策略失败 {fn}: {e}")
    items.sort(key=lambda x: x.get("saved_at", ""), reverse=True)
    return items


def _save_current_strategy(strategy: Dict[str, Any]) -> Optional[str]:
    """将当前策略保存为本地 JSON，返回文件路径（失败返回 None）"""
    try:
        os.makedirs(AI_STRATEGIES_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        template_id = strategy.get("template_id", "strategy")
        fname = f"ai_strategy_{ts}_{template_id}.json"
        path = os.path.join(AI_STRATEGIES_DIR, fname)
        payload = {
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "user_input": strategy.get("user_input", ""),
            "template_id": template_id,
            "strategy_type": strategy.get("strategy_type", ""),
            "name": (strategy.get("explanation") or {}).get("type", ""),
            "code": strategy.get("code", ""),
            "config": _json_safe(strategy.get("config", {})),
            "explanation": _json_safe(strategy.get("explanation", {})),
            "params": _json_safe(strategy.get("params", {})),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return path
    except Exception as e:
        logger.error(f"保存策略失败: {e}")
        st.error(f"保存策略失败: {e}")
        return None


# =========================================================================
# 回测
# =========================================================================
def _load_etf_dfs(
    provider: Any,
    codes: List[str],
    use_cache: bool,
    current_code: str,
    current_df: pd.DataFrame,
    lookback_days: int = 730,
) -> Dict[str, pd.DataFrame]:
    """为轮动回测加载多只 ETF 历史数据（失败标的使用当前标的兜底）"""
    start = (datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
             - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    dfs: Dict[str, pd.DataFrame] = {}
    for c in codes:
        if c == current_code:
            dfs[c] = current_df
            continue
        try:
            d = provider.get_history_data(c, start_date=start)
        except Exception as e:
            logger.warning(f"AI 策略轮动回测：{c} 数据获取失败: {e}")
            d = pd.DataFrame()
        if d is not None and not d.empty and "close" in d.columns and len(d) > 30:
            dfs[c] = d
    # 数据不足时用当前标的数据兜底，保证至少 1 只可回测
    if not dfs and current_df is not None and not current_df.empty:
        dfs[current_code] = current_df
    return dfs


def _run_strategy_backtest(
    strategy: Dict[str, Any],
    df: pd.DataFrame,
    code: str,
    provider: Any,
    use_cache: bool,
) -> Dict[str, Any]:
    """按策略类型执行回测，返回统一结果结构

    Returns
    -------
    dict
        - ``success``        : 是否成功
        - ``strategy_type``  : rule / grid / rotation
        - ``metrics``        : 回测指标字典
        - ``net_curve``      : list[float] 归一化净值（首值 1.0）
        - ``dates``          : list[str] 日期
        - ``benchmark``      : list[float] 基准（买入持有）归一化净值
        - ``error``          : 失败原因（成功时为 None）
    """
    stype = strategy.get("strategy_type", "rule")
    try:
        if stype == "rule":
            # 规则策略：执行代码取出策略函数 → run_backtest
            namespace: Dict[str, Any] = {}
            exec(strategy.get("code", ""), namespace)
            policy_fn = None
            for name, obj in namespace.items():
                if callable(obj) and not name.startswith("_") and name != "np":
                    policy_fn = obj
                    break
            if policy_fn is None:
                return {"success": False, "error": "未找到可调用的策略函数"}
            metrics = run_backtest(df, policy_fn, window=1)
            net = np.asarray(metrics.get("net_curve", []), dtype=float)
            if len(net) < 2:
                return {"success": False, "error": "回测净值曲线过短"}
            # run_backtest 内部会丢弃指标未就绪的前若干行，
            # 净值曲线对应原数据的末尾区间，对齐到尾部日期后再归一化
            dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").tolist()
            if len(dates) > len(net):
                dates = dates[len(dates) - len(net):]
            elif len(net) > len(dates):
                net = net[len(net) - len(dates):]
            net = net / net[0]
            note = None
            if float(np.ptp(net)) < 1e-9:
                note = "回测期间未产生有效交易（净值走平），请检查策略条件是否过严或数据区间。"
            return {
                "success": True, "strategy_type": "rule", "metrics": metrics,
                "net_curve": net.tolist(), "dates": dates,
                "benchmark": _buy_hold_benchmark(df), "error": None, "note": note,
            }

        if stype == "grid":
            # 网格策略：解析配置 → generate_grid → run_grid_backtest
            cfg = eval(strategy.get("code", ""))  # noqa: S307 - 模板生成的受控配置
            grid = generate_grid(
                lower=float(cfg.get("lower", cfg.get("lower_price", 0.8))),
                upper=float(cfg.get("upper", cfg.get("upper_price", 1.2))),
                n_grids=int(cfg.get("n_grids", cfg.get("grid_count", 10))),
            )
            result = run_grid_backtest(df, grid)
            net = np.asarray(result.get("net_curve", []), dtype=float)
            if len(net) < 2:
                return {"success": False, "error": "回测净值曲线过短"}
            net = net / net[0]
            note = None
            if float(np.ptp(net)) < 1e-9:
                note = "回测期间未产生有效交易（净值走平），请检查网格区间是否覆盖实际价格。"
            return {
                "success": True, "strategy_type": "grid", "metrics": result,
                "net_curve": net.tolist(), "dates": result.get("dates", []),
                "benchmark": _buy_hold_benchmark(df), "error": None, "note": note,
            }

        if stype == "rotation":
            # 轮动策略：解析配置 → 加载多标的 → run_rotation_backtest
            cfg = eval(strategy.get("code", ""))  # noqa: S307 - 模板生成的受控配置
            etf_codes = cfg.get("etf_codes") or [code]
            dfs = _load_etf_dfs(provider, list(etf_codes), use_cache, code, df)
            if len(dfs) < 1:
                return {"success": False, "error": "轮动回测需要至少 1 只 ETF 数据"}
            freq_map = {"daily": 1, "weekly": 5, "monthly": 21}
            freq = freq_map.get(str(cfg.get("rebalance_freq", "weekly")).lower(), 5)
            # 轮动引擎仅支持特定因子键（momentum/trend/low_vol/volume/rsi/macd/bias），
            # 模板配置中的 factor_weights 可能含未知键，过滤后回退到默认权重
            from strategies.rotation import ALL_FACTORS as ROTATION_FACTORS
            fw = cfg.get("factor_weights") or {}
            if isinstance(fw, dict):
                fw = {k: v for k, v in fw.items() if k in ROTATION_FACTORS}
            result = run_rotation_backtest(
                dfs,
                rebalance_freq=freq,
                top_n=max(1, int(cfg.get("top_n", 3))),
                factor_weights=fw or None,
                min_score=float(cfg.get("min_score", 0.0) or 0.0),
                stop_loss=float(cfg.get("stop_loss", 0.0) or 0.0),
            )
            net = np.asarray(result.get("net_curve", []), dtype=float)
            if len(net) < 2:
                return {"success": False, "error": "回测净值曲线过短"}
            net = net / net[0]
            # 净值全程走平 → 引擎未产生有效交易（如 top_n=1 满仓分配 + 手续费导致跳过买入）
            note = None
            if float(np.ptp(net)) < 1e-9:
                note = ("回测期间未产生有效交易（净值走平）。可能原因：Top N=1 时"
                        "满仓分配加上手续费后超出可用现金，引擎会跳过买入；"
                        "建议在对话中要求「Top 2 以上」或放宽调仓参数。")
            return {
                "success": True, "strategy_type": "rotation", "metrics": result,
                "net_curve": net.tolist(), "dates": result.get("dates", []),
                "benchmark": _buy_hold_benchmark(df), "error": None, "note": note,
            }

        return {"success": False, "error": f"未知策略类型: {stype}"}
    except Exception as e:
        logger.exception("AI 策略回测失败")
        return {"success": False, "error": str(e)}


def _buy_hold_benchmark(df: pd.DataFrame) -> List[float]:
    """买入持有基准：当前标的收盘价归一化净值"""
    try:
        close = df["close"].astype(float)
        first = float(close.iloc[0])
        if first <= 0:
            return []
        return (close / first).tolist()
    except Exception:
        return []


def _render_backtest_result(result: Dict[str, Any], code: str, pool: Dict[str, str]) -> None:
    """渲染回测结果：净值曲线 + 指标表格"""
    if not result.get("success"):
        st.error(f"回测失败：{result.get('error', '未知错误')}")
        return

    metrics = result.get("metrics", {}) or {}
    stype = result.get("strategy_type", "rule")

    # 提示信息（如净值走平等）
    if result.get("note"):
        st.info(result["note"])

    # ---- 指标卡片 ----
    def _fmt(v: Any, pct: bool = False) -> str:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return "-"
        if np.isnan(v) or np.isinf(v):
            return "-"
        return f"{v:+.2%}" if pct else f"{v:.3f}"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("累计收益", _fmt(metrics.get("total_return"), True))
    c2.metric("年化收益", _fmt(metrics.get("annualized_return"), True))
    c3.metric("夏普比率", _fmt(metrics.get("sharpe")))
    c4.metric("最大回撤", _fmt(metrics.get("max_drawdown"), True))

    # ---- 净值曲线 ----
    net = result.get("net_curve") or []
    dates = result.get("dates") or []
    bench = result.get("benchmark") or []
    if net:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates, y=net, name="策略净值", mode="lines",
            line=dict(color=COLOR_ACCENT, width=2),
        ))
        if bench and len(bench) >= len(dates):
            fig.add_trace(go.Scatter(
                x=dates, y=bench[:len(dates)], name="买入持有基准", mode="lines",
                line=dict(color=COLOR_NEUTRAL, width=1.5, dash="dash"),
            ))
        fig.update_layout(
            title=f"策略回测净值曲线（{pool.get(code, code)}）",
            height=360, margin=dict(l=10, r=10, t=42, b=10),
            legend=dict(orientation="h", y=1.08, x=0),
            yaxis_title="净值",
            hovermode="x unified",
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---- 指标明细表 ----
    rows: List[Dict[str, Any]] = []
    key_metrics: Dict[str, str] = {
        "累计收益": "total_return", "年化收益": "annualized_return",
        "夏普比率": "sharpe", "最大回撤": "max_drawdown", "波动率": "volatility",
    }
    for label, key in key_metrics.items():
        if key in metrics and metrics[key] is not None:
            rows.append({"指标": label, "数值": _fmt(metrics[key], key in ("total_return", "annualized_return", "max_drawdown"))})
    if "sortino" in metrics:
        rows.append({"指标": "Sortino", "数值": _fmt(metrics["sortino"])})
    if "calmar" in metrics:
        rows.append({"指标": "Calmar", "数值": _fmt(metrics["calmar"])})
    if stype == "rule":
        rows.append({"指标": "交易次数（平仓）", "数值": str(int(metrics.get("n_trades", 0)))})
        rows.append({"指标": "胜率", "数值": _fmt(metrics.get("win_rate"), True)})
        rows.append({"指标": "手续费总额", "数值": f"¥{metrics.get('total_cost', 0):,.0f}"})
    elif stype == "grid":
        rows.append({"指标": "买入次数", "数值": str(int(metrics.get("n_buys", 0)))})
        rows.append({"指标": "卖出次数", "数值": str(int(metrics.get("n_sells", 0)))})
        rows.append({"指标": "手续费总额", "数值": f"¥{metrics.get('total_cost', 0):,.0f}"})
    else:
        rows.append({"指标": "换手率", "数值": f"{metrics.get('turnover', 0):.2f}x"})
        rows.append({"指标": "止损触发次数", "数值": str(int(metrics.get("n_stop_loss", 0)))})

    st.dataframe(
        pd.DataFrame(rows), use_container_width=True, hide_index=True,
        column_config={"指标": st.column_config.TextColumn("指标"),
                       "数值": st.column_config.TextColumn("数值")},
    )


# =========================================================================
# 渲染入口
# =========================================================================
def render_ai_strategy_tab(
    provider: Any,
    df: pd.DataFrame,
    code: str,
    pool: Dict[str, str],
    use_cache: bool,
) -> None:
    """渲染「✨ AI 策略」Tab

    Parameters
    ----------
    provider : ETFDataProvider
        数据提供者（用于轮动回测加载多标的）。
    df : DataFrame
        当前分析标的的历史数据。
    code : str
        当前分析标的代码。
    pool : dict[str, str]
        ETF 池 {代码: 名称}。
    use_cache : bool
        是否启用缓存。
    """
    st.markdown("#### ✨ AI 策略生成器")
    st.caption("用自然语言描述策略，AI 生成可回测的量化策略代码（支持继续对话调参 / 加条件 / 回退版本）")

    # 未配置 LLM 时的降级提示
    if not _llm_available():
        st.warning("未配置 LLM API Key，使用本地规则匹配模式（模板匹配 + 关键词解析，核心功能不受影响）。"
                   "配置 `LLM_API_KEY` 后可获得更智能的自然语言解析。")

    _init_state()
    conv: ConversationManager = st.session_state[_SS_CONV]
    messages: List[Dict[str, Any]] = st.session_state[_SS_MESSAGES]
    current: Optional[Dict[str, Any]] = st.session_state[_SS_CURRENT]

    # =====================================================================
    # 左侧列：历史策略列表（版本 + 已保存）
    # =====================================================================
    with st.container(border=True):
        st.markdown("**📂 历史策略**")

        # ---- 会话内版本 ----
        versions = conv.versions
        if versions:
            st.markdown("**当前会话**")
            labels = []
            for i, v in enumerate(versions):
                exp = v.get("explanation") or {}
                params = v.get("params") or {}
                param_str = ", ".join(f"{k}={val}" for k, val in list(params.items())[:4])
                labels.append(f"V{i + 1} {exp.get('type', v.get('template_id', ''))} | {param_str}")
            sel_idx = st.selectbox("选择版本", range(len(versions)),
                                   format_func=lambda i: labels[i], key="ai_strategy_ver_sel")
            vc1, vc2, vc3 = st.columns(3)
            with vc1:
                if st.button("📥 切换", key="ai_strategy_ver_load", use_container_width=True):
                    conv.rollback(sel_idx)
                    st.session_state[_SS_CURRENT] = conv.current_strategy
                    st.session_state[_SS_BACKTEST] = None
                    messages.append({
                        "role": "assistant",
                        "content": f"📥 已切换到版本 V{sel_idx + 1}",
                        "action": "show",
                    })
                    st.rerun()
            with vc2:
                if st.button("🔄 重新生成", key="ai_strategy_ver_regen", use_container_width=True):
                    prompt = versions[sel_idx].get("user_input") or versions[sel_idx].get("template_id", "")
                    _send_user_message(prompt)
                    st.rerun()
            with vc3:
                if st.button("🗑 删除", key="ai_strategy_ver_del", use_container_width=True):
                    versions.pop(sel_idx)
                    if conv.current_strategy is not None and sel_idx == len(conv.versions):
                        conv.current_strategy = conv.versions[-1] if conv.versions else None
                    st.session_state[_SS_CURRENT] = conv.current_strategy
                    st.session_state[_SS_BACKTEST] = None
                    st.rerun()
        else:
            st.caption("当前会话还没有生成策略，请在右侧描述您的需求。")

        # ---- 已保存的策略文件 ----
        st.divider()
        st.markdown("**💾 已保存策略**")
        saved = _load_saved_strategies()
        if saved:
            saved_labels = [
                f"{s.get('name') or s.get('template_id', '')} | "
                f"{s.get('strategy_type', '')} | {s.get('saved_at', '')[:16]}"
                for s in saved
            ]
            sel_saved = st.selectbox("选择已保存策略", range(len(saved)),
                                     format_func=lambda i: saved_labels[i],
                                     key="ai_strategy_saved_sel")
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                if st.button("📥 载入", key="ai_strategy_saved_load", use_container_width=True):
                    s = saved[sel_saved]
                    strategy = {
                        "success": True,
                        "strategy_type": s.get("strategy_type", "rule"),
                        "template_id": s.get("template_id", ""),
                        "code": s.get("code", ""),
                        "config": s.get("config", {}),
                        "explanation": s.get("explanation", {}),
                        "params": s.get("params", {}),
                        "user_input": s.get("user_input", ""),
                        "error": None,
                    }
                    st.session_state[_SS_CURRENT] = strategy
                    st.session_state[_SS_BACKTEST] = None
                    messages.append({
                        "role": "assistant",
                        "content": f"📥 已载入保存的策略：**{strategy['explanation'].get('type', strategy['template_id'])}**",
                        "action": "show",
                    })
                    st.rerun()
            with sc2:
                if st.button("🔄 重新生成", key="ai_strategy_saved_regen", use_container_width=True):
                    prompt = saved[sel_saved].get("user_input") or saved[sel_saved].get("template_id", "")
                    _send_user_message(prompt)
                    st.rerun()
            with sc3:
                if st.button("🗑 删除", key="ai_strategy_saved_del", use_container_width=True):
                    fpath = os.path.join(AI_STRATEGIES_DIR, saved[sel_saved].get("_file", ""))
                    try:
                        os.remove(fpath)
                        st.success(f"已删除：{os.path.basename(fpath)}")
                    except OSError as e:
                        st.error(f"删除失败: {e}")
                    st.rerun()
        else:
            st.caption("暂无已保存的策略。生成策略后点击右侧「💾 保存策略」即可持久化。")

        # ---- 新对话 ----
        st.divider()
        if st.button("🆕 新对话", key="ai_strategy_new_conv", use_container_width=True):
            st.session_state[_SS_CONV] = ConversationManager()
            st.session_state[_SS_MESSAGES] = [{
                "role": "assistant",
                "content": "已开启新对话！描述您想要的策略即可。",
                "action": None,
            }]
            st.session_state[_SS_CURRENT] = None
            st.session_state[_SS_BACKTEST] = None
            st.rerun()

    # =====================================================================
    # 右侧：聊天式对话
    # =====================================================================
    right_col = st.container(border=True)

    # ---- 消息流 ----
    with right_col:
        for msg in messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # ---- 输入区 ----
    with right_col:
        with st.container():
            col_in, col_btn = st.columns([5, 1])
            with col_in:
                prompt = st.text_input(
                    "描述您的策略需求", key="ai_strategy_input", label_visibility="collapsed",
                    placeholder="例：帮我做一个 RSI 超买超卖策略，超卖 25，超买 75",
                )
            with col_btn:
                send_btn = st.button("发送 ➤", key="ai_strategy_send", type="primary",
                                     use_container_width=True)
            if send_btn and prompt:
                _send_user_message(prompt)
                st.session_state["ai_strategy_input"] = ""
                st.rerun()

    # ---- 示例提示词 ----
    with st.expander("💡 示例提示词（点一下填入）", expanded=False):
        for ex in EXAMPLE_PROMPTS:
            if st.button(ex, key=f"ai_strategy_ex_{ex[:12]}"):
                st.session_state["ai_strategy_input"] = ex
                st.rerun()

    # =====================================================================
    # 当前策略：代码 + 解释 + 回测 + 保存
    # =====================================================================
    if current and current.get("success"):
        st.divider()
        st.markdown("### 📊 当前策略")

        # ---- 结构化解释卡片 ----
        exp = current.get("explanation") or {}
        with st.container(border=True):
            c1, c2 = st.columns(2)
            c1.metric("策略类型", exp.get("type", current.get("template_id", "-")))
            c2.metric("模板 ID", current.get("template_id", "-"))
            st.markdown(
                f"**核心逻辑**：{exp.get('core_logic', '-')}\n\n"
                f"**入场条件**：{exp.get('entry_condition', '-')}\n\n"
                f"**出场条件**：{exp.get('exit_condition', '-')}\n\n"
                f"**适用场景**：{exp.get('use_case', '-')}\n\n"
                f"**风险提示**：{exp.get('risk_note', '-')}"
            )
            if current.get("params"):
                st.markdown(f"**参数**：`{', '.join(f'{k}={v}' for k, v in current['params'].items())}`")
            extra = (current.get("config") or {}).get("extra_conditions") or []
            if extra:
                st.markdown(f"**额外条件**：{', '.join(extra)}")

        # ---- 策略代码 ----
        with st.expander("📜 策略代码", expanded=True):
            st.code(current.get("code", ""), language="python")

        # ---- 操作按钮：回测 + 保存 ----
        bt_col1, bt_col2 = st.columns([1, 1])
        with bt_col1:
            run_bt = st.button("🚀 一键回测（当前标的）", key="ai_strategy_run_bt",
                               type="primary", use_container_width=True)
        with bt_col2:
            save_bt = st.button("💾 保存策略到本地", key="ai_strategy_save",
                                use_container_width=True)

        if run_bt:
            with st.spinner("正在回测，请稍候 ..."):
                result = _run_strategy_backtest(current, df, code, provider, use_cache)
            st.session_state[_SS_BACKTEST] = result
            st.session_state[_SS_BT_KEY] = f"{current.get('template_id', '')}-{datetime.now().timestamp():.0f}"
            st.rerun()

        if save_bt:
            path = _save_current_strategy(current)
            if path:
                st.success(f"✅ 策略已保存：`{os.path.basename(path)}`")
            st.rerun()

        # ---- 回测结果（跟随当前策略渲染） ----
        bt_result = st.session_state.get(_SS_BACKTEST)
        if bt_result:
            st.markdown("#### 📈 回测结果")
            _render_backtest_result(bt_result, code, pool)
    elif current and current.get("success") is False:
        st.warning(f"策略生成失败：{current.get('error', '未知错误')}")
