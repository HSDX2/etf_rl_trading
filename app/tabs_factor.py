"""因子分析 Tab 渲染模块

在「🧬 因子分析」Tab 中提供三个子页面：

1. **因子库浏览**：按类别分组浏览全部已注册因子，查看因子公式 / 说明 /
   取值方向 / 典型范围，并绘制当前标的的因子历史走势。
2. **因子分析**：选择多只 ETF → 单因子 IC/IR 分析（IC 时序图 + 指标卡片 +
   IC 衰减表）、分层回测（各组净值曲线 + 组指标 + 多空组合）、多因子相关性热力图。
3. **多因子选股**：因子集合 + 权重配置（等权 / 风险平价 / 自定义）+ Top N +
   调仓频率 → 综合打分排名表、雷达图、一键回测（策略 vs 基准）。

设计要点
--------
1. **数据缓存**：多 ETF 历史数据按「代码集合」缓存于 ``st.session_state``，
   避免每次 rerun 重复拉取数据源。
2. **容错**：所有数据获取与因子计算均 try/except 兜底，单只 ETF 失败不阻塞整体。
3. **图表**：全部使用 plotly（go.Figure），风格与 dashboard.py 保持一致。

依赖模块
--------
- ``analysis.factors``              : 因子引擎与注册表
- ``analysis.factor_analysis``      : IC/IR、分层回测、相关性分析
- ``analysis.multi_factor_selection``: 多因子打分 / 选股 / 回测
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# 将项目根目录加入 sys.path（直接运行本文件时也能导入项目模块）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from analysis.factors import FactorEngine, FactorRegistry
from analysis.factor_analysis import (
    ic_ir_analysis,
    factor_quantile_backtest,
    factor_correlation,
)
from analysis.multi_factor_selection import (
    score_factors,
    score_factors_detailed,
    select_top_n,
    factor_selection_backtest,
    radar_chart_data,
    equal_weights,
    custom_weights,
    risk_parity_weights,
)

logger = logging.getLogger("tabs_factor")

# 主题色（与 dashboard.py 保持一致）
COLOR_UP = "#e5484d"
COLOR_DOWN = "#0f9d8a"
COLOR_ACCENT = "#2563eb"
COLOR_NEUTRAL = "#9ca3af"

# 默认核心因子（仅保留注册表中存在的）
DEFAULT_FACTORS: List[str] = ["ret_n", "ma_deviation", "vol_20", "macd", "volume_ratio", "rsi"]

# 会话状态缓存 key
_SS_DFS = "factor_tab_dfs"          # 已加载的多 ETF 数据 {code: df}
_SS_DF_CODES = "factor_tab_dfs_codes"  # 已加载的代码集合（tuple）
_SS_ANALYSIS = "factor_tab_analysis"   # IC/IR 分析结果缓存
_SS_BACKTEST = "factor_tab_backtest"   # 分层回测结果缓存
_SS_CORR = "factor_tab_corr"           # 相关性矩阵缓存
_SS_SELECT = "factor_tab_select"       # 选股结果缓存
_SS_SELECT_BT = "factor_tab_select_bt" # 选股回测结果缓存


# =========================================================================
# 内部辅助
# =========================================================================
def _factor_metas() -> List[Dict[str, Any]]:
    """全部因子元数据（按类别 + 代码排序）"""
    return sorted(FactorRegistry.list_all(),
                  key=lambda m: (m.get("category", ""), m.get("code", "")))


def _factor_label(meta: Dict[str, Any]) -> str:
    return f"{meta.get('code', '')} · {meta.get('name', '')}（{meta.get('category', '')}）"


def _engine() -> FactorEngine:
    """全局共享因子引擎（懒加载）"""
    if "_factor_engine" not in st.session_state:
        st.session_state["_factor_engine"] = FactorEngine()
    return st.session_state["_factor_engine"]


def _load_etf_dfs(
    provider: Any,
    codes: List[str],
    use_cache: bool,
    lookback_days: int = 730,
) -> Dict[str, pd.DataFrame]:
    """加载多只 ETF 历史数据（单只失败自动跳过）"""
    start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    dfs: Dict[str, pd.DataFrame] = {}
    for c in codes:
        try:
            d = provider.get_history_data(c, start_date=start)
        except Exception as e:
            logger.warning(f"因子分析：{c} 数据获取失败: {e}")
            d = pd.DataFrame()
        if d is not None and not d.empty and "close" in d.columns and len(d) > 30:
            dfs[c] = d
    return dfs


def _get_cached_dfs(provider: Any, codes: List[str], use_cache: bool) -> Dict[str, pd.DataFrame]:
    """按代码集合缓存的多 ETF 数据（代码集合变化才重新拉取）"""
    key = tuple(sorted(codes))
    if st.session_state.get(_SS_DF_CODES) == key and st.session_state.get(_SS_DFS):
        return st.session_state[_SS_DFS]
    with st.spinner("正在加载多只 ETF 历史数据，请稍候 ..."):
        dfs = _load_etf_dfs(provider, codes, use_cache)
    st.session_state[_SS_DFS] = dfs
    st.session_state[_SS_DF_CODES] = key
    return dfs


def _empty_line_fig(title: str, height: int = 340) -> go.Figure:
    """空图表（无数据时占位）"""
    fig = go.Figure()
    fig.update_layout(title=title, height=height, template="plotly_white",
                      margin=dict(l=10, r=10, t=42, b=10))
    return fig


def _fmt_pct(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if np.isnan(v) or np.isinf(v):
        return "-"
    return f"{v:+.2%}"


def _fmt_num(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if np.isnan(v) or np.isinf(v):
        return "-"
    return f"{v:.4f}"


# =========================================================================
# 子页面 1：因子库浏览
# =========================================================================
def _render_factor_browser(df: pd.DataFrame, code: str, pool: Dict[str, str]) -> None:
    """因子库浏览：分类列表 + 因子详情 + 当前标的历史走势"""
    metas = _factor_metas()
    cats = sorted({m.get("category", "") for m in metas})

    st.markdown(f"因子库共注册 **{len(metas)}** 个因子，覆盖 {len(cats)} 个类别。")

    col_cat, col_sel = st.columns([1, 2])
    with col_cat:
        sel_cat = st.selectbox("因子类别", ["全部"] + cats, key="factor_browser_cat")
    with col_sel:
        filtered = [m for m in metas
                    if sel_cat == "全部" or m.get("category") == sel_cat]
        labels = [_factor_label(m) for m in filtered]
        sel_idx = st.selectbox("选择因子", range(len(filtered)),
                               format_func=lambda i: labels[i], key="factor_browser_sel")
    if not filtered:
        st.info("该类别下暂无因子")
        return
    meta = filtered[sel_idx]

    # ---- 因子详情 ----
    direction = "值越大越好" if meta.get("higher_is_better", True) else "值越小越好"
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("因子名称", meta.get("name", "-"))
        c2.metric("因子代码", meta.get("code", "-"))
        c3.metric("取值方向", direction)
        st.markdown(
            f"**公式**：`{meta.get('formula', '-')}`\n\n"
            f"**说明**：{meta.get('description', '-')}\n\n"
            f"**数据需求**：{', '.join(meta.get('data_requirements', [])) or '无'}\n\n"
            f"**典型范围**：[{meta.get('value_range', [-np.inf, np.inf])[0]:g}, "
            f"{meta.get('value_range', [-np.inf, np.inf])[1]:g}]"
        )

    # ---- 当前标的历史走势 ----
    st.markdown(f"**📈 {pool.get(code, code)} {meta.get('name', '')} 历史走势**")
    try:
        series = _engine().compute_factor(df, meta["code"])
        if series is None or series.dropna().empty:
            st.warning("当前标的数据不足或该因子计算失败，无法绘制走势图")
            return
        s = series.dropna()
        current_val = float(s.iloc[-1])
        c1, c2 = st.columns([3, 1])
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=s.index if not isinstance(s.index, pd.DatetimeIndex) else s.index,
                y=s.values, mode="lines", name=meta["code"],
                line=dict(color=COLOR_ACCENT, width=2),
            ))
            # 若 index 为 RangeIndex，改用 date 列
            if "date" in df.columns and len(df) == len(series):
                fig.data[0].x = pd.to_datetime(df["date"])
            fig.update_layout(
                title=f"{meta.get('name', '')} 走势（{pool.get(code, code)}）",
                height=320, margin=dict(l=10, r=10, t=42, b=10),
                yaxis_title=meta.get("code", "因子值"),
                hovermode="x unified", template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.metric("最新值", f"{current_val:.4f}")
            st.caption("数据区间同当前分析标的")
    except Exception as e:
        st.warning(f"因子计算失败：{e}")


# =========================================================================
# 子页面 2：因子分析
# =========================================================================
def _render_ic_result(result: Dict[str, Any], factor_code: str) -> None:
    """渲染 IC/IR 分析结果"""
    ic = result.get("ic_series")
    if ic is None or ic.dropna().empty:
        st.warning(result.get("summary", "IC 数据不足"))
        return

    ic_clean = ic.dropna()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("IC 均值", _fmt_num(result.get("ic_mean")))
    c2.metric("IR（IC均值/标准差）", _fmt_num(result.get("ir")))
    c3.metric("IC 胜率", _fmt_pct(result.get("ic_positive_ratio")))
    c4.metric("IC 标准差", _fmt_num(result.get("ic_std")))

    # IC 时序图
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ic_clean.index, y=ic_clean.values, mode="lines", name="IC",
        line=dict(color=COLOR_ACCENT, width=1.8),
    ))
    fig.add_hline(y=0, line_dash="dash", line_color=COLOR_NEUTRAL)
    ic_mean = float(result.get("ic_mean", 0.0))
    fig.add_hline(y=ic_mean, line_dash="dot", line_color=COLOR_UP,
                  annotation_text=f"均值 {ic_mean:+.4f}")
    fig.update_layout(
        title=f"IC 时序（{factor_code}）", height=300,
        margin=dict(l=10, r=10, t=42, b=10),
        yaxis_title="IC", hovermode="x unified", template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # IC 分布直方图
    hist = result.get("ic_histogram") or {}
    if hist and hist.get("bins"):
        bins = hist["bins"]
        counts = hist["counts"]
        # 直方图 bin 边距 → 柱形中心点
        centers = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]
        fig_hist = go.Figure(go.Bar(
            x=centers, y=counts,
            marker_color=COLOR_ACCENT, name="频数",
        ))
        # 标注分位数
        pcts = result.get("ic_percentiles") or {}
        for label, v in pcts.items():
            if v is not None and not pd.isna(v):
                fig_hist.add_vline(x=float(v), line_dash="dot",
                                   line_color=COLOR_NEUTRAL,
                                   annotation_text=f"{label} {float(v):+.4f}")
        fig_hist.update_layout(
            title=f"IC 分布（{factor_code}）", height=260,
            margin=dict(l=10, r=10, t=42, b=10),
            xaxis_title="IC", yaxis_title="频数",
            template="plotly_white", showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)
        pcts = result.get("ic_percentiles") or {}
        if pcts:
            st.caption("IC 分位数：" + " | ".join(
                f"{k} `{float(v):+.4f}`" for k, v in pcts.items()
                if v is not None and not pd.isna(v)
            ))

    # IC 衰减
    decay = result.get("ic_decay") or {}
    if decay:
        st.markdown("**IC 衰减（各持有期 IC 均值）**")
        decay_rows = []
        for k, v in decay.items():
            if v is not None and not pd.isna(v):
                decay_rows.append({"持有期（日）": int(k), "IC 均值": v})
        decay_df = pd.DataFrame(decay_rows)
        if not decay_df.empty:
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=[str(d["持有期（日）"]) for _, d in decay_df.iterrows()],
                y=[d["IC 均值"] for _, d in decay_df.iterrows()],
                marker_color=[COLOR_UP if v > 0 else COLOR_DOWN
                              for v in decay_df["IC 均值"]],
                name="IC 均值",
            ))
            fig2.update_layout(
                title="IC 衰减", height=260,
                margin=dict(l=10, r=10, t=42, b=10),
                xaxis_title="持有期（日）", yaxis_title="IC 均值",
                template="plotly_white",
            )
            st.plotly_chart(fig2, use_container_width=True)


def _render_quantile_result(result: Dict[str, Any]) -> None:
    """渲染分层回测结果"""
    if not result.get("group_curves"):
        st.warning(result.get("summary", "分层回测数据不足"))
        return

    group_curves = result["group_curves"]
    n_groups = result.get("n_groups", len(group_curves))

    # 各组净值曲线
    fig = go.Figure()
    group_colors = ["#2563eb", "#0f9d8a", "#f59e0b", "#a855f7", "#e5484d",
                    "#06b6d4", "#84cc16", "#f97316"]
    for g in range(1, n_groups + 1):
        curve = group_curves.get(g)
        if curve is None or curve.empty:
            continue
        color = group_colors[(g - 1) % len(group_colors)]
        name = "Low 组" if g == 1 else (f"Group{g}" if g != n_groups else "High 组")
        fig.add_trace(go.Scatter(
            x=curve.index, y=curve.values, mode="lines", name=name,
            line=dict(color=color, width=2 if g in (1, n_groups) else 1.4,
                      dash="solid" if g in (1, n_groups) else "solid"),
        ))
    # 多空组合
    ls = result.get("long_short_curve")
    if ls is not None and not ls.empty:
        fig.add_trace(go.Scatter(
            x=ls.index, y=ls.values, mode="lines", name="多空组合 (High-Low)",
            line=dict(color="#7c3aed", width=2, dash="dot"),
        ))
    # 基准
    bench = result.get("benchmark_curve")
    if bench is not None and not bench.empty:
        fig.add_trace(go.Scatter(
            x=bench.index, y=bench.values, mode="lines",
            name=f"基准 {result.get('benchmark_code', '')}",
            line=dict(color=COLOR_NEUTRAL, width=1.5, dash="dash"),
        ))
    fig.update_layout(
        title=f"因子 {result.get('factor_code', '')} 分层回测净值",
        height=380, margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", y=1.08, x=0),
        yaxis_title="净值", hovermode="x unified", template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    # 各组指标表
    gm = result.get("group_metrics")
    if gm is not None and not gm.empty:
        display = gm.copy()
        for col in ["total_return", "annual_return", "max_drawdown"]:
            if col in display.columns:
                display[col] = display[col].map(lambda v: _fmt_pct(v))
        if "sharpe" in display.columns:
            display["sharpe"] = display["sharpe"].map(_fmt_num)
        display = display.rename(columns={
            "group": "组号", "total_return": "累计收益", "annual_return": "年化收益",
            "sharpe": "夏普", "max_drawdown": "最大回撤",
        })
        st.markdown("**各组绩效指标**")
        st.dataframe(display, use_container_width=True, hide_index=True)

    # 多空组合指标
    ls_metrics = result.get("long_short_metrics") or {}
    if ls_metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("多空累计收益", _fmt_pct(ls_metrics.get("total_return")))
        m2.metric("多空年化收益", _fmt_pct(ls_metrics.get("annual_return")))
        m3.metric("多空夏普", _fmt_num(ls_metrics.get("sharpe")))
        m4.metric("多空最大回撤", _fmt_pct(ls_metrics.get("max_drawdown")))

    st.caption(result.get("summary", ""))


def _render_corr_result(corr: pd.DataFrame) -> None:
    """渲染因子相关性热力图"""
    if corr is None or corr.empty:
        st.warning("相关性矩阵为空")
        return
    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=[str(c) for c in corr.columns],
        y=[str(c) for c in corr.index],
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        colorbar=dict(title="相关系数"),
        text=np.round(corr.values, 2), texttemplate="%{text}",
        hovertemplate="%{y} ~ %{x}: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title="因子相关系数热力图",
        height=max(420, 40 * len(corr.columns)),
        margin=dict(l=10, r=10, t=42, b=10), template="plotly_white",
        xaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_factor_analysis(
    provider: Any, df: pd.DataFrame, code: str, pool: Dict[str, str], use_cache: bool,
) -> None:
    """因子分析：IC/IR + 分层回测 + 相关性热力图"""
    # ---- ETF 池选择 ----
    all_codes = list(pool.keys())
    default_codes = all_codes if len(all_codes) >= 3 else ["510300", "159915", "588000"]
    sel_etfs = st.multiselect(
        "选择 ETF 池（至少 3 只，用于截面分析）",
        options=all_codes or default_codes,
        default=default_codes,
        format_func=lambda c: f"{c} {pool.get(c, '')}",
        key="factor_analysis_etfs",
    )
    if len(sel_etfs) < 3:
        st.warning("请至少选择 3 只 ETF 进行截面分析")
        return

    # 数据懒加载：仅当用户点击加载 / 分析按钮时才拉取多只 ETF 数据
    dfs_key = tuple(sorted(sel_etfs))
    dfs_ready = (st.session_state.get(_SS_DF_CODES) == dfs_key
                 and bool(st.session_state.get(_SS_DFS)))
    if dfs_ready:
        st.success(f"已加载 {len(st.session_state[_SS_DFS])} 只 ETF 历史数据："
                   f"{', '.join(st.session_state[_SS_DFS].keys())}")
    else:
        st.caption("💡 点击「📥 加载 / 刷新数据」或任一分析按钮后，将自动加载多只 ETF 历史数据")

    if st.button("📥 加载 / 刷新数据", key="factor_analysis_load_btn"):
        st.session_state.pop(_SS_DFS, None)
        st.session_state.pop(_SS_DF_CODES, None)
        st.session_state.pop(_SS_ANALYSIS, None)
        st.session_state.pop(_SS_BACKTEST, None)
        st.session_state.pop(_SS_CORR, None)
        with st.spinner("正在加载多只 ETF 历史数据，请稍候 ..."):
            dfs = _load_etf_dfs(provider, sel_etfs, use_cache)
        st.session_state[_SS_DFS] = dfs
        st.session_state[_SS_DF_CODES] = dfs_key
        st.rerun()

    # ---- 因子与参数选择 ----
    metas = _factor_metas()
    labels = [_factor_label(m) for m in metas]
    sel_factor = st.selectbox("选择因子", range(len(metas)),
                              format_func=lambda i: labels[i], key="factor_analysis_factor")
    factor_code = metas[sel_factor]["code"]

    p1, p2, p3 = st.columns(3)
    with p1:
        forward_days = st.slider("前瞻期（交易日）", 1, 20, 5, key="factor_analysis_fwd")
    with p2:
        n_groups = st.slider("分层组数", 3, 8, 5, key="factor_analysis_groups")
    with p3:
        rebalance_days = st.select_slider("调仓间隔（交易日）", options=[5, 10, 20],
                                          value=5, key="factor_analysis_rb")

    b1, b2 = st.columns(2)
    with b1:
        run_ic = st.button("📊 IC/IR 分析", key="factor_analysis_ic_btn",
                           type="primary", use_container_width=True)
    with b2:
        run_bt = st.button("🧪 分层回测", key="factor_analysis_bt_btn",
                           type="primary", use_container_width=True)

    # ---- IC/IR 分析 ----
    if run_ic:
        with st.spinner(f"正在加载数据并计算因子 {factor_code} 的 IC/IR ..."):
            dfs = _get_cached_dfs(provider, sel_etfs, use_cache)
            if len(dfs) < 3:
                st.error(f"仅有 {len(dfs)} 只 ETF 数据可用（其余获取失败），无法进行截面分析")
            else:
                try:
                    result = ic_ir_analysis(dfs, factor_code, forward_days=forward_days)
                    st.session_state[_SS_ANALYSIS] = {
                        "factor": factor_code, "forward": forward_days, "result": result,
                    }
                except Exception as e:
                    st.error(f"IC/IR 分析失败：{e}")
                    st.session_state.pop(_SS_ANALYSIS, None)

    analysis = st.session_state.get(_SS_ANALYSIS)
    if analysis and analysis.get("factor") == factor_code:
        st.divider()
        _render_ic_result(analysis["result"], factor_code)

    # ---- 分层回测 ----
    if run_bt:
        with st.spinner(f"正在加载数据并对因子 {factor_code} 做分层回测 ..."):
            dfs = _get_cached_dfs(provider, sel_etfs, use_cache)
            if len(dfs) < 3:
                st.error(f"仅有 {len(dfs)} 只 ETF 数据可用（其余获取失败），无法进行截面分析")
            else:
                try:
                    bench_code = code if code in dfs else (list(dfs.keys())[0])
                    result = factor_quantile_backtest(
                        dfs, factor_code, n_groups=n_groups,
                        rebalance_days=rebalance_days, benchmark_code=bench_code,
                    )
                    st.session_state[_SS_BACKTEST] = {
                        "factor": factor_code, "result": result,
                    }
                except Exception as e:
                    st.error(f"分层回测失败：{e}")
                    st.session_state.pop(_SS_BACKTEST, None)

    backtest = st.session_state.get(_SS_BACKTEST)
    if backtest and backtest.get("factor") == factor_code:
        st.divider()
        _render_quantile_result(backtest["result"])

    # ---- 因子相关性热力图 ----
    st.divider()
    st.markdown("#### 🔗 多因子相关性热力图")
    corr_labels = [_factor_label(m) for m in metas]
    corr_codes = [m["code"] for m in metas]
    # 默认选核心因子中存在的
    default_corr = [c for c in DEFAULT_FACTORS if c in corr_codes][:6]
    sel_corr = st.multiselect(
        "选择因子（2 个以上）", corr_labels, default=[corr_labels[corr_codes.index(c)] for c in default_corr],
        key="factor_analysis_corr_factors",
    )
    sel_corr_codes = [corr_codes[corr_labels.index(l)] for l in sel_corr]
    if st.button("🎨 绘制热力图", key="factor_analysis_corr_btn", use_container_width=True):
        if len(sel_corr_codes) < 2:
            st.warning("请至少选择 2 个因子")
        else:
            with st.spinner("正在加载数据并计算因子相关性矩阵 ..."):
                dfs = _get_cached_dfs(provider, sel_etfs, use_cache)
                if len(dfs) < 2:
                    st.error(f"仅有 {len(dfs)} 只 ETF 数据可用，无法计算相关性")
                else:
                    try:
                        # 用多日截面合并样本：近 100 个交易日每 5 日采样一次截面拼装
                        frames = []
                        dates_all = None
                        for d in dfs.values():
                            if "date" in d.columns:
                                dd = pd.to_datetime(d["date"])
                                dates_all = dd if dates_all is None else dates_all.union(dd)
                        if dates_all is None or len(dates_all) < 20:
                            cross = _engine().compute_cross_section(dfs, sel_corr_codes)
                        else:
                            sample_dates = dates_all[-100:][::5]
                            frames = []
                            for dt in sample_dates:
                                try:
                                    cross_tmp = _engine().compute_cross_section(
                                        dfs, sel_corr_codes, date=str(dt.date())
                                    )
                                except Exception as e:
                                    logger.warning(f"截面因子计算失败 {str(dt.date())}: {e}")
                                    continue
                                if cross_tmp is not None and not cross_tmp.empty:
                                    cross_tmp = cross_tmp.copy()
                                    cross_tmp["_date"] = str(dt.date())
                                    frames.append(cross_tmp)
                            if frames:
                                pooled = pd.concat(frames)
                                cross = pooled.drop(columns="_date")
                            else:
                                cross = _engine().compute_cross_section(dfs, sel_corr_codes)
                        corr = factor_correlation(cross, method="spearman")
                        st.session_state[_SS_CORR] = {"corr": corr, "n_samples": len(cross)}
                    except Exception as e:
                        st.error(f"相关性分析失败：{e}")
                        st.session_state.pop(_SS_CORR, None)

    corr_cache = st.session_state.get(_SS_CORR)
    if corr_cache:
        st.caption(f"样本：{corr_cache.get('n_samples', 0)} 条（多日截面合并）")
        _render_corr_result(corr_cache["corr"])


# =========================================================================
# 子页面 3：多因子选股
# =========================================================================
def _compute_weights(factor_codes: List[str], wmode: str,
                     dfs: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    """按权重配置模式计算因子权重"""
    try:
        if wmode == "等权":
            return equal_weights(factor_codes)
        if wmode == "风险平价":
            cross = _engine().compute_cross_section(dfs, factor_codes)
            if cross is None or cross.empty or len(cross) < 2:
                return equal_weights(factor_codes)
            w = risk_parity_weights(cross)
            return w if w else equal_weights(factor_codes)
        # 自定义
        raw = {f: float(st.session_state.get(f"factor_custom_w_{f}", 1.0))
               for f in factor_codes}
        return custom_weights(factor_codes, raw)
    except Exception as e:
        logger.warning(f"权重计算失败，回退到等权: {e}")
        return equal_weights(factor_codes)


def _render_select_result(sel: Dict[str, Any], factor_codes: List[str],
                          pool: Dict[str, str], top_n: int) -> None:
    """渲染选股结果：排名表 + 雷达图"""
    det = sel.get("detailed")
    top = sel.get("top")
    if det is None or det.empty:
        st.warning("选股数据不足，无法生成排名与雷达图")
        return

    # ---- ETF 排名表（带各因子得分） ----
    rows: List[Dict[str, Any]] = []
    ranked = det.sort_values("total_score", ascending=False).head(top_n)
    for i, (ec, row) in enumerate(ranked.iterrows(), start=1):
        entry: Dict[str, Any] = {"排名": i, "ETF": f"{ec} {pool.get(str(ec), '')}",
                                 "综合得分": round(float(row.get("total_score", 0)), 4)}
        for f in factor_codes:
            if f in row.index:
                entry[f"因子·{f}"] = round(float(row.get(f, 0)), 3)
        rows.append(entry)
    st.markdown("**🏆 ETF 因子打分排名（Top N）**")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if top is not None and not top.empty:
        st.caption("得分集中度：Top N 得分绝对值之和占全部 ETF 的比例（cum_ratio）")

    # ---- 雷达图 ----
    radar = radar_chart_data(det, top_n=top_n)
    if radar:
        st.markdown("**📡 Top N 因子画像雷达图**")
        factor_names = list(next(iter(radar.values())).keys())
        fig = go.Figure()
        colors = ["#2563eb", "#e5484d", "#0f9d8a", "#f59e0b", "#a8557f", "#06b6d4"]
        for i, (ec, scores) in enumerate(radar.items()):
            theta = list(scores.keys()) + [list(scores.keys())[0]]
            r = list(scores.values()) + [list(scores.values())[0]]
            fig.add_trace(go.Scatterpolar(
                r=r, theta=theta, fill="toself",
                name=f"{ec} {pool.get(str(ec), '')}",
                line=dict(color=colors[i % len(colors)], width=2),
                opacity=0.35,
            ))
        fig.update_layout(
            title="Top N 因子雷达图", height=460,
            margin=dict(l=40, r=40, t=42, b=20),
            legend=dict(orientation="h", y=1.08, x=0),
            polar=dict(radialaxis=dict(visible=True, range=[-3, 3])),
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("雷达图显示的是标准化后的因子得分（Z-Score，方向已调整）")


def _render_select_backtest(sel_bt: Dict[str, Any]) -> None:
    """渲染选股回测结果：净值曲线 + 指标表"""
    net = sel_bt.get("net_curve")
    if net is None or net.empty:
        st.warning(sel_bt.get("summary", "选股回测数据不足"))
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=net.index, y=net.values, mode="lines", name="选股策略",
        line=dict(color=COLOR_ACCENT, width=2),
    ))
    bench = sel_bt.get("benchmark_curve")
    if bench is not None and not bench.empty:
        fig.add_trace(go.Scatter(
            x=bench.index, y=bench.values, mode="lines",
            name=f"基准 {sel_bt.get('benchmark_code', '')}",
            line=dict(color=COLOR_NEUTRAL, width=1.5, dash="dash"),
        ))
    fig.update_layout(
        title="多因子选股回测净值（策略 vs 基准）", height=360,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", y=1.08, x=0),
        yaxis_title="净值", hovermode="x unified", template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    m = sel_bt.get("metrics") or {}
    bm = sel_bt.get("benchmark_metrics") or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("策略累计收益", _fmt_pct(m.get("total_return")))
    c2.metric("策略年化收益", _fmt_pct(m.get("annualized")))
    c3.metric("策略夏普", _fmt_num(m.get("sharpe")))
    c4.metric("策略最大回撤", _fmt_pct(m.get("max_drawdown")))

    rows = [
        {"指标": "策略累计收益", "数值": _fmt_pct(m.get("total_return"))},
        {"指标": "策略年化收益", "数值": _fmt_pct(m.get("annualized"))},
        {"指标": "策略夏普", "数值": _fmt_num(m.get("sharpe"))},
        {"指标": "策略最大回撤", "数值": _fmt_pct(m.get("max_drawdown"))},
        {"指标": "策略波动率", "数值": _fmt_num(m.get("volatility"))},
        {"指标": "策略换手率", "数值": f"{m.get('turnover', 0):.2f}x"},
        {"指标": f"基准 {sel_bt.get('benchmark_code', '')} 累计收益", "数值": _fmt_pct(bm.get("total_return"))},
        {"指标": f"基准 {sel_bt.get('benchmark_code', '')} 夏普", "数值": _fmt_num(bm.get("sharpe"))},
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(sel_bt.get("summary", ""))


def _render_multi_factor(
    provider: Any, df: pd.DataFrame, code: str, pool: Dict[str, str], use_cache: bool,
) -> None:
    """多因子选股：打分排名 + 雷达图 + 一键回测"""
    # ---- ETF 池 ----
    all_codes = list(pool.keys())
    default_codes = all_codes if len(all_codes) >= 3 else ["510300", "159915", "588000"]
    sel_etfs = st.multiselect(
        "选择 ETF 池（至少 3 只）", options=all_codes or default_codes,
        default=default_codes,
        format_func=lambda c: f"{c} {pool.get(c, '')}",
        key="factor_select_etfs",
    )
    if len(sel_etfs) < 3:
        st.warning("请至少选择 3 只 ETF")
        return

    # 数据懒加载：仅当用户点击加载 / 选股 / 回测按钮时才拉取多只 ETF 数据
    dfs_key = tuple(sorted(sel_etfs))
    dfs_ready = (st.session_state.get(_SS_DF_CODES) == dfs_key
                 and bool(st.session_state.get(_SS_DFS)))
    if dfs_ready:
        st.success(f"已加载 {len(st.session_state[_SS_DFS])} 只 ETF 历史数据")
    else:
        st.caption("💡 点击「📥 加载 / 刷新数据」或「开始选股 / 一键回测」后，将自动加载多只 ETF 历史数据")

    if st.button("📥 加载 / 刷新数据", key="factor_select_load_btn"):
        st.session_state.pop(_SS_DFS, None)
        st.session_state.pop(_SS_DF_CODES, None)
        st.session_state.pop(_SS_SELECT, None)
        st.session_state.pop(_SS_SELECT_BT, None)
        with st.spinner("正在加载多只 ETF 历史数据，请稍候 ..."):
            dfs = _load_etf_dfs(provider, sel_etfs, use_cache)
        st.session_state[_SS_DFS] = dfs
        st.session_state[_SS_DF_CODES] = dfs_key
        st.rerun()

    # ---- 因子集合 ----
    metas = _factor_metas()
    all_codes_f = [m["code"] for m in metas]
    labels_f = [_factor_label(m) for m in metas]
    default_fs = [c for c in DEFAULT_FACTORS if c in all_codes_f]
    sel_fs = st.multiselect(
        "选择因子集合", labels_f,
        default=[labels_f[all_codes_f.index(c)] for c in default_fs],
        key="factor_select_factors",
    )
    factor_codes = [all_codes_f[labels_f.index(l)] for l in sel_fs]
    if len(factor_codes) < 2:
        st.warning("请至少选择 2 个因子")
        return

    # ---- 权重配置 ----
    wmode = st.radio(
        "权重配置", ["等权", "风险平价", "自定义"], horizontal=True,
        key="factor_select_wmode",
        help="等权：各因子权重相同；风险平价：按因子协方差分配权重；自定义：手动输入",
    )
    if wmode == "自定义":
        with st.container(border=True):
            st.markdown("**自定义因子权重**（自动归一化，可输入 0 剔除因子）")
            w_cols = st.columns(min(3, len(factor_codes)))
            for i, f in enumerate(factor_codes):
                with w_cols[i % len(w_cols)]:
                    st.number_input(f"权重·{f}", min_value=0.0, value=1.0,
                                    step=0.1, key=f"factor_custom_w_{f}")

    # ---- 选股参数 ----
    p1, p2 = st.columns(2)
    with p1:
        top_n = st.slider("Top N", 1, 5, min(3, len(sel_etfs)),
                          key="factor_select_topn")
    with p2:
        rebalance_days = st.select_slider("调仓频率（交易日）", options=[5, 10, 20],
                                          value=5, key="factor_select_rb")

    b1, b2 = st.columns(2)
    with b1:
        run_select = st.button("🎯 开始选股", key="factor_select_run",
                               type="primary", use_container_width=True)
    with b2:
        run_bt = st.button("📈 一键回测", key="factor_select_bt",
                           type="primary", use_container_width=True)

    # ---- 选股 ----
    if run_select:
        with st.spinner("正在加载数据并计算多因子得分 ..."):
            dfs = _get_cached_dfs(provider, sel_etfs, use_cache)
            if len(dfs) < 3:
                st.error(f"仅有 {len(dfs)} 只 ETF 数据可用，无法选股")
            else:
                try:
                    cross = _engine().compute_cross_section(dfs, factor_codes)
                    if cross is None or cross.empty:
                        raise ValueError("截面因子矩阵为空")
                    weights = _compute_weights(factor_codes, wmode, dfs)
                    detailed = score_factors_detailed(cross, weights=weights, method="zscore")
                    scores = score_factors(cross, weights=weights, method="zscore")
                    top = select_top_n(scores, top_n=top_n)
                    st.session_state[_SS_SELECT] = {
                        "detailed": detailed, "top": top, "weights": weights,
                    }
                except Exception as e:
                    st.error(f"选股失败：{e}")
                    st.session_state.pop(_SS_SELECT, None)

    sel = st.session_state.get(_SS_SELECT)
    if sel:
        st.divider()
        with st.container(border=True):
            st.markdown("**⚖️ 因子权重**")
            w = sel.get("weights") or {}
            if w:
                wcols = st.columns(min(4, len(w)))
                for i, (fk, fv) in enumerate(w.items()):
                    with wcols[i % len(wcols)]:
                        st.metric(fk, f"{fv:.2%}")
        _render_select_result(sel, factor_codes, pool, top_n)

    # ---- 一键回测 ----
    if run_bt:
        with st.spinner("正在加载数据并执行多因子选股回测 ..."):
            dfs = _get_cached_dfs(provider, sel_etfs, use_cache)
            if len(dfs) < 3:
                st.error(f"仅有 {len(dfs)} 只 ETF 数据可用，无法回测")
            else:
                try:
                    bench_code = code if code in dfs else (list(dfs.keys())[0])
                    weights = _compute_weights(factor_codes, wmode, dfs)
                    result = factor_selection_backtest(
                        dfs, factor_codes, weights=weights, top_n=top_n,
                        rebalance_days=rebalance_days, benchmark_code=bench_code,
                    )
                    st.session_state[_SS_SELECT_BT] = result
                except Exception as e:
                    st.error(f"选股回测失败：{e}")
                    st.session_state.pop(_SS_SELECT_BT, None)

    sel_bt = st.session_state.get(_SS_SELECT_BT)
    if sel_bt:
        st.divider()
        _render_select_backtest(sel_bt)


# =========================================================================
# 渲染入口
# =========================================================================
def render_factor_tab(
    provider: Any,
    df: pd.DataFrame,
    code: str,
    pool: Dict[str, str],
    use_cache: bool,
) -> None:
    """渲染「🧬 因子分析」Tab

    Parameters
    ----------
    provider : ETFDataProvider
        数据提供者（用于加载多只 ETF 历史数据）。
    df : DataFrame
        当前分析标的的历史数据。
    code : str
        当前分析标的代码。
    pool : dict[str, str]
        ETF 池 {代码: 名称}。
    use_cache : bool
        是否启用缓存。
    """
    st.markdown("#### 🧬 因子分析")
    st.caption("因子库浏览 → 单因子 IC/IR 与分层回测 → 多因子打分选股，一站式因子研究工具")

    sub_page = st.radio(
        "选择功能",
        ["📚 因子库浏览", "📊 因子分析", "🎯 多因子选股"],
        horizontal=True, key="factor_tab_page",
    )

    if sub_page == "📚 因子库浏览":
        _render_factor_browser(df, code, pool)
    elif sub_page == "📊 因子分析":
        _render_factor_analysis(provider, df, code, pool, use_cache)
    else:
        _render_multi_factor(provider, df, code, pool, use_cache)
