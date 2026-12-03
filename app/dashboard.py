"""ETF 强化学习交易系统 - 量化策略驾驶舱 (UI v2)

将原本的脚本工具升级为具有金融科技感的「ETF 量化策略驾驶舱」。

设计规范
--------
1. **布局**：侧边栏控制（多选/周期/参数/训练按钮组/状态灯） + 主区域展示
2. **视觉**：亮色主题（象牙白背景 #fafbfc + 金融蓝强调 #1f6feb）+ 等宽数字字体 + 涨红跌绿
3. **图表**：Plotly K线（含成交量副图 + rangeselector/rangeslider）+ 买卖信号（黄▲/紫▼）
4. **交互**：streamlit-autorefresh 每 5s 刷新实时行情；spinner 动画；表格排序与盈亏着色

启动
----
    cd etf_rl_trading
    streamlit run app/dashboard.py
"""
import os
import sys
import json
import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler as PDStyler
import plotly.graph_objects as go
import plotly.colors
from plotly.subplots import make_subplots
import streamlit as st

# 将项目根目录加入 sys.path，确保 streamlit run 时能导入项目模块
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from data.data_loader import ETFDataProvider
from config.settings import get_settings
from agents.env import ETFTradingEnv, make_synthetic_df
from agents.model import train_agent, load_agent, rl_policy, is_available as sb3_available
from analysis.patterns import detect_patterns, patterns_summary
from analysis.multi_timeframe import multi_timeframe_analysis, mtf_summary
from analysis.fund_flow import (
    fund_flow_summary,
    composite_score,
    ff_summary,
    score_summary,
    WEIGHTS as FF_WEIGHTS,
)
from analysis.support_resistance import find_support_resistance, levels_summary
from analysis.risk_manager import (
    risk_plan, format_risk_plan, kelly_position, scaling_plan, trailing_stop, risk_alert,
    portfolio_var, stress_test, monte_carlo_simulation, atr_position_sizing,
)
from analysis.ai_report import generate_report, format_report
from analysis.performance import performance_summary, monthly_stats
from analysis.alerts import scan_alerts, summarize_alerts, AlertConfig, LEVEL_META
from analysis.comparative import (
    multi_compare,
    returns_matrix,
    compare_summary,
    mansfield_rs,
    rs_momentum,
    risk_return_scatter,
    correlation_matrix,
    rs_trend_matrix,
)
from strategies.backtest import (
    run_backtest,
    compare_strategies,
    buy_hold_policy,
    ma_cross_policy,
    make_rsi_policy,
)
# 网格交易策略
from strategies.grid import (
    generate_grid,
    generate_grid_from_sr,
    run_grid_backtest,
    grid_summary,
    buy_hold_return,
)
# ETF 轮动策略引擎
from strategies.rotation import (
    calculate_factor_scores,
    select_top_n,
    run_rotation_backtest,
    rotation_summary,
    optimize_weights,
    walk_forward_validation,
    filter_by_correlation,
    compute_benchmark_comparison,
    markowitz_optimize,
    strategy_decay_analysis,
    factor_correlation_monitor,
    multi_period_resonance,
    detect_market_state,
    BENCHMARK_ETFS,
    FACTOR_LABELS as ROT_FACTOR_LABELS,
)
# ETF 折溢价监控 & 套利
from analysis.arbitrage import (
    fetch_etf_premium,
    fetch_etf_pool_premium,
    estimate_arbitrage,
    arbitrage_summary,
    format_premium_table,
)
# 板块轮动 & 热力图（rotation_summary 与 strategies.rotation 重名，此处别名避免遮蔽）
from analysis.sector_heatmap import (
    fetch_sector_data,
    sector_rankings,
    market_breadth,
    rotation_summary as sector_rotation_summary,
    format_sector_table,
)
# 组合优化器
from analysis.portfolio import (
    mean_variance_optimize,
    risk_parity_optimize,
    black_litterman_optimize,
    max_diversification_optimize,
    compare_optimization_methods,
    compute_returns,
)
# 策略归因分析
from analysis.attribution import (
    brinson_attribution,
    return_decomposition,
    time_attribution,
)
# 模拟盘交易
from trading.paper import PaperTrader
# 消息推送
from trading.notifications import NotificationManager
# 策略参数寻优
from analysis.strategy_optimizer import (
    optimize_rl_strategy,
    optimize_rotation_strategy,
    optimize_grid_strategy,
    optimize_rule_strategy,
    compare_optimizers,
)
# 券商实盘
from trading.broker import (
    create_broker,
    OrderDirection,
    OrderType,
    RiskGate,
    SignalExecutor,
)
# AI 策略生成 & 因子分析 Tab（独立渲染模块，保持本文件最小侵入）
from app.tabs_ai_strategy import render_ai_strategy_tab
from app.tabs_factor import render_factor_tab

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dashboard")


# =========================================================================
# 全局常量：ETF 池 / 主题色
# =========================================================================
ETF_POOL: Dict[str, str] = {
    "510300": "沪深300ETF",
    "159915": "创业板ETF",
    "512880": "证券ETF",
    "510500": "中证500ETF",
    "588000": "科创50ETF",
    "512760": "半导体ETF",
}

# =========================================================================
# 板块 → ETF 映射表（板块联动推荐）
# 结构：关键词 → [(ETF代码, ETF名称), ...]，匹配板块名称时按关键词包含关系命中。
# 覆盖主要行业/主题板块，代码均为真实场内 ETF。
# =========================================================================
SECTOR_ETF_MAP: Dict[str, List[Tuple[str, str]]] = {
    "半导体": [("512760", "半导体ETF"), ("512480", "半导体ETF联接")],
    "芯片": [("159813", "芯片ETF"), ("512760", "半导体ETF")],
    "证券": [("512880", "证券ETF"), ("512000", "券商ETF")],
    "银行": [("512800", "银行ETF")],
    "保险": [("512070", "非银金融ETF")],
    "军工": [("512660", "军工ETF"), ("512710", "国防军工ETF")],
    "国防": [("512710", "国防军工ETF")],
    "新能源": [("515030", "新能源车ETF"), ("516160", "新能源ETF")],
    "电池": [("159755", "电池ETF")],
    "光伏": [("515790", "光伏ETF")],
    "医药": [("512010", "医药ETF"), ("159929", "医药ETF")],
    "医疗": [("512170", "医疗ETF")],
    "白酒": [("512690", "酒ETF")],
    "消费": [("159928", "消费ETF"), ("515170", "食品饮料ETF")],
    "食品": [("515170", "食品饮料ETF")],
    "汽车": [("516110", "汽车ETF")],
    "房地产": [("512200", "房地产ETF")],
    "地产": [("512200", "房地产ETF")],
    "煤炭": [("515220", "煤炭ETF")],
    "钢铁": [("515210", "钢铁ETF")],
    "有色": [("512400", "有色金属ETF")],
    "黄金": [("518880", "黄金ETF")],
    "化工": [("516020", "化工ETF")],
    "计算机": [("512720", "计算机ETF")],
    "软件": [("159852", "软件ETF")],
    "通信": [("515880", "通信ETF")],
    "传媒": [("512980", "传媒ETF")],
    "游戏": [("516010", "游戏ETF")],
    "人工智能": [("159819", "人工智能ETF")],
    "AI": [("159819", "人工智能ETF")],
    "机器人": [("562500", "机器人ETF")],
    "农业": [("159825", "农业ETF")],
    "养殖": [("159865", "养殖ETF")],
    "电力": [("561560", "电力ETF"), ("159611", "电力ETF")],
    "基建": [("516950", "基建ETF")],
    "红利": [("515080", "中证红利ETF"), ("512890", "红利低波ETF")],
    "恒生": [("159920", "恒生ETF")],
    "港股": [("513050", "中概互联网ETF")],
    "互联网": [("513050", "中概互联网ETF")],
    "纳指": [("513100", "纳指ETF")],
    "标普": [("513500", "标普500ETF")],
}


def recommend_etfs_for_sector(sector_name: str, max_n: int = 3) -> List[Tuple[str, str]]:
    """根据板块名称推荐对应 ETF

    Parameters
    ----------
    sector_name : str
        板块名称（新浪/同花顺板块名）。
    max_n : int, default 3
        单个板块最多推荐的 ETF 数量。

    Returns
    -------
    list[(code, name)]
        推荐的 ETF 代码与名称列表（去重，最多 max_n 个）。
    """
    result: List[Tuple[str, str]] = []
    for keyword, etfs in SECTOR_ETF_MAP.items():
        # 板块名包含关键词即命中（如「半导体及元件」命中「半导体」）
        if keyword in sector_name:
            for e in etfs:
                if e not in result:
                    result.append(e)
    return result[:max_n]


def add_sector_etf_to_pool(code: str, name: str) -> None:
    """将板块推荐的 ETF 一键加入左侧轮动池（多选框）

    通过 st.button 的 on_click 回调调用：回调在脚本 rerun 之前执行，
    此时修改其他 widget 的 session_state 值安全且会生效。

    Parameters
    ----------
    code : str
        ETF 代码（6 位数字）。
    name : str
        ETF 名称，用于提示消息。
    """
    # 1) 确保代码进入可选池：预设池没有则追加到自定义代码列表
    custom = st.session_state.setdefault("custom_etf_codes", [])
    if code not in custom and code not in ETF_POOL:
        custom.append(code)
    # 2) 更新多选框选中值（在原有选择基础上追加）
    cur = list(st.session_state.get("etf_multiselect", ["510300"]))
    if code not in cur:
        cur.append(code)
    st.session_state["etf_multiselect"] = cur
    # 3) 记录成功消息，rerun 后由板块 Tab 顶部展示
    st.session_state["sector_etf_msg"] = {
        "type": "success",
        "text": f"✅ 已将 **{name}**（{code}）加入轮动池，可查看顶部行情卡片",
    }

# 主题色（简约风 —— 纯白画布 + 墨黑文字 + 单点强调蓝）
# 设计原则：克制用色、细边框、充足留白、信息层级靠字号与字重区分
COLOR_BG = "#ffffff"          # 主背景（纯白）
COLOR_CARD = "#ffffff"        # 卡片背景（纯白）
COLOR_BORDER = "#ececec"      # 极淡边框（近不可见，仅作分隔）
COLOR_TEXT = "#18181b"        # 主文字（墨黑）
COLOR_TEXT_MUTED = "#8a8a93"  # 辅助文字（中性灰）
COLOR_ACCENT = "#2563eb"      # 强调蓝（唯一点缀色）
COLOR_ACCENT_HOVER = "#1d4ed8"
COLOR_UP = "#e5484d"          # 涨红（保留 A 股习惯）
COLOR_DOWN = "#0f9d8a"        # 跌绿
COLOR_BUY = "#d97706"         # 买入信号：琥珀
COLOR_SELL = "#7c3aed"        # 卖出信号：紫
COLOR_MA5 = "#f59e0b"
COLOR_MA20 = "#3b82f6"
COLOR_RSI = "#a855f7"
COLOR_NEUTRAL = "#9ca3af"

# 时间周期选项
PERIOD_OPTIONS = {
    "日线": ("daily", "1d"),
    "5分钟": ("5min", "5m"),
    "1分钟": ("1min", "1m"),
}

# 模型持久化目录
MODELS_DIR = os.path.join(_PROJECT_ROOT, "models")
MODELS_INDEX = os.path.join(MODELS_DIR, "index.json")


# =========================================================================
# 模型持久化辅助函数
# =========================================================================
def load_models_index() -> List[Dict[str, Any]]:
    """读取模型索引文件（不存在时返回空列表）"""
    if not os.path.exists(MODELS_INDEX):
        return []
    try:
        with open(MODELS_INDEX, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"模型索引读取失败: {e}")
        return []


def save_models_index(records: List[Dict[str, Any]]) -> None:
    """写回模型索引文件"""
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(MODELS_INDEX, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def add_model_record(model_path: str, algo: str, code: str, window: int,
                     timesteps: int, n_rows: int) -> None:
    """新增一条模型记录（训练成功后调用）"""
    records = load_models_index()
    # 去重：同一路径只保留一条
    records = [r for r in records if r.get("path") != model_path]
    records.append({
        "path": model_path,
        "algo": algo,
        "code": code,
        "window": window,
        "timesteps": timesteps,
        "n_rows": n_rows,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    # 按时间倒序（最新在前）
    records.sort(key=lambda r: r.get("ts", ""), reverse=True)
    save_models_index(records)


def delete_model_record(model_path: str) -> None:
    """删除模型文件及其索引记录"""
    records = load_models_index()
    records = [r for r in records if r.get("path") != model_path]
    save_models_index(records)
    # 删除 .zip 文件（load_agent 的 path 不含后缀，实际文件是 path + .zip）
    for candidate in (model_path, model_path + ".zip"):
        if os.path.exists(candidate):
            try:
                os.remove(candidate)
            except Exception as e:
                logger.warning(f"删除模型文件失败: {candidate}: {e}")


# =========================================================================
# 页面配置（必须在所有 st 命令之前）
# =========================================================================
st.set_page_config(
    page_title="ETF 量化策略驾驶舱",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================================
# CSS：深色主题 + 等宽数字字体 + 卡片样式 + 状态灯
# =========================================================================
st.markdown(f"""
<style>
    /* =============================================================
       简约主题 —— 纯白画布 + 墨黑文字 + 单点强调蓝
       设计原则：克制用色、细边框、充足留白、层级靠字号与字重
       ============================================================= */

    /* ---- 全局排版 ---- */
    html, body, .stApp {{
        background-color: {COLOR_BG};
        color: {COLOR_TEXT};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
                     "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
        font-size: 14px;
        line-height: 1.6;
    }}
    /* 数字等宽：所有数字统一宽度，数据列更整齐（简约细节） */
    .stApp {{
        font-feature-settings: "tnum";
    }}

    /* ---- 隐藏 Streamlit 顶部 toolbar，营造沉浸感 ---- */
    header.stAppHeader, [data-testid="stHeader"] {{
        display: none !important;
    }}
    .block-container {{
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 100% !important;
    }}

    /* ---- 标题层级：减重、留白 ---- */
    h1 {{ color: {COLOR_TEXT} !important; font-weight: 600; font-size: 1.6rem; letter-spacing: -0.4px; }}
    h2 {{ color: {COLOR_TEXT} !important; font-weight: 600; font-size: 1.25rem; letter-spacing: -0.2px; }}
    h3 {{ color: {COLOR_TEXT} !important; font-weight: 500; font-size: 1.02rem; }}
    h4 {{ color: {COLOR_TEXT} !important; font-weight: 600; font-size: 0.95rem; letter-spacing: -0.1px; }}
    .stApp label, .stApp p, .stApp span, .stApp div {{ color: {COLOR_TEXT}; }}

    /* ---- 侧边栏：纯白、细右框线 ---- */
    [data-testid="stSidebar"] {{
        background-color: #ffffff;
        border-right: 1px solid {COLOR_BORDER};
    }}
    [data-testid="stSidebar"] > div:first-child {{ padding-top: 1.5rem !important; }}
    [data-testid="stSidebar"] * {{ color: {COLOR_TEXT}; }}
    [data-testid="stSidebar"] h3 {{
        color: {COLOR_TEXT_MUTED} !important;
        text-transform: uppercase;
        font-size: 0.68rem !important;
        letter-spacing: 0.9px;
        font-weight: 600 !important;
    }}

    /* ---- Tab 标签：下划线极简风 ---- */
    [data-testid="stTabs"] [data-baseweb="tab-list"] {{
        gap: 2px;
        border-bottom: 1px solid {COLOR_BORDER};
        margin-bottom: 1.25rem;
    }}
    [data-baseweb="tab"] {{
        background-color: transparent !important;
        color: {COLOR_TEXT_MUTED} !important;
        font-size: 0.9rem !important;
        font-weight: 500;
        padding: 9px 16px;
        border-radius: 0 !important;
        transition: color 0.15s ease;
    }}
    [data-baseweb="tab"]:hover {{
        color: {COLOR_TEXT} !important;
        background-color: #fafafa !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
        color: {COLOR_ACCENT} !important;
        box-shadow: inset 0 -2px 0 {COLOR_ACCENT} !important;
    }}

    /* ---- 分割线 ---- */
    hr {{ border-color: {COLOR_BORDER} !important; margin: 1.5rem 0; }}

    /* ---- 隐藏原生 metric（已改用自定义 KPI 卡片）---- */
    [data-testid="stMetric"] {{ display: none; }}

    /* ---- 表格：极简细线 ---- */
    .dataframe, .dataframe th, .dataframe td {{
        font-family: "SF Mono", "Cascadia Code", Consolas, "JetBrains Mono", monospace !important;
        font-size: 0.85rem !important;
        color: {COLOR_TEXT} !important;
        background-color: #ffffff !important;
    }}
    .dataframe {{ border: 1px solid {COLOR_BORDER} !important; border-radius: 6px; overflow: hidden; }}
    .dataframe th {{
        background-color: #fafafa !important;
        color: {COLOR_TEXT_MUTED} !important;
        font-weight: 500 !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.3px;
        border-bottom: 1px solid {COLOR_BORDER} !important;
        text-transform: none;
    }}
    .dataframe td {{ border-top: 1px solid {COLOR_BORDER} !important; padding: 8px 12px !important; }}
    .dataframe tbody tr:hover {{ background-color: #fafafa !important; }}

    /* ---- 按钮：白底细边框（素净）---- */
    .stButton > button {{
        border-radius: 6px;
        font-weight: 500;
        transition: all 0.15s ease;
        border: 1px solid {COLOR_BORDER};
        background-color: #ffffff;
        color: {COLOR_TEXT};
    }}
    .stButton > button:hover {{
        border-color: {COLOR_ACCENT};
        color: {COLOR_ACCENT};
        background-color: #fafafa;
    }}
    /* 主按钮（type="primary"）：唯一点缀色 */
    .stButton > button[kind="primary"] {{
        background-color: {COLOR_ACCENT};
        color: #ffffff;
        border-color: {COLOR_ACCENT};
    }}
    .stButton > button[kind="primary"]:hover {{
        background-color: {COLOR_ACCENT_HOVER};
        border-color: {COLOR_ACCENT_HOVER};
        color: #ffffff;
    }}

    /* ---- 输入控件 ---- */
    .stTextInput input, .stNumberInput input, .stDateInput input {{
        background-color: #ffffff !important;
        border: 1px solid {COLOR_BORDER} !important;
        border-radius: 6px !important;
        color: {COLOR_TEXT} !important;
    }}
    .stTextInput input:focus, .stNumberInput input:focus, .stDateInput input:focus {{
        border-color: {COLOR_ACCENT} !important;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.08) !important;
    }}

    /* ---- 滑块 ---- */
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div {{
        background-color: {COLOR_BORDER} !important;
    }}
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] > div > div:nth-child(2) {{
        background-color: {COLOR_ACCENT} !important;
    }}

    /* ---- 下拉/多选/单选 ---- */
    [data-baseweb="select"] > div {{
        background-color: #ffffff !important;
        border-color: {COLOR_BORDER} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stRadio"] label {{
        background-color: #ffffff;
        border-radius: 6px;
        padding: 6px 12px;
        border: 1px solid {COLOR_BORDER};
        margin-right: 4px;
    }}

    /* ---- checkbox 标签 ---- */
    .stCheckbox label {{ color: {COLOR_TEXT} !important; }}

    /* ---- 提示框（stAlert）：留白 + 淡底 ---- */
    .stAlert {{
        background-color: #fafafa !important;
        border-radius: 6px !important;
        border-left-width: 3px !important;
        color: {COLOR_TEXT} !important;
    }}
    div[data-testid="stNotification"] {{
        background-color: #ffffff !important;
        border: 1px solid {COLOR_BORDER} !important;
        color: {COLOR_TEXT} !important;
    }}

    /* ---- 状态指示灯 ---- */
    .status-dot {{
        display: inline-block; width: 8px; height: 8px;
        border-radius: 50%; margin-right: 6px; vertical-align: middle;
    }}
    .status-running {{
        background-color: #16a34a;
        animation: pulse 2s infinite;
    }}
    .status-idle {{ background-color: {COLOR_NEUTRAL}; }}
    @keyframes pulse {{
        0%,100% {{ opacity: 1; transform: scale(1); }}
        50% {{ opacity: 0.55; transform: scale(0.85); }}
    }}

    /* ---- 标签徽章 ---- */
    .badge {{
        display: inline-block; padding: 2px 8px; border-radius: 4px;
        font-size: 0.7rem; font-weight: 500; margin-right: 4px;
        font-family: "SF Mono", Consolas, monospace;
        letter-spacing: 0.3px;
    }}
    .badge-buy {{
        background-color: rgba(217, 119, 6, 0.08);
        color: {COLOR_BUY};
        border: 1px solid rgba(217, 119, 6, 0.25);
    }}
    .badge-sell {{
        background-color: rgba(124, 58, 237, 0.08);
        color: {COLOR_SELL};
        border: 1px solid rgba(124, 58, 237, 0.25);
    }}
    .badge-hold {{
        background-color: rgba(156, 163, 175, 0.08);
        color: {COLOR_NEUTRAL};
        border: 1px solid {COLOR_BORDER};
    }}

    /* ---- 图表容器：1px 细边框 + 小圆角（无阴影）---- */
    .stPlotlyChart, [data-testid="stArrowVegaLiteChart"] {{
        border-radius: 6px;
        border: 1px solid {COLOR_BORDER};
        background-color: {COLOR_CARD};
        padding: 4px;
    }}

    /* ---- expander 折叠面板：无底色、仅细边框 ---- */
    details[data-testid="stExpander"] {{
        background-color: #ffffff;
        border: 1px solid {COLOR_BORDER};
        border-radius: 6px;
    }}
    details[data-testid="stExpander"] summary {{
        color: {COLOR_TEXT} !important;
        font-weight: 500;
    }}

    /* ---- 代码块 ---- */
    code, .stCode {{
        background-color: #fafafa !important;
        color: {COLOR_ACCENT_HOVER} !important;
        border: 1px solid {COLOR_BORDER};
        border-radius: 3px;
        padding: 1px 6px;
        font-size: 0.85em;
    }}
</style>
""", unsafe_allow_html=True)


# =========================================================================
# 自动刷新：使用 streamlit 原生 @st.fragment(run_every=...) 每 5 秒刷新实时行情
# 相比第三方 streamlit-autorefresh，无需额外依赖、不会重跑整个脚本（仅刷新行情片段）
# =========================================================================


# =========================================================================
# 缓存：数据提供者单例
# =========================================================================
@st.cache_resource
def get_provider(use_cache: bool):
    return ETFDataProvider(use_cache=use_cache)


# =========================================================================
# 历史数据获取（手动缓存，确保数据源恢复后能立即刷新）
# =========================================================================
def fetch_history(code: str, start_date: str, _use_cache: bool, _period: str):
    # 手动缓存：用 session_state 存储，key 包含 code + start_date
    cache_key = f"hist_{code}_{start_date}"
    cached = st.session_state.get(cache_key)
    # 缓存有效期 60 秒（避免频繁请求数据源）
    if cached and "data" in cached and "ts" in cached:
        if (datetime.now() - cached["ts"]).total_seconds() < 60:
            logger.info(f"fetch_history 命中缓存: {code}, is_fallback={cached.get('is_fallback')}")
            st.session_state["data_fallback"] = cached.get("is_fallback", False)
            return cached["data"]

    logger.info(f"fetch_history 重新获取: code={code}, start_date={start_date}")
    provider = get_provider(_use_cache)
    # 临时挂一个 StringIO handler 到 data_loader 的 logger，捕获失败原因
    import io as _io
    _log_buf = _io.StringIO()
    _h = logging.StreamHandler(_log_buf)
    _h.setLevel(logging.WARNING)
    _h.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    dl_logger = logging.getLogger("data.data_loader")
    dl_logger.addHandler(_h)
    try:
        df = provider.get_history_data(code, start_date=start_date)
    finally:
        dl_logger.removeHandler(_h)

    # 调试：在页面上显示获取结果 + 失败原因（如有）
    log_tail = _log_buf.getvalue().strip()
    if not df.empty:
        msg = f"获取成功: {len(df)} 条, 日期 {df['date'].min().date()} ~ {df['date'].max().date()} | 数据源: {provider.data_source}"
        st.session_state["_debug_fetch"] = msg
    else:
        reason = f"\n原因: {log_tail}" if log_tail else "（无错误日志，可能数据源未返回数据）"
        st.session_state["_debug_fetch"] = f"获取失败: 返回空 DataFrame{reason}"
    if df.empty:
        # 数据源限流或失败时，回退到合成数据并提示
        st.session_state["data_fallback"] = True
        result = make_synthetic_df(n=300, seed=42)
        st.session_state[cache_key] = {"data": result, "ts": datetime.now(), "is_fallback": True}
        return result
    st.session_state["data_fallback"] = False
    st.session_state[cache_key] = {"data": df, "ts": datetime.now(), "is_fallback": False}
    return df


# =========================================================================
# 缓存：实时行情（5 秒 TTL，配合 fragment 定时刷新）
# =========================================================================
@st.cache_data(show_spinner=False, ttl=5)
def fetch_realtime(code: str, _use_cache: bool):
    return get_provider(_use_cache).get_realtime_data(code)


# =========================================================================
# 缓存：ETF 折溢价池（5 分钟 TTL）
# 性能优化：套利 Tab 每次 rerun 都会触发 fetch_etf_pool_premium 抓取
# 15+ 只 ETF 的实时行情，是页面卡顿主因。此处用 st.cache_data 缓存
# 5 分钟，rerun / 切 Tab 时直接命中缓存；点击「🔄 刷新」时传 refresh=1
# 强制绕过缓存重新抓取。
# =========================================================================
@st.cache_data(show_spinner=False, ttl=300)
def cached_etf_premium(codes_tuple: Tuple[str, ...], _refresh: int) -> pd.DataFrame:
    """带 5 分钟 Streamlit 缓存的 ETF 折溢价池抓取

    Parameters
    ----------
    codes_tuple : tuple
        ETF 代码元组（tuple 可哈希，供 st.cache_data 做缓存 key）。
    _refresh : int
        刷新计数；用户点击刷新按钮时 +1 以强制绕过缓存。

    Returns
    -------
    pandas.DataFrame
        fetch_etf_pool_premium() 的结果表。
    """
    return fetch_etf_pool_premium(list(codes_tuple))


# =========================================================================
# 缓存：行业板块数据（5 分钟 TTL，按数据源区分缓存 key）
# 性能优化：板块 Tab 原用 session_state 手动缓存，切数据源时容易串数据，
# 且无法跨会话复用。改为 st.cache_data 后：同源数据 5 分钟内 rerun /
# 切 Tab / 刷新页面均直接命中缓存；点击「🔄 刷新板块数据」传 refresh=1
# 强制绕过缓存重新抓取。
# =========================================================================
@st.cache_data(show_spinner=False, ttl=300)
def cached_sector_data(source: str, _refresh: int) -> pd.DataFrame:
    """带 5 分钟 Streamlit 缓存的行业板块数据抓取

    Parameters
    ----------
    source : str
        数据源："sina" 或 "ths"（作为缓存 key 的一部分，自动区分）。
    _refresh : int
        刷新计数；用户点击刷新按钮时 +1 以强制绕过缓存。

    Returns
    -------
    pandas.DataFrame
        fetch_sector_data() 的结果表。
    """
    return fetch_sector_data(source)


# =========================================================================
# Fragment：实时行情卡片，每 5 秒自动刷新（仅此片段，不重跑整脚本）
# 使用 streamlit 原生 @st.fragment(run_every=...)，无需第三方依赖
# =========================================================================
@st.fragment(run_every=timedelta(seconds=5))
def render_realtime_cards(selected_codes: List[str], use_cache: bool,
                           name_map: Dict[str, str]) -> None:
    """渲染多选 ETF 的实时行情卡片网格，每 5s 自动刷新

    Parameters
    ----------
    selected_codes : list
        选中的 ETF 代码列表
    use_cache : bool
        是否启用 Redis 缓存
    name_map : dict
        代码 -> 名称映射（含预设池 + 自定义代码）
    """
    st.markdown("### 💹 实时行情")
    n_rt = len(selected_codes)
    # 自适应列数：1-2 个用 2 列，3-4 个用 4 列，更多则 3 列
    n_cols = 2 if n_rt <= 2 else (4 if n_rt <= 4 else 3)
    rt_cols = st.columns(n_cols)
    for i, c in enumerate(selected_codes):
        with rt_cols[i % n_cols]:
            rti = fetch_realtime(c, use_cache)
            etf_name = name_map.get(c, "")
            if not rti:
                st.markdown(
                    f'<div style="background-color:{COLOR_CARD}; padding:14px 16px; '
                    f'border-radius:8px; border:1px solid {COLOR_BORDER}; '
                    f'border-left:3px solid {COLOR_NEUTRAL};">'
                    f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem; '
                    f'letter-spacing:0.3px;">{c} · {etf_name}</div>'
                    f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.9rem; margin-top:8px;">行情暂不可用</div>'
                    f'</div>', unsafe_allow_html=True
                )
                continue
            price = float(rti.get("price", 0))
            chg = float(rti.get("change_pct", 0))
            chg_color = COLOR_UP if chg >= 0 else COLOR_DOWN
            arrow = "▲" if chg >= 0 else "▼"
            st.markdown(
                f'<div style="background-color:{COLOR_CARD}; padding:14px 16px; '
                f'border-radius:8px; border:1px solid {COLOR_BORDER}; '
                f'border-left:3px solid {chg_color};">'
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
                f'text-transform:uppercase; letter-spacing:0.5px;">{c} · {etf_name}</div>'
                f'<div style="font-family:Consolas,monospace; font-size:1.55rem; '
                f'font-weight:600; color:{COLOR_TEXT}; margin-top:4px;">{price:.3f}</div>'
                f'<div style="font-family:Consolas,monospace; color:{chg_color}; '
                f'font-size:0.85rem; margin-top:2px; font-weight:500;">{arrow} {chg:+.2f}%</div>'
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.7rem; margin-top:6px;">'
                f'{rti.get("timestamp", "N/A")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# =========================================================================
# 缓存：RL 训练（按 code+algo+timesteps+window 缓存）
# =========================================================================
@st.cache_resource(show_spinner="模型正在自我进化中 ...")
def train_rl(df_hash: str, df: pd.DataFrame, algo: str,
             timesteps: int, window: int,
             learning_rate: float, n_steps: int,
             save_path: Optional[str] = None):
    """训练 RL 模型。df_hash 仅用于缓存键区分不同数据。

    save_path 不为空时，训练完成后将模型保存到磁盘并写入模型索引，
    实现模型持久化（进程重启后仍可从侧边栏「历史模型」加载）。
    """
    model = train_agent(
        df, algo=algo, total_timesteps=timesteps, verbose=0,
        env_kwargs={"window": window},
        algo_kwargs={"learning_rate": learning_rate, "n_steps": n_steps},
        save_path=save_path,
    )
    return model


# =========================================================================
# 辅助：状态指示灯
# =========================================================================
def status_indicator(running: bool, label: str = "运行中") -> None:
    color_cls = "status-running" if running else "status-idle"
    text = "运行中" if running else "待机"
    st.markdown(
        f'<div style="background-color:{COLOR_CARD}; padding:10px 14px; '
        f'border-radius:6px; margin-top:10px; font-size:0.85rem; '
        f'border:1px solid {COLOR_BORDER};">'
        f'<span class="status-dot {color_cls}"></span>'
        f'<span style="color:{COLOR_TEXT_MUTED};">{label}：</span>'
        f'<span style="color:{COLOR_TEXT}; font-weight:600;">{text}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# =========================================================================
# 辅助：构造交易记录 DataFrame（含盈亏）
# =========================================================================
def build_trade_log(detail: Dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """从回测 detail 中提取交易记录，构造可排序、可着色的 DataFrame"""
    signals = detail.get("trade_signals", [])
    if not signals:
        return pd.DataFrame(columns=["日期", "价格", "动作", "持仓动作", "盈亏", "盈亏%"])

    rows: List[Dict[str, Any]] = []
    prev_price: Optional[float] = None
    for i, sig in enumerate(signals):
        act = int(sig["action"])
        price = float(sig["price"])
        # 盈亏：相对上一笔卖出/买入价（粗略估算，仅用于展示）
        if prev_price is not None and act == 2:  # 卖出
            pnl = price - prev_price
            pnl_pct = pnl / prev_price * 100 if prev_price else 0.0
        else:
            pnl = 0.0
            pnl_pct = 0.0
        if act == 1:
            prev_price = price  # 记录买入价
        rows.append({
            "序号": i + 1,
            "日期": sig["date"],
            "价格": round(price, 4),
            "动作": {0: "持有", 1: "买入", 2: "卖出"}.get(act, "未知"),
            "盈亏": round(pnl, 4),
            "盈亏%": round(pnl_pct, 3),
        })
    return pd.DataFrame(rows)


# =========================================================================
# 辅助：盈亏列着色 Styler
# =========================================================================
def color_pnl_columns(styler: PDStyler) -> PDStyler:
    """对盈亏列着色：正绿（A 股习惯，盈利用涨色）/ 负红"""
    color_map = {
        "买入": f"color: {COLOR_BUY}; font-weight: 600;",
        "卖出": f"color: {COLOR_SELL}; font-weight: 600;",
        "持有": f"color: {COLOR_NEUTRAL};",
    }
    styler = styler.map(lambda v: color_map.get(v, ""), subset=["动作"])
    # 盈亏列：正值涨色，负值跌色
    def _pnl_color(v: float) -> str:
        if v > 0:
            return f"color: {COLOR_UP}; font-weight: 600;"
        if v < 0:
            return f"color: {COLOR_DOWN}; font-weight: 600;"
        return "color: #9e9e9e;"
    styler = styler.map(_pnl_color, subset=["盈亏", "盈亏%"])
    # 数值格式
    styler = styler.format({"盈亏": "{:+.4f}", "盈亏%": "{:+.3f}%"})
    return styler


# =========================================================================
# ============================ 侧边栏 ============================
# =========================================================================
with st.sidebar:
    st.markdown("### 🚀 ETF 量化驾驶舱")
    st.caption("强化学习 · 实时分析 · 策略回测")

    # ---------- 快速入门预设（新手友好） ----------
    with st.expander("🎯 快速入门（新手推荐）", expanded=False):
        st.markdown(
            "第一次使用？选择一个预设方案，参数会自动配置好："
        )
        preset = st.selectbox(
            "选择预设方案",
            ["自定义", "保守稳健", "积极进攻", "AI 智能学习"],
            index=0,
            help="保守=只用基础策略；积极=加 RSI；AI=启用强化学习"
        )
        if preset != "自定义":
            if preset == "保守稳健":
                show_buyhold_p, show_ma_p, show_rsi_p = True, True, False
                ma_short_p, ma_long_p = 5, 20
                rsi_os_p, rsi_ob_p = 30, 70
            elif preset == "积极进攻":
                show_buyhold_p, show_ma_p, show_rsi_p = True, True, True
                ma_short_p, ma_long_p = 3, 10
                rsi_os_p, rsi_ob_p = 20, 80
            else:  # AI 智能学习
                show_buyhold_p, show_ma_p, show_rsi_p = True, True, True
                ma_short_p, ma_long_p = 5, 20
                rsi_os_p, rsi_ob_p = 30, 70
            st.session_state["preset_applied"] = True
            st.success(f"已应用「{preset}」预设，可在下方微调。")

    st.divider()

    # ---------- 1. ETF 标的选取 ----------
    st.subheader("📊 选择 ETF 标的")
    st.caption("💡 ETF = 一篮子股票的组合，类似指数基金，风险比单只股票低")

    # 1a) 自定义代码输入：用 session_state 持久化已添加的自定义代码
    if "custom_etf_codes" not in st.session_state:
        st.session_state["custom_etf_codes"] = []  # 存放已验证的自定义代码列表

    # 显示上一次提交的结果消息（跨 rerun 持久化，因为清空输入需要 rerun）
    if "custom_etf_msg" in st.session_state:
        msg = st.session_state.pop("custom_etf_msg")
        if msg["type"] == "success":
            st.success(msg["text"])
        else:
            st.error(msg["text"])

    # 如果上次提交后标记了需要清空输入，在 widget 渲染前显式置空
    # （必须在 form 之前执行，否则会触发 "widget state after instantiation" 错误）
    if st.session_state.pop("clear_etf_input", False):
        st.session_state["custom_etf_input"] = ""

    # 用 form 包裹，点击「添加」后才提交，避免每次输入都重跑
    # 注意：不使用 clear_on_submit=True —— 它会在脚本读取 widget 值之前就清空，
    # 导致下方 if add_clicked and custom_code 永远拿到空字符串，功能失效
    with st.form("custom_etf_form"):
        custom_col1, custom_col2 = st.columns([4, 1])
        with custom_col1:
            custom_code = st.text_input(
                "➕ 自定义 ETF 代码（可选）",
                value="",
                max_chars=6,
                placeholder="如 510310 / 159919，输入后点「添加」",
                help="列表没有想分析的 ETF？直接输入 6 位代码即可。"
                     "沪市 5 开头、深市 1 开头。留空则只用下方预设列表。",
                key="custom_etf_input",
            )
        with custom_col2:
            st.write("")  # 对齐高度
            add_clicked = st.form_submit_button("➕ 添加", help="将输入的代码添加到下方选择列表")

    # 处理添加按钮
    if add_clicked and custom_code:
        cc = custom_code.strip()
        if len(cc) == 6 and cc.isdigit() and cc[0] in ("1", "5"):
            if cc not in st.session_state["custom_etf_codes"]:
                st.session_state["custom_etf_codes"].append(cc)
            st.session_state["custom_etf_msg"] = {
                "type": "success",
                "text": f"✅ 已添加 {cc}，可在下方列表中选择",
            }
        else:
            st.session_state["custom_etf_msg"] = {
                "type": "error",
                "text": (
                    f"❌ 代码 **{cc}** 无效：ETF 代码应为 6 位数字。\n\n"
                    "沪市 ETF 以 **5** 开头（如 510300 沪深300ETF），"
                    "深市 ETF 以 **1** 开头（如 159915 创业板ETF）。"
                ),
            }
        # 标记需要清空输入框，然后 rerun 以显示消息
        st.session_state["clear_etf_input"] = True
        st.rerun()

    # 1b) 预设池 + 用户自定义合并
    pool: Dict[str, str] = dict(ETF_POOL)
    for cc in st.session_state.get("custom_etf_codes", []):
        if cc not in pool:
            pool[cc] = "自定义"

    # 显示已添加的自定义代码标签
    if st.session_state.get("custom_etf_codes"):
        tag_html = " ".join([
            f'<span style="background-color:{COLOR_ACCENT}; color:white; '
            f'padding:2px 10px; border-radius:12px; font-size:0.78rem; '
            f'margin-right:6px;">{cc} 自定义</span>'
            for cc in st.session_state["custom_etf_codes"]
        ])
        st.markdown(f'<div style="margin:4px 0 8px;">已添加：{tag_html}</div>',
                     unsafe_allow_html=True)
    # 多选框初始值：无 default 参数，完全由 session_state 控制，
    # 使板块 Tab 的「一键加入」回调能可靠更新选中值
    if "etf_multiselect" not in st.session_state:
        st.session_state["etf_multiselect"] = ["510300"]
    selected_codes = st.multiselect(
        "ETF 标的（可多选，用于行情展示）",
        options=list(pool.keys()),
        format_func=lambda c: f"{c} {pool[c]}",
        key="etf_multiselect",
        help="多选的标的会显示在顶部行情卡片；下面单独选择一个进行深入分析"
    )
    if not selected_codes:
        st.warning("请至少选择一个 ETF 标的")
        st.stop()
    code = st.selectbox(
        "深入分析标的（回测对象）",
        options=selected_codes,
        format_func=lambda c: f"{c} {pool.get(c, '')}",
        key="current_code",
        help="选择一个标的进行策略回测和 RL 训练"
    )

    # ---------- 2. 时间周期 ----------
    st.divider()
    st.subheader("⏱️ K 线周期")
    period_label = st.radio(
        "周期",
        options=list(PERIOD_OPTIONS.keys()),
        index=0,
        horizontal=True,
        help="日线=每天一根K线；分钟级=更精细但数据量大"
    )
    period_key, period_short = PERIOD_OPTIONS[period_label]
    if period_key != "daily":
        st.info("💡 当前数据层以日线演示，分钟级接口可在 data_loader 中扩展。")

    # ---------- 3. 数据区间 ----------
    st.divider()
    st.subheader("📅 历史数据区间")
    # 默认取近 2 年数据：日线约 500 条，RL 训练 episode 更长、信号更充分
    default_start = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    start_date = st.date_input("起始日期", datetime.strptime(default_start, "%Y-%m-%d"))
    use_cache = st.checkbox("启用 Redis 缓存（需本地 Redis）", value=False,
                             help="勾选后首次拉取的数据会缓存到 Redis，下次秒级返回")
    # 手动刷新数据：清除所有手动缓存，强制重新获取
    if st.button("🔄 刷新数据", use_container_width=True,
                  help="清除缓存并重新从数据源获取最新数据"):
        # 清除手动缓存
        keys_to_remove = [k for k in st.session_state if k.startswith("hist_")]
        for k in keys_to_remove:
            del st.session_state[k]
        st.cache_data.clear()
        st.rerun()

    # ---------- 4. 策略参数（新手友好：术语解释） ----------
    st.divider()
    st.subheader("🎯 策略选择与参数")

    with st.expander("📖 策略说明（点开看解释）", expanded=False):
        st.markdown(
            "**买入持有**：第一天买入，一直持有。最简单的基准策略。\n\n"
            "**MA 金叉死叉**：MA=移动平均线。短周期均线向上穿过长周期均线时买入（金叉），"
            "向下穿过时卖出（死叉）。反映趋势变化。\n\n"
            "**RSI 超买超卖**：RSI=相对强弱指数（0-100）。RSI<超卖线时认为跌过头了（买入），"
            "RSI>超买线时认为涨过头了（卖出）。反映短期反转。\n\n"
            "**RL 智能体**：强化学习模型，通过反复试错学习最优交易时机。"
            "需要点击「开始训练」后才会启用。"
        )

    # 读取预设值（如果有）
    preset_applied = st.session_state.get("preset_applied", False)
    col_a, col_b = st.columns(2)
    with col_a:
        show_buyhold = st.checkbox("✅ 买入持有", value=True, help="最简单的基准策略")
        show_ma = st.checkbox("✅ MA 金叉死叉", value=True, help="均线交叉判断趋势")
        ma_short = st.slider("MA 短周期（天）", 3, 30, 5, key="ma_short",
                              help="短期均线天数，越小越敏感")
        ma_long = st.slider("MA 长周期（天）", 10, 120, 20, key="ma_long",
                             help="长期均线天数，越大越平稳")
    with col_b:
        show_rsi = st.checkbox("✅ RSI 超买超卖", value=True, help="判断超买超卖反转")
        rsi_oversold = st.slider("RSI 超卖线", 5, 50, 30,
                                  help="RSI 低于此值→认为超卖→买入信号")
        rsi_overbought = st.slider("RSI 超买线", 50, 95, 70,
                                    help="RSI 高于此值→认为超买→卖出信号")

    # ---------- 5. RL 训练参数（新手友好） ----------
    st.divider()
    st.subheader("🤖 AI 智能体设置")
    st.caption("💡 强化学习=让 AI 通过反复试错学习何时买/卖")

    with st.expander("📖 AI 参数解释", expanded=False):
        st.markdown(
            "**算法**：PPO 较稳定适合新手；A2C 速度更快但波动大。\n\n"
            "**训练步数**：AI 练习的次数。越多越聪明但越慢。10000 步约 1-2 分钟。\n\n"
            "**观测窗口**：AI 决策时看过去多少天的数据。5=看最近 5 天。\n\n"
            "**学习率**：AI 每次更新学到的知识幅度。太大不稳定，太小太慢。\n\n"
            "**n_steps**：每次更新前收集多少步经验。影响稳定性与速度。"
        )

    rl_algo = st.selectbox("算法", ["PPO", "A2C"],
                            help="PPO 稳定推荐；A2C 快速但波动大")
    rl_timesteps = st.slider("训练步数", 2000, 50000, 20000, step=2000,
                               help="日线约 250 条/年，10000 步仅 ~40 轮 episode 偏少；"
                                    "建议 20000 起步（约 2-4 分钟），太少会导致策略学不到规律、买入点杂乱")
    rl_window = st.slider("观测窗口（天）", 1, 20, 5,
                          help="AI 决策时看过去多少天")
    rl_lr = st.slider("学习率 (×1e-4)", 1, 50, 3, help="新手保持默认即可") / 1e4
    rl_n_steps = st.select_slider("n_steps", options=[128, 256, 512, 1024], value=256)

    # ---------- 6. 训练按钮组 ----------
    st.divider()
    st.subheader("⚡ 训练控制")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        train_btn = st.button("🟢 开始训练", type="primary", use_container_width=True,
                               help="点击后 AI 开始学习，需要等待 1-2 分钟")
    with col_btn2:
        stop_btn = st.button("🔴 停止/清除", use_container_width=True,
                              help="清除已训练的模型，回到无 AI 状态")

    if stop_btn:
        st.session_state.pop("rl_model", None)
        st.session_state.pop("rl_window", None)
        st.session_state.pop("rl_algo", None)
        st.success("已清除 AI 模型（磁盘上的历史模型仍在，可在下方重新加载）")

    # ---------- 6.5 历史模型管理（持久化） ----------
    st.divider()
    st.subheader("📂 历史模型")
    st.caption("训练完成的模型会自动保存到磁盘，刷新页面或重启后仍可加载")
    model_records = load_models_index()
    if model_records:
        # 展示格式：PPO | 510300 | 20000步 | 2026-08-05 17:00
        path_to_rec = {r["path"]: r for r in model_records}
        selected_path = st.selectbox(
            "选择已保存的模型",
            options=[r["path"] for r in model_records],
            format_func=lambda p: (
                f"{path_to_rec[p]['algo']} | {path_to_rec[p]['code']} "
                f"| {path_to_rec[p]['timesteps']}步 | {path_to_rec[p]['ts']}"
            ),
        )
        col_load, col_del = st.columns(2)
        with col_load:
            load_hist_btn = st.button("📥 加载模型", use_container_width=True)
        with col_del:
            del_hist_btn = st.button("🗑 删除模型", use_container_width=True)

        if load_hist_btn:
            # 注意：此处仍在侧边栏作用域，is_fallback 尚未定义，用 session_state 判断
            if st.session_state.get("data_fallback", False):
                st.error("❌ 当前是合成数据，无法加载历史模型（数据口径不一致）。请等待真实数据恢复。")
            elif not os.path.exists(selected_path + ".zip"):
                st.warning("模型文件已不存在（可能被手动删除），请删除该记录后重新训练。")
            else:
                try:
                    rec = path_to_rec[selected_path]
                    loaded = load_agent(selected_path, algo=rec["algo"])
                    st.session_state["rl_model"] = loaded
                    st.session_state["rl_window"] = rec["window"]
                    st.session_state["rl_algo"] = rec["algo"]
                    st.session_state["rl_train_result"] = {
                        "code": rec["code"],
                        "algo": rec["algo"],
                        "timesteps": rec["timesteps"],
                        "n_rows": rec["n_rows"],
                        "ts": rec["ts"],
                        "sharpe": None,
                        "total_return": None,
                        "from_history": True,  # 标记为历史加载
                    }
                    st.rerun()
                except Exception as e:
                    st.error(f"加载模型失败: {e}")
        if del_hist_btn:
            # 若删除的是当前使用的模型，同时清除会话
            if st.session_state.get("rl_model") is not None:
                st.session_state.pop("rl_model", None)
                st.session_state.pop("rl_window", None)
                st.session_state.pop("rl_algo", None)
            delete_model_record(selected_path)
            st.rerun()
    else:
        st.caption("暂无已保存的模型。点击上方「🟢 开始训练」后会自动保存。")

    # ---------- 7. 系统状态指示灯 ----------
    st.divider()
    rl_active = "rl_model" in st.session_state
    status_indicator(running=rl_active, label="AI 智能体状态")
    st.caption(
        f"📊 数据源：Akshare（新浪/东财多接口容错）\n\n"
        f"🤖 RL 引擎：{'✓ 已就绪' if sb3_available() else '✗ 未安装'}\n\n"
        f"🔄 实时刷新：✓ 每 5 秒"
    )


# =========================================================================
# ============================ 主区域 ============================
# =========================================================================
# 获取当前分析标的数据
df = fetch_history(code, start_date.strftime("%Y-%m-%d"), use_cache, period_key)
is_fallback = st.session_state.get("data_fallback", False)

# 调试信息
_debug = st.session_state.get("_debug_fetch", "")
if _debug:
    st.info(f"🔧 调试: {_debug}")

# 新手引导横幅（仅首次显示）
if "guide_shown" not in st.session_state:
    st.session_state["guide_shown"] = True
    with st.container(border=True):
        st.markdown("#### 👋 欢迎使用 ETF 量化驾驶舱")
        st.markdown(
            "**三步上手**：① 左侧选择 ETF 标的 → ② 调整策略参数 → ③ 查看图表与回测结果。"
            "想用 AI？点击左侧「开始训练」即可。"
            "不理解术语？左侧每个参数都有 ❓ 帮助提示，点开「📖 说明」查看通俗解释。"
        )

# 数据状态提示（更友好）
if is_fallback:
    st.warning(
        "⚠️ 实时数据源暂时不可用（可能限流或网络问题），已自动切换到本地缓存/合成数据。"
        "页面功能不受影响，数据恢复后会自动更新。"
    )
elif df.empty:
    st.error("未能获取历史数据。请稍后重试或检查网络连接。")
    st.stop()

# =========================================================================
# 主标题
# =========================================================================
title = f"📈 {ETF_POOL.get(code, code)} 量化驾驶舱"
st.markdown(f"## {title}")
st.caption(
    f"`{code}` · 数据区间 `{df['date'].min().date()} ~ {df['date'].max().date()}` · "
    f"共 `{len(df)}` 条 · 周期 `{period_label}`"
)

# =========================================================================
# 顶部：实时行情卡片（fragment，每 5 秒自动刷新）
# =========================================================================
render_realtime_cards(selected_codes, use_cache, pool)

# =========================================================================
# 多标的对比 + 相对强度（RS）面板
# 仅在多选 ≥ 2 个标的时展示，借鉴 TradingView / KairoTrend Multi-Compare
# =========================================================================
if len(selected_codes) >= 2:
    st.divider()
    with st.expander("🔬 多标的对比 · 相对强度（RS）", expanded=True):
        st.markdown(
            "把所选 ETF 归一化到起始日 = 1.0，横向比较累计涨跌；"
            "并以 **沪深300ETF（510300）** 为基准，计算各标的的 RS（相对强度）。"
            "RS > 1 代表跑赢基准，RS < 1 代表跑输基准。"
        )

        # 1) 加载所有选中标的的历史数据
        #    主分析标的（code）直接复用已加载的 df，避免重复请求
        #    其余标的使用 fetch_history，并检测合成数据跳过（避免污染对比）
        compare_dfs: Dict[str, pd.DataFrame] = {}
        progress = st.progress(0, text="正在加载对比数据...")
        skipped_codes: List[str] = []
        for i, c in enumerate(selected_codes):
            if c == code and not df.empty:
                # 复用主分析标的已加载数据
                compare_dfs[c] = df
                progress.progress((i + 1) / len(selected_codes),
                                  text=f"已加载 {i+1}/{len(selected_codes)}: {c}（已缓存）")
                continue
            d = fetch_history(c, start_date, use_cache, period_key)
            # 检测合成数据：fetch_history 失败时回退到 make_synthetic_df(n=300, seed=42)
            # 合成数据特征：恰好 300 条；真实数据通常 480+ 条（2年日线）
            if d is not None and not d.empty and len(d) == 300:
                skipped_codes.append(c)
                progress.progress((i + 1) / len(selected_codes),
                                  text=f"已加载 {i+1}/{len(selected_codes)}: {c}（数据获取失败，跳过）")
                continue
            compare_dfs[c] = d
            progress.progress((i + 1) / len(selected_codes),
                              text=f"已加载 {i+1}/{len(selected_codes)}: {c} {pool.get(c, '')}")
        progress.empty()

        if skipped_codes:
            st.warning(
                f"以下标的获取真实数据失败（可能数据源限流），已从对比中排除：**{', '.join(skipped_codes)}**。"
                "可稍后点击「🔄 刷新数据」重试。"
            )

        # 过滤掉空 DataFrame
        compare_dfs = {c: d for c, d in compare_dfs.items() if d is not None and not d.empty}
        if len(compare_dfs) >= 2:
            # 2) 选基准：默认 510300，若不在选中列表则取第一个
            benchmark_default = "510300" if "510300" in compare_dfs else list(compare_dfs.keys())[0]
            bench_code = st.selectbox(
                "📊 基准标的（用于计算相对强度 RS）",
                options=list(compare_dfs.keys()),
                index=list(compare_dfs.keys()).index(benchmark_default),
                format_func=lambda c: f"{c} {pool.get(c, '')}",
                key="rs_benchmark",
                help="RS = 标的归一化收益 / 基准归一化收益。通常选沪深300ETF 作为宽基基准。"
            )

            # 3) 多标的归一化对比 + 收益矩阵
            multi_df = multi_compare(compare_dfs, benchmark_code=bench_code)
            ret_df = returns_matrix(compare_dfs)
            summary = compare_summary(multi_df, ret_df, benchmark_code=bench_code)

            # ---- 一句话总结 ----
            if summary.get("summary"):
                st.success(f"📊 {summary['summary']}")

            # ---- 归一化净值曲线 ----
            st.markdown("##### 📈 归一化净值曲线（起始日 = 1.0）")
            # 排除 RS 列，只画净值
            nav_cols = [c for c in multi_df.columns
                        if c != "date" and not c.endswith("_RS")]
            fig_compare = go.Figure()
            for c in nav_cols:
                series = multi_df[c].replace(0, np.nan)
                # 基准用虚线突出
                is_bench = (c == bench_code)
                fig_compare.add_trace(go.Scatter(
                    x=multi_df["date"], y=series,
                    name=f"{c} {pool.get(c, '')}",
                    line=dict(
                        color=COLOR_ACCENT if is_bench else None,
                        dash="dash" if is_bench else "solid",
                        width=2 if is_bench else 1.5,
                    ),
                ))
            fig_compare.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=30, b=10),
                hovermode="x unified",
                legend=dict(orientation="h", y=-0.15, x=0),
                yaxis=dict(title="归一化净值", gridcolor=COLOR_BORDER),
                xaxis=dict(gridcolor=COLOR_BORDER),
            )
            st.plotly_chart(fig_compare, use_container_width=True)

            # ---- 多周期收益矩阵热力图 ----
            st.markdown("##### 🎨 多周期收益矩阵（红涨绿跌）")
            if not ret_df.empty:
                # 把 code 和名称拼到 index（如「510300 沪深300ETF」），数值列格式化为百分比
                # 注意：不使用 styler.background_gradient（依赖 matplotlib），
                # 改用 st.dataframe 的 column_config 格式化（Streamlit 原生，无需额外依赖）
                # 使用公开 API st.column_config（旧版本内部路径 streamlit.elements 不可用）
                _cc = st.column_config
                disp = ret_df.copy()
                for col in disp.columns:
                    disp[col] = disp[col].astype(float)
                disp.index = [f"{c} {pool.get(c, '')}".strip() for c in disp.index]
                # 用 NumberColumn 统一格式化为百分比（小数 → 带 % 显示）
                col_cfgs = {col: _cc.NumberColumn(label=col, format="%.2f%%")
                            for col in disp.columns}
                # 数值放大 100 倍配合 format="%.2f%%" 显示百分比
                st.dataframe(disp * 100, column_config=col_cfgs, use_container_width=True)

            # ---- RS 排名表 ----
            if summary.get("rs_ranking"):
                st.markdown(f"##### 🏆 相对强度（RS）排名  ·  基准 = {bench_code}")
                rs_data = []
                for c, rs in summary["rs_ranking"].items():
                    ret_total = summary["latest_returns"].get(c, 0.0)
                    rs_data.append({
                        "代码": c,
                        "名称": pool.get(c, ""),
                        "区间累计收益": ret_total,
                        "RS（相对基准）": rs,
                        "强弱": "🟢 跑赢" if rs > 1.001 else ("🔴 跑输" if rs < 0.999 else "⚪ 持平"),
                    })
                rs_table = pd.DataFrame(rs_data).sort_values("RS（相对基准）", ascending=False)
                st.dataframe(
                    rs_table.style.format({
                        "区间累计收益": "{:.2%}",
                        "RS（相对基准）": "{:.3f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

            # ---- Mansfield RS 趋势（最强 vs 最弱） ----
            if summary.get("rs_strongest") and summary.get("rs_weakest"):
                st.markdown("##### 📉 Mansfield RS 趋势（最强 vs 最弱标的）")
                sc = summary["rs_strongest"]["code"]
                wc = summary["rs_weakest"]["code"]
                if sc in compare_dfs and wc in compare_dfs and bench_code in compare_dfs:
                    mrs_strong = mansfield_rs(compare_dfs[sc], compare_dfs[bench_code])
                    mrs_weak = mansfield_rs(compare_dfs[wc], compare_dfs[bench_code])
                    fig_mrs = go.Figure()
                    fig_mrs.add_trace(go.Scatter(
                        x=compare_dfs[sc]["date"], y=mrs_strong.values,
                        name=f"{sc} {pool.get(sc, '')}（最强）",
                        line=dict(color=COLOR_UP, width=2),
                    ))
                    fig_mrs.add_trace(go.Scatter(
                        x=compare_dfs[wc]["date"], y=mrs_weak.values,
                        name=f"{wc} {pool.get(wc, '')}（最弱）",
                        line=dict(color=COLOR_DOWN, width=2),
                    ))
                    # 0 轴
                    fig_mrs.add_hline(y=0, line_dash="dash", line_color=COLOR_TEXT_MUTED,
                                      annotation_text="中性（与基准同步）")
                    fig_mrs.update_layout(
                        height=320,
                        margin=dict(l=10, r=10, t=20, b=10),
                        legend=dict(orientation="h", y=-0.2, x=0),
                        yaxis=dict(title="Mansfield RS", gridcolor=COLOR_BORDER),
                        xaxis=dict(gridcolor=COLOR_BORDER),
                    )
                    st.plotly_chart(fig_mrs, use_container_width=True)

            # ---- RS 动量排名表（RS 变化率：30日/90日） ----
            # 判断「相对强度正在改善」还是「正在恶化」
            if bench_code in compare_dfs:
                mom_df = rs_momentum(compare_dfs, compare_dfs[bench_code])
                if not mom_df.empty:
                    st.markdown("##### 🚀 RS 动量排名（相对强度在改善 vs 恶化）")
                    st.caption(
                        "RS 动量 = RS今日 / RS(N日前) - 1。"
                        "**正值 → 相对强度正在改善（正在变强）**；"
                        "**负值 → 相对强度正在恶化（正在变弱）**。"
                        "用于发现「正在走强」的标的，而非仅仅看历史累计 RS。"
                    )
                    # 拼上名称，格式化百分比
                    mom_disp = mom_df.copy()
                    mom_disp.index = [f"{c} {pool.get(c, '')}".strip() for c in mom_disp.index]
                    # 强弱标记
                    def _mom_tag(v):
                        if pd.isna(v):
                            return "—"
                        if v > 0.01:
                            return "🟢 改善"
                        if v < -0.01:
                            return "🔴 恶化"
                        return "⚪ 持平"
                    for col in mom_disp.columns:
                        mom_disp[f"{col}_tag"] = mom_disp[col].apply(_mom_tag)
                    # 用 column_config 格式化百分比
                    _cc = st.column_config
                    col_cfgs = {col: _cc.NumberColumn(label=col, format="%.2f%%")
                                for col in mom_df.columns}
                    st.dataframe(mom_disp[mom_df.columns] * 100,
                                 column_config=col_cfgs,
                                 use_container_width=True)

            # ---- 风险/收益散点图 ----
            # 横轴=年化波动率，纵轴=累计收益，颜色=夏普比率
            rr_df = risk_return_scatter(compare_dfs)
            if not rr_df.empty:
                st.markdown("##### 🎯 风险/收益散点图（波动率 vs 累计收益）")
                st.caption(
                    "横轴=年化波动率（风险），纵轴=累计收益率。"
                    "**左上角 = 高收益低风险（最优）**；"
                    "**右下角 = 低收益高风险（最差）**。"
                    "颜色表示夏普比率（越高越好）。"
                )
                fig_rr = go.Figure()
                # 添加象限背景
                vol_mid = float(rr_df["volatility"].median())
                ret_mid = float(rr_df["return"].median())
                fig_rr.add_hrect(y0=ret_mid, y1=rr_df["return"].max() * 1.1,
                                 fillcolor="rgba(22, 163, 74, 0.04)",
                                 line_width=0)
                fig_rr.add_hrect(y0=rr_df["return"].min() * 1.1, y1=ret_mid,
                                 fillcolor="rgba(239, 68, 68, 0.04)",
                                 line_width=0)
                # 散点
                for code, row in rr_df.iterrows():
                    fig_rr.add_trace(go.Scatter(
                        x=[row["volatility"]],
                        y=[row["return"]],
                        mode="markers+text",
                        marker=dict(
                            size=18,
                            color=row["sharpe"],
                            colorscale="Viridis",
                            showscale=False,
                            line=dict(width=1, color=COLOR_BORDER),
                            colorbar=dict(title="夏普") if code == rr_df.index[0] else None,
                        ),
                        text=f"{code}",
                        textposition="top center",
                        name=f"{code} {pool.get(code, '')}",
                        hovertemplate=(
                            f"<b>{code} {pool.get(code, '')}</b><br>"
                            f"年化波动率: {row['volatility']:.2%}<br>"
                            f"累计收益: {row['return']:.2%}<br>"
                            f"最大回撤: {row['max_drawdown']:.2%}<br>"
                            f"夏普比率: {row['sharpe']:.2f}<extra></extra>"
                        ),
                    ))
                fig_rr.update_layout(
                    height=420,
                    margin=dict(l=10, r=10, t=20, b=10),
                    showlegend=False,
                    hovermode="closest",
                    xaxis=dict(title="年化波动率（风险）", tickformat=".0%", gridcolor=COLOR_BORDER),
                    yaxis=dict(title="累计收益率", tickformat=".0%", gridcolor=COLOR_BORDER),
                )
                # 添加象限分隔线
                fig_rr.add_hline(y=ret_mid, line_dash="dot", line_color=COLOR_TEXT_MUTED, opacity=0.5)
                fig_rr.add_vline(x=vol_mid, line_dash="dot", line_color=COLOR_TEXT_MUTED, opacity=0.5)
                st.plotly_chart(fig_rr, use_container_width=True)

            # ---- 相关性热力图 ----
            # 标的间日收益率相关系数，避免选了一堆高度相关的标的
            corr_df = correlation_matrix(compare_dfs)
            if not corr_df.empty:
                st.markdown("##### 🔥 相关性热力图（标的间收益率相关系数）")
                st.caption(
                    "颜色越红 → 相关性越高（>0.8 高度相关，分散化效果差）；"
                    "颜色越绿 → 相关性越低甚至负相关（分散化效果好）。"
                    "选 ETF 时尽量挑相关性低的组合，降低整体风险。"
                )
                # 准备热力图数据
                corr_labels = [f"{c} {pool.get(c, '')}".strip() for c in corr_df.columns]
                fig_corr = go.Figure(data=go.Heatmap(
                    z=corr_df.values,
                    x=corr_labels,
                    y=corr_labels,
                    colorscale="RdYlGn_r",  # 红=高相关，绿=低相关
                    zmid=0,
                    zmin=-1,
                    zmax=1,
                    hovertemplate=(
                        "<b>%{y} vs %{x}</b><br>"
                        "相关系数: %{z:.3f}<extra></extra>"
                    ),
                    colorbar=dict(title="相关系数", x=1.02),
                ))
                fig_corr.update_layout(
                    height=max(320, 80 * len(corr_df)),
                    margin=dict(l=10, r=10, t=20, b=10),
                    xaxis=dict(tickangle=-30, gridcolor=COLOR_BORDER),
                    yaxis=dict(autorange="reversed", gridcolor=COLOR_BORDER),
                )
                # 在格子里标注数值
                annotations = []
                for i, row in enumerate(corr_df.values):
                    for j, v in enumerate(row):
                        annotations.append(dict(
                            x=j, y=i,
                            text=f"{v:.2f}" if pd.notna(v) else "",
                            showarrow=False,
                            font=dict(
                                color="white" if abs(v) > 0.5 else COLOR_TEXT,
                                size=10,
                            ),
                        ))
                fig_corr.update_layout(annotations=annotations)
                st.plotly_chart(fig_corr, use_container_width=True)

            # ---- 全标的 RS 趋势热力图 ----
            # 所有标的相对基准的 RS 随时间变化，一眼看出群体强弱
            if bench_code in compare_dfs:
                rstm_df = rs_trend_matrix(compare_dfs, compare_dfs[bench_code], resample_freq="W")
                # rs_trend_matrix 返回：行=日期，列=标的代码
                if not rstm_df.empty:
                    st.markdown("##### 🌡️ 全标的 RS 趋势热力图（周线）")
                    st.caption(
                        f"每行=标的，每列=周。颜色=RS 值（相对 {bench_code} 的强度）。"
                        "**绿色越深 = 越跑赢基准**；**红色越深 = 越跑输基准**；"
                        "白色 = 与基准同步。横向看能发现某标的何时开始走强/走弱。"
                    )
                    # 排除基准本身
                    rstm_no_bench = rstm_df.drop(columns=[bench_code], errors="ignore")
                    if not rstm_no_bench.empty:
                        # 限制最近 26 周（半年）以避免太宽
                        rstm_show_raw = rstm_no_bench.tail(26)
                        # 转置为：行=标的代码，列=日期（周）
                        rstm_show = rstm_show_raw.T
                        # 准备标签
                        y_labels = [f"{c} {pool.get(c, '')}".strip() for c in rstm_show.index]
                        # 日期格式化为 MM-DD
                        x_labels = [d.strftime("%m-%d") for d in rstm_show.columns]
                        fig_hm = go.Figure(data=go.Heatmap(
                            z=rstm_show.values,
                            x=x_labels,
                            y=y_labels,
                            colorscale="RdYlGn",  # 绿=跑赢，红=跑输
                            zmid=1.0,  # RS=1 为中性（与基准同步）
                            zmin=0.7,
                            zmax=1.3,
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "周: %{x}<br>"
                                "RS: %{z:.3f}<extra></extra>"
                            ),
                            colorbar=dict(title="RS", x=1.02),
                        ))
                        fig_hm.update_layout(
                            height=max(200, 60 * len(rstm_show)),
                            margin=dict(l=10, r=10, t=20, b=10),
                            xaxis=dict(tickangle=-30, gridcolor=COLOR_BORDER),
                            yaxis=dict(autorange="reversed", gridcolor=COLOR_BORDER),
                        )
                        st.plotly_chart(fig_hm, use_container_width=True)

            with st.expander("📖 多标的对比怎么读？", expanded=False):
                st.markdown(
                    """
**① 归一化净值曲线**：所有标的起始日 = 1.0，曲线越高代表累计涨幅越大。虚线为基准。

**② 多周期收益矩阵**：各标的在 1周/1月/3月/6月/1年/YTD 的收益率。
- 红色 = 涨，绿色 = 跌（A股习惯）
- 看哪个标的在多个周期都红 → 持续强势
- 只在短期红、长期绿 → 可能只是反弹

**③ RS 排名**：RS = 标的收益 / 基准收益。
- RS > 1：跑赢基准（强势）
- RS < 1：跑输基准（弱势）
- RS 越高越强

**④ Mansfield RS 趋势**：标准化的相对强度，0 轴为中性。
- 曲线在 0 轴上方且上行 → 相对强度在改善（值得关注）
- 曲线在 0 轴下方且下行 → 相对强度在恶化（建议规避）
- 选「最强 vs 最弱」两个标的对比，看相对强度的分化趋势

**⑤ RS 动量排名**：RS 在 30日/90日 的变化率，判断「正在变强」还是「正在变弱」。
- 🟢 改善（RS 动量 > 0）：相对强度在上升，可能正处于启动阶段
- 🔴 恶化（RS 动量 < 0）：相对强度在下降，可能正在见顶回落
- 💡 比 RS 排名更前瞻，能发现「还没涨起来但正在走强」的标的

**⑥ 风险/收益散点图**：横轴=年化波动率（风险），纵轴=累计收益。
- 左上角 = 高收益低风险（最优标的）
- 右下角 = 低收益高风险（应规避）
- 颜色表示夏普比率（收益/风险比，越高越好）
- 💡 不只看收益，还要看「承担了多少风险换来的收益」

**⑦ 相关性热力图**：标的间日收益率相关系数。
- 颜色越红 → 相关性越高（>0.8 高度相关，分散化效果差）
- 颜色越绿 → 相关性越低（分散化效果好）
- 💡 选 ETF 时挑相关性低的组合，能降低整体风险（如同时选证券+创业板就比证券+证券保险好）

**⑧ 全标的 RS 趋势热力图**：所有标的相对基准的 RS 随时间变化（周线）。
- 绿色越深 = 越跑赢基准；红色越深 = 越跑输基准
- 横向看一条色带，能发现该标的「何时开始走强/走弱」
- 纵向看一周，能看出某周「哪些标的同时走强」

**💡 用法建议**：
1. 先看 **RS 排名 + RS 动量** 找出强势且正在走强的标的
2. 用 **风险/收益散点图** 验证收益是否匹配风险
3. 用 **相关性热力图** 选组合，降低相关性
4. 用 **RS 趋势热力图** 确认走强时机
5. 切到上方「深入分析标的」选择它 → 进入 K线/形态/风险管理 模块做详细分析
                    """
                )
        else:
            st.info("至少需要 2 个标的有有效数据才能进行对比。")

# =========================================================================
# 构建策略字典
# =========================================================================
strategies: Dict[str, Callable] = {}
if show_buyhold:
    strategies["买入持有"] = buy_hold_policy
if show_ma:
    strategies[f"MA{ma_short}/MA{ma_long}"] = ma_cross_policy
if show_rsi:
    strategies[f"RSI({rsi_oversold}/{rsi_overbought})"] = make_rsi_policy(rsi_oversold, rsi_overbought)

rl_model = None
rl_ready = False
# 数据源状态变化时，清除之前可能在合成数据上训练的旧模型
if is_fallback and "rl_model" in st.session_state:
    st.session_state.pop("rl_model", None)
    st.session_state.pop("rl_window", None)
    st.session_state.pop("rl_algo", None)
    st.warning("已清除旧模型（数据源切换，避免训练/回测数据不一致）")

# RL 训练：合成数据或数据量不足时禁止训练
if train_btn and sb3_available():
    if is_fallback:
        st.error(
            "❌ 无法在合成数据上训练 AI 模型！合成数据是随机生成的，没有真实市场规律。"
            "请等待真实数据源恢复后再训练（检查网络或稍后重试）。"
        )
    elif len(df) < 100:
        st.error(
            f"❌ 数据量不足（仅 {len(df)} 条），至少需要 100 条历史数据才能训练。"
            "请在侧边栏将「起始日期」往前调整以获取更多数据。"
        )
    else:
        # 显式 spinner 文案
        with st.spinner("模型正在自我进化中 ..."):
            try:
                df_hash = f"{code}_{df['date'].min().date()}_{len(df)}"
                # 生成持久化路径：models/rl_{algo}_{code}_{时间戳}（SB3 自动加 .zip）
                model_path = os.path.join(
                    MODELS_DIR,
                    f"rl_{rl_algo.lower()}_{code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                rl_model = train_rl(df_hash, df, rl_algo, rl_timesteps, rl_window,
                                    rl_lr, rl_n_steps, save_path=model_path)
                # 写入模型索引（持久化，供「历史模型」加载）
                add_model_record(model_path, rl_algo, code, rl_window,
                                 rl_timesteps, len(df))
                st.session_state["rl_model"] = rl_model
                st.session_state["rl_window"] = rl_window
                st.session_state["rl_algo"] = rl_algo
                st.session_state["rl_train_result"] = {
                    "code": code,
                    "algo": rl_algo,
                    "timesteps": rl_timesteps,
                    "n_rows": len(df),
                    "ts": datetime.now().strftime("%H:%M:%S"),
                    "sharpe": None,  # 回测后回填
                    "total_return": None,
                }
                rl_ready = True
                # 持久化提示（不会像 toast 几秒后消失）
                st.success(
                    f"✅ {rl_algo} 训练完成！\n\n"
                    f"- 标的：{code}\n"
                    f"- 训练步数：{rl_timesteps}\n"
                    f"- 真实数据：{len(df)} 条\n"
                    f"- 完成时间：{st.session_state['rl_train_result']['ts']}\n"
                    f"- 模型已保存：`{os.path.basename(model_path)}.zip`\n\n"
                    f"现在下方「信号来源策略」下拉框已可选 **RL-{rl_algo}**，"
                    f"K 线图将显示其买卖点。刷新页面后可在侧边栏「历史模型」重新加载。"
                )
                st.toast(f"✅ {rl_algo} 训练完成并已保存", icon="🤖")
            except Exception as e:
                st.error(f"RL 训练失败: {e}")
elif "rl_model" in st.session_state:
    rl_model = st.session_state["rl_model"]
    rl_ready = True
    # 持久化「已训练」状态提示：刷新页面后仍可见，让用户知道有可用模型
    res = st.session_state.get("rl_train_result")
    if res:
        st.info(
            f"🤖 已加载训练好的 {res['algo']} 模型"
            f"（标的 {res['code']}，{res['n_rows']} 条数据，{res['timesteps']} 步，"
            f"训练于 {res['ts']}）。下方「信号来源策略」可选 RL-{res['algo']} 查看买卖点。"
        )
# 注意：不再自动加载 models/ppo_smoke.zip——该模型是在合成数据（随机噪声）上
# 训练的冒烟产物，在真实数据上信号毫无意义（曾导致"买入点全在下跌处"）。
# 必须由用户在真实数据上点击「开始训练」后才会启用 RL 策略。

if rl_ready:
    win = st.session_state.get("rl_window", rl_window)
    strategies[f"RL-{st.session_state.get('rl_algo', rl_algo)}"] = rl_policy(rl_model)

if not strategies:
    st.warning("请至少在侧边栏选择一个策略。")
    st.stop()

# =========================================================================
# 回测（所有选中策略统一 window）
# =========================================================================
backtest_window = st.session_state.get("rl_window", rl_window) if rl_ready else rl_window
with st.spinner("正在回测策略 ..."):
    summary, details = compare_strategies(
        df, strategies,
        window=backtest_window,
        transaction_cost=3e-4,
    )

# =========================================================================
# Tabs 模式：所有功能模块改为标签页导航，切换更快、页面更紧凑
# =========================================================================
tab_overview, tab_mtf, tab_flow, tab_sr, tab_risk, tab_alerts, tab_ai, tab_backtest, tab_grid, tab_rotation, tab_arbitrage, tab_sector, tab_portfolio, tab_paper, tab_optimizer, tab_broker, tab_ai_strategy, tab_factor = st.tabs([
    "📊 行情总览",      # 核心指标 + K线/成交量/买卖信号 + 形态识别
    "🔄 多周期趋势",    # 日/周/月多时间框架分析
    "💰 资金流向",      # OBV/CMF/A-D + 综合信号评分
    "📐 关键价位",      # 支撑/阻力位识别
    "🛡️ 风险管理",      # 交易结构计划（止损/止盈/凯利/分批/追踪）
    "🔔 智能盯盘",      # 条件预警中心
    "🤖 AI 报告",       # 结构化分析报告
    "📈 回测绩效",      # 净值曲线 + 策略对比 + 交易记录 + 绩效回顾
    "🔷 网格交易",      # 网格策略回测
    "🎯 ETF 轮动",      # 多因子轮动策略
    "💱 ETF 套利",      # 折溢价监控 & 套利机会
    "🌡️ 板块热力图",    # 行业板块排名 & 轮动分析
    "🧮 组合优化",      # 组合优化器（均值-方差/风险平价/BL/最大分散化）
    "💼 模拟交易",      # 模拟盘交易系统
    "🔧 参数寻优",      # Optuna 策略参数自动寻优
    "🔗 实盘对接",      # 券商 API 实盘交易
    "✨ AI 策略",       # AI 自然语言策略生成
    "🧬 因子分析",      # 因子库 + IC分析 + 多因子选股
], key="main_tabs")

with tab_overview:
    # =========================================================================
    # KPI 卡片：当前分析标的的"最优策略"指标
    # =========================================================================
    best_name = summary.iloc[0]["strategy"] if not summary.empty else list(strategies)[0]
    best = details.get(best_name, {})
    # 今日收益：用 df 最后一根 K 线的涨跌幅近似
    last_row = df.iloc[-1]
    today_ret = (last_row["close"] / last_row["close"] - 1) if "close" in last_row else 0
    # 改为：最近两根 K 线的涨跌
    if len(df) >= 2:
        today_ret = float(df.iloc[-1]["close"] / df.iloc[-2]["close"] - 1)
    else:
        today_ret = 0.0

    def kpi_card(label: str, value: str, delta: str,
                 is_positive: Optional[bool] = None, icon: str = "",
                 accent: Optional[str] = None) -> str:
        """生成自定义 KPI 卡片

        设计要点（亮色金融风）：
        - 极淡灰背景 + 左侧 4px 强彩色边条 = 视觉重心
        - 涨跌语义色：涨用红、跌用绿（A 股习惯）
        - 若提供 ``accent``，则用其作边条色（用于中性指标如夏普/回撤）
        - 无 box-shadow，靠边框 + 留白营造层次
        """
        # 边条颜色优先级：accent > is_positive > 中性灰
        if accent:
            bar_color = accent
            arrow = ""
        elif is_positive is True:
            bar_color = COLOR_UP
            arrow = "▲"
        elif is_positive is False:
            bar_color = COLOR_DOWN
            arrow = "▼"
        else:
            bar_color = COLOR_NEUTRAL
            arrow = ""

        # delta 数字颜色：涨跌用对应涨跌色；中性指标用 accent
        if is_positive is True:
            delta_color = COLOR_UP
        elif is_positive is False:
            delta_color = COLOR_DOWN
        elif accent:
            delta_color = accent
        else:
            delta_color = COLOR_TEXT_MUTED

        delta_html = (
            f'<span style="color:{delta_color}; font-size:0.88rem; '
            f'font-weight:600; letter-spacing:0.2px;">'
            f'{arrow} {delta}</span>' if delta else ""
        )
        # 卡片背景：极淡灰，与主背景区分开
        return f"""
        <div style="background-color:#f6f8fa;
                    border-radius:10px; padding:18px 20px;
                    border:1px solid {COLOR_BORDER};
                    border-left:4px solid {bar_color};
                    height:100%; box-sizing:border-box;
                    transition: box-shadow 0.2s ease;">
            <div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem;
                        text-transform:uppercase; letter-spacing:0.6px;
                        font-weight:600; margin-bottom:8px;">
                {icon} {label}
            </div>
            <div style="font-family:Consolas,'JetBrains Mono',monospace;
                        font-size:1.7rem; font-weight:600;
                        color:{COLOR_TEXT}; margin-bottom:6px; letter-spacing:-0.5px;">
                {value}
            </div>
            {delta_html}
        </div>
        """

    st.markdown("#### 📊 核心指标")
    k1, k2, k3, k4 = st.columns(4)
    net = best.get("final_net_worth", 0)
    delta_net = best.get("total_return", 0)
    sharpe = best.get("sharpe", 0)
    mdd = best.get("max_drawdown", 0)
    # 4 个 KPI 用不同强调色：净值/今日收益按涨跌、夏普=金融蓝、回撤=琥珀
    with k1:
        st.markdown(kpi_card("当前净值", f"{net:,.0f}", f"{delta_net:+.2%}",
                             is_positive=(delta_net >= 0), icon="💰",
                             accent=COLOR_ACCENT), unsafe_allow_html=True)
    with k2:
        st.markdown(kpi_card("今日收益", f"{today_ret:+.2%}", "",
                             is_positive=(today_ret >= 0), icon="📈",
                             accent="#0ea5e9"), unsafe_allow_html=True)  # 天蓝
    with k3:
        sharpe_label = "优" if sharpe >= 1 else ("良" if sharpe >= 0 else "差")
        st.markdown(kpi_card("夏普比率", f"{sharpe:.3f}", sharpe_label,
                             icon="⚖️", accent=COLOR_ACCENT), unsafe_allow_html=True)
    with k4:
        mdd_warn = "⚠️ 风险" if mdd < -0.1 else "风险可控"
        st.markdown(kpi_card("最大回撤", f"{mdd:+.2%}", mdd_warn,
                             icon="🛡️", accent="#d97706"), unsafe_allow_html=True)  # 琥珀

    st.markdown(
        f'<div style="margin-top:12px; margin-bottom:18px; color:{COLOR_TEXT_MUTED}; '
        f'font-size:0.88rem; padding:10px 14px; background-color:#f6f8fa; '
        f'border-radius:6px; border:1px solid {COLOR_BORDER};">'
        f'🎯 最优策略：<span style="color:{COLOR_BUY}; font-weight:600;">{best_name}</span> · '
        f'总收益 <span style="color:{COLOR_UP if best.get("total_return",0) >=0 else COLOR_DOWN}; font-weight:600;">'
        f'{best.get("total_return",0):+.2%}</span> · '
        f'年化 <span style="color:{COLOR_UP if best.get("annualized_return",0) >=0 else COLOR_DOWN}; font-weight:600;">'
        f'{best.get("annualized_return",0):+.2%}</span> · '
        f'胜率 {best.get("win_rate",0):.1%} · '
        f'交易笔数 {best.get("n_buys",0) + best.get("n_sells",0)}'
        f'</div>',
        unsafe_allow_html=True
    )

    # 指标含义解释（新手友好）
    with st.expander("📖 这些指标是什么意思？", expanded=False):
        st.markdown(
            "**净值**：投入 10 万本金，按策略交易后现在的总资产。>10 万=盈利，<10 万=亏损。\n\n"
            "**今日收益**：最近一根 K 线的涨跌幅（日线=昨天相比前天的涨跌）。\n\n"
            "**夏普比率**：衡量「每承担 1 单位风险获得多少超额收益」。>1 优秀，0-1 一般，<0 亏损。"
            "新手记住：越高越好。\n\n"
            "**最大回撤**：从历史最高点跌到最低点的最大跌幅。反映最坏情况下会亏多少。"
            "例如 -20% 表示最多时亏了 20%。\n\n"
            "**胜率**：盈利交易笔数 ÷ 总交易笔数。50% 以上算不错。\n\n"
            "**年化收益**：把策略收益换算成一年的收益率，方便和银行理财对比。"
        )

    st.divider()

    # =========================================================================
    # 核心图表区：K线 + 成交量 + RSI + 买卖信号 + 形态识别
    # =========================================================================
    st.markdown("#### 📉 K 线走势 · 成交量 · 买卖信号")

    # --- 图表形态识别（类似 KairoTrend 的 pattern recognition）---
    detected_patterns = detect_patterns(df, window=3, lookback=60)
    with st.expander(
        f"🔍 图表形态识别"
        f"{' · 已识别 ' + str(len(detected_patterns)) + ' 个形态' if detected_patterns else ' · 近期无明显形态'}",
        expanded=len(detected_patterns) > 0,
    ):
        if detected_patterns:
            st.markdown(patterns_summary(detected_patterns))
            st.caption("注：形态识别基于局部极值点规则，置信度仅供参考，不构成投资建议。")
        else:
            st.caption("近期 60 个交易日内未识别到明显图表形态。可尝试切换标的或调整时间范围。")

    # 信号来源策略选择
    sig_strategy = st.selectbox(
        "📊 在 K 线上标记哪个策略的买卖点？", list(details.keys()),
        index=0, key="sig_select",
        help="不同策略的买卖时机不同，选一个查看它在 K 线上的买卖位置"
    )
    sig_detail = details[sig_strategy]

    with st.expander("📖 K 线图怎么看？", expanded=False):
        st.markdown(
            "**K 线**：每根柱子代表一天。红色=涨，绿色=跌（A 股习惯）。\n"
            "柱子实体=开盘到收盘的价格区间，细线（影线）=当天最高最低价。\n\n"
            "**MA5/MA20**：黄色=5 日均线，蓝色=20 日均线。反映短期和中期趋势。\n\n"
            "**成交量**：中间副图柱状图，反映交易活跃度。\n\n"
            "**RSI**：底部副图，0-100 区间。>70 超买（可能回调），<30 超卖（可能反弹）。\n\n"
            "**买卖信号**：黄色▲=买入信号，紫色▼=卖出信号。"
        )

    # 对齐信号到 df：按日期匹配，避免不同策略信号长度与 df 行数不一致导致 ValueError
    # trade_signals 中的 date 是动作触发当天的日期字符串；同一天可能多次动作，取最后一个
    from collections import OrderedDict

    df_disp = df.copy().reset_index(drop=True)
    df_disp["date_str"] = df_disp["date"].dt.strftime("%Y-%m-%d")

    signals = sig_detail.get("trade_signals", [])
    if signals:
        action_by_date: Dict[str, int] = OrderedDict()
        for s in signals:
            action_by_date[str(s["date"])] = int(s["action"])
        df_disp["action"] = df_disp["date_str"].apply(lambda d: action_by_date.get(d, 0))
    else:
        df_disp["action"] = 0

    buy_mask = df_disp["action"] == 1
    sell_mask = df_disp["action"] == 2

    # 构造子图：3 行（K线+MA / 成交量 / RSI）
    fig_k = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.55, 0.2, 0.25],
        vertical_spacing=0.04,
        subplot_titles=("K 线 + MA + 买卖信号", "成交量", "RSI(14)"),
    )

    # --- K 线（涨红跌绿，中国习惯）---
    fig_k.add_trace(go.Candlestick(
        x=df_disp["date"], open=df_disp["open"], high=df_disp["high"],
        low=df_disp["low"], close=df_disp["close"], name="K线",
        increasing_line_color=COLOR_UP, decreasing_line_color=COLOR_DOWN,
        increasing_fillcolor=COLOR_UP, decreasing_fillcolor=COLOR_DOWN,
        increasing_line_width=1, decreasing_line_width=1,
    ), row=1, col=1)

    # MA 均线
    if "ma5" in df_disp.columns:
        fig_k.add_trace(go.Scatter(
            x=df_disp["date"], y=df_disp["ma5"], mode="lines", name=f"MA5",
            line=dict(color=COLOR_MA5, width=1.3),
        ), row=1, col=1)
    if "ma20" in df_disp.columns:
        fig_k.add_trace(go.Scatter(
            x=df_disp["date"], y=df_disp["ma20"], mode="lines", name=f"MA20",
            line=dict(color=COLOR_MA20, width=1.3),
        ), row=1, col=1)

    # 买入信号（黄色 ▲，置于 low 下方）
    fig_k.add_trace(go.Scatter(
        x=df_disp.loc[buy_mask, "date"], y=df_disp.loc[buy_mask, "low"] * 0.992,
        mode="markers", name="买入 ▲",
        marker=dict(symbol="triangle-up", size=13, color=COLOR_BUY,
                    line=dict(width=1, color="rgba(255,255,255,0.2)"), opacity=0.95),
        text=[f"买入 {p:.3f}" for p in df_disp.loc[buy_mask, "close"]],
        hovertemplate="%{x}<br>%{text}<extra></extra>",
    ), row=1, col=1)

    # 卖出信号（紫色 ▼，置于 high 上方）
    fig_k.add_trace(go.Scatter(
        x=df_disp.loc[sell_mask, "date"], y=df_disp.loc[sell_mask, "high"] * 1.008,
        mode="markers", name="卖出 ▼",
        marker=dict(symbol="triangle-down", size=13, color=COLOR_SELL,
                    line=dict(width=1, color="rgba(255,255,255,0.2)"), opacity=0.95),
        text=[f"卖出 {p:.3f}" for p in df_disp.loc[sell_mask, "close"]],
        hovertemplate="%{x}<br>%{text}<extra></extra>",
    ), row=1, col=1)

    # --- 图表形态标注（关键点连线 + 颈线/突破价位）---
    # 在 K 线第一行叠加识别到的形态：用虚线连接关键点 + 水平线标颈线/突破
    for pat in detected_patterns[:2]:  # 最多标注 2 个形态，避免图面过乱
        kp = pat.get("key_points", [])
        if len(kp) >= 2:
            # 关键点连线（形态轮廓）
            kp_x = [df_disp.iloc[idx]["date"] for idx, _ in kp]
            kp_y = [price for _, price in kp]
            dir_color = COLOR_DOWN if pat["direction"] == "看跌" else (
                COLOR_UP if pat["direction"] == "看涨" else COLOR_NEUTRAL)
            fig_k.add_trace(go.Scatter(
                x=kp_x, y=kp_y, mode="lines+markers",
                name=f"形态: {pat['name']}",
                line=dict(color=dir_color, width=1.5, dash="dot"),
                marker=dict(size=8, color=dir_color),
                hovertemplate=f"{pat['name']}<br>%{{x}}<br>%{{y:.3f}}<extra></extra>",
            ), row=1, col=1)
        # 颈线 / 突破价位水平线
        level = pat.get("breakout_price") or pat.get("neckline")
        if level and pat.get("neckline"):
            fig_k.add_hline(
                y=level, line_dash="dash", line_color=dir_color,
                annotation_text=f"{pat['name']} 颈线 {level:.3f}",
                annotation_position="top left",
                annotation_font=dict(size=10, color=dir_color),
                opacity=0.7, row=1, col=1,
            )

    # --- 成交量（涨红跌绿）---
    vol_colors = [COLOR_UP if c >= o else COLOR_DOWN
                  for c, o in zip(df_disp["close"], df_disp["open"])]
    fig_k.add_trace(go.Bar(
        x=df_disp["date"], y=df_disp["volume"], name="成交量",
        marker_color=vol_colors, opacity=0.7,
        showlegend=False,
    ), row=2, col=1)

    # --- RSI ---
    if "rsi" in df_disp.columns:
        fig_k.add_trace(go.Scatter(
            x=df_disp["date"], y=df_disp["rsi"], mode="lines", name="RSI",
            line=dict(color=COLOR_RSI, width=1.4),
        ), row=3, col=1)
        fig_k.add_hline(y=70, line_dash="dash", line_color=COLOR_UP,
                        annotation_text="超买 70", row=3, col=1, opacity=0.6)
        fig_k.add_hline(y=30, line_dash="dash", line_color=COLOR_DOWN,
                        annotation_text="超卖 30", row=3, col=1, opacity=0.6)
        fig_k.add_hrect(y0=30, y1=70, fillcolor="#9e9e9e", opacity=0.05, row=3, col=1)

    # X 轴：rangeselector + rangeslider
    fig_k.update_xaxes(
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1月", step="month", stepmode="backward"),
                dict(count=3, label="3月", step="month", stepmode="backward"),
                dict(count=6, label="6月", step="month", stepmode="backward"),
                dict(count=1, label="1年", step="year", stepmode="backward"),
                dict(step="all", label="全部"),
            ]),
            bgcolor=COLOR_CARD, activecolor=COLOR_ACCENT,
            font=dict(color=COLOR_TEXT, size=11),
        ),
        row=1, col=1,
    )
    # 给最后一行（RSI）的 x 轴加 rangeslider
    fig_k.update_xaxes(rangeslider=dict(visible=True, thickness=0.04), row=3, col=1)

    # 全局布局：亮色主题
    fig_k.update_layout(
        height=820,
        template="plotly_white",
        plot_bgcolor=COLOR_CARD,
        paper_bgcolor=COLOR_BG,
        font=dict(family="Consolas, JetBrains Mono, monospace", size=12, color=COLOR_TEXT),
        legend=dict(orientation="h", y=1.06, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=COLOR_TEXT)),
        margin=dict(l=50, r=20, t=60, b=20),
        xaxis_rangeslider_visible=False,  # 第一行不显示自带 slider（用自定义）
    )
    fig_k.update_yaxes(title_text="价格", row=1, col=1, gridcolor="#eaeef2",
                       color=COLOR_TEXT_MUTED)
    fig_k.update_yaxes(title_text="成交量", row=2, col=1, gridcolor="#eaeef2",
                       color=COLOR_TEXT_MUTED)
    fig_k.update_yaxes(title_text="RSI", row=3, col=1, gridcolor="#eaeef2",
                       range=[0, 100], color=COLOR_TEXT_MUTED)
    fig_k.update_xaxes(gridcolor="#eaeef2", color=COLOR_TEXT_MUTED)

    st.plotly_chart(fig_k, use_container_width=True)

    # =========================================================================
    # 日内走势（Phase 3：分钟级 K 线 + VWAP + 成交量）
    # =========================================================================
    with st.expander("📉 日内走势（分钟级）", expanded=False):
        try:
            intraday_df = get_provider(use_cache).get_intraday_data(code, period="5")
            if intraday_df is not None and not intraday_df.empty and len(intraday_df) > 5:
                # VWAP 计算
                if "amount" in intraday_df.columns and "volume" in intraday_df.columns:
                    cum_amount = intraday_df["amount"].cumsum()
                    cum_vol = intraday_df["volume"].cumsum()
                    intraday_df["vwap"] = cum_amount / cum_vol.replace(0, np.nan)
                # 分钟 K 线
                fig_intra = go.Figure()
                fig_intra.add_trace(go.Candlestick(
                    x=intraday_df["datetime"], open=intraday_df["open"],
                    high=intraday_df["high"], low=intraday_df["low"],
                    close=intraday_df["close"], name="5min K线",
                    increasing_line_color="red", decreasing_line_color="green",
                ))
                if "vwap" in intraday_df.columns:
                    fig_intra.add_trace(go.Scatter(
                        x=intraday_df["datetime"], y=intraday_df["vwap"],
                        name="VWAP", line=dict(color="orange", width=1.5),
                    ))
                fig_intra.update_layout(height=400, xaxis_rangeslider_visible=False,
                                        margin=dict(l=20, r=20, t=30, b=20),
                                        title=f"{code} 日内 5 分钟 K 线")
                st.plotly_chart(fig_intra, use_container_width=True)
                # 成交量柱状图
                if "volume" in intraday_df.columns:
                    fig_vol_intra = go.Figure(data=go.Bar(
                        x=intraday_df["datetime"], y=intraday_df["volume"],
                        marker_color="#1f6feb", name="成交量",
                    ))
                    fig_vol_intra.update_layout(height=150, margin=dict(l=20, r=20, t=10, b=20),
                                                title="日内成交量")
                    st.plotly_chart(fig_vol_intra, use_container_width=True)
            else:
                st.info("暂无分钟级数据（可能非交易时段或数据源未返回）")
        except Exception as e:
            st.warning(f"分钟级数据获取失败: {e}（日线功能不受影响）")

with tab_mtf:
    # =========================================================================
    # 多时间框架分析（类似 KairoTrend 的 Multi-timeframe structure）
    # =========================================================================
    st.markdown("#### 🔄 多时间框架分析（日 / 周 / 月）")
    mtf = multi_timeframe_analysis(df)

    # 共振状态横幅
    if mtf["alignment"] == "一致看涨":
        banner_color = "#16a34a"  # 绿
        banner_bg = "#f0fdf4"
    elif mtf["alignment"] == "一致看跌":
        banner_color = "#dc2626"  # 红
        banner_bg = "#fef2f2"
    elif mtf["alignment"] == "整体震荡":
        banner_color = "#6b7280"  # 灰
        banner_bg = "#f9fafb"
    else:  # 周期分歧
        banner_color = "#d97706"  # 琥珀
        banner_bg = "#fffbeb"

    st.markdown(
        f'<div style="background-color:{banner_bg}; padding:14px 18px; '
        f'border-radius:8px; border-left:4px solid {banner_color}; '
        f'margin-bottom:14px;">'
        f'<div style="color:{banner_color}; font-size:1.05rem; font-weight:600;">'
        f'{mtf["alignment"]}（bias = {mtf["bias_score"]:+.0f}）</div>'
        f'<div style="color:{COLOR_TEXT}; font-size:0.88rem; margin-top:4px;">'
        f'{mtf["recommendation"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 三周期卡片：日 / 周 / 月
    mtf_cols = st.columns(3)
    for col, key, label in [
        (mtf_cols[0], "daily", "📅 日线"),
        (mtf_cols[1], "weekly", "🗓 周线"),
        (mtf_cols[2], "monthly", "📆 月线"),
    ]:
        t = mtf[key]
        dir_color = COLOR_UP if t["direction"] == "看涨" else (
            COLOR_DOWN if t["direction"] == "看跌" else COLOR_NEUTRAL)
        arrow = "▲" if t["ret_period"] > 0 else "▼"
        rsi_state = "超买" if t["rsi"] > 70 else ("超卖" if t["rsi"] < 30 else "中性")
        col.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {dir_color}; border-radius:8px; padding:14px 16px; '
            f'height:100%; box-sizing:border-box;">'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
            f'text-transform:uppercase; letter-spacing:0.5px;">{label}</div>'
            f'<div style="color:{dir_color}; font-size:1.05rem; font-weight:600; '
            f'margin:4px 0;">{t["direction"]}</div>'
            f'<div style="font-family:Consolas,monospace; font-size:1.4rem; '
            f'color:{COLOR_TEXT}; font-weight:600;">{t["close"]:.3f}</div>'
            f'<div style="font-family:Consolas,monospace; color:{dir_color}; '
            f'font-size:0.85rem; margin-top:2px;">{arrow} {t["ret_period"]:+.2%}（近5周期）</div>'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.75rem; margin-top:8px;">'
            f'RSI {t["rsi"]:.1f}（{rsi_state}）· 强度 {t["strength"]:.0%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 新手解释
    with st.expander("📖 多时间框架分析怎么读？", expanded=False):
        st.markdown(
            "**为什么看多周期？** 单一周期容易被噪音骗，多周期共振 = 信号更可靠。\n\n"
            "- **一致看涨**：日/周/月都看涨 → 趋势强劲，可逢低做多\n"
            "- **一致看跌**：日/周/月都看跌 → 趋势强劲，建议观望或减仓\n"
            "- **周期分歧**：日线看涨但月线看跌 → 方向不明，注意风险\n"
            "- **强度**：价格偏离 MA20 的幅度（0~100%），反映趋势强弱\n\n"
            "*本分析将日线数据自动 resample 到周/月线，零额外网络调用。*"
        )

with tab_flow:
    # =========================================================================
    # 资金流向 + 多因子综合评分（类似 KairoTrend 的 Signal Scoring）
    # =========================================================================
    st.markdown("#### 💰 资金流向 + 综合信号评分")

    # 资金流向指标（OBV / CMF / A-D 吸筹派发）
    ff = fund_flow_summary(df)

    # 评分卡颜色
    if ff["flow_bias"] == "净流入":
        ff_banner_color = "#16a34a"
        ff_banner_bg = "#f0fdf4"
    elif ff["flow_bias"] == "净流出":
        ff_banner_color = "#dc2626"
        ff_banner_bg = "#fef2f2"
    else:
        ff_banner_color = "#6b7280"
        ff_banner_bg = "#f9fafb"

    st.markdown(
        f'<div style="background-color:{ff_banner_bg}; padding:12px 16px; '
        f'border-radius:8px; border-left:4px solid {ff_banner_color}; '
        f'margin-bottom:14px;">'
        f'<div style="color:{ff_banner_color}; font-size:1.0rem; font-weight:600;">'
        f'资金流向：{ff["flow_bias"]}（资金流分项 {ff["flow_score"]:.1f}/10）</div>'
        f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-top:4px;">'
        f'OBV {ff["obv_trend"]}（斜率 {ff["obv_slope"]:+.2f}）· '
        f'CMF(20) {ff["cmf"]:+.3f} {ff["cmf_state"]} · '
        f'A/D {ff["ad_trend"]}（斜率 {ff["ad_slope"]:+.2f}）</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 资金流三指标卡片
    ff_cols = st.columns(3)
    ff_card_data = [
        ("📊 OBV 能量潮", "obv", "OBV 是把每日的成交量按涨跌符号累加得到的趋势线。"
         "OBV 上行 = 资金认可上涨，OBV 下行 = 资金在撤退。"),
        ("💧 CMF(20) 钱德动量", "cmf", "CMF 用收盘价在当日 high-low 区间内的位置"
         "给成交量加权后求和。正 = 资金净流入，负 = 资金净流出。"),
        ("🏦 A/D 吸筹派发", "ad", "A/D 与 OBV 类似但用价格位置加权，对小阳小阴更敏感。"
         "A/D 上行 = 主力在吸筹，下行 = 主力在派发。"),
    ]
    for col, (title, key, hint) in zip(ff_cols, ff_card_data):
        if key == "obv":
            val_text = ff["obv_trend"]
            slope = ff["obv_slope"]
            accent = COLOR_UP if ff["obv_trend"] == "上行" else (
                COLOR_DOWN if ff["obv_trend"] == "下行" else COLOR_NEUTRAL)
        elif key == "cmf":
            val_text = f"{ff['cmf']:+.3f}"
            slope = ff["cmf"]
            accent = COLOR_UP if ff["cmf"] > 0.05 else (
                COLOR_DOWN if ff["cmf"] < -0.05 else COLOR_NEUTRAL)
        else:
            val_text = ff["ad_trend"]
            slope = ff["ad_slope"]
            accent = COLOR_UP if ff["ad_trend"] == "上行" else (
                COLOR_DOWN if ff["ad_trend"] == "下行" else COLOR_NEUTRAL)

        col.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {accent}; border-radius:8px; padding:12px 14px; '
            f'height:100%; box-sizing:border-box;">'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
            f'text-transform:uppercase; letter-spacing:0.5px;">{title}</div>'
            f'<div style="color:{accent}; font-size:1.15rem; font-weight:600; '
            f'margin:4px 0;">{val_text}</div>'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; line-height:1.4;">'
            f'{hint}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 量价配合 / 背离提示
    if ff.get("volume_price_synergy"):
        st.markdown(
            f'<div style="color:#16a34a; font-size:0.85rem; margin:4px 0 14px;">'
            f'✅ 量价齐升：价格上涨 + 成交量配合，强势信号</div>',
            unsafe_allow_html=True,
        )

    # 多因子综合评分（复用 mtf + detected_patterns）
    score = composite_score(df, mtf=mtf, pattern_result=detected_patterns)

    # 评分仪表横幅
    if score["total"] >= 8.0:
        score_color, score_bg = "#16a34a", "#f0fdf4"
    elif score["total"] >= 6.5:
        score_color, score_bg = "#22c55e", "#f0fdf4"
    elif score["total"] >= 4.5:
        score_color, score_bg = "#6b7280", "#f9fafb"
    elif score["total"] >= 3.0:
        score_color, score_bg = "#f97316", "#fff7ed"
    else:
        score_color, score_bg = "#dc2626", "#fef2f2"

    st.markdown(
        f'<div style="background-color:{score_bg}; padding:16px 18px; '
        f'border-radius:8px; border-left:5px solid {score_color}; '
        f'margin:8px 0 14px;">'
        f'<div style="display:flex; align-items:baseline; gap:12px; flex-wrap:wrap;">'
        f'<div style="color:{score_color}; font-size:1.3rem; font-weight:700;">'
        f'{score["emoji"]} {score["level"]}</div>'
        f'<div style="color:{score_color}; font-size:2.0rem; font-weight:700; '
        f'font-family:Consolas,monospace;">{score["total"]:.1f}'
        f'<span style="font-size:0.9rem; color:{COLOR_TEXT_MUTED}; font-weight:500;">'
        f' / 10</span></div>'
        f'</div>'
        f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem; margin-top:4px;">'
        f'权重：趋势 {score["weights"]["trend"]:.0%} · 动量 {score["weights"]["momentum"]:.0%} '
        f'· 资金 {score["weights"]["flow"]:.0%} · 形态 {score["weights"]["pattern"]:.0%}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # 评分四维明细
    score_cols = st.columns(4)
    label_map = {
        "trend": ("📅 多周期趋势", COLOR_ACCENT),
        "momentum": ("⚡ 动量(RSI/涨跌)", "#0ea5e9"),
        "flow": ("💧 资金流向", "#16a34a"),
        "pattern": ("🔍 形态识别", "#a855f7"),
    }
    for col, key in zip(score_cols, ("trend", "momentum", "flow", "pattern")):
        comp = score["components"][key]
        label, accent = label_map[key]
        s = comp["score"]
        if s >= 7:
            s_color = "#16a34a"
        elif s >= 5.5:
            s_color = "#22c55e"
        elif s >= 4.5:
            s_color = "#6b7280"
        elif s >= 3:
            s_color = "#f97316"
        else:
            s_color = "#dc2626"

        # 进度条（HTML 模拟）
        pct = max(0, min(100, s * 10))
        bar_html = (
            f'<div style="background:{COLOR_BORDER}; height:6px; border-radius:3px; '
            f'margin:8px 0 6px; overflow:hidden;">'
            f'<div style="background:{s_color}; width:{pct}%; height:100%; '
            f'border-radius:3px; transition:width 0.3s;"></div></div>'
        )

        # 关键依据（最多 2 条）
        reasons_html = ""
        for r in comp["reasons"][:2]:
            reasons_html += (
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
                f'line-height:1.5; margin-top:2px;">· {r}</div>'
            )

        col.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {accent}; border-radius:8px; padding:14px 16px; '
            f'height:100%; box-sizing:border-box;">'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
            f'text-transform:uppercase; letter-spacing:0.5px;">{label}</div>'
            f'<div style="color:{s_color}; font-size:1.6rem; font-weight:700; '
            f'font-family:Consolas,monospace; margin:2px 0 0;">{s:.1f}'
            f'<span style="font-size:0.8rem; color:{COLOR_TEXT_MUTED}; font-weight:500;">'
            f' / 10</span></div>'
            f'{bar_html}'
            f'{reasons_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # 新手解释
    with st.expander("📖 资金流 + 评分怎么读？", expanded=False):
        st.markdown(
            "**OBV / CMF / A-D 三大资金指标**\n\n"
            "- **OBV**：把成交量按涨跌符号累加，是最朴素的资金线。OBV 创新高 + 价格创新高 = 趋势确认。\n"
            "- **CMF**：用 close 在 high-low 区间内的位置加权（多分配给小阳线的量、少分配给小阴线的量），"
            "更准反映'真实资金方向'。\n"
            "- **A/D**：与 OBV 类似但用价格位置加权，对小阴小阳敏感度更高，适合判断主力吸筹/派发。\n\n"
            "**综合评分（0-10）怎么算？**\n\n"
            "| 维度 | 权重 | 内容 |\n"
            "|---|---|---|\n"
            f"| 多周期趋势 | {score['weights']['trend']:.0%} | 日/周/月趋势方向 + 价格/MA20 偏离 |\n"
            f"| 动量 | {score['weights']['momentum']:.0%} | RSI + 近 5/20 日涨跌 |\n"
            f"| 资金流向 | {score['weights']['flow']:.0%} | OBV + CMF + A-D 综合 + 量价配合 |\n"
            f"| 形态识别 | {score['weights']['pattern']:.0%} | 已识别的看涨/看跌形态 |\n\n"
            "**等级划分**：≥8 强烈看多 / 6.5-8 看多 / 4.5-6.5 中性 / 3-4.5 看空 / <3 强烈看空。\n\n"
            "*评分可解释：每张卡片的'关键依据'列出了具体加分扣分项，避免黑盒。*"
        )

with tab_sr:
    # =========================================================================
    # 支撑/阻力位识别（类似 KairoTrend 的 Support/Resistance）
    # =========================================================================
    st.markdown("#### 📐 支撑 / 阻力位识别")
    sr = find_support_resistance(df, lookback=120, n_levels=6)

    if sr and sr.get("levels"):
        cp = sr["current_price"]

        # 把支撑阻力按价格排序，在当前价上下标注
        sr_levels = sorted(sr["levels"], key=lambda x: x["price"])

        # 用表格展示
        sr_data = []
        for lv in sr_levels:
            dist = (lv["price"] - cp) / cp * 100
            sr_data.append({
                "价格": f"{lv['price']:.4f}",
                "类型": "🛑 阻力" if lv["type"] == "resistance" else "🟢 支撑",
                "距当前价": f"{dist:+.1f}%",
                "强度": f"{lv['strength']:.1f}",
                "方法": lv["method"],
            })
        st.dataframe(sr_data, use_container_width=True, hide_index=True)

        # 关键价位摘要横幅
        nr = sr.get("nearest_resistance")
        ns = sr.get("nearest_support")
        nr_dist = f"+{(nr - cp) / cp * 100:.1f}%" if nr else "—"
        ns_dist = f"-{(cp - ns) / cp * 100:.1f}%" if ns else "—"
        nr_text = f"{nr:.4f} ({nr_dist})" if nr else "—"
        ns_text = f"{ns:.4f} ({ns_dist})" if ns else "—"
        st.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-radius:8px; padding:12px 16px; margin:8px 0;">'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">当前价 </span>'
            f'<span style="color:{COLOR_TEXT}; font-weight:600; font-family:Consolas,monospace;">{cp:.4f}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:20px;">上方阻力 </span>'
            f'<span style="color:{COLOR_DOWN}; font-weight:600; font-family:Consolas,monospace;">{nr_text}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:20px;">下方支撑 </span>'
            f'<span style="color:{COLOR_UP}; font-weight:600; font-family:Consolas,monospace;">{ns_text}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with st.expander("📖 支撑/阻力怎么读？", expanded=False):
        st.markdown(
            "**支撑位**：价格下跌时容易'撑住'的价位，买方倾向于在此进场。\n\n"
            "**阻力位**：价格上涨时容易'受阻'的价位，卖方倾向于在此出场。\n\n"
            "**识别方法**：\n"
            "- **swing 聚类**：把近期局部极值点（swing high/low）中价格接近的聚成一簇，"
            "簇内点数越多 = 越关键。\n"
            "- **成交密集区**（Volume Profile）：按价格区间统计成交量，"
            "成交量峰值 = 密集成交区，往往是强支撑/阻力。\n\n"
            "*强度 = 簇内点数 + 成交量权重，越高越关键。*"
        )

with tab_risk:
    # =========================================================================
    # 风险管理（类似 KairoTrend 的 Risk Management）
    # =========================================================================
    st.markdown("#### 🛡️ 风险管理 · 交易结构计划")

    # 交互参数
    risk_cols = st.columns(4)
    with risk_cols[0]:
        risk_account = st.number_input(
            "账户本金（元）", min_value=1000, value=100000, step=10000,
            help="你的总资金量，用于计算仓位")
    with risk_cols[1]:
        risk_pct = st.slider(
            "单笔风险比例", min_value=0.5, max_value=5.0, value=1.0, step=0.5,
            help="单笔最大亏损占账户比例。1% = 保守，3% = 激进") / 100
    with risk_cols[2]:
        risk_atr_mult = st.slider(
            "止损 ATR 乘数", min_value=1.0, max_value=3.0, value=1.5, step=0.5,
            help="止损 = 入场 ± N×ATR。1.0=紧止损，2.0=宽止损")
    with risk_cols[3]:
        risk_direction = st.selectbox(
            "方向", ["做多", "做空"], index=0,
            help="做多=看涨，做空=看跌")

    # 生成交易计划
    risk_plan_result = risk_plan(
        df,
        account_size=float(risk_account),
        risk_pct=float(risk_pct),
        atr_mult_stop=float(risk_atr_mult),
        direction="long" if risk_direction == "做多" else "short",
        support=sr.get("nearest_support") if sr else None,
        resistance=sr.get("nearest_resistance") if sr else None,
    )

    if risk_plan_result and risk_plan_result.get("entry", 0) > 0:
        rp = risk_plan_result
        is_long = rp["direction"] == "做多"

        # 止损止盈可视化
        entry = rp["entry"]
        sl = rp["stop_loss"]
        tps = rp["take_profits"]

        # 计算各价位相对入场价距离
        sl_dist = (sl - entry) / entry * 100
        tp_dists = [(tp["price"] - entry) / entry * 100 for tp in tps]

        # 主横幅：入场 + 仓位 + 风险
        pos_color = COLOR_UP if is_long else COLOR_DOWN
        st.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {pos_color}; border-radius:8px; padding:14px 18px; '
            f'margin:8px 0 14px;">'
            f'<div style="display:flex; align-items:baseline; gap:16px; flex-wrap:wrap;">'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">方向</span><br>'
            f'<span style="color:{pos_color}; font-weight:600;">{rp["direction"]}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">入场价</span><br>'
            f'<span style="color:{COLOR_TEXT}; font-weight:600; font-family:Consolas,monospace;">{entry:.4f}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">ATR({rp["atr_period"]})</span><br>'
            f'<span style="color:{COLOR_TEXT}; font-family:Consolas,monospace;">{rp["atr"]:.4f}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">建议仓位</span><br>'
            f'<span style="color:{COLOR_ACCENT}; font-weight:600; font-family:Consolas,monospace;">'
            f'{rp["shares"]} 股</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">资金占比</span><br>'
            f'<span style="color:{COLOR_TEXT}; font-family:Consolas,monospace;">{rp["position_pct"]:.1%}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">最大亏损</span><br>'
            f'<span style="color:{COLOR_DOWN}; font-weight:600; font-family:Consolas,monospace;">'
            f'{rp["max_loss"]:.0f} 元</span></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        # 止损/止盈卡片
        tp_cols = st.columns(1 + len(tps))
        # 止损卡
        sl_color = COLOR_DOWN if is_long else COLOR_UP
        tp_cols[0].markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {sl_color}; border-radius:8px; padding:14px 16px;">'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
            f'text-transform:uppercase; letter-spacing:0.5px;">🛑 止损</div>'
            f'<div style="color:{sl_color}; font-size:1.5rem; font-weight:700; '
            f'font-family:Consolas,monospace; margin:4px 0;">{sl:.4f}</div>'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">'
            f'{sl_dist:+.1f}% · 每股风险 {rp["risk_per_share"]:.4f}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        # 止盈卡
        for i, (col, tp) in enumerate(zip(tp_cols[1:], tps)):
            tp_color = COLOR_UP if is_long else COLOR_DOWN
            col.markdown(
                f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
                f'border-left:4px solid {tp_color}; border-radius:8px; padding:14px 16px;">'
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.72rem; '
                f'text-transform:uppercase; letter-spacing:0.5px;">🎯 止盈 {tp["rr"]:.0f}R</div>'
                f'<div style="color:{tp_color}; font-size:1.5rem; font-weight:700; '
                f'font-family:Consolas,monospace; margin:4px 0;">{tp["price"]:.4f}</div>'
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem;">'
                f'{tp_dists[i]:+.1f}%{tp["note"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 文字说明
        st.markdown(f"*{rp['rationale']}*")

    with st.expander("📖 风险管理怎么用？", expanded=False):
        st.markdown(
            "**核心理念**：先管下行，再谈盈利。每笔交易进场前就要想好'亏多少走人'。\n\n"
            "**ATR 止损**：用平均真实波幅（ATR）衡量波动大小，"
            f"止损 = 入场价 ± {risk_atr_mult}×ATR。波动大 → 止损放宽，避免被噪音洗出。\n\n"
            "**仓位反推**：基于'单笔最大亏损 = 账户 × 风险比例'反推可买股数。\n"
            "例：账户 10 万，风险 1% → 单笔最多亏 1000 元。"
            "若每股风险 0.35 元 → 可买 2857 股。\n\n"
            "**盈亏比（R）**：止盈目标按风险倍数设定。1R = 盈亏比 1:1，2R = 1:2。\n"
            "- 1R 保守止盈，2R 标准目标，3R 扩展目标\n"
            "- 建议分批止盈：1R 平半仓，2R 平剩余\n\n"
            "*本模块仅供参考，不构成投资建议。*"
        )

        # ---- 高级：凯利公式 ----
        st.markdown("#### 📐 凯利公式最优仓位")
        kelly_cols = st.columns(3)
        with kelly_cols[0]:
            kelly_win = st.slider("胜率（%）", min_value=10, max_value=90, value=55, step=5,
                                  help="历史胜率。55% = 一半以上交易盈利") / 100
        with kelly_cols[1]:
            kelly_avg_win = st.number_input("平均盈利（元/股）", min_value=0.01, value=0.30, step=0.05,
                                            help="每次盈利交易平均赚多少")
        with kelly_cols[2]:
            kelly_avg_loss = st.number_input("平均亏损（元/股）", min_value=0.01, value=0.20, step=0.05,
                                             help="每次亏损交易平均亏多少（正值）")

        kelly = kelly_position(
            win_rate=kelly_win, avg_win=kelly_avg_win, avg_loss=kelly_avg_loss,
            account_size=float(risk_account), kelly_fraction=0.5, max_risk_pct=0.05,
        )
        k_color = "#16a34a" if kelly["kelly_used"] > 0 else "#dc2626"
        st.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-left:4px solid {k_color}; border-radius:8px; padding:12px 16px; margin:8px 0;">'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">全凯利 </span>'
            f'<span style="color:{k_color}; font-weight:600; font-family:Consolas,monospace;">{kelly["kelly_full"]:.1%}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:16px;">半凯利(实际) </span>'
            f'<span style="color:{k_color}; font-weight:600; font-family:Consolas,monospace;">{kelly["kelly_used"]:.1%}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:16px;">建议投入 </span>'
            f'<span style="color:{COLOR_ACCENT}; font-weight:600; font-family:Consolas,monospace;">{kelly["position_value"]:.0f} 元</span>'
            f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem; margin-top:4px;">{kelly["rationale"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ---- 高级：分批建仓 ----
        st.markdown("#### 📦 分批建仓计划")
        scaling = scaling_plan(
            total_shares=risk_plan_result["shares"],
            entry_price=risk_plan_result["entry"],
            stop_loss=risk_plan_result["stop_loss"],
            n_batches=3,
            direction="long" if risk_direction == "做多" else "short",
        )
        if scaling.get("batches"):
            scale_data = []
            for b in scaling["batches"]:
                scale_data.append({
                    "批次": f"第{b['batch_no']}批",
                    "股数": b["shares"],
                    "占比": f"{b['ratio']:.0%}",
                    "入场价": f"{b['entry_price']:.4f}",
                    "进场条件": b["entry_condition"],
                    "每股风险": f"{b['risk_per_share']:.4f}",
                    "最大亏损": f"{b['max_loss']:.0f}",
                })
            st.dataframe(scale_data, use_container_width=True, hide_index=True)
            st.markdown(
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">'
                f'加权均价 <b style="color:{COLOR_TEXT};font-family:Consolas,monospace;">'
                f'{scaling["avg_entry_estimate"]:.4f}</b> · {scaling["rationale"]}'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ---- 高级：追踪止损 ----
        st.markdown("#### 🔒 追踪止损（Trailing Stop）")
        ts_cols = st.columns(3)
        with ts_cols[0]:
            ts_current = st.number_input(
                "当前价", min_value=0.01,
                value=float(risk_plan_result["entry"]),
                step=0.01, format="%.4f",
                help="持仓期间的最新价格")
        with ts_cols[1]:
            ts_highest = st.number_input(
                "持仓最高价", min_value=0.01,
                value=float(risk_plan_result["entry"]) * 1.02,
                step=0.01, format="%.4f",
                help="建仓以来出现过的最高价")
        with ts_cols[2]:
            ts_atr_mult = st.slider(
                "追踪 ATR 乘数", min_value=1.0, max_value=4.0, value=2.0, step=0.5,
                help="追踪止损 = 最高价 − N×ATR。越大越宽")

        ts = trailing_stop(
            current_price=float(ts_current),
            entry_price=risk_plan_result["entry"],
            highest_price=float(ts_highest),
            atr=risk_plan_result["atr"],
            direction="long" if risk_direction == "做多" else "short",
            atr_mult=float(ts_atr_mult),
            min_profit_to_activate=0.01,
        )

        if ts["activated"]:
            ts_color = "#16a34a" if ts["signal"] == "持有" else "#dc2626"
            st.markdown(
                f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
                f'border-left:4px solid {ts_color}; border-radius:8px; padding:12px 16px; margin:8px 0;">'
                f'<span style="color:{ts_color}; font-weight:600;">{ts["signal"]}</span>'
                f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:16px;">追踪止损 </span>'
                f'<span style="color:{ts_color}; font-weight:600; font-family:Consolas,monospace;">{ts["trailing_stop"]:.4f}</span>'
                f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:16px;">锁定浮盈 </span>'
                f'<span style="color:#16a34a; font-weight:600; font-family:Consolas,monospace;">{ts["locked_profit_pct"]:.2%}</span>'
                f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.78rem; margin-top:4px;">{ts["rationale"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info(f"追踪止损未激活：当前盈利 {ts['current_profit_pct']:.2%}，需达到 1% 才激活")

        # ---- 高级：风险预警 ----
        st.markdown("#### 🚨 风险预警")
        alert = risk_alert(
            current_price=float(ts_current),
            entry_price=risk_plan_result["entry"],
            stop_loss=risk_plan_result["stop_loss"],
            take_profit=risk_plan_result["take_profits"][0]["price"] if risk_plan_result["take_profits"] else risk_plan_result["entry"],
            position_shares=risk_plan_result["shares"],
            account_size=float(risk_account),
            direction="long" if risk_direction == "做多" else "short",
            atr=risk_plan_result["atr"],
            trailing_stop_price=ts.get("trailing_stop") if ts.get("activated") else None,
        )

        # 风险等级颜色
        level_colors = {
            "低风险": ("#16a34a", "#f0fdf4"),
            "中风险": ("#f97316", "#fff7ed"),
            "高风险": ("#ea580c", "#fff7ed"),
            "危险": ("#dc2626", "#fef2f2"),
        }
        lv_color, lv_bg = level_colors.get(alert["risk_level"], ("#6b7280", "#f9fafb"))

        st.markdown(
            f'<div style="background-color:{lv_bg}; padding:14px 18px; '
            f'border-radius:8px; border-left:5px solid {lv_color}; margin:8px 0;">'
            f'<div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">'
            f'<div style="color:{lv_color}; font-size:1.2rem; font-weight:700;">{alert["risk_level"]}</div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">浮动盈亏 </span>'
            f'<span style="color:{"#16a34a" if alert["pnl"] >= 0 else "#dc2626"}; font-weight:600; '
            f'font-family:Consolas,monospace;">{alert["pnl"]:+.0f} 元 ({alert["pnl_pct"]:+.2%})</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">距止损 </span>'
            f'<span style="color:{lv_color}; font-weight:600; font-family:Consolas,monospace;">{alert["stop_distance"]:.2%}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">距止盈 </span>'
            f'<span style="color:{COLOR_ACCENT}; font-weight:600; font-family:Consolas,monospace;">{alert["tp_distance"]:.2%}</span></div>'
            f'<div><span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">生效止损 </span>'
            f'<span style="color:{COLOR_TEXT}; font-weight:600; font-family:Consolas,monospace;">'
            f'{alert["active_stop"]:.4f}</span></div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        for a in alert["alerts"]:
            st.markdown(f"- {a}")

    # ---- 组合级 VaR / 压力测试 ----
    st.markdown("---")
    st.markdown("#### 📊 组合级风险度量")

    risk_portfolio_value = st.number_input(
        "组合市值（元）",
        min_value=10000.0, value=float(risk_account), step=10000.0,
        key="risk_portfolio_value",
        help="用于计算 VaR 和压力测试的当前组合总市值。",
    )

    if not df.empty and risk_portfolio_value > 0:
        # 计算 VaR
        var_col1, var_col2 = st.columns(2)
        with var_col1:
            var_confidence = st.selectbox(
                "VaR 置信水平",
                options=[0.90, 0.95, 0.99],
                format_func=lambda x: f"{x:.0%}",
                index=1,
                key="var_confidence",
            )
        with var_col2:
            var_horizon = st.selectbox(
                "VaR 时间跨度",
                options=[1, 5, 10, 20],
                format_func=lambda x: f"{x} 天",
                index=0,
                key="var_horizon",
            )

        prices = df["close"].astype(float)
        returns_series = prices.pct_change().dropna()

        var_result = portfolio_var(
            returns_series,
            confidence_level=float(var_confidence),
            time_horizon_days=int(var_horizon),
            method="historical",
        )

        # VaR 卡片
        st.markdown(
            '<div style="background-color:#f0f9ff; border:1px solid #bae6fd; border-radius:8px; padding:14px 18px; margin:8px 0;">'
            '<span style="color:#0369a1; font-size:0.85rem;">'
            'VaR / CVaR · 历史模拟法</span></div>',
            unsafe_allow_html=True,
        )

        vm1, vm2, vm3, vm4 = st.columns(4)
        var_loss = abs(var_result["var_pct"]) * risk_portfolio_value
        cvar_loss = abs(var_result["cvar_pct"]) * risk_portfolio_value
        vm1.metric(f"{var_confidence:.0%} VaR ({var_horizon}天)",
                   f"{var_result['var_pct']:.2%}",
                   f"¥{var_loss:,.0f}")
        vm2.metric(f"{var_confidence:.0%} CVaR ({var_horizon}天)",
                   f"{var_result['cvar_pct']:.2%}",
                   f"¥{cvar_loss:,.0f}")
        vm3.metric("VaR 单日损失", f"{abs(var_result['var_pct']) / np.sqrt(int(var_horizon)):.2%}")
        vm4.metric("CVaR / VaR", f"{var_result['cvar_pct'] / var_result['var_pct']:.2f}"
                   if var_result['var_pct'] != 0 else "N/A")

        # VaR 分布可视化
        if len(returns_series) > 50:
            fig_var = go.Figure()
            fig_var.add_trace(go.Histogram(
                x=returns_series.values * 100,
                nbinsx=80,
                marker_color="#2563eb",
                opacity=0.7,
                name="日收益率分布",
            ))
            var_threshold = -var_result["var_pct"] * 100
            fig_var.add_vline(
                x=var_threshold,
                line_dash="dash", line_color="#dc2626", line_width=2,
                annotation_text=f"{var_confidence:.0%} VaR = {var_result['var_pct']:.2%}",
                annotation_position="top",
            )
            fig_var.update_layout(
                height=280,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis_title="日收益率 (%)",
                yaxis_title="频次",
                showlegend=False,
            )
            st.plotly_chart(fig_var, use_container_width=True)

        # 压力测试
        st.markdown("---")
        st.markdown("#### ⚡ 压力测试")

        # 构造持仓权重（基于当前 single ETF）
        stress_holdings = {code: 1.0}

        stress_result = stress_test(
            portfolio_value=risk_portfolio_value,
            holdings=stress_holdings,
            dfs={code: df},
        )

        # 压力测试结果
        st.markdown(
            f'<div style="background-color:{"#fef2f2" if stress_result["max_loss_pct"] < -0.15 else "#fffbeb"}; '
            f'border:1px solid {"#fecaca" if stress_result["max_loss_pct"] < -0.15 else "#fde68a"}; '
            f'border-radius:8px; padding:14px 18px; margin:8px 0;">'
            f'<span style="color:{"#dc2626" if stress_result["max_loss_pct"] < -0.15 else "#b45309"}; '
            f'font-size:0.88rem;">'
            f'{stress_result["summary"]}</span></div>',
            unsafe_allow_html=True,
        )

        # 压力测试表格
        if stress_result["scenarios"]:
            st.markdown("**📋 压力情景详情**")
            stress_rows = []
            for s in stress_result["scenarios"]:
                loss_color = "#16a34a" if s["loss_pct"] >= 0 else "#dc2626"
                stress_rows.append({
                    "情景": s["name"],
                    "描述": s["description"],
                    "组合损失": f'<span style="color:{loss_color};">{s["loss_pct"]:+.2%}</span>',
                    "损失金额": f"¥{abs(s['loss_amount']):,.0f}",
                    "剩余市值": f"¥{s['new_value']:,.0f}",
                })
            st.markdown(
                pd.DataFrame(stress_rows).to_html(escape=False, index=False),
                unsafe_allow_html=True,
            )

            # 压力测试条形图
            fig_stress = go.Figure()
            scenarios_names = [s["name"] for s in stress_result["scenarios"]]
            scenarios_loss = [s["loss_pct"] * 100 for s in stress_result["scenarios"]]
            bar_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in scenarios_loss]
            fig_stress.add_trace(go.Bar(
                x=scenarios_loss,
                y=scenarios_names,
                orientation='h',
                marker_color=bar_colors,
                text=[f"{v:+.2f}%" for v in scenarios_loss],
                textposition='outside',
            ))
            fig_stress.update_layout(
                height=max(200, 60 * len(scenarios_names)),
                margin=dict(l=10, r=30, t=10, b=10),
                xaxis_title="损失比例 (%)",
                xaxis=dict(zeroline=True, zerolinecolor="#94a3b8"),
                showlegend=False,
            )
            st.plotly_chart(fig_stress, use_container_width=True)

    # ---- 蒙特卡洛模拟 ----
    st.markdown("---")
    st.markdown("#### 🎲 蒙特卡洛模拟")

    st.markdown(
        '<div style="background-color:#fffbeb; border:1px solid #fde68a; border-radius:6px; padding:10px 14px; margin:8px 0 12px;">'
        '<span style="color:#92400e; font-size:0.85rem;">'
        '💡 蒙特卡洛模拟：基于历史收益率分布，生成大量随机路径，评估策略在未来的风险收益分布。'
        '</span></div>',
        unsafe_allow_html=True,
    )

    mc_col1, mc_col2, mc_col3 = st.columns(3)
    with mc_col1:
        mc_n_sim = st.number_input(
            "模拟路径数",
            min_value=100, max_value=50000, value=5000, step=1000,
            key="mc_n_sim",
        )
    with mc_col2:
        mc_horizon = st.select_slider(
            "模拟期限（交易日）",
            options=[21, 63, 126, 252, 504],
            value=252,
            format_func=lambda x: {21: "1月", 63: "3月", 126: "6月", 252: "1年", 504: "2年"}.get(x, str(x)),
            key="mc_horizon",
        )
    with mc_col3:
        mc_initial = st.number_input(
            "初始资金（元）",
            min_value=10000.0, value=100000.0, step=10000.0,
            key="mc_initial",
        )

    if st.button("🎲 开始蒙特卡洛模拟", key="mc_start"):
        with st.spinner("正在生成蒙特卡洛模拟路径..."):
            try:
                if all_data is not None and not all_data.empty:
                    net_curve = (all_data["close"] / all_data["close"].iloc[0]).tolist()
                else:
                    st.error("请先选择一个 ETF 并获取数据")
                    net_curve = None

                if net_curve and len(net_curve) >= 60:
                    mc_progress = st.progress(0, text="生成随机路径中...")

                    mc_result = monte_carlo_simulation(
                        net_curve=net_curve,
                        n_simulations=int(mc_n_sim),
                        horizon_days=int(mc_horizon),
                        initial_capital=float(mc_initial),
                        seed=42,
                    )

                    mc_progress.progress(100, text="模拟完成！")

                    if "error" in mc_result:
                        st.error(f"蒙特卡洛模拟失败：{mc_result.get('message', mc_result['error'])}")
                    else:
                        st.success(mc_result["summary"])

                        # 分位数卡片
                        st.markdown("**📊 分位数收益预测**")
                        p_cols = st.columns(5)
                        p_labels = ["5%", "25%", "50%", "75%", "95%"]
                        for idx, label in enumerate(p_labels):
                            with p_cols[idx]:
                                p_data = mc_result["percentiles"].get(label, {})
                                ret = p_data.get("return", 0)
                                val = p_data.get("value", 0)
                                color = "#dc2626" if ret < 0 else "#16a34a"
                                st.markdown(
                                    f'<div style="text-align:center; padding:8px; background-color:#f8fafc; border-radius:6px;">'
                                    f'<div style="font-size:0.8rem; color:#64748b;">{label}分位</div>'
                                    f'<div style="font-size:1.1rem; font-weight:600; color:{color};">{ret:+.1%}</div>'
                                    f'<div style="font-size:0.75rem; color:#94a3b8;">¥{val:,.0f}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                        # 模拟路径图
                        if mc_result.get("simulated_paths"):
                            st.markdown("**📈 模拟路径分布**")
                            fig_mc = go.Figure()
                            for path in mc_result["simulated_paths"][:50]:
                                fig_mc.add_trace(go.Scatter(
                                    x=mc_result["time_axis"],
                                    y=path,
                                    mode="lines",
                                    line=dict(color="#94a3b8", width=0.5),
                                    showlegend=False,
                                    hoverinfo="skip",
                                ))

                            percentiles_to_plot = ["5%", "50%", "95%"]
                            for cl in percentiles_to_plot:
                                p_data = mc_result["percentiles"].get(cl, {})
                                if p_data:
                                    fig_mc.add_hline(
                                        y=p_data.get("value", 0),
                                        line_dash="dash",
                                        line_color="#1f6feb" if cl == "50%" else "#dc2626" if cl == "5%" else "#16a34a",
                                        annotation_text=f"{cl}: {p_data.get('return', 0):+.1%}",
                                    )

                            fig_mc.update_layout(
                                height=400,
                                margin=dict(l=10, r=10, t=30, b=10),
                                xaxis_title="交易日",
                                yaxis_title="组合价值（元）",
                                showlegend=False,
                            )
                            st.plotly_chart(fig_mc, use_container_width=True)

                        # 统计摘要
                        st.markdown("**📋 模拟统计摘要**")
                        stat_cols = st.columns(4)
                        with stat_cols[0]:
                            st.metric("95% VaR", f"{mc_result['var_95']:.2%}", delta="极端亏损阈值")
                        with stat_cols[1]:
                            st.metric("95% CVaR", f"{mc_result['cvar_95']:.2%}", delta="极端亏损均值")
                        with stat_cols[2]:
                            st.metric("期望收益", f"{mc_result['mean_return']:.2%}", delta=f"夏普 {mc_result['sharpe_ratio']:.2f}")
                        with stat_cols[3]:
                            st.metric("中位最大回撤", f"{mc_result['median_max_drawdown']:.2%}", delta="5%分位" if mc_result['p95_max_drawdown'] != 0 else "")

                else:
                    st.warning("需要先选择 ETF 并获取至少 60 个交易日的数据")
            except Exception as mc_e:
                st.error(f"蒙特卡洛模拟异常：{mc_e}")

    with st.expander("📖 蒙特卡洛模拟怎么用？", expanded=False):
        st.markdown(
            """
**蒙特卡洛模拟** 通过随机生成大量未来路径，评估策略的风险收益分布。

**核心指标**：
- **VaR (Value at Risk)**：在给定置信水平下的最大可能损失。95% VaR = -5% 意味着有 95% 把握单日亏损不超过 5%
- **CVaR (Conditional VaR)**：超过 VaR 的平均损失。95% CVaR = -8% 意味着极端情况下平均亏损 8%
- **分位数收益**：5% 分位 = 最差 5% 情景的收益；95% 分位 = 最好 5% 情景的收益

**建议**：
- 模拟路径数越多结果越稳定，但计算量越大（5000 为合理默认值）
- 模拟期限建议使用 1 年（252 交易日）对应年度规划
- 结合历史 VaR/CVaR 对比，验证两种方法的一致性
"""
        )

    # ---- ATR 动态仓位管理 ----
    st.markdown("---")
    st.markdown("📊 ATR 动态仓位管理")

    st.markdown(
        '<div style="background-color:#f0fdf4; border:1px solid #bbf7d0; border-radius:6px; padding:10px 14px; margin:8px 0 12px;">'
        '<span style="color:#166534; font-size:0.85rem;">'
        '💡 ATR 动态仓位管理：基于波动率调整仓位大小。高波动资产自动降仓，低波动资产自动加仓，'
        '实现组合波动率均衡。'
        '</span></div>',
        unsafe_allow_html=True,
    )

    atr_col1, atr_col2, atr_col3 = st.columns(3)
    with atr_col1:
        atr_total = st.number_input(
            "总资金（元）",
            min_value=10000.0, value=100000.0, step=10000.0,
            key="atr_total",
        )
    with atr_col2:
        atr_max = st.slider(
            "组合最大 ATR (%)",
            min_value=0.005, max_value=0.05, value=0.02, step=0.005,
            format="%.3f",
            key="atr_max",
            help="组合 ATR 超过此阈值时自动缩减整体仓位",
        )
    with atr_col3:
        atr_target_vol = st.slider(
            "目标年化波动率 (%)",
            min_value=5, max_value=30, value=15, step=1,
            key="atr_target_vol",
            help="期望的组合年化波动率，用于调整各资产仓位",
        )

    if st.button("📊 执行 ATR 仓位管理", key="atr_start"):
        with st.spinner("正在计算 ATR 动态仓位..."):
            try:
                if etf_dfs and len(etf_dfs) >= 2:
                    atr_result = atr_position_sizing(
                        dfs=etf_dfs,
                        total_capital=atr_total,
                        max_portfolio_atr=atr_max,
                        target_vol=atr_target_vol / 100,
                    )

                    if "error" in atr_result:
                        st.error(f"ATR 仓位管理失败：{atr_result.get('message', atr_result['error'])}")
                    else:
                        st.success(atr_result["summary"])

                        # 仓位配置表
                        st.markdown("**🎯 建议仓位配置**")
                        atr_rows = []
                        for code, info in atr_result["sorted_positions"]:
                            atr_rows.append({
                                "ETF": code,
                                "目标权重": f"{info['target_weight']:.1%}",
                                "持仓市值": f"¥{info['position_value']:,.0f}",
                                "股数": f"{info['shares']:,.0f}",
                                "当前 ATR": f"{info['current_atr']:.3f}",
                                "ATR%": f"{info['atr_pct']:.2%}",
                                "波动等级": info["vol_rank"],
                            })
                        st.dataframe(pd.DataFrame(atr_rows), use_container_width=True, hide_index=True)

                        # 风险指标
                        atr_metrics = st.columns(4)
                        with atr_metrics[0]:
                            st.metric("组合 ATR", f"{atr_result['portfolio_atr']:.2%}")
                        with atr_metrics[1]:
                            st.metric("ATR 缩放因子", f"{atr_result['scale_factor']:.2f}x")
                        with atr_metrics[2]:
                            st.metric("平均 ATR%", f"{atr_result['avg_atr_pct']:.2%}")
                        with atr_metrics[3]:
                            st.metric("波动资产数", f"{sum(1 for p in atr_result['positions'].values() if p['vol_rank'] == '高')} 高 / {sum(1 for p in atr_result['positions'].values() if p['vol_rank'] == '低')} 低")

                        # 仓位可视化
                        if atr_result.get("sorted_positions"):
                            st.markdown("**📈 仓位权重分布**")
                            fig_atr = go.Figure()
                            codes_list = [code for code, _ in atr_result["sorted_positions"]]
                            weights = [info["target_weight"] for _, info in atr_result["sorted_positions"]]
                            colors = ["#dc2626" if info["vol_rank"] == "高" else "#f59e0b" if info["vol_rank"] == "中" else "#16a34a" 
                                      for _, info in atr_result["sorted_positions"]]

                            fig_atr.add_trace(go.Bar(
                                x=codes_list,
                                y=[w * 100 for w in weights],
                                marker_color=colors,
                                text=[f"{w:.1%}" for w in weights],
                                textposition="outside",
                            ))
                            fig_atr.update_layout(
                                height=350,
                                margin=dict(l=10, r=10, t=30, b=10),
                                xaxis_title="ETF",
                                yaxis_title="目标权重 (%)",
                                showlegend=False,
                            )
                            st.plotly_chart(fig_atr, use_container_width=True)
                else:
                    st.warning("请先选择至少 2 只 ETF 组成轮动池")
            except Exception as atr_e:
                st.error(f"ATR 仓位管理异常：{atr_e}")

    with st.expander("📖 ATR 仓位管理怎么用？", expanded=False):
        st.markdown(
            """
**ATR 动态仓位管理** 使用 Average True Range 调整资产配置：

**核心原理**：
- 波动率越高的资产（ATR% 越大），分配的仓位越低
- 波动率越低的资产，分配的仓位越高
- 目标是让每个资产对组合波动的贡献更均衡

**关键参数**：
- **组合最大 ATR**：控制组合整体波动上限，超过时自动缩减所有仓位
- **目标年化波动率**：期望的年化波动水平，用于调整各资产的相对仓位

**波动等级**：
- 🔴 高波动：ATR% 超过平均 20% 以上，建议降仓
- 🟡 中波动：接近平均水平
- 🟢 低波动：ATR% 低于平均 20% 以下，可适当加仓

**建议**：结合 Markowitz 优化结果交叉验证，两者结果类似时更可靠。
"""
        )

    with st.expander("📖 风险管理怎么用？", expanded=False):
        st.markdown(
            """
**风险管理模块** 从三个维度保护你的交易：

1. **单标的风控**（上方卡片）：基于 ATR 的动态止损、多档止盈、凯利公式仓位、分批建仓
2. **持仓预警**：实时监控盈亏、距止损/止盈距离
3. **组合级度量**（下方）：VaR/CVaR 量化极端损失概率、压力测试模拟黑天鹅情景

**VaR 解读**：
- 95% VaR = -3% → 有 95% 的把握单日亏损不超过 3%
- 99% CVaR = -5% → 极端情况下（1%概率）平均亏损 5%

**压力测试情景**：
- 🛡️ 温和调整：-5%
- ⚡ 中等冲击：-10%
- 🚨 金融危机级：宽基 -15% / 行业 -20%
- 💥 极端股灾：宽基 -25% / 行业 -35%
- 📊 历史最大回撤重演：按每只 ETF 历史最大回撤幅度

**建议**：保持「最大损失比例」以上的流动性储备。
"""
        )

with tab_alerts:
    # =========================================================================
    # 智能盯盘 · 条件预警（聚合所有分析模块的信号）
    # =========================================================================
    st.markdown("#### 🔔 智能盯盘 · 条件预警")

    # 用户可配置预警阈值（折叠面板，默认收起）
    with st.expander("⚙️ 预警阈值配置（可选，默认值已合理）", expanded=False):
        cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
        with cfg_col1:
            cfg_surge = st.slider("单日大涨警戒线（%）", 1, 10, 3, key="alert_surge")
            cfg_plunge = st.slider("单日大跌警戒线（%）", 1, 10, 3, key="alert_plunge")
            cfg_new_high = st.slider("创新高/新低天数", 20, 120, 60, key="alert_newhigh")
        with cfg_col2:
            cfg_rsi_ob = st.slider("RSI 超买线", 50, 90, 70, key="alert_rsi_ob")
            cfg_rsi_os = st.slider("RSI 超卖线", 10, 50, 30, key="alert_rsi_os")
            cfg_vol_surge = st.slider("放量量比阈值", 1.5, 5.0, 2.0, 0.5, key="alert_vol")
        with cfg_col3:
            cfg_score_buy = st.slider("强烈看多评分线", 6.0, 10.0, 8.0, 0.5, key="alert_score_buy")
            cfg_score_sell = st.slider("强烈看空评分线", 0.0, 4.0, 2.0, 0.5, key="alert_score_sell")
            cfg_sr_break = st.slider("突破/跌破确认线（%）", 0.1, 3.0, 0.5, 0.1, key="alert_sr_break")

        # 开关各类预警
        toggle_cols = st.columns(4)
        enable_flags = {}
        flag_labels = [
            ("enable_price", "价格类", True),
            ("enable_ma", "均线类", True),
            ("enable_rsi", "RSI 类", True),
            ("enable_volume", "量能类", True),
            ("enable_pattern", "形态类", True),
            ("enable_mtf", "多周期类", True),
            ("enable_fund_flow", "资金流类", True),
            ("enable_score", "综合评分", True),
        ]
        for i, (key, label, default) in enumerate(flag_labels):
            with toggle_cols[i % 4]:
                enable_flags[key] = st.checkbox(label, value=default, key=f"alert_{key}")

    # 构建预警配置
    alert_config = AlertConfig(
        price_surge_pct=cfg_surge / 100.0,
        price_plunge_pct=-cfg_plunge / 100.0,
        new_high_days=cfg_new_high,
        new_low_days=cfg_new_high,
        sr_break_pct=cfg_sr_break / 100.0,
        rsi_overbought=float(cfg_rsi_ob),
        rsi_oversold=float(cfg_rsi_os),
        volume_surge_ratio=cfg_vol_surge,
        score_strong_buy=cfg_score_buy,
        score_strong_sell=cfg_score_sell,
        **enable_flags,
    )

    # 扫描预警（复用已计算的上下文，避免重复计算）
    alert_context = {
        "patterns": detected_patterns,
        "mtf": mtf,
        "fund_flow": ff,
        "score": score,
        "support_resistance": sr,
    }
    triggered_alerts = scan_alerts(df, config=alert_config, context=alert_context)
    alert_summary = summarize_alerts(triggered_alerts)

    # ---- 预警汇总横幅 ----
    if alert_summary["total"] == 0:
        banner_bg = "#f0fdf4"
        banner_border = "#16a34a"
        banner_icon = "✅"
        banner_text = "暂无预警，市场平稳"
    else:
        if alert_summary["has_urgent"]:
            banner_bg = "#fef2f2"
            banner_border = "#dc2626"
            banner_icon = "🚨"
        elif alert_summary["has_sell_signal"] and not alert_summary["has_buy_signal"]:
            banner_bg = "#fffbeb"
            banner_border = "#d97706"
            banner_icon = "⚠️"
        elif alert_summary["has_buy_signal"] and not alert_summary["has_sell_signal"]:
            banner_bg = "#f0fdf4"
            banner_border = "#16a34a"
            banner_icon = "🎯"
        else:
            banner_bg = "#f9fafb"
            banner_border = "#6b7280"
            banner_icon = "📊"
        banner_text = alert_summary["headline"]

    # 拼接预警统计文字（避免三元表达式与字符串拼接优先级混淆）
    if alert_summary["parts"]:
        _banner_sub = f'共 {alert_summary["total"]} 条预警 · ' + " · ".join(alert_summary["parts"])
    else:
        _banner_sub = f'共 {alert_summary["total"]} 条预警 · 无分级预警'

    st.markdown(
        f'<div style="background-color:{banner_bg}; padding:14px 18px; '
        f'border-radius:8px; border-left:5px solid {banner_border}; margin:8px 0 14px;">'
        f'<div style="display:flex; align-items:center; gap:12px;">'
        f'<span style="font-size:1.6rem;">{banner_icon}</span>'
        f'<div>'
        f'<div style="color:{banner_border}; font-size:1.15rem; font-weight:700;">{banner_text}</div>'
        f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.85rem; margin-top:2px;">'
        f'{_banner_sub}</div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )

    # ---- 预警级别统计卡片 ----
    if triggered_alerts:
        level_cols = st.columns(4)
        level_order = ["紧急", "警告", "关注", "提示"]
        for i, lv in enumerate(level_order):
            cnt = alert_summary["by_level"].get(lv, 0)
            meta = LEVEL_META[lv]
            with level_cols[i]:
                st.markdown(
                    f'<div style="background-color:{COLOR_CARD}; padding:12px 14px; '
                    f'border-radius:8px; border:1px solid {COLOR_BORDER}; '
                    f'border-top:3px solid {meta["color"]}; text-align:center;">'
                    f'<div style="font-size:1.8rem;">{meta["emoji"]}</div>'
                    f'<div style="font-size:1.4rem; font-weight:700; color:{meta["color"]}; '
                    f'font-family:\'SF Mono\', Consolas, monospace;">{cnt}</div>'
                    f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.8rem;">{lv}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # ---- 预警详情列表 ----
        st.markdown("#### 📋 预警详情（按级别排序）")
        for a in triggered_alerts:
            meta = LEVEL_META[a.level]
            border_color = meta["color"]
            # 紧急和警告用浅色背景，关注和提示用白色
            if a.level in ("紧急", "警告"):
                bg = f"{meta['color']}10"  # 10 = 约 6% 透明度
            else:
                bg = COLOR_CARD

            st.markdown(
                f'<div style="background-color:{bg}; padding:12px 16px; '
                f'border-radius:6px; border-left:4px solid {border_color}; '
                f'margin:8px 0;">'
                f'<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">'
                f'<span style="font-size:1.1rem;">{meta["emoji"]}</span>'
                f'<span style="color:{border_color}; font-weight:700; font-size:1rem;">'
                f'{a.title}</span>'
                f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.75rem; '
                f'background-color:{COLOR_BORDER}; padding:2px 8px; border-radius:10px;">'
                f'{a.type}</span>'
                f'</div>'
                f'<div style="color:{COLOR_TEXT}; font-size:0.88rem; margin-top:6px;">'
                f'{a.message}</div>'
                f'<div style="color:{COLOR_ACCENT}; font-size:0.82rem; margin-top:4px;">'
                f'💡 {a.suggestion}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with st.expander("📖 智能盯盘怎么用？", expanded=False):
        st.markdown(
            """
**智能盯盘** 把前面所有分析模块（形态/多时间框架/资金流/支撑阻力/风险/综合评分）
的信号统一汇总成一个「预警中心」，让你一眼看到当前市场触发了哪些条件。

**预警级别**：
- 🔴 **紧急**：立即关注，可能需要操作（如死叉、跌破支撑、大跌、看跌形态）
- 🟡 **警告**：风险升高，保持警惕（如 RSI 超买、创新低、跌破 MA20）
- 🟢 **关注**：出现机会信号（如金叉、突破阻力、RSI 超卖、看涨形态）
- 🔵 **提示**：信息性提示（如放量、缩量）

**预警类型**：
1. **价格类**：突破阻力 / 跌破支撑 / 创新高 / 创新低 / 大涨 / 大跌
2. **均线类**：金叉 / 死叉 / 站上 MA20 / 跌破 MA20
3. **RSI 类**：超买 / 超卖
4. **量能类**：放量 / 缩量
5. **形态类**：看涨形态 / 看跌形态
6. **多时间框架类**：多周期共振看涨 / 看跌
7. **资金流向类**：净流入 / 净流出
8. **综合评分类**：强烈看多 / 强烈看空

**怎么用**：
- 预警多不代表要操作，关键是看**级别**和**多空方向**
- 🔴 紧急预警多 → 考虑减仓或止损
- 🟢 关注预警多 → 可关注机会，结合其他指标判断
- 多空预警都有 → 信号分歧，建议观望
- 可在上方「⚙️ 预警阈值配置」调整各类预警的灵敏度
"""
        )

    # =========================================================================
    # 消息推送配置（Phase 5）
    # =========================================================================
    with st.expander("📲 消息推送配置", expanded=False):
        st.markdown("配置后，止损/止盈触发、风险预警等事件将自动推送到你的手机。")
        try:
            _notify_settings = get_settings()
            _notify_enabled = _notify_settings.NOTIFY_ENABLED
        except Exception as e:
            logger.warning(f"读取消息推送配置失败: {e}")
            _notify_enabled = False
        notify_enabled = st.checkbox("启用消息推送", value=_notify_enabled, key="notify_enabled")
        if notify_enabled:
            nc1, nc2, nc3 = st.columns(3)
            with nc1:
                notify_webhook = st.text_input("企业微信/钉钉 Webhook URL", "", key="notify_webhook",
                                                placeholder="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=...")
            with nc2:
                notify_serverchan = st.text_input("Server酱 SendKey", "", key="notify_serverchan",
                                                   placeholder="SCTxxx...")
            with nc3:
                notify_bark = st.text_input("Bark URL (iOS)", "", key="notify_bark",
                                             placeholder="https://api.day.app/your_key")
            if st.button("🔔 测试推送", key="notify_test"):
                nm_test = NotificationManager(
                    webhook_url=notify_webhook,
                    serverchan_key=notify_serverchan,
                    bark_url=notify_bark,
                    enabled=True,
                )
                results = nm_test.test_all_channels()
                for channel, ok in results.items():
                    if ok:
                        st.success(f"✅ {channel} 推送成功")
                    else:
                        st.error(f"❌ {channel} 推送失败")

with tab_ai:
    # =========================================================================
    # AI 结构化分析报告（类似 KairoTrend 的 AI Structured Read）
    # =========================================================================
    st.markdown("#### 🤖 AI 结构化分析报告")

    # 获取当前 ETF 信息
    report_code = st.session_state.get("current_code", "510300")
    report_name = ETF_POOL.get(report_code, "")

    # 生成报告
    ai_report = generate_report(
        df, code=report_code, name=report_name,
        mtf=mtf, ff=ff, score=score, sr=sr,
        risk=risk_plan_result, patterns=detected_patterns,
    )

    # 操作建议横幅
    action = ai_report["action"]
    confidence = ai_report["confidence"]
    if "做多" in action:
        action_color, action_bg = "#16a34a", "#f0fdf4"
    elif "清仓" in action or "减仓" in action:
        action_color, action_bg = "#dc2626", "#fef2f2"
    else:
        action_color, action_bg = "#6b7280", "#f9fafb"

    st.markdown(
        f'<div style="background-color:{action_bg}; padding:16px 18px; '
        f'border-radius:8px; border-left:5px solid {action_color}; margin:8px 0 14px;">'
        f'<div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">'
        f'<div style="color:{action_color}; font-size:1.4rem; font-weight:700;">'
        f'操作建议：{action}</div>'
        f'<div style="color:{COLOR_TEXT_MUTED}; font-size:0.88rem;">'
        f'信心度 {confidence:.0%}</div>'
        f'</div>'
        f'<div style="color:{COLOR_TEXT}; font-size:0.88rem; margin-top:4px;">'
        f'{ai_report["summary"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # 报告各段
    for sec in ai_report.get("sections", []):
        st.markdown(f"**{sec['heading']}**")
        st.markdown(sec["content"])

    with st.expander("📖 这份报告怎么读？", expanded=False):
        st.markdown(
            "**AI 结构化分析报告** 把前面所有分析模块的输出汇总成一段"
            "自然语言的操作建议，让普通用户也能秒懂'现在该怎么操作'。\n\n"
            "**报告结构**：\n"
            "- 📊 市场概况：最新价 + 近期涨跌\n"
            "- 🔄 趋势分析：多周期共振状态\n"
            "- 💰 资金分析：OBV/CMF/A-D 资金流向\n"
            "- 🔍 形态分析：已识别的 K 线形态\n"
            "- 📐 关键价位：支撑/阻力位\n"
            "- 🛡️ 风险管理：止损/止盈/仓位\n"
            "- 📋 综合评分：0-10 分 + 等级\n\n"
            "**操作建议**：基于综合评分自动生成\n"
            "- ≥8 强烈看多 → 逢低做多\n"
            "- 6.5-8 看多 → 轻仓做多\n"
            "- 4.5-6.5 中性 → 观望\n"
            "- 3-4.5 看空 → 减仓观望\n"
            "- <3 强烈看空 → 清仓避险\n\n"
            "*报告纯规则驱动，不调用 LLM，毫秒级响应。*"
        )

with tab_backtest:
    # =========================================================================
    # 净值曲线对比
    # =========================================================================
    st.markdown("#### 📈 策略净值曲线对比")
    fig_nav = go.Figure()
    dates_nav = list(df_disp["date"])
    for name, m in details.items():
        curve = m.get("net_curve", [])
        if not curve:
            continue
        init = curve[0] if curve[0] else 1.0
        norm = [v / init for v in curve]
        n = min(len(norm), len(dates_nav))
        fig_nav.add_trace(go.Scatter(
            x=dates_nav[:n], y=norm[:n], mode="lines", name=name,
            line=dict(width=1.8),
        ))
    fig_nav.update_layout(
        height=420, template="plotly_white",
        plot_bgcolor=COLOR_CARD, paper_bgcolor=COLOR_BG,
        font=dict(family="Consolas, monospace", size=12, color=COLOR_TEXT),
        xaxis_title="日期", yaxis_title="归一化净值",
        legend=dict(orientation="h", y=1.08, x=0,
                    font=dict(color=COLOR_TEXT)),
        margin=dict(l=50, r=20, t=20, b=40),
        hovermode="x unified",
    )
    fig_nav.update_xaxes(
        rangeselector=dict(
            buttons=list([
                dict(count=1, label="1月", step="month", stepmode="backward"),
                dict(count=3, label="3月", step="month", stepmode="backward"),
                dict(count=6, label="6月", step="month", stepmode="backward"),
                dict(step="all", label="全部"),
            ]),
            bgcolor=COLOR_CARD, activecolor=COLOR_ACCENT,
            font=dict(color=COLOR_TEXT, size=11),
        ),
        rangeslider=dict(visible=True, thickness=0.05),
        gridcolor="#eaeef2",
        color=COLOR_TEXT_MUTED,
    )
    fig_nav.update_yaxes(gridcolor="#eaeef2", color=COLOR_TEXT_MUTED)
    st.plotly_chart(fig_nav, use_container_width=True)

    st.divider()

    # =========================================================================
    # 策略对比表
    # =========================================================================
    st.markdown("#### 📋 策略表现对比")
    st.dataframe(summary, use_container_width=True, hide_index=True, height=200)

    st.divider()

    # =========================================================================
    # 底部：交易记录日志表
    # =========================================================================
    st.markdown("#### 📒 交易记录明细")
    st.caption("💡 每一行 = 一次买卖操作。盈亏为相对上次买入的浮动盈亏，红色=赚，绿色=亏")
    trade_df = build_trade_log(sig_detail, df_disp)
    if trade_df.empty:
        st.info("该策略在回测期间未产生交易记录（可能一直持有）。")
    else:
        st.caption(f"📊 策略 **{sig_strategy}** 共产生 `{len(trade_df)}` 条记录"
                   f"（买入 `{int((trade_df['动作']=='买入').sum())}` 笔，"
                   f"卖出 `{int((trade_df['动作']=='卖出').sum())}` 笔）")
        # Styler 同时控制格式与着色（避免与 column_config.format 冲突）
        styled = trade_df.style.pipe(color_pnl_columns)
        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
            height=min(400, 80 + len(trade_df) * 32),
        )

    # =========================================================================
    # 详细指标展开
    # =========================================================================
    with st.expander("🔍 查看所有策略的详细指标对比"):
        for name, m in details.items():
            st.markdown(f"**{name}**")
            cols = st.columns(6)
            cols[0].metric("最终净值", f"{m['final_net_worth']:.0f}")
            cols[1].metric("总收益", f"{m['total_return']:+.2%}")
            cols[2].metric("年化收益", f"{m['annualized_return']:+.2%}")
            cols[3].metric("夏普比率", f"{m['sharpe']:.3f}")
            cols[4].metric("最大回撤", f"{m['max_drawdown']:+.2%}")
            cols[5].metric("胜率", f"{m['win_rate']:.1%}")
            st.markdown("---")

    st.divider()

    # =========================================================================
    # 交易日历绩效回顾
    # =========================================================================
    st.markdown("#### 📅 交易日历绩效回顾")

    # 用当前选中的策略回测结果生成绩效回顾
    # 初始资金取回测净值曲线的首点，确保与 net_curve 完全匹配，避免 P&L 计算偏差
    _perf_init = float(sig_detail.get("net_curve", [100000.0])[0])
    perf_summary = performance_summary(sig_detail, df_disp, initial_balance=_perf_init)

    if perf_summary and not perf_summary["pnl_df"].empty:
        pnl_df = perf_summary["pnl_df"]
        monthly = perf_summary["monthly"]

        # 摘要横幅
        st.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-radius:8px; padding:14px 18px; margin:8px 0 14px;">'
            f'<div style="color:{COLOR_TEXT}; font-size:0.92rem;">'
            f'{perf_summary["summary_text"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 最佳/最差日 + 连胜/连亏
        best = perf_summary["best_day"]
        worst = perf_summary["worst_day"]
        perf_cols = st.columns(4)
        perf_cols[0].metric("最佳交易日", best["date"], f"+{best['pnl']:.0f} 元 ({best['return']:+.2%})",
                            delta_color="normal")
        perf_cols[1].metric("最差交易日", worst["date"], f"{worst['pnl']:.0f} 元 ({worst['return']:+.2%})",
                            delta_color="inverse")
        perf_cols[2].metric("最长连盈", f"{perf_summary['max_win_streak']} 天")
        perf_cols[3].metric("最长连亏", f"{perf_summary['max_loss_streak']} 天")

        st.markdown("#### 📊 日 P&L 分布")

        # 逐日 P&L 柱状图（红绿）
        import plotly.graph_objects as go
        fig_pnl = go.Figure()
        colors = ["#16a34a" if p > 0 else "#dc2626" for p in pnl_df["daily_pnl"]]
        fig_pnl.add_trace(go.Bar(
            x=pnl_df["date"],
            y=pnl_df["daily_pnl"],
            marker_color=colors,
            name="日 P&L",
            hovertemplate="%{x|%Y-%m-%d}<br>P&L: %{y:.0f} 元<extra></extra>",
        ))
        fig_pnl.update_layout(
            template="plotly_white",
            height=300,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="", yaxis_title="盈亏（元）",
            showlegend=False,
        )
        st.plotly_chart(fig_pnl, use_container_width=True)

        # 月度统计表
        if not monthly.empty:
            st.markdown("#### 📅 月度统计")
            # 收益色阶
            monthly_display = monthly.copy()
            monthly_display["total_return"] = monthly_display["total_return"].apply(
                lambda x: f"{x:+.2%}"
            )
            monthly_display["win_rate"] = monthly_display["win_rate"].apply(
                lambda x: f"{x:.1%}"
            )
            monthly_display["max_drawdown"] = monthly_display["max_drawdown"].apply(
                lambda x: f"{x:.2%}"
            )
            monthly_display["volatility"] = monthly_display["volatility"].apply(
                lambda x: f"{x:.2%}"
            )
            monthly_display["avg_daily_pnl"] = monthly_display["avg_daily_pnl"].apply(
                lambda x: f"{x:.0f}"
            )
            monthly_display = monthly_display.rename(columns={
                "month_label": "月份", "total_return": "月收益",
                "n_days": "天数", "win_rate": "胜率",
                "n_positive": "盈天", "n_negative": "亏天",
                "avg_daily_pnl": "日均盈亏",
                "volatility": "波动率", "max_drawdown": "最大回撤",
                "sharpe": "夏普",
            })
            st.dataframe(
                monthly_display[["月份", "月收益", "天数", "胜率", "盈天", "亏天",
                                 "日均盈亏", "波动率", "最大回撤", "夏普"]],
                use_container_width=True, hide_index=True,
            )

            # 月度收益柱状图
            fig_monthly = go.Figure()
            monthly_colors = ["#16a34a" if r > 0 else "#dc2626"
                              for r in monthly["total_return"]]
            fig_monthly.add_trace(go.Bar(
                x=monthly["month_label"],
                y=monthly["total_return"] * 100,
                marker_color=monthly_colors,
                name="月度收益",
                hovertemplate="%{x}<br>收益: %{y:.2f}%<extra></extra>",
            ))
            fig_monthly.update_layout(
                template="plotly_white", height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="", yaxis_title="月度收益（%）",
                showlegend=False,
            )
            st.plotly_chart(fig_monthly, use_container_width=True)

        # 滚动指标
        rolling = perf_summary.get("rolling")
        if rolling is not None and not rolling.empty:
            st.markdown("#### 📈 滚动指标（30 日窗口）")
            fig_roll = go.Figure()
            fig_roll.add_trace(go.Scatter(
                x=rolling["date"], y=rolling["rolling_sharpe"],
                mode="lines", name="滚动夏普",
                line=dict(color=COLOR_ACCENT, width=1.5),
            ))
            fig_roll.add_trace(go.Scatter(
                x=rolling["date"], y=rolling["rolling_max_dd"] * 100,
                mode="lines", name="滚动最大回撤(%)",
                line=dict(color="#dc2626", width=1.5),
            ))
            fig_roll.update_layout(
                template="plotly_white", height=280,
                margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="", yaxis_title="",
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig_roll, use_container_width=True)

        with st.expander("📖 绩效回顾怎么读？", expanded=False):
            st.markdown(
                "**日 P&L 柱状图**：每根柱子代表一天的盈亏。绿=盈利，红=亏损。\n\n"
                "**月度统计**：\n"
                "- **月收益**：当月的总收益率\n"
                "- **胜率**：盈利天数 / 总交易天数\n"
                "- **最大回撤**：当月从最高点到最低点的最大跌幅\n"
                "- **夏普**：风险调整后的收益指标，>1 为好\n\n"
                "**滚动指标**：\n"
                "- **滚动夏普**：过去 30 天的风险调整收益，越高越好\n"
                "- **滚动最大回撤**：过去 30 天的最大跌幅，越接近 0 越好\n\n"
                "*连盈/连亏天数反映策略的持续性，连亏过长需警惕策略失效。*"
            )

    # =========================================================================
    # 归因分析子区域（Phase 2）
    # =========================================================================
    with st.expander("🔍 归因分析", expanded=False):
        st.markdown("### Brinson 归因：配置效应 vs 选择效应 vs 交互效应")
        # 用当前 ETF 池构建简单的归因分析
        if len(selected_codes) >= 2:
            # 构建组合权重（等权）和基准权重（买入持有第一只）
            port_weights = {c: 1.0 / len(selected_codes) for c in selected_codes}
            bench_weights = {selected_codes[0]: 1.0}
            # 计算各 ETF 期间收益
            port_rets = {}
            bench_rets = {}
            for c in selected_codes:
                try:
                    _attr_df = fetch_history(c, (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d"), use_cache, "1y")
                    if _attr_df is not None and not _attr_df.empty and len(_attr_df) > 10:
                        port_rets[c] = float(_attr_df["close"].iloc[-1] / _attr_df["close"].iloc[0] - 1)
                        bench_rets[c] = port_rets[c]
                except Exception as e:
                    logger.warning(f"Brinson 归因数据获取失败 {c}: {e}")
            if port_rets:
                brinson_result = brinson_attribution(port_rets, bench_rets, port_weights, bench_weights)
                # Brinson 归因柱状图
                fig_brinson = go.Figure(data=[
                    go.Bar(name="配置效应", x=["Brinson归因"], y=[brinson_result["total_allocation"]], marker_color="1f6feb"),
                    go.Bar(name="选择效应", x=["Brinson归因"], y=[brinson_result["total_selection"]], marker_color="28a745"),
                    go.Bar(name="交互效应", x=["Brinson归因"], y=[brinson_result["total_interaction"]], marker_color="fd7e14"),
                ])
                fig_brinson.update_layout(barmode="group", height=300, margin=dict(l=20, r=20, t=30, b=20),
                                          title="Brinson 归因分解")
                st.plotly_chart(fig_brinson, use_container_width=True)
                # 明细表
                if brinson_result.get("detail"):
                    detail_df = pd.DataFrame(brinson_result["detail"])
                    st.dataframe(detail_df, use_container_width=True, hide_index=True)
        else:
            st.info("请选择至少 2 只 ETF 进行归因分析")

        # 时间归因
        st.markdown("### 月度收益归因")
        best_name_attr = summary.iloc[0]["strategy"] if not summary.empty else list(strategies)[0]
        best_detail_attr = details.get(best_name_attr, {})
        net_curve_attr = best_detail_attr.get("net_curve", [])
        if len(net_curve_attr) > 30:
            ta_result = time_attribution(net_curve_attr, freq="M")
            if ta_result.get("periods"):
                ta_df = pd.DataFrame(ta_result["periods"])
                # 月度收益热力图
                if len(ta_df) > 0:
                    fig_ta = go.Figure(data=go.Heatmap(
                        z=[ta_df["return"].tolist()],
                        x=ta_df["period"].tolist(),
                        y=["月收益"],
                        colorscale="RdYlGn",
                        text=[[f"{r:+.2%}" for r in ta_df["return"].tolist()]],
                        texttemplate="%{text}",
                    ))
                    fig_ta.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=20),
                                         title="月度收益热力图")
                    st.plotly_chart(fig_ta, use_container_width=True)
                    st.info(f"最佳时段: {ta_result.get('best_period', 'N/A')}（{ta_result.get('best_return', 0):+.2%}） | "
                            f"最差时段: {ta_result.get('worst_period', 'N/A')}（{ta_result.get('worst_return', 0):+.2%}） | "
                            f"正收益占比: {ta_result.get('win_rate', 0):.1%}")

with tab_grid:
    # =========================================================================
    # 网格交易策略（震荡市利器：基于支撑/阻力位自动布网，回测与买入持有对比）
    # =========================================================================
    st.markdown("#### 🔷 网格交易策略")

    # ---- 网格参数配置 ----
    with st.expander("⚙️ 网格参数配置（可选，默认基于支撑/阻力位自动生成）", expanded=False):
        _grid_cp = float(sr.get("current_price", 0.0)) if sr else 0.0

        # 默认区间：用支撑/阻力位自动生成
        _default_lower = _grid_cp * 0.9
        _default_upper = _grid_cp * 1.1
        if sr and sr.get("support"):
            _default_lower = float(sr["support"][-1]) * 0.98
        if sr and sr.get("resistance"):
            _default_upper = float(sr["resistance"][0]) * 1.02

        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            grid_lower = st.number_input(
                "网格下界（支撑位）", min_value=0.01,
                value=round(_default_lower, 4), step=0.01, format="%.4f",
                key="grid_lower_input",
            )
        with gc2:
            grid_upper = st.number_input(
                "网格上界（阻力位）", min_value=0.01,
                value=round(_default_upper, 4), step=0.01, format="%.4f",
                key="grid_upper_input",
            )
        with gc3:
            grid_n = st.slider("网格数（越多越密集）", 3, 20, 8, key="grid_n_input")

        gc4, gc5 = st.columns(2)
        with gc4:
            grid_capital = st.number_input(
                "总资金（元）", min_value=10000.0, value=100000.0, step=10000.0,
                key="grid_capital_input",
            )
        with gc5:
            grid_cost = st.number_input(
                "单边手续费率", min_value=0.0, value=0.0003, step=0.0001,
                format="%.4f", key="grid_cost_input",
            )

        # 一键从支撑/阻力位自动生成
        if st.button("🎯 自动从支撑/阻力位生成", key="grid_auto_btn"):
            if sr and (sr.get("support") or sr.get("resistance")):
                _auto_grid = generate_grid_from_sr(sr, n_grids=grid_n, padding=0.02)
                st.session_state["grid_lower_input"] = round(_auto_grid["lower"], 4)
                st.session_state["grid_upper_input"] = round(_auto_grid["upper"], 4)
                st.success(
                    f"已自动生成：下界 {_auto_grid['lower']:.4f} ~ "
                    f"上界 {_auto_grid['upper']:.4f}（含 2% 缓冲）"
                )
            else:
                st.warning("未识别到支撑/阻力位，无法自动生成，请手动输入区间")

    # ---- 生成网格并回测 ----
    if grid_upper > grid_lower and _grid_cp > 0:
        grid_cfg = generate_grid(
            grid_lower, grid_upper, n_grids=grid_n, current_price=_grid_cp
        )

        # 网格信息横幅
        _cur_grid = grid_cfg["current_grid"]
        st.markdown(
            f'<div style="background-color:{COLOR_CARD}; border:1px solid {COLOR_BORDER}; '
            f'border-radius:8px; padding:12px 16px; margin:8px 0 12px;">'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem;">网格区间 </span>'
            f'<span style="color:{COLOR_TEXT}; font-weight:600; font-family:Consolas,monospace;">'
            f'{grid_lower:.4f} ~ {grid_upper:.4f}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:18px;">网格数 </span>'
            f'<span style="color:{COLOR_TEXT}; font-weight:600;">{grid_n}</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:18px;">每格宽度 </span>'
            f'<span style="color:{COLOR_ACCENT}; font-weight:600; font-family:Consolas,monospace;">'
            f'{grid_cfg["step"]:.4f} ({grid_cfg["grid_pct"]:.2%})</span>'
            f'<span style="color:{COLOR_TEXT_MUTED}; font-size:0.82rem; margin-left:18px;">当前价所在格 </span>'
            f'<span style="color:{COLOR_UP}; font-weight:600;">第 {_cur_grid} 格</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 执行回测
        grid_result = run_grid_backtest(
            df, grid_cfg,
            total_capital=grid_capital,
            transaction_cost=grid_cost,
        )
        bh_ret = buy_hold_return(df)

        # ---- 汇总统计 ----
        grid_sum = grid_summary(grid_result, bh_return=bh_ret)
        excess = grid_sum["excess_return"]

        # 摘要横幅（根据超额收益着色）
        if excess is not None and excess > 0:
            banner_bg, banner_border = "#f0fdf4", "#16a34a"
        elif excess is not None and excess < 0:
            banner_bg, banner_border = "#fef2f2", "#dc2626"
        else:
            banner_bg, banner_border = COLOR_CARD, COLOR_BORDER
        st.markdown(
            f'<div style="background-color:{banner_bg}; border-left:4px solid {banner_border}; '
            f'border-radius:6px; padding:12px 16px; margin:8px 0 12px;">'
            f'<div style="color:{COLOR_TEXT}; font-size:0.92rem;">{grid_sum["headline"]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ---- 关键指标卡片 ----
        gk1, gk2, gk3, gk4 = st.columns(4)
        gk1.metric(
            "累计收益", f"{grid_result['total_return']:+.2%}",
            f"买入持有 {bh_ret:+.2%}", delta_color="normal",
        )
        gk2.metric("夏普比率", f"{grid_result['sharpe']:.3f}")
        gk3.metric("最大回撤", f"{grid_result['max_drawdown']:.2%}")
        gk4.metric(
            "交易笔数",
            f"{grid_result['n_buys'] + grid_result['n_sells']}",
            f"{grid_result['n_buys']} 买 / {grid_result['n_sells']} 卖",
        )

        # ---- 净值曲线：网格 vs 买入持有 ----
        st.markdown("#### 📈 网格策略 vs 买入持有 净值曲线")
        import plotly.graph_objects as go
        fig_grid = go.Figure()
        # 网格净值
        fig_grid.add_trace(go.Scatter(
            x=grid_result["dates"], y=grid_result["net_curve"],
            mode="lines", name="网格策略",
            line=dict(color=COLOR_ACCENT, width=2),
        ))
        # 买入持有净值（同步起点）
        _bh_curve = (df["close"].astype(float).values / df["close"].astype(float).values[0]) * grid_capital
        fig_grid.add_trace(go.Scatter(
            x=grid_result["dates"], y=list(_bh_curve),
            mode="lines", name="买入持有",
            line=dict(color=COLOR_TEXT_MUTED, width=1.5, dash="dash"),
        ))
        # 标注网格线
        for lv in grid_cfg["levels"]:
            fig_grid.add_hline(
                y=lv, line_dash="dot", line_color=COLOR_BORDER,
                opacity=0.4, layer="below",
            )
        fig_grid.update_layout(
            template="plotly_white", height=380,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="", yaxis_title="净值（元）",
            legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig_grid, use_container_width=True)

        # ---- 每格盈亏统计 ----
        st.markdown("#### 📊 每格盈亏统计")
        per_grid = grid_result["per_grid_stats"]
        if per_grid:
            pg_rows = []
            for g_idx in sorted(per_grid.keys()):
                gs = per_grid[g_idx]
                pg_rows.append({
                    "格序号": g_idx,
                    "价格区间": f"{gs['lower']:.4f} ~ {gs['upper']:.4f}",
                    "买入次数": gs["n_buys"],
                    "卖出次数": gs["n_sells"],
                    "盈亏（元）": f"{gs['pnl']:+.2f}",
                    "盈亏率": f"{gs['pnl_pct']:+.2%}",
                })
            st.dataframe(pg_rows, use_container_width=True, hide_index=True)

            # 最优/最差格
            if grid_sum["best_grid"] and grid_sum["worst_grid"]:
                bg = grid_sum["best_grid"]
                wg = grid_sum["worst_grid"]
                bcol1, bcol2 = st.columns(2)
                bcol1.metric(
                    "最佳网格",
                    f"第 {bg['grid']} 格",
                    f"{bg['pnl']:+.2f} 元 ({bg['pnl_pct']:+.2%})",
                    delta_color="normal",
                )
                bcol2.metric(
                    "最差网格",
                    f"第 {wg['grid']} 格",
                    f"{wg['pnl']:+.2f} 元 ({wg['pnl_pct']:+.2%})",
                    delta_color="inverse",
                )

        # ---- 交易记录明细 ----
        with st.expander(f"📒 网格交易记录明细（共 {len(grid_result['trades'])} 笔）", expanded=False):
            if grid_result["trades"]:
                trade_rows = []
                for tr in grid_result["trades"][-200:]:  # 最近 200 笔
                    trade_rows.append({
                        "日期": tr["date"],
                        "方向": "🟢 买入" if tr["action"] == "买入" else "🔴 卖出",
                        "网格": tr["grid"],
                        "价格": f"{tr['price']:.4f}",
                        "份数": f"{tr['shares']:.2f}",
                        "金额": f"{tr['amount']:.0f}",
                        "手续费": f"{tr['cost']:.2f}",
                        "盈亏": f"{tr['pnl']:+.2f}" if tr["pnl"] != 0 else "—",
                    })
                st.dataframe(trade_rows, use_container_width=True, hide_index=True)
            else:
                st.info("区间内无网格交易触发，可能是价格未跨越网格线")

        # ---- 使用说明 ----
        with st.expander("📖 网格交易怎么用？", expanded=False):
            st.markdown(
                """
**网格交易** 是震荡市最经典的策略：在价格区间内布设一组等距网格，
价格每跌一格买一份、每涨一格卖一份，赚取波段差价。

**适用场景**：
- ✅ **震荡市**（价格在区间内来回波动）→ 网格收益显著
- ❌ **单边大涨** → 网格过早卖出，跑输买入持有
- ❌ **单边大跌** → 网格不断买入，可能套牢

**参数说明**：
- **网格下界/上界**：建议设为近期支撑位和阻力位（可点「自动从支撑/阻力位生成」）
- **网格数**：越多越密集，单笔利润小但交易频繁；越少越稀疏，单笔利润大
- **每格宽度** = (上界 - 下界) / 网格数，一般建议 1%~3%

**怎么用**：
1. 先看上方「📐 支撑/阻力位识别」找出关键价位
2. 点「自动从支撑/阻力位生成」一键填入区间
3. 调整网格数（震荡剧烈可多设几格）
4. 查看「净值曲线对比」：绿线（网格）跑赢灰线（买入持有）= 震荡市有效
5. 查看「每格盈亏统计」：找出最赚钱的网格区间

**策略逻辑**：
- 开盘时在当前价以下的格预先买入（建底仓）
- 价格每跌一格 → 买入一份（用该格资金）
- 价格每涨一格 → 卖出该格持仓（获利了结）
- 每格独立管理资金，互不干扰
"""
            )
    else:
        st.info("请确保网格上界 > 下界，且当前标的有有效价格数据")

with tab_rotation:
    # =========================================================================
    # ETF 轮动策略（多因子打分 + 定期换仓，从单标的升级为组合管理）
    # =========================================================================
    st.markdown("#### 🎯 ETF 轮动策略")

    st.markdown(
        '<div style="background-color:#f0f7ff; border:1px solid #bfdbfe; border-radius:6px; padding:12px 16px; margin:8px 0 16px;">'
        '<span style="color:#1e40af; font-size:0.88rem; font-weight:500;">'
        '💡 轮动策略：对 ETF 池进行多因子打分，定期选 Top N 等权持有，适合震荡市或结构性行情。'
        '</span></div>',
        unsafe_allow_html=True,
    )

    # ---- 轮动参数配置 ----
    with st.expander("⚙️ 轮动参数配置", expanded=False):
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            rebalance_freq = st.select_slider(
                "调仓频率",
                options=[5, 10, 21, 63],
                value=21,
                format_func=lambda x: {5: "每周", 10: "双周", 21: "每月", 63: "每季"}.get(x, str(x)),
                key="rot_rebalance_freq",
            )
        with rc2:
            top_n = st.slider("持仓数量 (Top N)", 1, 5, 3, key="rot_top_n")
        with rc3:
            rot_capital = st.number_input(
                "总资金（元）", min_value=10000.0, value=100000.0, step=10000.0,
                key="rot_capital_input",
            )

        # 组合构建与风控
        rc4, rc5, rc6 = st.columns(3)
        with rc4:
            rot_construction = st.selectbox(
                "组合构建方式",
                options=["equal", "score_weighted"],
                format_func=lambda x: {"equal": "等权分配", "score_weighted": "按得分加权"}.get(x, x),
                help="等权分配：Top N 平均分配资金；按得分加权：因子得分越高的标的分配越多资金。",
                key="rot_construction",
            )
        with rc5:
            rot_use_min_score = st.checkbox("空仓保护", value=False,
                                            help="开启后，当所有候选 ETF 得分低于阈值时空仓持现金，避免弱市硬扛。")
            rot_min_score = st.slider(
                "空仓阈值", 0.30, 0.70, 0.45, 0.01,
                disabled=not rot_use_min_score,
                help="因子得分低于该阈值的标的不入选；全部低于阈值则空仓。",
                key="rot_min_score",
            )
        with rc6:
            rot_use_stop_loss = st.checkbox("止损保护", value=False,
                                            help="开启后，单只 ETF 从买入价回撤超过阈值即卖出，控制单标的风险。")
            rot_stop_loss = st.slider(
                "止损线 (%)", 3, 20, 8, 1,
                disabled=not rot_use_stop_loss,
                help="单只 ETF 自买入价回撤超过该比例即止损离场。",
                key="rot_stop_loss",
            )

        # 因子权重配置（7 大因子）
        st.markdown("**因子权重配置**（合计建议为 1.0，拖动即实时生效）")
        fw1, fw2, fw3 = st.columns(3)
        with fw1:
            w_mom = st.slider("动量因子", 0.0, 1.0, 0.25, key="rot_w_mom")
            w_rsi = st.slider("RSI 因子", 0.0, 1.0, 0.10, key="rot_w_rsi",
                              help="相对强弱指标：RSI 越高代表强势，适合趋势延续行情。")
        with fw2:
            w_trend = st.slider("趋势因子", 0.0, 1.0, 0.25, key="rot_w_trend")
            w_macd = st.slider("MACD 因子", 0.0, 1.0, 0.10, key="rot_w_macd",
                               help="MACD 柱状图强度：柱状图为正且扩大代表动能向上。")
        with fw3:
            w_vol = st.slider("低波动因子", 0.0, 1.0, 0.10, key="rot_w_vol")
            w_vol_factor = st.slider("成交量因子", 0.0, 1.0, 0.10, key="rot_w_vol_factor")
            w_bias = st.slider("乖离率因子", 0.0, 1.0, 0.10, key="rot_w_bias",
                               help="价格偏离均线程度：适度正乖离代表强势，极端乖离预警回调。")

        # 归一化权重
        total_w = w_mom + w_trend + w_vol + w_vol_factor + w_rsi + w_macd + w_bias
        if total_w > 0:
            factor_weights = {
                "momentum": w_mom / total_w,
                "trend": w_trend / total_w,
                "low_vol": w_vol / total_w,
                "volume": w_vol_factor / total_w,
                "rsi": w_rsi / total_w,
                "macd": w_macd / total_w,
                "bias": w_bias / total_w,
            }
        else:
            factor_weights = {"momentum": 0.3, "trend": 0.3, "low_vol": 0.2, "volume": 0.2}

        st.caption(
            f"当前权重: 动量 {factor_weights['momentum']:.0%} | "
            f"趋势 {factor_weights['trend']:.0%} | "
            f"低波动 {factor_weights['low_vol']:.0%} | "
            f"成交量 {factor_weights['volume']:.0%} | "
            f"RSI {factor_weights['rsi']:.0%} | "
            f"MACD {factor_weights['macd']:.0%} | "
            f"乖离 {factor_weights['bias']:.0%}"
        )

    # ---- 准备 ETF 池数据 ----
    # 收集所有选中 ETF 的数据
    if len(selected_codes) >= 2:
        # 加载所有选中标的的历史数据
        etf_dfs: Dict[str, pd.DataFrame] = {}
        rot_progress = st.progress(0, text="正在加载 ETF 池数据...")
        for i, c in enumerate(selected_codes):
            if c == code and not df.empty:
                etf_dfs[c] = df
            else:
                d = fetch_history(c, start_date, use_cache, period_key)
                if d is not None and not d.empty and len(d) > 50:
                    etf_dfs[c] = d
            rot_progress.progress((i + 1) / len(selected_codes),
                                  text=f"已加载 {i+1}/{len(selected_codes)}: {c}")
        rot_progress.empty()

        if len(etf_dfs) >= 2:
            # 执行轮动回测
            rotation_result = run_rotation_backtest(
                etf_dfs,
                rebalance_freq=rebalance_freq,
                top_n=top_n,
                factor_weights=factor_weights,
                total_capital=rot_capital,
                construction=rot_construction,
                min_score=rot_min_score if rot_use_min_score else 0.0,
                stop_loss=rot_stop_loss / 100.0 if rot_use_stop_loss else 0.0,
            )
            rot_summary = rotation_summary(rotation_result)

            # ---- 汇总横幅 ----
            excess = rot_summary["excess_return"]
            if excess > 0:
                banner_bg, banner_border = "#f0fdf4", "#16a34a"
            elif excess < 0:
                banner_bg, banner_border = "#fef2f2", "#dc2626"
            else:
                banner_bg, banner_border = COLOR_CARD, COLOR_BORDER

            st.markdown(
                f'<div style="background-color:{banner_bg}; border-left:4px solid {banner_border}; '
                f'border-radius:6px; padding:12px 16px; margin:8px 0 12px;">'
                f'<div style="color:{COLOR_TEXT}; font-size:0.92rem;">{rot_summary["headline"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ---- 关键指标卡片 ----
            rk1, rk2, rk3, rk4 = st.columns(4)
            rk1.metric(
                "累计收益", f"{rotation_result['total_return']:+.2%}",
                f"等权 {rot_summary['equal_weight_return']:+.2%}",
                delta_color="normal",
            )
            rk2.metric("年化收益", f"{rotation_result['annualized_return']:+.2%}")
            rk3.metric("夏普比率", f"{rotation_result['sharpe']:.3f}")
            rk4.metric("最大回撤", f"{rotation_result['max_drawdown']:.2%}")

            rk5, rk6, rk7, rk8 = st.columns(4)
            rk5.metric("索提诺比率", f"{rotation_result['sortino']:.3f}")
            rk6.metric("CALMAR 比率", f"{rotation_result['calmar']:.3f}")
            rk7.metric("年化波动率", f"{rotation_result['volatility']:.2%}")
            rk8.metric(
                "单边换手率",
                f"{rotation_result['turnover']:.2f}x",
                f"调仓 {rotation_result['n_rebalances']} 次 · 止损 {rotation_result['n_stop_loss']} 次",
            )

            # ---- 因子权重自动寻优 ----
            with st.expander("🎯 因子权重自动寻优", expanded=False):
                st.markdown(
                    '<div style="background-color:#f5f5f4; border:1px solid #e7e5e4; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#57534e; font-size:0.85rem;">'
                    '💡 自动在 7 大因子的权重空间中随机搜索，找出目标指标最优的权重组合，无需手动试错。'
                    '注意：ETF 池标的过少或高度相关时，权重对选股结果影响有限，寻优提升可能不明显；'
                    '建议 5 只以上风格差异大的池子，效果更佳。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                oc1, oc2, oc3 = st.columns([1, 1, 1])
                with oc1:
                    opt_objective = st.selectbox(
                        "优化目标",
                        options=["sharpe", "return", "calmar"],
                        format_func=lambda x: {
                            "sharpe": "夏普比率（风险调整收益）",
                            "return": "累计收益",
                            "calmar": "CALMAR（收益/回撤比）",
                        }.get(x, x),
                        key="rot_opt_objective",
                        help="寻优时以哪个指标作为最优标准。",
                    )
                with oc2:
                    opt_n = st.slider(
                        "搜索次数", 20, 120, 60, 10, key="rot_opt_n",
                        help="次数越多覆盖越充分，但耗时越长（约 0.2~0.5 秒/次）。",
                    )
                with oc3:
                    opt_seed = st.number_input(
                        "随机种子", min_value=0, value=42, step=1, key="rot_opt_seed",
                        help="固定种子保证结果可复现；换种子可探索不同组合。",
                    )
                opt_start = st.button("🚀 开始寻优", key="rot_opt_start")

                if opt_start:
                    opt_progress = st.progress(0, text="正在搜索最优权重...")

                    def _opt_cb(done: int, total: int, text: str) -> None:
                        opt_progress.progress(done / total, text=text)

                    try:
                        opt_result = optimize_weights(
                            etf_dfs,
                            rebalance_freq=rebalance_freq,
                            top_n=top_n,
                            total_capital=rot_capital,
                            objective=opt_objective,
                            n_iterations=int(opt_n),
                            step=0.05,
                            seed=int(opt_seed),
                            baseline_weights=factor_weights,
                            progress_cb=_opt_cb,
                        )
                        st.session_state["rot_opt_result"] = opt_result
                        st.session_state["rot_opt_objective_label"] = opt_result["objective_label"]
                    except Exception as opt_e:
                        st.error(f"寻优失败：{opt_e}")
                    finally:
                        opt_progress.empty()

                # 展示寻优结果（rerun 后从 session_state 读取）
                opt_result = st.session_state.get("rot_opt_result")
                if opt_result:
                    obj_label = st.session_state.get("rot_opt_objective_label", "目标指标")
                    best_obj = opt_result["best_objective"]
                    base_obj = opt_result["baseline_objective"]
                    improvement = opt_result["improvement"]

                    # 摘要横幅
                    opt_banner_color = "#16a34a" if improvement >= 0 else "#dc2626"
                    st.markdown(
                        f'<div style="background-color:#f0fdf4; border-left:4px solid {opt_banner_color}; '
                        f'border-radius:6px; padding:10px 14px; margin:8px 0 10px;">'
                        f'<div style="color:#18181b; font-size:0.9rem;">'
                        f'✅ 寻优完成：{obj_label} {base_obj:.3f} → <b>{best_obj:.3f}</b> '
                        f'（提升 {improvement:+.3f}，相对 {opt_result["relative_improvement"]:+.1%}）· '
                        f'共搜索 {opt_result["n_trials"]} 组'
                        f'</div></div>',
                        unsafe_allow_html=True,
                    )

                    # 最优 vs 基准 指标对比
                    om1, om2, om3, om4 = st.columns(4)
                    bm = opt_result["baseline_metrics"]
                    fm = opt_result["best_metrics"]
                    om1.metric("累计收益", f"{fm['total_return']:+.2%}", f"基准 {bm['total_return']:+.2%}")
                    om2.metric("夏普比率", f"{fm['sharpe']:.3f}", f"基准 {bm['sharpe']:.3f}")
                    om3.metric("CALMAR", f"{fm['calmar']:.3f}", f"基准 {bm['calmar']:.3f}")
                    om4.metric("最大回撤", f"{fm['max_drawdown']:.2%}", f"基准 {bm['max_drawdown']:.2%}")

                    # 最优权重条形图
                    opt_w = opt_result["best_weights"]
                    factor_zh = {"momentum": "动量", "trend": "趋势", "low_vol": "低波动",
                                 "volume": "成交量", "rsi": "RSI", "macd": "MACD", "bias": "乖离"}
                    opt_labels = [factor_zh.get(f, f) for f in opt_w]
                    opt_vals = [opt_w[f] for f in opt_w]
                    fig_opt = go.Figure(go.Bar(
                        x=opt_vals, y=opt_labels, orientation='h',
                        marker_color=[COLOR_ACCENT if v > 0 else "#e4e4e7" for v in opt_vals],
                        text=[f"{v:.0%}" for v in opt_vals],
                        textposition='outside',
                    ))
                    fig_opt.update_layout(
                        height=260,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis_title="权重",
                        xaxis=dict(range=[0, max(opt_vals) * 1.25 if opt_vals else 1]),
                        showlegend=False,
                    )
                    st.plotly_chart(fig_opt, use_container_width=True)

                    # Top 5 组合表格
                    with st.expander("🏆 Top 5 权重组合", expanded=False):
                        top_rows = []
                        for rank, combo in enumerate(opt_result["top_combinations"][:5], start=1):
                            w_summary = " · ".join(
                                f"{factor_zh.get(f, f)} {w:.0%}"
                                for f, w in combo["weights"].items() if w > 0
                            )
                            top_rows.append({
                                "排名": rank,
                                f"{obj_label}": f"{combo['objective']:.3f}",
                                "累计收益": f"{combo['total_return']:+.2%}",
                                "夏普": f"{combo['sharpe']:.2f}",
                                "最大回撤": f"{combo['max_drawdown']:.2%}",
                                "权重组合": w_summary,
                            })
                        st.dataframe(top_rows, use_container_width=True, hide_index=True)

                    st.caption("💡 将上方「最优权重」按比例填入「⚙️ 轮动参数配置」中的因子权重滑块即可复现该结果。")

            # ---- 因子得分表 ----
            st.markdown("##### 📊 当前因子得分排名")
            scores = calculate_factor_scores(etf_dfs, factor_weights)
            if not scores.empty:
                # 只显示权重 > 0 的因子列
                active_cols = [f for f in ["momentum", "trend", "low_vol", "volume", "rsi", "macd", "bias"]
                               if factor_weights.get(f, 0) > 0]
                col_map = {"momentum": "动量", "trend": "趋势", "low_vol": "低波动",
                            "volume": "成交量", "rsi": "RSI", "macd": "MACD", "bias": "乖离",
                            "score": "综合得分"}
                score_display = scores.reset_index()
                score_display.columns = ["代码"] + [col_map.get(c, c) for c in scores.columns]
                display_cols = ["代码"] + [col_map[c] for c in active_cols] + ["综合得分"]
                for col_name in display_cols[1:]:
                    score_display[col_name] = score_display[col_name].apply(lambda x: f"{x:.3f}")
                score_display["名称"] = score_display["代码"].map(pool)
                score_display = score_display[["代码", "名称"] + display_cols[1:]]
                st.dataframe(score_display, use_container_width=True, hide_index=True)

            # ---- 净值曲线对比 ----
            st.markdown("##### 📈 组合净值曲线对比")
            if rotation_result["net_curve"] and rotation_result["equal_weight"]["net_curve"]:
                fig_curve = go.Figure()

                # 轮动策略净值
                fig_curve.add_trace(go.Scatter(
                    x=rotation_result["dates"],
                    y=rotation_result["net_curve"],
                    mode='lines',
                    name='轮动策略',
                    line=dict(color=COLOR_ACCENT, width=2),
                ))

                # 等权持有净值
                ew_curve = rotation_result["equal_weight"]["net_curve"]
                fig_curve.add_trace(go.Scatter(
                    x=rotation_result["dates"][:len(ew_curve)],
                    y=ew_curve,
                    mode='lines',
                    name='等权持有',
                    line=dict(color=COLOR_NEUTRAL, width=2, dash='dash'),
                ))

                fig_curve.update_layout(
                    height=400,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="日期",
                    yaxis_title="组合净值",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    hovermode='x unified',
                )
                st.plotly_chart(fig_curve, use_container_width=True)

            # ---- 月度收益热力图 ----
            monthly_returns = rotation_result.get("monthly_returns")
            if monthly_returns is not None and not monthly_returns.empty:
                st.markdown("##### 📅 月度收益热力图")
                mr = monthly_returns.copy()
                mr.index = mr.index.astype(str)
                month_labels = [f"{m}月" for m in mr.columns]
                fig_mr = go.Figure(go.Heatmap(
                    z=mr.values * 100,
                    x=month_labels,
                    y=mr.index.astype(str),
                    colorscale=[
                        [0.0, "#0f9d8a"], [0.45, "#eef2f4"],
                        [0.5, "#fef2f2"], [1.0, "#dc2626"],
                    ],
                    zmid=0,
                    text=[[(f"{v:.1f}%" if not pd.isna(v) else "") for v in row] for row in mr.values * 100],
                    texttemplate="%{text}",
                    hovertemplate="%{y} %{x}<br>收益 %{text}<extra></extra>",
                    colorbar=dict(title="%"),
                ))
                fig_mr.update_layout(
                    height=max(200, 90 + 30 * len(mr)),
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="月份", yaxis_title="年份",
                )
                st.plotly_chart(fig_mr, use_container_width=True)

            # ---- 持仓变化堆叠图 ----
            rot_positions = rotation_result.get("positions", [])
            if len(rot_positions) >= 2:
                st.markdown("##### 💼 持仓权重变化")
                pos_df = pd.DataFrame([{**{"date": p["date"]}, **p["weights"]} for p in rot_positions])
                pos_df = pos_df.set_index("date").fillna(0.0)
                fig_pos = go.Figure()
                palette = ["#2563eb", "#d97706", "#7c3aed", "#0f9d8a", "#dc2626",
                           "#0891b2", "#65a30d", "#db2777"]
                for i, code_c in enumerate(pos_df.columns):
                    fig_pos.add_trace(go.Scatter(
                        x=pos_df.index, y=pos_df[code_c],
                        mode='lines', stackgroup='one',
                        name=pool.get(code_c, code_c),
                        line=dict(width=0.5, color=palette[i % len(palette)]),
                    ))
                fig_pos.update_layout(
                    height=320,
                    margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="调仓日期",
                    yaxis_title="持仓权重",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    hovermode='x unified',
                )
                st.plotly_chart(fig_pos, use_container_width=True)

            # ---- 最近持仓 ----
            if rotation_result["rebalance_log"]:
                latest = rotation_result["rebalance_log"][-1]
                st.markdown("##### 💼 最近一次持仓")
                lcol1, lcol2, lcol3 = st.columns(3)
                lcol1.metric("调仓日期", latest["date"])
                lcol2.metric("持仓标的", f"{', '.join(latest['selected'])}")
                lcol3.metric("组合市值", f"¥{latest['portfolio_value']:,.0f}")

                # 持仓价格表
                hold_rows = []
                for code_c in latest["selected"]:
                    hold_rows.append({
                        "代码": code_c,
                        "名称": pool.get(code_c, code_c),
                        "价格": f"{latest['prices'][code_c]:.4f}",
                    })
                st.dataframe(hold_rows, use_container_width=True, hide_index=True)

            # ---- 调仓历史 ----
            with st.expander(f"📒 调仓历史（共 {len(rotation_result['rebalance_log'])} 次）", expanded=False):
                if rotation_result["rebalance_log"]:
                    reb_rows = []
                    for reb in rotation_result["rebalance_log"]:
                        reb_rows.append({
                            "日期": reb["date"],
                            "持仓": ', '.join(reb["selected"]),
                            "市值": f"¥{reb['portfolio_value']:,.0f}",
                        })
                    st.dataframe(reb_rows, use_container_width=True, hide_index=True)

            # ---- ETF 池相关性过滤 ----
            with st.expander("🔍 ETF 池相关性过滤", expanded=False):
                st.markdown(
                    '<div style="background-color:#f5f5f4; border:1px solid #e7e5e4; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#57534e; font-size:0.85rem;">'
                    '💡 相关性过滤：去除 ETF 池中高度同质化的标的（如沪深300与上证50相关性 > 0.9），'
                    '避免"伪分散"。过滤后保留夏普比率更高的标的。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                cf1, cf2 = st.columns([1, 3])
                with cf1:
                    corr_threshold = st.slider(
                        "相关性阈值", 0.50, 0.95, 0.80, 0.05,
                        key="rot_corr_threshold",
                        help="超过此阈值的两只 ETF 视为同质化，保留夏普更高的一只。",
                    )
                with cf2:
                    if st.button("🔎 执行相关性过滤", key="rot_corr_check"):
                        try:
                            cf_result = filter_by_correlation(etf_dfs, max_corr=corr_threshold)
                            st.session_state["rot_cf_result"] = cf_result
                        except Exception as cf_e:
                            st.error(f"过滤失败：{cf_e}")

                cf_result = st.session_state.get("rot_cf_result")
                if cf_result:
                    kept = cf_result["filtered_codes"]
                    removed = cf_result["removed_codes"]
                    st.markdown(f"**过滤结果**：保留 {len(kept)} 只，移除 {len(removed)} 只同质化标的")

                    if removed:
                        st.markdown("**⚠️ 被移除的标的**：")
                        removed_rows = []
                        for pair in cf_result["pairs_above_threshold"]:
                            removed_rows.append({
                                "保留": f"{pair['kept']} ({pool.get(pair['kept'], '')})",
                                "移除": f"{pair['removed']} ({pool.get(pair['removed'], '')})",
                                "相关系数": f"{pair['correlation']:.3f}",
                                "保留夏普": f"{pair['sharpe_kept']:.2f}",
                                "移除夏普": f"{pair['sharpe_removed']:.2f}",
                            })
                        st.dataframe(removed_rows, use_container_width=True, hide_index=True)

                        if st.button("➕ 用过滤结果替换 ETF 池", key="rot_cf_apply"):
                            st.session_state["etf_multiselect"] = kept
                            st.success(f"ETF 池已更新为 {kept}")
                            st.rerun()
                    else:
                        st.success("✅ 所有 ETF 相关性均低于阈值，无需过滤")

                    # 相关性热力图
                    corr_matrix = cf_result.get("correlation_matrix")
                    if corr_matrix is not None and not corr_matrix.empty:
                        st.markdown("**📊 ETF 池相关性矩阵**")
                        fig_corr = go.Figure(go.Heatmap(
                            z=corr_matrix.values.round(2),
                            x=corr_matrix.columns.tolist(),
                            y=corr_matrix.index.tolist(),
                            colorscale=[
                                [0.0, "#2563eb"], [0.5, "#ffffff"],
                                [1.0, "#dc2626"],
                            ],
                            zmid=0,
                            text=[[f"{v:.2f}" for v in row] for row in corr_matrix.values],
                            texttemplate="%{text}",
                            colorbar=dict(title="相关系数"),
                        ))
                        fig_corr.update_layout(
                            height=max(200, 60 * len(corr_matrix)),
                            margin=dict(l=10, r=10, t=10, b=10),
                        )
                        st.plotly_chart(fig_corr, use_container_width=True)

            # ---- 基准扩展对比 ----
            with st.expander("📊 扩展基准对比", expanded=False):
                st.markdown(
                    '<div style="background-color:#f5f5f4; border:1px solid #e7e5e4; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#57534e; font-size:0.85rem;">'
                    '💡 将轮动策略与多个主流基准（沪深300/中证500/创业板/科创50等）做对比，'
                    '明确策略"跑赢了谁"。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

                # 加载基准 ETF 数据
                bench_options = list(BENCHMARK_ETFS.keys())
                bench_labels = {k: f"{v[1]} ({v[0]})" for k, v in BENCHMARK_ETFS.items()}
                selected_benchmarks = st.multiselect(
                    "选择对比基准",
                    options=bench_options,
                    default=["hs300", "zz500"],
                    format_func=lambda x: bench_labels.get(x, x),
                    key="rot_bench_select",
                )

                if selected_benchmarks:
                    bench_data = {}
                    for bkey in selected_benchmarks:
                        bcode = BENCHMARK_ETFS[bkey][0]
                        if bcode in etf_dfs:
                            bench_data[bkey] = etf_dfs[bcode]
                        else:
                            try:
                                bdf = fetch_history(bcode, start_date, use_cache, period_key)
                                if bdf is not None and not bdf.empty and len(bdf) > 30:
                                    bench_data[bkey] = bdf
                            except Exception as e:
                                logger.warning(f"基准数据获取失败 {bkey}: {e}")

                    if bench_data and rotation_result["net_curve"]:
                        comp_result = compute_benchmark_comparison(
                            rotation_result["net_curve"],
                            rotation_result["dates"],
                            bench_data,
                        )

                        if comp_result["comparisons"]:
                            # 对比表格
                            comp_rows = []
                            for c in comp_result["comparisons"]:
                                comp_rows.append({
                                    "基准": c["benchmark_name"],
                                    "累计收益": f"{c['total_return']:+.2%}",
                                    "年化收益": f"{c['annualized_return']:+.2%}",
                                    "夏普": f"{c['sharpe']:.2f}",
                                    "最大回撤": f"{c['max_drawdown']:.2%}",
                                    "超额收益": f"{c['excess_return']:+.2%}",
                                })
                            st.dataframe(comp_rows, use_container_width=True, hide_index=True)

                            # 净值曲线叠加
                            fig_bench = go.Figure()
                            fig_bench.add_trace(go.Scatter(
                                x=rotation_result["dates"],
                                y=rotation_result["net_curve"],
                                mode='lines',
                                name='轮动策略',
                                line=dict(color=COLOR_ACCENT, width=2.5),
                            ))
                            colors_bench = ["#d97706", "#7c3aed", "#0f9d8a", "#dc2626",
                                            "#0891b2", "#65a30d"]
                            for idx, c in enumerate(comp_result["comparisons"]):
                                fig_bench.add_trace(go.Scatter(
                                    x=rotation_result["dates"][:len(c["net_curve"])],
                                    y=c["net_curve"],
                                    mode='lines',
                                    name=c["benchmark_name"],
                                    line=dict(color=colors_bench[idx % len(colors_bench)], width=1.5, dash='dot'),
                                ))
                            fig_bench.update_layout(
                                height=360,
                                margin=dict(l=10, r=10, t=10, b=10),
                                xaxis_title="日期",
                                yaxis_title="净值",
                                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                                hovermode='x unified',
                            )
                            st.plotly_chart(fig_bench, use_container_width=True)

                            # 最强/最弱基准提示
                            best_b = comp_result.get("best_benchmark")
                            worst_b = comp_result.get("worst_benchmark")
                            tips = []
                            if best_b:
                                tips.append(f"✅ 跑赢最强基准：{best_b['benchmark_name']}（超额 {best_b['excess_return']:+.2%}）")
                            if worst_b:
                                tips.append(f"⚠️ 跑输最弱基准：{worst_b['benchmark_name']}（超额 {worst_b['excess_return']:+.2%}）")
                            if tips:
                                for t in tips:
                                    st.markdown(f"- {t}")
                        else:
                            st.info("选定基准与策略日期不重叠，无法对比")
                    elif not bench_data:
                        st.warning("所选基准数据加载失败，请检查网络或更换基准")

            # ---- Walk-Forward 样本外验证 ----
            with st.expander("🧪 Walk-Forward 样本外验证", expanded=False):
                st.markdown(
                    '<div style="background-color:#fef3c7; border:1px solid #fde68a; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#92400e; font-size:0.85rem;">'
                    '💡 Walk-Forward：将历史数据滚动切分为「训练集+验证集」，在训练集上优化权重、'
                    '在未见的验证集上检验。如果样本外表现远差于样本内 → 过拟合警告。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                wf1, wf2, wf3 = st.columns(3)
                with wf1:
                    wf_splits = st.slider("滚动窗口数", 2, 6, 4, 1, key="wf_splits",
                                          help="将数据切成 N 段滚动窗口，越多越稳健但越慢。")
                with wf2:
                    wf_train_ratio = st.slider("训练集比例", 0.4, 0.8, 0.6, 0.05, key="wf_train_ratio",
                                               help="每个窗口中用于优化的比例，剩余用于样本外测试。")
                with wf3:
                    wf_obj = st.selectbox("优化目标", options=["sharpe", "return", "calmar"],
                                          format_func=lambda x: {"sharpe": "夏普比率", "return": "累计收益",
                                                                 "calmar": "CALMAR"}.get(x, x),
                                          key="wf_objective")

                wf_start = st.button("🧪 开始 Walk-Forward 验证", key="wf_start")
                if wf_start:
                    wf_progress = st.progress(0, text="正在执行 Walk-Forward 验证...")

                    def _wf_cb(done, total, text):
                        wf_progress.progress(done / total, text=text)

                    try:
                        wf_result = walk_forward_validation(
                            etf_dfs,
                            rebalance_freq=rebalance_freq,
                            top_n=top_n,
                            factor_weights=factor_weights,
                            total_capital=rot_capital,
                            objective=wf_obj,
                            n_splits=int(wf_splits),
                            train_ratio=wf_train_ratio,
                            n_iterations=20,
                            progress_cb=_wf_cb,
                        )
                        st.session_state["wf_result"] = wf_result
                    except Exception as wf_e:
                        st.error(f"Walk-Forward 失败：{wf_e}")
                    finally:
                        wf_progress.empty()

                wf_result = st.session_state.get("wf_result")
                if wf_result and wf_result.get("n_windows", 0) > 0:
                    # 警告横幅
                    warning = wf_result.get("warning", "")
                    is_overfit = "过拟合" in warning
                    banner_color = "#dc2626" if is_overfit else "#16a34a"
                    st.markdown(
                        f'<div style="background-color:{"#fef2f2" if is_overfit else "#f0fdf4"}; '
                        f'border-left:4px solid {banner_color}; '
                        f'border-radius:6px; padding:10px 14px; margin:8px 0 10px;">'
                        f'<div style="font-size:0.9rem;">{warning}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # 关键指标
                    wm1, wm2, wm3, wm4 = st.columns(4)
                    oos = wf_result["oos_metrics"]
                    is_m = wf_result["is_metrics"]
                    wm1.metric("样本外平均收益", f"{oos['avg_total_return']:+.2%}",
                               f"样本内 {is_m['avg_total_return']:+.2%}")
                    wm2.metric("样本外平均夏普", f"{oos['avg_sharpe']:.3f}",
                               f"样本内 {is_m['avg_sharpe']:.3f}")
                    wm3.metric("样本外最大回撤", f"{oos['avg_max_drawdown']:.2%}")
                    wm4.metric("正收益窗口占比", f"{oos['positive_ratio']:.0%}",
                               f"窗口数 {wf_result['n_windows']}")

                    # IS-OOS 差距可视化
                    gap = wf_result["is_oos_gap"]
                    st.markdown(f"**样本内-外夏普差距**：{gap:+.3f} "
                                f"({'✅ 可接受' if abs(gap) < 0.5 else '⚠️ 较大' if abs(gap) < 1.0 else '🚨 严重'})")

                    # 各窗口详情
                    with st.expander(f"📋 各窗口详细结果（共 {wf_result['n_windows']} 个窗口）", expanded=False):
                        wf_rows = []
                        for w in wf_result["windows"]:
                            oos_w = w["oos_metrics"]
                            wf_rows.append({
                                "窗口": w["window_idx"],
                                "训练期": w["train_period"],
                                "验证期": w["test_period"],
                                "OOS 收益": f"{oos_w['total_return']:+.2%}",
                                "OOS 夏普": f"{oos_w['sharpe']:.2f}",
                                "OOS 回撤": f"{oos_w['max_drawdown']:.2%}",
                                "IS 收益": f"{w['is_metrics']['total_return']:+.2%}",
                                "IS 夏普": f"{w['is_metrics']['sharpe']:.2f}",
                            })
                        st.dataframe(wf_rows, use_container_width=True, hide_index=True)

                    # OOS 最优权重
                    best_oos_w = wf_result.get("best_oos_weights", {})
                    if best_oos_w:
                        st.markdown("**🏆 样本外最优权重**")
                        oos_w_data = [{"因子": ROT_FACTOR_LABELS.get(f, f), "权重": f"{w:.0%}"}
                                      for f, w in best_oos_w.items() if w > 0]
                        st.dataframe(oos_w_data, use_container_width=True, hide_index=True)
                        if st.button("📌 回填此权重到配置", key="wf_apply_weights"):
                            for f, w in best_oos_w.items():
                                slider_key_map = {
                                    "momentum": "rot_w_mom", "trend": "rot_w_trend",
                                    "low_vol": "rot_w_vol", "volume": "rot_w_vol_factor",
                                    "rsi": "rot_w_rsi", "macd": "rot_w_macd",
                                    "bias": "rot_w_bias",
                                }
                                skey = slider_key_map.get(f)
                                if skey and skey in st.session_state:
                                    st.session_state[skey] = float(w)
                            st.success("权重已回填到配置面板，刷新页面生效")

            # ---- Markowitz 组合优化器 ----
            with st.expander("📐 Markowitz 组合优化", expanded=False):
                st.markdown(
                    '<div style="background-color:#eff6ff; border:1px solid #bfdbfe; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#1e40af; font-size:0.85rem;">'
                    '💡 Markowitz 均值-方差优化：在给定风险下最大化收益，或在给定收益下最小化风险。'
                    '支持三种模式：最大夏普（市场组合）、目标收益、目标风险。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                mk1, mk2, mk3 = st.columns(3)
                with mk1:
                    mk_mode = st.selectbox("优化目标",
                                           options=["max_sharpe", "min_variance", "max_return"],
                                           format_func=lambda x: {"max_sharpe": "最大夏普比率",
                                                                  "min_variance": "给定收益最小方差",
                                                                  "max_return": "给定风险最大收益"}.get(x, x),
                                           key="mk_mode")
                with mk2:
                    mk_rf = st.number_input("无风险利率 (%)",
                                            min_value=0.0, max_value=10.0, value=2.0, step=0.5,
                                            key="mk_rf")
                with mk3:
                    mk_max_w = st.slider("单 ETF 最大权重 (%)", 10, 100, 50, 5, key="mk_max_w")

                mk_target_ret = None
                mk_target_risk = None
                if mk_mode == "min_variance":
                    mk_target_ret = st.number_input("目标年化收益 (%)",
                                                     min_value=-10.0, max_value=50.0, value=10.0, step=1.0,
                                                     key="mk_target_ret") / 100
                elif mk_mode == "max_return":
                    mk_target_risk = st.number_input("目标年化波动率 (%)",
                                                       min_value=5.0, max_value=50.0, value=15.0, step=1.0,
                                                       key="mk_target_risk") / 100

                if st.button("📐 执行 Markowitz 优化", key="mk_start"):
                    with st.spinner("正在求解最优资产配置..."):
                        try:
                            if etf_dfs and len(etf_dfs) >= 2:
                                mk_result = markowitz_optimize(
                                    dfs=etf_dfs,
                                    target_return=mk_target_ret,
                                    target_risk=mk_target_risk,
                                    risk_free_rate=mk_rf / 100,
                                    max_weight=mk_max_w / 100,
                                    min_weight=0.0,
                                )
                                if "error" in mk_result:
                                    st.error(f"Markowitz 优化失败：{mk_result.get('message', mk_result['error'])}")
                                else:
                                    st.success(mk_result["summary"])

                                    # 有效前沿图
                                    if mk_result.get("efficient_frontier"):
                                        st.markdown("**📈 有效前沿（EF）**")
                                        fig_ef = go.Figure()
                                        ef_returns = [p["return"] * 100 for p in mk_result["efficient_frontier"]]
                                        ef_risks = [p["risk"] * 100 for p in mk_result["efficient_frontier"]]
                                        ef_sharpes = [p["sharpe"] for p in mk_result["efficient_frontier"]]

                                        fig_ef.add_trace(go.Scatter(
                                            x=ef_risks, y=ef_returns,
                                            mode="lines+markers",
                                            line=dict(color="#1f6feb", width=2),
                                            marker=dict(size=5, color="#1f6feb"),
                                            name="有效前沿",
                                            hovertemplate="风险: %{x:.1f}%<br>收益: %{y:.1f}%<br>夏普: %{customdata:.2f}<extra></extra>",
                                            customdata=ef_sharpes,
                                        ))

                                        # 标记最优点
                                        if mk_result["target"] == "max_sharpe":
                                            fig_ef.add_trace(go.Scatter(
                                                x=[mk_result["portfolio_risk"] * 100],
                                                y=[mk_result["portfolio_return"] * 100],
                                                mode="markers",
                                                marker=dict(size=15, color="#dc2626", symbol="star"),
                                                name="市场组合",
                                                hovertemplate="市场组合<br>风险: %{x:.1f}%<br>收益: %{y:.1f}%<extra></extra>",
                                            ))

                                        fig_ef.update_layout(
                                            height=380,
                                            margin=dict(l=10, r=10, t=30, b=10),
                                            xaxis_title="年化波动率 (%)",
                                            yaxis_title="年化收益 (%)",
                                            showlegend=True,
                                        )
                                        st.plotly_chart(fig_ef, use_container_width=True)

                                    # 最优配置表
                                    st.markdown("**🎯 最优资产配置**")
                                    mk_rows = []
                                    for code, info in mk_result["sorted_weights"]:
                                        mk_rows.append({
                                            "ETF": code,
                                            "权重": f"{info['weight']:.1%}",
                                            "预期收益": f"{info['expected_return']:.2%}",
                                            "个体风险": f"{info['individual_risk']:.2%}",
                                            "贡献": f"{info['weight'] * info['expected_return']:.2%}",
                                        })
                                    st.dataframe(pd.DataFrame(mk_rows), use_container_width=True, hide_index=True)

                                    # 组合指标
                                    mk_cols = st.columns(3)
                                    with mk_cols[0]:
                                        st.metric("预期年化收益", f"{mk_result['portfolio_return']:.2%}")
                                    with mk_cols[1]:
                                        st.metric("年化波动率", f"{mk_result['portfolio_risk']:.2%}")
                                    with mk_cols[2]:
                                        st.metric("夏普比率", f"{mk_result['portfolio_sharpe']:.3f}")
                            else:
                                st.warning("请先选择至少 2 只 ETF 组成轮动池")
                        except Exception as mk_e:
                            st.error(f"Markowitz 优化异常：{mk_e}")

            # ---- 策略衰减分析 ----
            with st.expander("📉 策略衰减分析", expanded=False):
                st.markdown(
                    '<div style="background-color:#fef2f2; border:1px solid #fecaca; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#991b1b; font-size:0.85rem;">'
                    '💡 衰减分析：将净值曲线切分为滚动窗口，检测策略的 Alpha 是否随时间衰减。'
                    '趋势斜率为负 → 策略可能失效，需要更新因子或参数。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                da1, da2 = st.columns(2)
                with da1:
                    da_window = st.slider("窗口大小（交易日）", 20, 120, 60, 10, key="da_window")
                with da2:
                    da_step = st.slider("滚动步长（交易日）", 5, 40, 20, 5, key="da_step")

                if st.button("📉 开始衰减分析", key="da_start"):
                    with st.spinner("正在分析策略衰减趋势..."):
                        try:
                            if rot_backtest_result and "net_curve" in rot_backtest_result:
                                da_result = strategy_decay_analysis(
                                    net_curve=rot_backtest_result["net_curve"],
                                    window_size=da_window,
                                    step_size=da_step,
                                )
                                if "error" in da_result:
                                    st.error(f"衰减分析失败：{da_result.get('message', da_result['error'])}")
                                else:
                                    st.success(da_result["summary"])

                                    # 衰减等级卡片
                                    level = da_result["decay_level"]
                                    level_color = {"严重衰减": "#dc2626", "轻微衰减": "#f59e0b",
                                                   "稳定": "#16a34a", "改善中": "#2563eb"}.get(level, "#6b7280")
                                    st.markdown(
                                        f'<div style="text-align:center; padding:16px; background-color:#f8fafc; border-radius:8px; margin:12px 0;">'
                                        f'<div style="font-size:1.2rem; font-weight:600; color:{level_color};">状态：{level}</div>'
                                        f'<div style="font-size:0.85rem; color:#64748b; margin-top:8px;">'
                                        f'衰减幅度: {da_result["sharpe_decay_pct"]:.1%} | '
                                        f'夏普趋势斜率: {da_result["sharpe_trend"]["slope"]:.4f}</div>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )

                                    # 滚动窗口夏普趋势图
                                    if da_result.get("windows"):
                                        st.markdown("**📈 滚动窗口夏普比率趋势**")
                                        fig_da = go.Figure()
                                        win_sharpes = [w["sharpe"] for w in da_result["windows"]]
                                        win_indices = list(range(len(da_result["windows"])))

                                        fig_da.add_trace(go.Scatter(
                                            x=win_indices, y=win_sharpes,
                                            mode="lines+markers",
                                            line=dict(color="#1f6feb", width=2),
                                            marker=dict(size=6),
                                            name="窗口夏普",
                                        ))

                                        # 趋势线
                                        slope = da_result["sharpe_trend"]["slope"]
                                        intercept = da_result["sharpe_trend"]["intercept"]
                                        trend_y = [slope * x + intercept for x in win_indices]
                                        fig_da.add_trace(go.Scatter(
                                            x=win_indices, y=trend_y,
                                            mode="lines",
                                            line=dict(color="#dc2626", width=2, dash="dash"),
                                            name="趋势线",
                                        ))

                                        fig_da.update_layout(
                                            height=350,
                                            margin=dict(l=10, r=10, t=30, b=10),
                                            xaxis_title="窗口序号",
                                            yaxis_title="夏普比率",
                                            showlegend=True,
                                        )
                                        st.plotly_chart(fig_da, use_container_width=True)

                                    # 窗口统计表
                                    da_rows = []
                                    for w in da_result.get("windows", [])[-10:]:
                                        da_rows.append({
                                            "窗口": w["window_idx"],
                                            "起止": f"{w['start_idx']}-{w['end_idx']}",
                                            "年化收益": f"{w['annual_return']:+.2%}",
                                            "波动率": f"{w['annual_vol']:.2%}",
                                            "夏普": f"{w['sharpe']:.3f}",
                                            "最大回撤": f"{w['max_drawdown']:.2%}",
                                        })
                                    if da_rows:
                                        st.markdown(f"**📋 最近 {len(da_rows)} 个窗口明细**")
                                        st.dataframe(pd.DataFrame(da_rows), use_container_width=True, hide_index=True)
                            else:
                                st.warning("请先执行轮动回测")
                        except Exception as da_e:
                            st.error(f"衰减分析异常：{da_e}")

            # ---- 动态因子相关性监控 ----
            with st.expander("🔗 因子相关性监控", expanded=False):
                st.markdown(
                    '<div style="background-color:#fdf4ff; border:1px solid #f5d0fe; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#7e22ce; font-size:0.85rem;">'
                    '💡 因子相关性监控：检测因子之间的多重共线性。高共线性 = 冗余因子，'
                    '会导致权重不稳定、过拟合风险增加。VIF > 5 需警惕，> 10 严重。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

                if st.button("🔗 运行因子相关性监控", key="fc_start"):
                    with st.spinner("正在分析因子相关性结构..."):
                        try:
                            if etf_dfs and len(etf_dfs) >= 3:
                                fc_result = factor_correlation_monitor(
                                    dfs=etf_dfs,
                                    factor_weights=factor_weights,
                                )
                                if "error" in fc_result:
                                    st.error(f"因子相关性监控失败：{fc_result.get('message', fc_result['error'])}")
                                else:
                                    st.success(fc_result["summary"])

                                    # 共线性等级
                                    coll_level = fc_result["collinearity_level"]
                                    coll_color = {"严重共线性": "#dc2626", "中度共线性": "#f59e0b",
                                                  "良好": "#16a34a"}.get(coll_level, "#6b7280")
                                    st.markdown(
                                        f'<div style="display:flex; justify-content:space-around; padding:12px; background-color:#f8fafc; border-radius:8px; margin:12px 0;">'
                                        f'<div style="text-align:center;"><div style="color:#64748b; font-size:0.8rem;">共线性</div>'
                                        f'<div style="color:{coll_color}; font-weight:600; font-size:1.1rem;">{coll_level}</div></div>'
                                        f'<div style="text-align:center;"><div style="color:#64748b; font-size:0.8rem;">条件数</div>'
                                        f'<div style="font-weight:600; font-size:1.1rem;">{fc_result["condition_number"]:.1f}</div></div>'
                                        f'<div style="text-align:center;"><div style="color:#64748b; font-size:0.8rem;">高相关对</div>'
                                        f'<div style="font-weight:600; font-size:1.1rem;">{len(fc_result["high_corr_pairs"])}</div></div>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )

                                    # 因子相关性热力图
                                    corr_matrix = fc_result.get("correlation_matrix")
                                    if corr_matrix is not None and not corr_matrix.empty:
                                        st.markdown("**📊 因子相关性热力图**")
                                        fig_fc = go.Figure(data=go.Heatmap(
                                            z=corr_matrix.values,
                                            x=list(corr_matrix.columns),
                                            y=list(corr_matrix.index),
                                            colorscale="RdBu",
                                            zmid=0,
                                            zmin=-1, zmax=1,
                                            text=corr_matrix.values.round(2),
                                            texttemplate="%{text}",
                                            textfont={"size": 10},
                                        ))
                                        fig_fc.update_layout(
                                            height=450,
                                            margin=dict(l=10, r=10, t=30, b=10),
                                        )
                                        st.plotly_chart(fig_fc, use_container_width=True)

                                    # VIF 检测
                                    vif_data = fc_result.get("vif_scores", {})
                                    if vif_data:
                                        st.markdown("**📋 VIF 多重共线性检测**")
                                        vif_rows = []
                                        for factor, info in vif_data.items():
                                            vif_rows.append({
                                                "因子": ROT_FACTOR_LABELS.get(factor, factor),
                                                "VIF": f"{info['vif']:.2f}",
                                                "等级": info["level"],
                                                "建议": "保持" if info["vif"] < 5 else "考虑剔除或合并" if info["vif"] < 10 else "强烈建议剔除",
                                            })
                                        st.dataframe(pd.DataFrame(vif_rows), use_container_width=True, hide_index=True)

                                    # 高相关因子对
                                    if fc_result.get("high_corr_pairs"):
                                        st.markdown("**⚠️ 高相关因子对**")
                                        hc_rows = []
                                        for pair in fc_result["high_corr_pairs"]:
                                            hc_rows.append({
                                                "因子 1": ROT_FACTOR_LABELS.get(pair["factor_1"], pair["factor_1"]),
                                                "因子 2": ROT_FACTOR_LABELS.get(pair["factor_2"], pair["factor_2"]),
                                                "相关系数": f"{pair['correlation']:.3f}",
                                                "预警等级": pair["warning_level"],
                                            })
                                        st.dataframe(pd.DataFrame(hc_rows), use_container_width=True, hide_index=True)
                                        st.warning("建议：对高相关因子进行合并或剔除冗余因子，以提高模型稳定性")
                            else:
                                st.warning("请先选择至少 3 只 ETF 组成轮动池")
                        except Exception as fc_e:
                            st.error(f"因子相关性监控异常：{fc_e}")

            # ---- 多周期共振因子 ----
            with st.expander("🌊 多周期共振分析", expanded=False):
                st.markdown(
                    '<div style="background-color:#fdf4ff; border:1px solid #f5d0fe; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#7e22ce; font-size:0.85rem;">'
                    '💡 多周期共振：分析短/中/长三个周期的趋势信号一致性。'
                    '三周期共振 = 高胜率信号，可作为选股过滤器。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

                mp_col1, mp_col2, mp_col3 = st.columns(3)
                with mp_col1:
                    mp_short = st.number_input("短周期（天）", min_value=5, max_value=60, value=20, step=5, key="mp_short")
                with mp_col2:
                    mp_medium = st.number_input("中周期（天）", min_value=30, max_value=120, value=60, step=10, key="mp_medium")
                with mp_col3:
                    mp_long = st.number_input("长周期（天）", min_value=60, max_value=250, value=120, step=20, key="mp_long")

                if st.button("🌊 执行多周期共振分析", key="mp_start"):
                    with st.spinner("正在分析多周期共振..."):
                        try:
                            if etf_dfs and len(etf_dfs) >= 2:
                                mp_result = multi_period_resonance(
                                    dfs=etf_dfs,
                                    short_period=int(mp_short),
                                    medium_period=int(mp_medium),
                                    long_period=int(mp_long),
                                )

                                if "error" in mp_result:
                                    st.error(f"共振分析失败：{mp_result.get('message', mp_result['error'])}")
                                else:
                                    st.success(mp_result["summary"])

                                    # 共振热度图
                                    if mp_result.get("etf_results"):
                                        st.markdown("**📊 多周期趋势热度图**")
                                        fig_mp = go.Figure()

                                        etfs = list(mp_result["etf_results"].keys())
                                        periods = ["短周期", "中周期", "长周期"]
                                        trends_data = []
                                        for etf in etfs:
                                            r = mp_result["etf_results"][etf]
                                            trends_data.append([
                                                r["short_trend"],
                                                r["medium_trend"],
                                                r["long_trend"],
                                            ])

                                        trend_colors = {
                                            "强势上涨": "#16a34a",
                                            "上涨": "#22c55e",
                                            "震荡": "#94a3b8",
                                            "下跌": "#f97316",
                                            "强势下跌": "#dc2626",
                                        }

                                        z_data = []
                                        for row in trends_data:
                                            z_row = []
                                            for t in row:
                                                color = trend_colors.get(t, "#94a3b8")
                                                z_row.append(1.0 if "上涨" in t else 0.0 if t == "震荡" else -1.0)
                                            z_data.append(z_row)

                                        fig_mp.add_trace(go.Heatmap(
                                            z=z_data,
                                            x=periods,
                                            y=etfs,
                                            colorscale=[
                                                [0, "#dc2626"],
                                                [0.5, "#94a3b8"],
                                                [1, "#16a34a"],
                                            ],
                                            zmid=0,
                                            text=trends_data,
                                            texttemplate="%{text}",
                                            textfont={"size": 10},
                                        ))
                                        fig_mp.update_layout(
                                            height=max(300, 60 * len(etfs)),
                                            margin=dict(l=10, r=10, t=30, b=10),
                                        )
                                        st.plotly_chart(fig_mp, use_container_width=True)

                                    # 信号强度排名
                                    if mp_result.get("sorted_results"):
                                        st.markdown("**🏆 共振信号排名**")
                                        mp_rows = []
                                        for rank, (code, info) in enumerate(mp_result["sorted_results"], 1):
                                            mp_rows.append({
                                                "排名": rank,
                                                "ETF": code,
                                                "共振得分": f"{info['resonance_score']:.2f}",
                                                "信号": info["signal"],
                                                "短周期": f"{info['short_return']:+.2%}",
                                                "中周期": f"{info['medium_return']:+.2%}",
                                                "长周期": f"{info['long_return']:+.2%}",
                                                "确认": "✅" if info["is_confirmed"] else "🔶" if info["is_partial"] else "⚠️",
                                            })
                                        st.dataframe(pd.DataFrame(mp_rows), use_container_width=True, hide_index=True)

                                    # 市场广度指标
                                    mp_metrics = st.columns(3)
                                    with mp_metrics[0]:
                                        st.metric("看多 ETF", f"{mp_result['bullish_count']} 只")
                                    with mp_metrics[1]:
                                        st.metric("看空 ETF", f"{mp_result['bearish_count']} 只")
                                    with mp_metrics[2]:
                                        st.metric("市场广度", f"{mp_result['market_breadth']:.0%}")
                            else:
                                st.warning("请先选择至少 2 只 ETF 组成轮动池")
                        except Exception as mp_e:
                            st.error(f"共振分析异常：{mp_e}")

            # ---- 市场状态识别 ----
            with st.expander("🎯 市场状态识别", expanded=False):
                st.markdown(
                    '<div style="background-color:#fff7ed; border:1px solid #fed7aa; border-radius:6px; padding:10px 14px; margin:6px 0 10px;">'
                    '<span style="color:#9a3412; font-size:0.85rem;">'
                    '💡 市场状态识别：判断当前市场所处的环境（牛市/熊市/震荡/危机），'
                    '并给出自适应的仓位和风控参数建议。'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

                ms_col1, ms_col2 = st.columns(2)
                with ms_col1:
                    ms_benchmark = st.selectbox(
                        "基准指数",
                        options=list(etf_dfs.keys()) if etf_dfs else ["510300"],
                        index=0,
                        key="ms_benchmark",
                    )
                with ms_col2:
                    ms_window = st.slider("分析窗口（天）", 10, 120, 20, 5, key="ms_window")

                if st.button("🎯 识别市场状态", key="ms_start"):
                    with st.spinner("正在分析市场状态..."):
                        try:
                            if etf_dfs and len(etf_dfs) >= 3:
                                ms_result = detect_market_state(
                                    dfs=etf_dfs,
                                    benchmark_code=ms_benchmark,
                                    window_short=ms_window,
                                    window_long=ms_window * 3,
                                )

                                if "error" in ms_result:
                                    st.error(f"市场状态识别失败：{ms_result.get('message', ms_result['error'])}")
                                else:
                                    # 状态卡片
                                    state_colors = {
                                        "牛市": "#16a34a",
                                        "温和上涨": "#22c55e",
                                        "震荡市": "#94a3b8",
                                        "高波动震荡": "#f59e0b",
                                        "熊市": "#f97316",
                                        "危机模式": "#dc2626",
                                    }
                                    state_color = state_colors.get(ms_result["market_state"], "#6b7280")

                                    st.markdown(
                                        f'<div style="display:flex; justify-content:space-around; padding:16px; background-color:#f8fafc; border-radius:10px; margin:12px 0;">'
                                        f'<div style="text-align:center;"><div style="font-size:0.9rem; color:#64748b;">市场状态</div>'
                                        f'<div style="color:{state_color}; font-weight:700; font-size:1.3rem; margin-top:4px;">{ms_result["market_state"]}</div></div>'
                                        f'<div style="text-align:center;"><div style="font-size:0.9rem; color:#64748b;">趋势强度</div>'
                                        f'<div style="font-weight:600; font-size:1.1rem; margin-top:4px;">{ms_result["trend_strength"]:.1%}</div></div>'
                                        f'<div style="text-align:center;"><div style="font-size:0.9rem; color:#64748b;">波动率比率</div>'
                                        f'<div style="font-weight:600; font-size:1.1rem; margin-top:4px;">{ms_result["vol_ratio"]:.2f}x</div></div>'
                                        f'<div style="text-align:center;"><div style="font-size:0.9rem; color:#64748b;">市场广度</div>'
                                        f'<div style="font-weight:600; font-size:1.1rem; margin-top:4px;">{ms_result["market_breadth"]:.0%}</div></div>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )

                                    # 状态描述
                                    st.markdown(f"**📝 状态描述**: {ms_result['state_description']}")

                                    # 自适应参数
                                    adaptive = ms_result["adaptive_params"]
                                    st.markdown("**⚙️ 自适应参数建议**")
                                    ap_cols = st.columns(2)
                                    with ap_cols[0]:
                                        position_advice = "加仓" if adaptive["max_position_add"] > 0.05 else "减仓" if adaptive["max_position_add"] < -0.05 else "保持"
                                        st.markdown(f"- **仓位建议**: {position_advice} ({adaptive['max_position_add']:+.0%})")
                                    with ap_cols[1]:
                                        stop_advice = "收紧止损" if adaptive["stop_loss_tight"] else "正常止损"
                                        st.markdown(f"- **止损建议**: {stop_advice}")

                                    # 波动率对比图
                                    st.markdown("**📈 波动率对比**")
                                    fig_vol = go.Figure()
                                    fig_vol.add_trace(go.Bar(
                                        x=["短期波动", "长期波动"],
                                        y=[ms_result["short_vol"] * 100, ms_result["long_vol"] * 100],
                                        marker_color=["#f59e0b" if ms_result["short_vol"] > ms_result["long_vol"] else "#94a3b8", "#94a3b8"],
                                        text=[f"{ms_result['short_vol']:.1%}", f"{ms_result['long_vol']:.1%}"],
                                        textposition="outside",
                                    ))
                                    fig_vol.update_layout(
                                        height=250,
                                        margin=dict(l=10, r=10, t=10, b=10),
                                        yaxis_title="年化波动率 (%)",
                                        showlegend=False,
                                    )
                                    st.plotly_chart(fig_vol, use_container_width=True)
                            else:
                                st.warning("请先选择至少 3 只 ETF 组成轮动池")
                        except Exception as ms_e:
                            st.error(f"市场状态识别异常：{ms_e}")

            # ---- 使用说明 ----
            with st.expander("📖 轮动策略怎么用？", expanded=False):
                st.markdown(
                    """
**ETF 轮动策略引擎** 是多标的组合管理的核心功能：对一组 ETF 进行 7 大因子打分，
定期买入最强的 Top N、卖出变弱的标的，赚取「强者恒强」的趋势收益。

**适用场景**：
- ✅ **结构性行情**（板块轮动、风格切换）→ 轮动捕捉强势板块
- ✅ **震荡市**（无明确趋势）→ 轮动比单一持仓更稳健
- ❌ **单边暴跌**（股灾级行情）→ 所有策略都难幸免

**因子说明**（权重可调）：
- **动量因子**：过去 20 日涨幅，强者恒强
- **趋势因子**：均线多头排列程度，判断趋势强度
- **低波动因子**：波动率越低，得分越高（风险调整收益）
- **成交量因子**：量价配合度，量价齐升加分
- **RSI 因子**：相对强弱指标，RSI 越高代表强势
- **MACD 因子**：MACD 柱状图强度，动能向上加分
- **乖离率因子**：价格偏离均线程度，适度正乖离加分、极端乖离预警

**风控能力**：
- **空仓保护**：所有候选得分低于阈值时清仓持现金，弱市不硬扛
- **止损保护**：单标的从买入价回撤超阈值即离场，控制单标的风险
- **组合构建**：等权分配 / 按得分加权（得分越高分配越多资金）

**怎么用**：
1. 在左侧选择 **2 只或以上 ETF** 组成轮动池
2. 调整「调仓频率」：周频/双周/月频/季频
3. 调整「持仓数量」：一般 3-5 只
4. 按需开启「空仓保护」「止损保护」控制风险
5. 查看「因子得分表」了解当前哪只最强
6. 查看「净值曲线」：蓝线（轮动）跑赢灰线（等权）= 有效
7. 用「月度收益热力图」观察策略的月度表现分布

**注意事项**：
- 轮动策略依赖趋势延续性，震荡市中可能跑输等权
- 调仓频率越高、换手率越大，交易成本越高
- 建议结合大盘环境判断是否启用
"""
                )
        else:
            st.info(f"ETF 池有效数据不足（当前 {len(etf_dfs)} 只），请确保至少 2 只 ETF 有真实数据")
    else:
        st.info("请在左侧选择 **2 只或以上 ETF** 组成轮动池，才能执行轮动回测")

    # =========================================================================
    # Walk-Forward 验证子区域（Phase 6）
    # =========================================================================
    with st.expander("🔬 Walk-Forward 样本外验证", expanded=False):
        st.markdown("通过滚动窗口切分数据，检验策略在未见数据上的泛化能力。")
        _wf_etf_dfs = st.session_state.get("_wf_etf_dfs", {})
        if not _wf_etf_dfs:
            # 尝试加载 ETF 池数据
            try:
                _wf_etf_dfs = {}
                _wf_start = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
                for _wf_code in selected_codes:
                    _wf_d = fetch_history(_wf_code, _wf_start, use_cache, "1y")
                    if _wf_d is not None and not _wf_d.empty and len(_wf_d) > 50:
                        _wf_etf_dfs[_wf_code] = _wf_d
            except Exception as e:
                logger.warning(f"Walk-Forward 数据获取失败 {_wf_code}: {e}")
        if len(_wf_etf_dfs) >= 2:
            wf_col1, wf_col2 = st.columns(2)
            with wf_col1:
                wf_n_splits = st.slider("分割数 (n_splits)", 2, 8, 4, key="wf_n_splits")
            with wf_col2:
                wf_train_ratio = st.slider("训练集比例", 0.4, 0.8, 0.6, 0.05, key="wf_train_ratio")

            if st.button("🚀 运行 Walk-Forward 验证", key="wf_run"):
                with st.spinner("正在执行 Walk-Forward 验证..."):
                    try:
                        from strategies.rotation import multi_strategy_walk_forward, adaptive_walk_forward, walk_forward_significance
                        # 多策略对比
                        wf_result = multi_strategy_walk_forward(
                            _wf_etf_dfs, n_splits=wf_n_splits, train_ratio=wf_train_ratio,
                            top_n=min(3, len(_wf_etf_dfs)),
                        )
                        st.session_state["wf_result"] = wf_result
                        # 自适应参数选择
                        wf_adaptive = adaptive_walk_forward(
                            _wf_etf_dfs, n_splits=wf_n_splits, train_ratio=wf_train_ratio,
                        )
                        st.session_state["wf_adaptive"] = wf_adaptive
                        st.success("✅ Walk-Forward 验证完成！")
                    except Exception as e:
                        st.error(f"Walk-Forward 失败: {e}")

            # 显示结果
            wf_result = st.session_state.get("wf_result")
            if wf_result:
                # 策略对比表
                if wf_result.get("strategy_comparison"):
                    st.markdown("#### 策略样本外对比")
                    comp_df = pd.DataFrame([
                        {"策略": k, "平均收益": f"{v['avg_return']:+.2%}",
                         "平均夏普": f"{v['avg_sharpe']:.3f}", "胜率": f"{v['win_rate']:.1%}",
                         "有效Split数": v["n_splits"]}
                        for k, v in wf_result["strategy_comparison"].items()
                    ])
                    st.dataframe(comp_df, use_container_width=True, hide_index=True)

                # Split 区间可视化（甘特图样式）
                st.markdown("#### 各 Split 训练/测试区间")
                fig_wf = go.Figure()
                for s in wf_result.get("splits", []):
                    split_idx = s["split"]
                    # 训练区间
                    fig_wf.add_trace(go.Bar(
                        x=[s["train_end"] - s["train_start"]],
                        y=[f"Split {split_idx}"],
                        base=[s["train_start"]],
                        orientation="h",
                        name=f"Split {split_idx} 训练" if split_idx == 0 else None,
                        marker_color="#1f6feb",
                        opacity=0.6,
                    ))
                    # 测试区间
                    fig_wf.add_trace(go.Bar(
                        x=[s["test_end"] - s["test_start"]],
                        y=[f"Split {split_idx}"],
                        base=[s["test_start"]],
                        orientation="h",
                        name=f"Split {split_idx} 测试" if split_idx == 0 else None,
                        marker_color="#f59e0b",
                        opacity=0.8,
                    ))
                fig_wf.update_layout(barmode="overlay", height=200,
                                      margin=dict(l=20, r=20, t=30, b=20),
                                      title="Walk-Forward 数据切分（蓝=训练，橙=测试）",
                                      showlegend=True)
                st.plotly_chart(fig_wf, use_container_width=True)

                # 统计显著性
                wf_adaptive = st.session_state.get("wf_adaptive")
                if wf_adaptive:
                    sig = walk_forward_significance(wf_adaptive)
                    st.markdown("#### 统计显著性检验")
                    sig_col1, sig_col2, sig_col3 = st.columns(3)
                    sig_col1.metric("t 统计量", f"{sig.get('t_statistic', 0):.3f}")
                    sig_col2.metric("p-value", f"{sig.get('p_value', 1):.4f}")
                    sig_col3.metric("是否显著", "✅ 是" if sig.get("is_significant") else "❌ 否")
                    if sig.get("bootstrap_ci"):
                        st.info(f"Bootstrap 95%% 置信区间: [{sig['bootstrap_ci'][0]:+.4f}, {sig['bootstrap_ci'][1]:+.4f}]")
                        st.info(f"平均样本外收益: {sig.get('mean_return', 0):+.4f} | 标准差: {sig.get('std_return', 0):.4f}")
        else:
            st.info("ETF 池数据不足，无法执行 Walk-Forward 验证（请确保至少 2 只 ETF 有数据）")

with tab_arbitrage:
    # =========================================================================
    # ETF 折溢价监控 & 套利机会（基于 IOPV 实时估值计算折溢价）
    # =========================================================================
    st.markdown("#### 💱 ETF 折溢价监控 & 套利机会")

    st.markdown(
        '<div style="background-color:#f0fdf4; border:1px solid #bbf7d0; border-radius:6px; padding:12px 16px; margin:8px 0 16px;">'
        '<span style="color:#166534; font-size:0.88rem; font-weight:500;">'
        '💡 折溢价 = (市价 - 净值) / 净值。正值为溢价（市价高），负值为折价（市价低）。'
        '套利机会 = 折溢价率 > 所有交易成本（佣金 + 印花税 + 冲击成本）。'
        '</span></div>',
        unsafe_allow_html=True,
    )

    # ---- 参数配置 ----
    with st.expander("⚙️ 套利参数配置", expanded=False):
        ac1, ac2 = st.columns(2)
        with ac1:
            arb_capital = st.number_input(
                "单笔交易金额（元）",
                min_value=10000.0,
                value=100000.0,
                step=10000.0,
                key="arb_capital",
                help="用于估算套利收益的单笔交易金额",
            )
        with ac2:
            min_premium = st.slider(
                "最低折溢价率 (%)",
                min_value=0.05,
                max_value=1.0,
                value=0.1,
                step=0.05,
                key="arb_min_premium",
                help="只显示折溢价率超过该阈值的 ETF",
            )
            st.caption(f"当前阈值: {min_premium:.2f}%")

        ac3, ac4, ac5 = st.columns(3)
        with ac3:
            arb_commission = st.number_input(
                "佣金率 (%)",
                min_value=0.0,
                max_value=0.5,
                value=0.03,
                step=0.01,
                format="%f",
                key="arb_commission",
                help="单边佣金率，默认万三",
            )
        with ac4:
            arb_stamp = st.number_input(
                "印花税率 (%)",
                min_value=0.0,
                max_value=0.5,
                value=0.05,
                step=0.01,
                format="%f",
                key="arb_stamp",
                help="卖出股票时收取，默认万五",
            )
        with ac5:
            arb_impact = st.number_input(
                "冲击成本 (%)",
                min_value=0.0,
                max_value=1.0,
                value=0.1,
                step=0.05,
                format="%f",
                key="arb_impact",
                help="流动性影响成本，默认千一",
            )

        st.caption(
            f"当前设置: 单笔 ¥{arb_capital:,.0f} | "
            f"最低折溢价 {min_premium:.2f}% | "
            f"佣金 {arb_commission:.2f}% | "
            f"印花税 {arb_stamp:.2f}% | "
            f"冲击成本 {arb_impact:.2f}%"
        )

        # 手动刷新按钮：点击后刷新计数 +1，强制绕过 5 分钟缓存重新抓取
        if st.button("🔄 刷新折溢价数据", key="arb_refresh_btn"):
            st.session_state["arb_refresh"] = (
                st.session_state.get("arb_refresh", 0) + 1
            )

    # ---- 获取 ETF 池折溢价数据（5 分钟缓存，rerun 不重复抓取） ----
    if len(selected_codes) >= 1:
        with st.spinner("🔍 正在获取 ETF 折溢价数据..."):
            premium_df = cached_etf_premium(
                tuple(selected_codes), st.session_state.get("arb_refresh", 0)
            )

        if not premium_df.empty:
            # 计算汇总
            arb_summary = arbitrage_summary(premium_df, trade_amount=arb_capital)

            # ---- 汇总横幅 ----
            st.markdown(
                f'<div style="background-color:{COLOR_CARD}; border-left:4px solid {COLOR_ACCENT}; '
                f'border-radius:6px; padding:12px 16px; margin:8px 0 12px;">'
                f'<div style="color:{COLOR_TEXT}; font-size:0.92rem; font-weight:500;">'
                f'{arb_summary["headline"]}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ---- 关键指标卡片 ----
            ack1, ack2, ack3, ack4 = st.columns(4)
            ack1.metric(
                "溢价 ETF",
                f"{arb_summary['premium_count']} 只",
                delta="市价 > 净值",
            )
            ack2.metric(
                "折价 ETF",
                f"{arb_summary['discount_count']} 只",
                delta="市价 < 净值",
            )

            # 最高溢价
            if arb_summary["highest_premium"]:
                hp = arb_summary["highest_premium"]
                ack3.metric(
                    "最高溢价",
                    f"{hp['code']}",
                    f"{hp['premium_pct']:+.2f}%",
                )
            else:
                ack3.metric("最高溢价", "无")

            # 最大折价
            if arb_summary["deepest_discount"]:
                dd = arb_summary["deepest_discount"]
                ack4.metric(
                    "最大折价",
                    f"{dd['code']}",
                    f"{dd['premium_pct']:+.2f}%",
                )
            else:
                ack4.metric("最大折价", "无")

            # ---- 折溢价排行榜 ----
            st.markdown("##### 📊 ETF 折溢价排行榜")

            # 过滤低于阈值的
            filtered_df = premium_df[premium_df["premium_pct"].abs() >= min_premium]
            if filtered_df.empty:
                filtered_df = premium_df  # 如果全部低于阈值，显示全部

            display_df = format_premium_table(filtered_df)
            if not display_df.empty:
                # 添加着色：溢价为红色，折价为绿色
                def _highlight_premium(val):
                    if isinstance(val, str) and '%' in val:
                        num = float(val.replace('%', ''))
                        if num > 0:
                            return 'color: #e5484d'  # 涨红
                        elif num < 0:
                            return 'color: #0f9d8a'  # 跌绿
                    return ''

                styled = display_df.style.map(
                    _highlight_premium,
                    subset=['折溢价率', '涨跌额', '涨跌幅'],
                )
                st.dataframe(styled, use_container_width=True, hide_index=True)

            # ---- 套利机会详情 ----
            st.markdown("##### 💰 套利机会详情")

            opps = arb_summary["arbitrage_opportunities"]
            if opps:
                st.markdown(
                    f'<div style="background-color:#fef3c7; border:1px solid #fbbf24; border-radius:6px; padding:10px 14px; margin:0 0 12px;">'
                    f'<span style="color:#92400e; font-weight:500;">'
                    f'✅ 发现 {len(opps)} 个潜在套利机会（扣除成本后仍有正收益）'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )

                # 套利机会表格
                opp_rows = []
                for opp in opps:
                    arb_detail = estimate_arbitrage(
                        premium_df[premium_df["code"] == opp["code"]].iloc[0].to_dict(),
                        trade_amount=arb_capital,
                        commission_rate=arb_commission / 100,
                        stamp_tax_rate=arb_stamp / 100,
                        impact_cost=arb_impact / 100,
                    )
                    opp_rows.append({
                        "代码": opp["code"],
                        "名称": opp["name"],
                        "市价": f"{premium_df[premium_df['code']==opp['code']]['price'].values[0]:.3f}",
                        "净值": f"{premium_df[premium_df['code']==opp['code']]['nav'].values[0]:.3f}",
                        "折溢价率": f"{opp['premium_pct']:+.2f}%",
                        "套利方向": opp["direction"],
                        "毛利润": f"¥{arb_detail['gross_profit']:+.0f}",
                        "总成本": f"¥{arb_detail['total_cost']:-.0f}",
                        "净利润": f"¥{arb_detail['net_profit']:+.0f}",
                        "净利率": f"{opp['net_profit_rate']:+.3%}",
                    })

                opp_df = pd.DataFrame(opp_rows)
                # 净利润着色：正红负绿，突出套利结果
                def _highlight_profit(val):
                    if isinstance(val, str) and val.startswith("¥"):
                        num = float(val.replace("¥", "").replace("+", "").replace(",", ""))
                        if num > 0:
                            return "color: #e5484d; font-weight: 600"
                        elif num < 0:
                            return "color: #0f9d8a; font-weight: 600"
                    return ""

                st.dataframe(
                    opp_df.style.map(_highlight_profit, subset=["净利润"]),
                    use_container_width=True,
                    hide_index=True,
                )

                # 逐个展示套利机会详情
                st.markdown("##### 📋 套利机会逐一分析")
                for idx, opp in enumerate(opps):
                    with st.expander(
                        f"{'🔴' if '溢价' in opp['direction'] else '🟢'} "
                        f"{opp['code']} {opp['name']} — {opp['direction']}",
                        expanded=(idx == 0),
                    ):
                        # 获取该 ETF 的完整数据
                        etf_row = premium_df[premium_df["code"] == opp["code"]].iloc[0]
                        arb_detail = estimate_arbitrage(
                            etf_row.to_dict(),
                            trade_amount=arb_capital,
                            commission_rate=arb_commission / 100,
                            stamp_tax_rate=arb_stamp / 100,
                            impact_cost=arb_impact / 100,
                        )

                        detail_c1, detail_c2, detail_c3 = st.columns(3)
                        detail_c1.metric("市价", f"¥{etf_row['price']:.3f}")
                        detail_c2.metric("净值 (IOPV)", f"¥{etf_row['nav']:.3f}")
                        detail_c3.metric("折溢价率", f"{opp['premium_pct']:+.2f}%")

                        # 套利流程说明
                        if "折价" in opp["direction"]:
                            flow_text = (
                                "**折价套利流程**（市价 < 净值）：\n"
                                "1. 🔵 买入 ETF（市价买入）\n"
                                "2. 🔄 赎回 ETF（按净值换取一篮子股票）\n"
                                "3. 🔴 卖出一篮子股票（二级市场卖出）\n\n"
                                "**注意**：折价套利需要持有底仓才能实现 T+0，"
                                "个人投资者通常无法直接赎回，"
                                "但可以通过「T+0 日内交易」方式变相实现。"
                            )
                        else:
                            flow_text = (
                                "**溢价套利流程**（市价 > 净值）：\n"
                                "1. 🔵 买入一篮子股票\n"
                                "2. 🔄 申购 ETF（按净值获得 ETF 份额）\n"
                                "3. 🔴 卖出 ETF（市价卖出获利）\n\n"
                                "**注意**：溢价套利需要能做 T+0（通常需底仓），"
                                "申购门槛较高，适合机构投资者。"
                            )

                        st.markdown(flow_text)

                        # 成本收益详情
                        st.markdown("**💰 成本收益测算**")
                        pnl_col1, pnl_col2, pnl_col3 = st.columns(3)
                        pnl_col1.metric("毛利润", f"¥{arb_detail['gross_profit']:+.0f}")
                        pnl_col2.metric("总成本", f"¥{arb_detail['total_cost']:-.0f}")
                        pnl_col3.metric("净利润", f"¥{arb_detail['net_profit']:+.0f}",
                                         f"{arb_detail['net_profit_rate']:+.3%}")

                        st.caption(
                            f"保本溢价率: {arb_detail['break_even_premium']*100:.3f}% | "
                            f"当前 {opp['premium_pct']:+.2f}% | "
                            f"安全边际: {(opp['premium_pct'] - arb_detail['break_even_premium']*100):+.3f}%"
                        )
            else:
                st.markdown(
                    '<div style="background-color:#f0f9ff; border:1px solid #bae6fd; border-radius:6px; padding:10px 14px; margin:0 0 12px;">'
                    '<span style="color:#0c4a6e; font-weight:500;">'
                    '💤 当前无可用套利机会（折溢价率不足以覆盖所有交易成本）'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

            # ---- 单只详情分析 ----
            with st.expander("🔍 单只 ETF 折溢价详情", expanded=False):
                st.markdown("输入 ETF 代码查看折溢价详情：")
                detail_code = st.text_input(
                    "ETF 代码",
                    value=selected_codes[0] if selected_codes else "510300",
                    key="arb_detail_code",
                )

                if detail_code:
                    detail_data = fetch_etf_premium(detail_code)
                    if detail_data.get("is_valid"):
                        dd_c1, dd_c2, dd_c3 = st.columns(3)
                        dd_c1.metric("市价", f"¥{detail_data['price']:.3f}")
                        dd_c2.metric("净值", f"¥{detail_data['nav']:.3f}")
                        dd_c3.metric(
                            "折溢价率",
                            f"{detail_data['premium_pct']:+.2f}%",
                            delta_color="normal",
                        )

                        st.markdown(f"**最新价**: ¥{detail_data['price']:.3f}")
                        st.markdown(f"**IOPV 估值**: ¥{detail_data['nav']:.3f}")
                        st.markdown(f"**折溢价**: {detail_data['premium_pct']:+.2f}%")
                        st.markdown(f"**换手率**: {detail_data['turnover_rate']:.2f}%")
                        st.markdown(f"**成交额**: ¥{detail_data['amount']/10000:,.0f} 万")
                        st.markdown(f"**数据时间**: {detail_data['timestamp']}")

                        # 套利估算
                        arb_est = estimate_arbitrage(
                            detail_data,
                            trade_amount=arb_capital,
                            commission_rate=arb_commission / 100,
                            stamp_tax_rate=arb_stamp / 100,
                            impact_cost=arb_impact / 100,
                        )
                        st.markdown(f"**套利方向**: {arb_est['direction']}")
                        st.markdown(f"**保本溢价**: {arb_est['break_even_premium']*100:.3f}%")
                        if arb_est["is_available"]:
                            st.success(
                                f"✅ 可套利！净利润 ¥{arb_est['net_profit']:+.0f} "
                                f"({arb_est['net_profit_rate']:+.3%})"
                            )
                        else:
                            st.warning(
                                f"⚠️ 无法套利：折溢价 {detail_data['premium_pct']:+.2f}% "
                                f"< 保本 {arb_est['break_even_premium']*100:.3f}%"
                            )
                    else:
                        st.error(f"获取 {detail_code} 折溢价数据失败: {detail_data.get('error', '未知错误')}")

            # ---- 使用说明 ----
            with st.expander("📖 ETF 套利怎么用？", expanded=False):
                st.markdown(
                    """
**ETF 套利** 是 ETF 独有的交易方式，利用「市价」与「净值（IOPV）」之间的价差获利。

**核心原理**：
- ETF 有两个价格：**市价**（二级市场买卖价格）和 **净值**（一篮子股票的实际价值）
- 当市价 ≠ 净值时，就存在套利空间
- 最终套利机会会被市场快速抹平

**两种套利方向**：
1. **溢价套利**（市价 > 净值）：
   → 买入一篮子股票 → 申购 ETF → 按市价卖出 ETF
   → 赚「市价 - 净值」的差价

2. **折价套利**（市价 < 净值）：
   → 按市价买入 ETF → 赎回 ETF → 卖出一篮子股票
   → 赚「净值 - 市价」的差价

**成本构成**：
- 佣金：买卖双边各 0.03%
- 印花税：卖出股票 0.05%
- 冲击成本：0.1%（流动性影响）
- 总成本约 0.15%，所以折溢价率需 > 0.2% 才有收益

**个人投资者实战**：
- ✅ **T+0 折溢价套利**：日内买卖 ETF，利用价格回归获利
- ✅ **底仓套利**：持有 ETF 底仓，T+0 做变相套利
- ❌ **申购赎回套利**：门槛高，仅适合机构（通常几十万起）

**实战技巧**：
1. 关注流动性好的 ETF（换手率 > 5%）
2. 折溢价率 > 0.3% 时才考虑操作
3. 快进快出，避免隔夜风险
4. 结合大盘趋势判断折价/溢价是否会扩大
"""
                )

        else:
            st.warning("⚠️ 无法获取折溢价数据，可能非交易时间或数据源限流")
            st.caption("交易时间：周一至周五 9:30-11:30, 13:00-15:00")
    else:
        st.info("请先在左侧选择至少 1 只 ETF，然后点击「🔄 刷新数据」")

with tab_sector:
    # =========================================================================
    # 板块轮动 & 市场热力图
    # =========================================================================
    st.markdown("#### 🌡️ 板块轮动 & 市场热力图")

    st.markdown(
        '<div style="background-color:#fef3c7; border:1px solid #fde68a; border-radius:6px; padding:12px 16px; margin:8px 0 16px;">'
        '<span style="color:#92400e; font-size:0.88rem; font-weight:500;">'
        '💡 板块热力图展示当前市场各行业板块的涨跌幅排名、资金流向和市场情绪，'
        '帮助识别强势板块和弱势板块，捕捉轮动机会。'
        '</span></div>',
        unsafe_allow_html=True,
    )

    # ---- 参数配置 ----
    with st.expander("⚙️ 板块参数配置", expanded=False):
        sc1, sc2 = st.columns(2)
        with sc1:
            sector_source = st.selectbox(
                "数据源",
                options=["sina", "ths"],
                format_func=lambda x: "新浪财经" if x == "sina" else "同花顺",
                index=0,
                key="sector_source",
            )
        with sc2:
            sector_top_n = st.slider(
                "显示板块数量",
                min_value=5,
                max_value=49,
                value=20,
                key="sector_top_n",
            )

        sc3, sc4 = st.columns(2)
        with sc3:
            sort_by = st.selectbox(
                "排序方式",
                options=["change_pct", "total_amount", "rs_score"],
                format_func=lambda x: {
                    "change_pct": "涨跌幅",
                    "total_amount": "成交额",
                    "rs_score": "相对强度",
                }.get(x, x),
                key="sector_sort_by",
            )
        with sc4:
            st.caption("💡 点击「🔄 刷新板块数据」获取最新行情")

        if st.button("🔄 刷新板块数据", key="sector_refresh_btn", width='stretch'):
            st.session_state["sector_refresh"] = (
                st.session_state.get("sector_refresh", 0) + 1
            )

    # ---- 获取板块数据（5 分钟缓存，rerun / 切 Tab 不重复抓取） ----
    with st.spinner("🔍 正在获取板块数据..."):
        sector_df = cached_sector_data(
            sector_source, st.session_state.get("sector_refresh", 0)
        )

    if not sector_df.empty:
        # 计算轮动摘要
        rot_summary = sector_rotation_summary(sector_df)
        breadth = rot_summary["breadth"]

        # ---- 市场宽度卡片 ----
        st.markdown("##### 📊 市场宽度")

        # 情绪横幅
        sentiment = breadth.get("sentiment", "中性")
        if sentiment in ["强势", "偏多"]:
            banner_bg, banner_border = "#f0fdf4", "#16a34a"
            sentiment_emoji = "🟢"
        elif sentiment in ["弱势", "偏空"]:
            banner_bg, banner_border = "#fef2f2", "#dc2626"
            sentiment_emoji = "🔴"
        else:
            banner_bg, banner_border = COLOR_CARD, COLOR_BORDER
            sentiment_emoji = "⚪"

        st.markdown(
            f'<div style="background-color:{banner_bg}; border-left:4px solid {banner_border}; '
            f'border-radius:6px; padding:12px 16px; margin:8px 0 12px;">'
            f'<div style="color:{COLOR_TEXT}; font-size:0.92rem; font-weight:500;">'
            f'{sentiment_emoji} {rot_summary["headline"]}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 关键指标卡片
        bk1, bk2, bk3, bk4, bk5 = st.columns(5)
        bk1.metric("板块总数", f"{breadth['sector_count']}")
        bk2.metric(
            "上涨板块",
            f"{breadth['up_count']}",
            f"{breadth['up_ratio']:.0%}",
        )
        bk3.metric("下跌板块", f"{breadth['down_count']}")
        bk4.metric(
            "平均涨幅",
            f"{breadth['avg_change']:+.2f}%",
            delta_color="normal",
        )
        bk5.metric(
            "市场情绪",
            sentiment,
            f"宽度 {breadth['breadth_score']:.0f}",
        )

        # ---- 涨跌幅热力图 ----
        st.markdown("##### 🌡️ 板块涨跌幅热力图")

        # 创建热力图数据
        heatmap_data = sector_df[["sector_name", "change_pct"]].copy()
        heatmap_data = heatmap_data.sort_values("change_pct", ascending=False)

        # 计算颜色映射
        def _change_to_color(val):
            """将涨跌幅转换为颜色"""
            if val > 3:
                return "#dc2626"  # 深红
            elif val > 1:
                return "#ef4444"  # 红
            elif val > 0:
                return "#fca5a5"  # 浅红
            elif val == 0:
                return "#e5e7eb"  # 灰
            elif val > -1:
                return "#86efac"  # 浅绿
            elif val > -3:
                return "#22c55e"  # 绿
            else:
                return "#16a34a"  # 深绿

        # 创建热力图网格（每行5列）
        sectors = heatmap_data["sector_name"].tolist()
        changes = heatmap_data["change_pct"].tolist()

        # 显示前 sector_top_n 个板块
        display_sectors = sectors[:sector_top_n]
        display_changes = changes[:sector_top_n]

        # 每行 5 个板块
        cols_per_row = 5
        for i in range(0, len(display_sectors), cols_per_row):
            row_sectors = display_sectors[i:i+cols_per_row]
            row_changes = display_changes[i:i+cols_per_row]
            cols = st.columns(len(row_sectors))
            for j, (sector, change) in enumerate(zip(row_sectors, row_changes)):
                with cols[j]:
                    color = _change_to_color(change)
                    text_color = "#ffffff" if abs(change) > 2 else "#18181b"
                    st.markdown(
                        f'<div title="{sector} {change:+.2f}%" '
                        f'style="background-color:{color}; border:1px solid rgba(0,0,0,0.08); '
                        f'border-radius:6px; padding:12px 8px; '
                        f'text-align:center; margin:4px 0;">'
                        f'<div style="color:{text_color}; font-size:0.75rem; font-weight:500; '
                        f'white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">'
                        f'{sector}'
                        f'</div>'
                        f'<div style="color:{text_color}; font-size:0.95rem; font-weight:700; '
                        f'margin-top:4px;">'
                        f'{change:+.2f}%'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # ---- 强势板块 Top 10 ----
        st.markdown("##### 🔥 强势板块 Top 10")

        top10 = sector_df.nlargest(10, "change_pct")
        top10_display = format_sector_table(top10, sort_by="change_pct", top_n=10)
        if not top10_display.empty:
            def _highlight_change(val):
                if isinstance(val, str) and '%' in val:
                    num = float(val.replace('%', '').replace('+', ''))
                    if num > 0:
                        return 'color: #e5484d; font-weight: 600'
                    elif num < 0:
                        return 'color: #0f9d8a; font-weight: 600'
                return ''

            styled_top = top10_display.style.map(
                _highlight_change,
                subset=['涨跌幅'],
            )
            st.dataframe(styled_top, use_container_width=True, hide_index=True)

        # ---- 板块联动 ETF 推荐 ----
        st.markdown("##### 🚀 板块联动 ETF 推荐")
        st.caption("根据强势板块自动匹配对应 ETF，点击「➕」一键加入左侧轮动池")

        # 加入成功的提示消息（rerun 后展示）
        if "sector_etf_msg" in st.session_state:
            msg = st.session_state.pop("sector_etf_msg")
            if msg["type"] == "success":
                st.success(msg["text"], icon="✅")

        # 取强势板块 Top 8，逐个匹配推荐 ETF
        strong_sectors = sector_df.nlargest(8, "change_pct")[
            ["sector_name", "change_pct"]
        ]
        sector_recs: List[Tuple[str, float, List[Tuple[str, str]]]] = []
        for _, srow in strong_sectors.iterrows():
            recs = recommend_etfs_for_sector(str(srow["sector_name"]))
            if recs:
                sector_recs.append(
                    (str(srow["sector_name"]), float(srow["change_pct"]), recs)
                )

        if not sector_recs:
            st.info("当前强势板块暂无可匹配的 ETF 映射，可稍后刷新或手动在左侧添加代码")
        else:
            for sec_name, sec_chg, recs in sector_recs:
                # 板块名 + 涨跌幅（红涨绿跌）
                chg_color = COLOR_UP if sec_chg >= 0 else COLOR_DOWN
                st.markdown(
                    f'<div style="display:flex; align-items:baseline; gap:8px; '
                    f'margin:10px 0 2px;">'
                    f'<span style="font-weight:600; color:{COLOR_TEXT};">{sec_name}</span>'
                    f'<span style="font-size:0.8rem; color:{chg_color};">{sec_chg:+.2f}%</span>'
                    f'<span style="font-size:0.75rem; color:{COLOR_TEXT_MUTED};">推荐：</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                rec_cols = st.columns(len(recs))
                for ci, (ecode, ename) in enumerate(recs):
                    with rec_cols[ci]:
                        # 已选中则按钮置灰不可重复添加
                        already_in = ecode in st.session_state.get(
                            "etf_multiselect", []
                        )
                        st.button(
                            f"➕ {ecode} {ename}",
                            key=f"sect_rec_{sec_name}_{ecode}",
                            use_container_width=True,
                            disabled=already_in,
                            help="已在轮动池" if already_in else "点击加入左侧轮动池",
                            on_click=add_sector_etf_to_pool,
                            args=(ecode, ename),
                        )

        # ---- 弱势板块 Bottom 10 ----
        st.markdown("##### 🧊 弱势板块 Bottom 10")

        bottom10 = sector_df.nsmallest(10, "change_pct")
        bottom10_display = format_sector_table(bottom10, sort_by="change_pct", top_n=10)
        if not bottom10_display.empty:
            styled_bottom = bottom10_display.style.map(
                _highlight_change,
                subset=['涨跌幅'],
            )
            st.dataframe(styled_bottom, use_container_width=True, hide_index=True)

        # ---- 完整板块排名 ----
        with st.expander("📋 完整板块排名", expanded=False):
            sorted_df = sector_df.sort_values(sort_by, ascending=False)
            full_display = format_sector_table(sorted_df, sort_by=sort_by, top_n=49)
            if not full_display.empty:
                st.dataframe(full_display, use_container_width=True, hide_index=True)

        # ---- 轮动信号说明 ----
        with st.expander("📖 怎么看板块热力图？", expanded=False):
            st.markdown(
                """
**板块热力图** 是快速了解市场整体状况的可视化工具：

**颜色含义**：
- 🔴 **红色越深**：涨幅越大（强势板块）
- 🟢 **绿色越深**：跌幅越大（弱势板块）
- ⚪ **灰色**：平盘或波动很小

**关键指标解读**：
1. **市场宽度（上涨比例）**：
   - > 70%：普涨行情，大部分板块上涨
   - 50-70%：结构性行情，板块分化明显
   - < 30%：普跌行情，大部分板块下跌

2. **轮动信号**：
   - **普涨**：所有板块齐涨，市场情绪高涨
   - **结构性行情**：少数板块领涨，其他板块平淡
   - **震荡轮动**：板块涨跌交替，无明显主线
   - **分化下跌**：少数板块抗跌，多数板块下跌
   - **普跌**：全线下跌，谨慎观望

3. **相对强度（σ）**：
   - > +2σ：极强（远超平均）
   - +1 ~ +2σ：强势
   - -1 ~ +1σ：正常
   - < -1σ：弱势

**使用技巧**：
1. 早盘快速浏览热力图，了解当天市场风格
2. 关注连续多日强势的板块，可能有资金持续流入
3. 强势板块中找 ETF 对应标的进行轮动策略
4. 弱势板块如果已经调整到位，可能存在反弹机会
"""
            )
    else:
        st.error("⚠️ 无法获取板块数据，请检查网络连接或稍后重试")
        st.caption("数据源：新浪财经 / 同花顺")

# =========================================================================
# 🧮 组合优化 Tab
# =========================================================================
with tab_portfolio:
    st.header("🧮 组合优化器")
    st.markdown("基于多只 ETF 的历史收益率，使用 4 种经典方法构建最优资产配置。")

    # --- ETF 池选择 ---
    opt_codes = st.multiselect(
        "选择 ETF 池（至少 2 只）",
        options=list(pool.keys()),
        default=list(pool.keys())[:min(5, len(pool))],
        key="opt_etf_pool",
    )

    if len(opt_codes) < 2:
        st.warning("请至少选择 2 只 ETF 进行组合优化")
    else:
        # 获取各 ETF 历史数据并计算收益率
        opt_dfs = {}
        start_date_opt = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
        for code in opt_codes:
            try:
                _df = get_provider(use_cache).get_history_data(code, start_date=start_date_opt)
                if _df is not None and not _df.empty and len(_df) > 50:
                    opt_dfs[code] = _df
            except Exception as e:
                logger.warning(f"寻优数据获取失败 {code}: {e}")

        if len(opt_dfs) < 2:
            st.warning("数据不足，无法进行优化")
        else:
            returns_df = compute_returns(opt_dfs)
            if returns_df.empty or len(returns_df) < 30:
                st.warning("收益率数据不足（需至少 30 个交易日）")
            else:
                st.info(f"✅ 已加载 {len(opt_dfs)} 只 ETF，{len(returns_df)} 个交易日收益率")

                # --- 约束设置 ---
                opt_col1, opt_col2, opt_col3 = st.columns(3)
                with opt_col1:
                    opt_min_w = st.slider("最小权重", 0.0, 0.5, 0.0, 0.05, key="opt_min_w")
                with opt_col2:
                    opt_max_w = st.slider("最大权重", 0.1, 1.0, 1.0, 0.05, key="opt_max_w")
                with opt_col3:
                    opt_target_ret = st.slider("目标年化收益（0=最大化夏普）", 0.0, 0.3, 0.0, 0.01, key="opt_target_ret")

                # --- 一键对比 ---
                if st.button("🚀 运行四种优化方法", key="opt_run"):
                    with st.spinner("正在计算最优组合..."):
                        try:
                            target = opt_target_ret if opt_target_ret > 0 else None
                            comp_result = compare_optimization_methods(
                                returns_df,
                                min_weight=opt_min_w,
                                max_weight=opt_max_w,
                            )
                            st.success("✅ 优化完成！")
                        except Exception as e:
                            st.error(f"优化失败: {e}")
                            comp_result = None

                    if comp_result:
                        # --- 指标对比表 ---
                        st.subheader("📊 方法对比")
                        methods = comp_result["methods"]
                        compare_rows = []
                        for name, r in methods.items():
                            label = {"mean_variance": "均值-方差", "risk_parity": "风险平价",
                                     "black_litterman": "Black-Litterman", "max_diversification": "最大分散化"}.get(name, name)
                            compare_rows.append({
                                "方法": label,
                                "预期收益": f"{r['return']:+.2%}",
                                "波动率": f"{r['volatility']:.2%}",
                                "夏普比率": f"{r['sharpe']:.3f}",
                            })
                        st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)

                        # --- 权重分布图 ---
                        st.subheader("🥧 权重分布")
                        weight_cols = st.columns(4)
                        for idx, (name, r) in enumerate(methods.items()):
                            with weight_cols[idx]:
                                label = {"mean_variance": "均值-方差", "risk_parity": "风险平价",
                                         "black_litterman": "B-L模型", "max_diversification": "最大分散化"}.get(name, name)
                                st.markdown(f"**{label}**")
                                w_df = pd.DataFrame([
                                    {"ETF": k, "权重": v}
                                    for k, v in r["weights"].items() if v > 0.001
                                ])
                                if not w_df.empty:
                                    fig_w = go.Figure(data=[go.Pie(
                                        labels=w_df["ETF"], values=w_df["权重"],
                                        hole=0.3, marker=dict(colors=plotly.colors.qualitative.Set2),
                                    )])
                                    fig_w.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=250)
                                    st.plotly_chart(fig_w, use_container_width=True)

                # --- Black-Litterman 观点编辑器 ---
                with st.expander("📝 Black-Litterman 观点编辑器", expanded=False):
                    st.markdown("输入你对 ETF 未来表现的主观看法，模型将融合市场均衡与你观点输出最优权重。")
                    n_views = st.number_input("观点数量", 0, 5, 1, key="bl_n_views")
                    views_list = []
                    for i in range(n_views):
                        v_col1, v_col2, v_col3, v_col4 = st.columns(4)
                        with v_col1:
                            v_left = st.selectbox(f"观点{i+1} 左侧", opt_codes, key=f"bl_left_{i}")
                        with v_col2:
                            v_right_opts = ["None"] + [c for c in opt_codes if c != v_left]
                            v_right = st.selectbox(f"右侧（None=绝对观点）", v_right_opts, key=f"bl_right_{i}")
                        with v_col3:
                            v_ret = st.number_input(f"预期超额收益", -0.5, 0.5, 0.05, 0.01, key=f"bl_ret_{i}")
                        with v_col4:
                            v_conf = st.slider(f"信心度", 0.1, 1.0, 0.7, 0.1, key=f"bl_conf_{i}")
                        views_list.append({
                            "left": v_left,
                            "right": v_right if v_right != "None" else None,
                            "expect_return": v_ret,
                            "confidence": v_conf,
                        })


# =========================================================================
# 💼 模拟交易 Tab
# =========================================================================
with tab_paper:
    st.header("💼 模拟交易")
    st.markdown("模拟真实交易环境，跟踪组合表现。数据持久化存储，关闭后重新打开可继续。")

    # --- 初始化 PaperTrader ---
    try:
        _settings = get_settings()
        _paper_dir = _settings.PAPER_TRADING_DIR
        _paper_capital = _settings.PAPER_INITIAL_CAPITAL
    except Exception as e:
        logger.warning(f"读取模拟盘配置失败: {e}")
        _paper_dir = os.path.join(_PROJECT_ROOT, "data")
        _paper_capital = 100000.0
    paper_name = st.text_input("组合名称", "default", key="paper_name")
    # 创建数据提供者
    _paper_provider = get_provider(use_cache)
    if "paper_trader" not in st.session_state or st.session_state.get("_paper_name") != paper_name:
        st.session_state["paper_trader"] = PaperTrader(
            name=paper_name,
            initial_capital=_paper_capital,
            data_provider=_paper_provider,
            data_dir=_paper_dir,
        )
        st.session_state["_paper_name"] = paper_name

    trader = st.session_state["paper_trader"]

    # --- 组合摘要 ---
    summary_paper = trader.get_portfolio_summary()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("组合总值", f"¥{summary_paper['total_value']:,.0f}")
    k2.metric("累计收益", f"{summary_paper['total_return']:+.2%}")
    k3.metric("可用现金", f"¥{summary_paper['cash']:,.0f}")
    k4.metric("持仓市值", f"¥{summary_paper['market_value']:,.0f}")
    k5.metric("夏普比率", f"{summary_paper['sharpe']:.3f}")

    st.divider()

    # --- 下单面板 ---
    st.subheader("📝 下单")
    order_col1, order_col2, order_col3, order_col4 = st.columns(4)
    with order_col1:
        order_code = st.selectbox("ETF 代码", list(pool.keys()), key="order_code")
    with order_col2:
        order_dir = st.selectbox("方向", ["买入", "卖出"], key="order_dir")
    with order_col3:
        order_qty = st.number_input("数量（份）", 100, 100000, 1000, 100, key="order_qty")
    with order_col4:
        order_price = st.number_input("价格（0=市价）", 0.0, 100.0, 0.0, 0.001, key="order_price",
                                       help="0 表示使用最新市价")

    # 止损止盈（可选）
    sl_col1, sl_col2 = st.columns(2)
    with sl_col1:
        order_sl = st.number_input("止损价（0=不设）", 0.0, 100.0, 0.0, 0.01, key="order_sl")
    with sl_col2:
        order_tp = st.number_input("止盈价（0=不设）", 0.0, 100.0, 0.0, 0.01, key="order_tp")

    if st.button("📤 提交订单", key="order_submit", type="primary"):
        price = order_price if order_price > 0 else None
        sl = order_sl if order_sl > 0 else None
        tp = order_tp if order_tp > 0 else None
        result = trader.place_order(
            order_code, order_dir, order_qty,
            price=price, stop_loss=sl, take_profit=tp,
        )
        if result["success"]:
            st.success(f"✅ 订单成交: {order_dir} {order_code} {order_qty}份")
            st.rerun()
        else:
            st.error(f"❌ 订单失败: {result['message']}")

    st.divider()

    # --- 持仓列表 ---
    st.subheader("📋 当前持仓")
    positions = trader.get_positions()
    if positions:
        pos_df = pd.DataFrame(positions)
        pos_df.columns = ["代码", "数量", "成本价", "现价", "市值", "盈亏", "盈亏%"]
        st.dataframe(pos_df, use_container_width=True, hide_index=True)
    else:
        st.info("暂无持仓，请在上方下单面板买入 ETF")

    # --- 交易历史 ---
    with st.expander("📜 交易历史", expanded=False):
        hist_df = trader.get_trade_history()
        if not hist_df.empty:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
        else:
            st.info("暂无交易记录")

    # --- 预警检查 ---
    alerts_list = trader.check_alerts()
    if alerts_list:
        st.divider()
        st.subheader("⚠️ 触发预警")
        for a in alerts_list:
            st.warning(a["message"])

    # --- 净值曲线 + 风险指标（Phase 4）---
    st.divider()
    with st.expander("📊 净值曲线 & 风险指标", expanded=False):
        nav_data = trader.nav_history
        if len(nav_data) >= 2:
            nav_values = [n["nav"] for n in nav_data]
            nav_times = [n["timestamp"][:16] for n in nav_data]
            # 净值曲线
            fig_nav = go.Figure()
            fig_nav.add_trace(go.Scatter(
                x=nav_times, y=nav_values, name="组合净值",
                line=dict(color="#1f6feb", width=2), fill="tozeroy",
                fillcolor="rgba(31,111,235,0.1)",
            ))
            fig_nav.add_hline(y=trader.initial_capital, line_dash="dash",
                               line_color="gray", annotation_text="初始资金")
            fig_nav.update_layout(height=300, margin=dict(l=20, r=20, t=30, b=20),
                                   title="组合净值走势")
            st.plotly_chart(fig_nav, use_container_width=True)
            # 风险指标
            risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)
            risk_col1.metric("夏普比率", f"{summary_paper['sharpe']:.3f}")
            risk_col2.metric("最大回撤", f"{summary_paper['max_drawdown']:+.2%}")
            risk_col3.metric("总交易次数", f"{summary_paper['n_trades']}")
            risk_col4.metric("持仓数量", f"{summary_paper['n_positions']}")
        else:
            st.info("交易记录不足，无法生成净值曲线（至少需要 2 次估值）")

    # --- 重置按钮 ---
    with st.expander("⚙️ 组合管理", expanded=False):
        if st.button("🔄 重置组合", key="paper_reset"):
            trader.reset()
            st.success("组合已重置")
            st.rerun()


# =========================================================================
# 🔧 参数寻优 Tab
# =========================================================================
with tab_optimizer:
    st.header("🔧 策略参数自动寻优")
    st.markdown("基于 Optuna TPE 贝叶斯优化，自动搜索策略最优参数。")

    opt_strategy_type = st.selectbox(
        "选择寻优策略",
        ["MA/RSI 规则策略", "网格策略", "轮动策略", "RL 策略"],
        key="opt_strategy_type",
    )

    opt_col1, opt_col2, opt_col3 = st.columns(3)
    with opt_col1:
        opt_n_trials = st.slider("试验次数", 10, 200, 50, key="opt_n_trials")
    with opt_col2:
        opt_objective = st.selectbox("优化目标", ["sharpe", "calmar", "return", "sortino"], key="opt_objective")
    with opt_col3:
        opt_train_ratio = st.slider("训练集比例", 0.5, 0.9, 0.7, 0.05, key="opt_train_ratio")

    if st.button("🚀 开始寻优", key="opt_run", type="primary"):
        with st.spinner(f"正在寻优 {opt_strategy_type}（{opt_n_trials} 次试验）..."):
            try:
                if opt_strategy_type == "MA/RSI 规则策略":
                    opt_result = optimize_rule_strategy(df, n_trials=opt_n_trials, objective=opt_objective)
                elif opt_strategy_type == "网格策略":
                    opt_result = optimize_grid_strategy(df, n_trials=opt_n_trials, objective=opt_objective)
                elif opt_strategy_type == "轮动策略":
                    _opt_dfs = {}
                    for _oc in selected_codes:
                        _od = fetch_history(_oc, (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d"), use_cache, "2y")
                        if _od is not None and not _od.empty:
                            _opt_dfs[_oc] = _od
                    opt_result = optimize_rotation_strategy(_opt_dfs, n_trials=opt_n_trials, objective=opt_objective)
                else:
                    opt_result = optimize_rl_strategy(df, n_trials=opt_n_trials, objective=opt_objective, total_timesteps=5000)

                st.session_state["opt_result"] = opt_result
                st.success("✅ 寻优完成！")
            except Exception as e:
                st.error(f"寻优失败: {e}")

    opt_result = st.session_state.get("opt_result")
    if opt_result:
        st.divider()
        st.subheader("📊 寻优结果")

        # 最优参数
        st.markdown("#### 最优参数")
        best_params = opt_result.get("best_params", {})
        param_cols = st.columns(min(len(best_params), 4))
        for i, (k, v) in enumerate(best_params.items()):
            with param_cols[i % len(param_cols)]:
                st.metric(k, f"{v:.4f}" if isinstance(v, float) else str(v))

        # 最优目标值
        st.markdown(f"#### 最优 {opt_result.get('objective', 'sharpe')} 值: **{opt_result.get('best_objective', 0):.4f}**")

        # 试验历史
        if opt_result.get("study_history"):
            with st.expander("📜 试验历史", expanded=False):
                hist_df = pd.DataFrame(opt_result["study_history"])
                st.dataframe(hist_df, use_container_width=True, hide_index=True)


# =========================================================================
# 🔗 实盘对接 Tab
# =========================================================================
with tab_broker:
    st.header("🔗 券商 API 实盘对接")
    st.markdown("连接券商终端，实现策略信号 → 实盘订单自动转换。")
    st.warning("⚠️ 实盘交易涉及真金白银，请谨慎操作。默认使用模拟券商。")

    # 券商选择
    broker_col1, broker_col2 = st.columns(2)
    with broker_col1:
        broker_type = st.selectbox("券商类型", ["sim", "qmt", "ptrade"], key="broker_type",
                                    format_func=lambda x: {"sim": "模拟券商", "qmt": "迅投 QMT", "ptrade": "恒生 Ptrade"}[x])
    with broker_col2:
        broker_account = st.text_input("账号 ID", "SIM001", key="broker_account")

    # 风控设置
    st.subheader("🛡️ 风控设置")
    risk_col1, risk_col2, risk_col3 = st.columns(3)
    with risk_col1:
        max_single_risk = st.slider("单笔风险上限 (%)", 0.5, 10.0, 2.0, 0.5, key="max_single_risk")
    with risk_col2:
        max_position = st.slider("总仓位上限 (%)", 30, 100, 80, 5, key="max_position")
    with risk_col3:
        max_daily_trades = st.number_input("日交易次数上限", 1, 50, 20, key="max_daily_trades")

    allow_live = st.checkbox("✅ 启用实盘交易（需券商已连接）", value=False, key="allow_live")

    if st.button("🔗 连接券商", key="broker_connect"):
        try:
            broker = create_broker(broker_type, account_id=broker_account)
            if broker.connect():
                st.success(f"✅ {broker.name} 连接成功")
                st.session_state["broker"] = broker
            else:
                st.error(f"❌ {broker.name} 连接失败")
        except Exception as e:
            st.error(f"连接异常: {e}")

    # 账户信息
    broker = st.session_state.get("broker")
    if broker and broker.connected:
        st.divider()
        balance = broker.get_balance()
        positions = broker.get_positions()

        k1, k2, k3 = st.columns(3)
        k1.metric("总资产", f"¥{balance.get('total_asset', 0):,.0f}")
        k2.metric("可用现金", f"¥{balance.get('cash', 0):,.0f}")
        k3.metric("持仓市值", f"¥{balance.get('market_value', 0):,.0f}")

        if positions:
            st.subheader("📋 当前持仓")
            pos_df = pd.DataFrame(positions)
            st.dataframe(pos_df, use_container_width=True, hide_index=True)

        # 手动下单
        st.subheader("📝 手动下单")
        order_col1, order_col2, order_col3 = st.columns(3)
        with order_col1:
            live_code = st.selectbox("ETF", list(pool.keys()), key="live_code")
        with order_col2:
            live_dir = st.selectbox("方向", ["buy", "sell"], key="live_dir")
        with order_col3:
            live_qty = st.number_input("数量", 100, 100000, 1000, 100, key="live_qty")

        if st.button("📤 提交订单", key="live_order", type="primary"):
            gate = RiskGate(
                max_single_risk_pct=max_single_risk / 100,
                max_position_pct=max_position / 100,
                max_daily_trades=max_daily_trades,
                allow_trading=allow_live,
            )
            check = gate.check(broker, live_code, OrderDirection(live_dir), live_qty, 0)
            if check["passed"]:
                result = broker.place_order(live_code, OrderDirection(live_dir), live_qty)
                if result.get("success"):
                    st.success(f"✅ {result['message']}")
                    st.rerun()
                else:
                    st.error(f"❌ {result['message']}")
            else:
                st.warning(f"⚠️ 风控拦截: {'; '.join(check['reasons'])}")
    else:
        st.info("请先连接券商")


# =========================================================================
# ✨ AI 策略 Tab（AI 自然语言策略生成）
# =========================================================================
with tab_ai_strategy:
    render_ai_strategy_tab(get_provider(use_cache), df, code, pool, use_cache)


# =========================================================================
# 🧬 因子分析 Tab（因子库 + IC分析 + 多因子选股）
# =========================================================================
with tab_factor:
    render_factor_tab(get_provider(use_cache), df, code, pool, use_cache)


