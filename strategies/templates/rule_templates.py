"""规则策略模板集（category = "rule"）

提供 7 个经典技术指标规则策略模板，每个模板生成一个符合
``PolicyFn = Callable[[np.ndarray], int]`` 接口的 Python 函数，
可直接接入 :func:`strategies.backtest.run_backtest`。

观测向量布局（9 维）
--------------------
``[daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]``

模板列表
--------
1. ``ma_cross``              MA 金叉死叉
2. ``rsi_oversold_overbought`` RSI 超买超卖
3. ``macd_trend``            MACD 趋势（用均线偏离近似）
4. ``bollinger_mean_reversion`` 布林带均值回归
5. ``ma_volume_filter``      双均线 + 成交量过滤
6. ``momentum_breakout``     动量突破
7. ``atr_trend_following``   ATR 趋势跟踪（用振幅近似）
"""
from __future__ import annotations

import logging
import os as _os
import sys as _sys
from typing import List

# 直接运行本文件时（如 `python strategies/templates/rule_templates.py`），
# 确保项目根目录在 sys.path 中，使 `strategies` 包可被导入。
if __name__ == "__main__":
    _project_root = _os.path.dirname(_os.path.dirname(
        _os.path.dirname(_os.path.abspath(__file__))))
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)

from strategies.templates.base import StrategyTemplate

logger = logging.getLogger(__name__)


# =========================================================================
# 1. MA 金叉死叉
# =========================================================================
MA_CROSS_TEMPLATE = StrategyTemplate(
    template_id="ma_cross",
    name="MA 金叉死叉",
    category="rule",
    description=(
        "基于长短周期均线的趋势跟踪策略。价格站上两条均线（金叉形态）"
        "时空仓买入，跌破任一均线（死叉形态）时持仓卖出。"
    ),
    params=[
        {"name": "short_period", "type": "int", "default": 5,
         "description": "短期均线周期", "min": 2, "max": 60},
        {"name": "long_period", "type": "int", "default": 20,
         "description": "长期均线周期", "min": 5, "max": 250},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """MA 金叉死叉策略（short={short_period}, long={long_period}）\n'
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    ma5_dev = float(obs[2])\n"
        "    ma20_dev = float(obs[3])\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 金叉：价格站上两条均线，空仓或低仓时买入\n"
        "    if ma5_dev > 0 and ma20_dev > 0 and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 死叉：跌破任一均线，持仓时卖出\n"
        "    if (ma5_dev < 0 or ma20_dev < 0) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="趋势明显的单边行情，能有效捕捉大级别上涨",
    risk_note="震荡市中频繁金叉死叉，易产生连续亏损（反复打脸）",
)


# =========================================================================
# 2. RSI 超买超卖
# =========================================================================
RSI_TEMPLATE = StrategyTemplate(
    template_id="rsi_oversold_overbought",
    name="RSI 超买超卖",
    category="rule",
    description=(
        "基于 RSI 相对强弱指标的反转策略。RSI 跌破超卖线时买入，"
        "涨破超买线时卖出，适合震荡市高抛低吸。"
    ),
    params=[
        {"name": "oversold", "type": "float", "default": 30.0,
         "description": "超卖阈值（RSI 低于此值视为超卖）", "min": 0.0, "max": 50.0},
        {"name": "overbought", "type": "float", "default": 70.0,
         "description": "超买阈值（RSI 高于此值视为超买）", "min": 50.0, "max": 100.0},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """RSI 超买超卖策略（oversold={oversold}, overbought={overbought}）\n'
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    rsi = float(obs[4]) * 100.0\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 超卖 + 仓位低 → 买入\n"
        "    if rsi < {oversold} and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 超买 + 持仓 → 卖出\n"
        "    if rsi > {overbought} and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="震荡市 / 横盘整理，适合高抛低吸",
    risk_note="单边趋势中容易过早抄底或过早逃顶，错过主升浪",
)


# =========================================================================
# 3. MACD 趋势
# =========================================================================
MACD_TEMPLATE = StrategyTemplate(
    template_id="macd_trend",
    name="MACD 趋势",
    category="rule",
    description=(
        "基于均线偏离度近似判断 MACD 趋势方向。短期均线偏离大于长期均线"
        "偏离时视为多头趋势（MACD 柱在零轴上方），反之为空头趋势。"
    ),
    params=[
        {"name": "fast", "type": "int", "default": 12,
         "description": "快线周期（对应 EMA12）", "min": 2, "max": 60},
        {"name": "slow", "type": "int", "default": 26,
         "description": "慢线周期（对应 EMA26）", "min": 5, "max": 120},
        {"name": "signal", "type": "int", "default": 9,
         "description": "信号线周期", "min": 2, "max": 30},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """MACD 趋势策略（fast={fast}, slow={slow}, signal={signal}）\n'
        "\n"
        "    用 ma5_dev 和 ma20_dev 近似判断趋势方向：\n"
        "    - 多头：ma5_dev > 0 且 ma5_dev > ma20_dev（短期偏离更大，动能向上）\n"
        "    - 空头：ma5_dev < 0 或 ma5_dev < ma20_dev\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    ma5_dev = float(obs[2])\n"
        "    ma20_dev = float(obs[3])\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 多头趋势 + 空仓 → 买入\n"
        "    if ma5_dev > 0 and ma5_dev > ma20_dev and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 空头趋势 + 持仓 → 卖出\n"
        "    if (ma5_dev < 0 or ma5_dev < ma20_dev) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="中期趋势行情，能较好识别趋势启动与衰竭",
    risk_note="指标有滞后性，V 型反转时反应较慢；震荡市假信号较多",
)


# =========================================================================
# 4. 布林带均值回归
# =========================================================================
BOLLINGER_TEMPLATE = StrategyTemplate(
    template_id="bollinger_mean_reversion",
    name="布林带均值回归",
    category="rule",
    description=(
        "基于布林带的均值回归策略。价格跌破下轨且 RSI 超卖时买入（超卖反弹），"
        "涨破上轨且 RSI 超买时卖出（获利了结）。"
    ),
    params=[
        {"name": "period", "type": "int", "default": 20,
         "description": "布林带中轨周期（MA 周期）", "min": 5, "max": 120},
        {"name": "std_dev", "type": "float", "default": 2.0,
         "description": "布林带宽度（标准差倍数）", "min": 0.5, "max": 5.0},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """布林带均值回归策略（period={period}, std_dev={std_dev}）\n'
        "\n"
        "    用 ma20_dev 近似布林带位置，结合 RSI 判断超买超卖：\n"
        "    - 买入：ma20_dev < -0.05 且 rsi < 40（跌破下轨 + 超卖）\n"
        "    - 卖出：ma20_dev > 0.05 且 rsi > 60（涨破上轨 + 超买）\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    ma20_dev = float(obs[3])\n"
        "    rsi = float(obs[4]) * 100.0\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 超卖反弹：价格跌破下轨区域 + RSI 超卖 + 仓位低\n"
        "    if ma20_dev < -0.05 and rsi < 40.0 and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 获利了结：价格涨破上轨区域 + RSI 超买 + 持仓\n"
        "    if ma20_dev > 0.05 and rsi > 60.0 and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="震荡市 / 区间整理，均值回归特征明显的品种",
    risk_note="单边趋势中可能持续逆势操作，造成较大亏损",
)


# =========================================================================
# 5. 双均线 + 成交量过滤
# =========================================================================
MA_VOLUME_TEMPLATE = StrategyTemplate(
    template_id="ma_volume_filter",
    name="双均线 + 成交量过滤",
    category="rule",
    description=(
        "在 MA 金叉死叉基础上加入成交量过滤。金叉时需成交量同步放大"
        "（vol_z 高于阈值）才确认买入信号，提高信号可靠性。"
    ),
    params=[
        {"name": "short", "type": "int", "default": 5,
         "description": "短期均线周期", "min": 2, "max": 60},
        {"name": "long", "type": "int", "default": 20,
         "description": "长期均线周期", "min": 5, "max": 250},
        {"name": "vol_threshold", "type": "float", "default": 1.0,
         "description": "成交量 z-score 阈值（大于此值视为放量）",
         "min": -3.0, "max": 5.0},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """双均线 + 成交量过滤策略（short={short}, long={long}, vol_threshold={vol_threshold}）\n'
        "\n"
        "    金叉 + 放量 → 买入；死叉 → 卖出。\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    ma5_dev = float(obs[2])\n"
        "    ma20_dev = float(obs[3])\n"
        "    vol_z = float(obs[5])\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 金叉 + 成交量放大 → 买入\n"
        "    if ma5_dev > 0 and ma20_dev > 0 and vol_z > {vol_threshold} and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 死叉 → 卖出\n"
        "    if (ma5_dev < 0 or ma20_dev < 0) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="趋势启动确认，放量突破的有效性更高",
    risk_note="缩量上涨行情中可能错过买入机会；震荡市仍有假突破",
)


# =========================================================================
# 6. 动量突破
# =========================================================================
MOMENTUM_TEMPLATE = StrategyTemplate(
    template_id="momentum_breakout",
    name="动量突破",
    category="rule",
    description=(
        "基于日收益率和均线偏离的动量突破策略。当日涨幅超过阈值且"
        "价格站上短期均线时视为强势突破，追涨买入；下跌超过阈值或"
        "盈利后回落时卖出。"
    ),
    params=[
        {"name": "lookback", "type": "int", "default": 20,
         "description": "动量回看周期（用于参考）", "min": 5, "max": 120},
        {"name": "threshold", "type": "float", "default": 0.02,
         "description": "日涨跌幅突破阈值（如 0.02 = 2%）",
         "min": 0.001, "max": 0.2},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """动量突破策略（lookback={lookback}, threshold={threshold}）\n'
        "\n"
        "    - 买入：日涨幅 > 阈值 且 价格站上 MA5（强势突破确认）\n"
        "    - 卖出：日跌幅 < -阈值 或 持仓中出现回落信号\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    daily_ret = float(obs[0])\n"
        "    ma5_dev = float(obs[2])\n"
        "    rsi = float(obs[4]) * 100.0\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 强势突破：大涨 + 站上 MA5 + 仓位低 → 买入\n"
        "    if daily_ret > {threshold} and ma5_dev > 0 and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 跌破止损：大跌 或 超买后回落 → 卖出\n"
        "    if (daily_ret < -{threshold} or (rsi > 70.0 and ma5_dev < 0)) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="强势行情 / 突破行情，捕捉主升浪",
    risk_note="假突破风险高，震荡市容易追高被套；需配合止损",
)


# =========================================================================
# 7. ATR 趋势跟踪
# =========================================================================
ATR_TREND_TEMPLATE = StrategyTemplate(
    template_id="atr_trend_following",
    name="ATR 趋势跟踪",
    category="rule",
    description=(
        "基于 ATR（平均真实波幅）的趋势跟踪策略。用日内振幅 range 近似 ATR，"
        "价格创新高且波动率适中时买入，价格回落超过一定幅度时卖出。"
    ),
    params=[
        {"name": "atr_period", "type": "int", "default": 14,
         "description": "ATR 计算周期", "min": 5, "max": 60},
        {"name": "atr_mult", "type": "float", "default": 2.0,
         "description": "ATR 倍数（用于判断突破 / 回落幅度）",
         "min": 0.5, "max": 5.0},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """ATR 趋势跟踪策略（atr_period={atr_period}, atr_mult={atr_mult}）\n'
        "\n"
        "    用 range（日内振幅 / 收盘价）近似 ATR 比例，判断趋势强度：\n"
        "    - 买入：ma5_dev > 0.02（价格创新高）且波动率适中\n"
        "    - 卖出：ma5_dev < 0 或 振幅过大（趋势可能反转）\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        '    """\n'
        "    ma5_dev = float(obs[2])\n"
        "    ma20_dev = float(obs[3])\n"
        "    atr_ratio = float(obs[6])  # range = (high-low)/close，近似 ATR/价格\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 趋势启动：价格显著高于 MA5 + 中期趋势向上 + 波动率不过分大\n"
        "    if (ma5_dev > 0.02 and ma20_dev > 0\n"
        "            and atr_ratio < 0.05 * {atr_mult} and position < 0.3):\n"
        "        return 1\n"
        "\n"
        "    # 趋势结束：跌破 MA5 或 振幅急剧放大（冲顶信号）\n"
        "    if (ma5_dev < 0 or atr_ratio > 0.08 * {atr_mult}) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="趋势行情，能有效跟踪趋势并在趋势衰竭时离场",
    risk_note="震荡市中反复止损；ATR 近似基于单日振幅，精度有限",
)


# =========================================================================
# 8. 均值回归（价格远离均线 + RSI 极端时回归）
# =========================================================================
MEAN_REVERSION_TEMPLATE = StrategyTemplate(
    template_id="mean_reversion",
    name="均值回归",
    category="rule",
    description=(
        "基于价格均值回归特性的反转策略。价格过度偏离中期均线"
        "（超卖）且 RSI 处于低位时买入做反弹，价格回归均线附近"
        "或 RSI 进入高位时卖出获利。适合震荡行情。"
    ),
    params=[
        {"name": "ma_period", "type": "int", "default": 20,
         "description": "中期均线周期（均值回归的锚）", "min": 5, "max": 120},
        {"name": "dev_threshold", "type": "float", "default": 0.05,
         "description": "偏离均线的超卖阈值（价格低于均线此比例时触发买入）",
         "min": 0.01, "max": 0.2},
        {"name": "rsi_oversold", "type": "float", "default": 35.0,
         "description": "RSI 超卖阈值", "min": 10.0, "max": 50.0},
        {"name": "rsi_overbought", "type": "float", "default": 65.0,
         "description": "RSI 超买阈值（触及此值时卖出获利）",
         "min": 50.0, "max": 90.0},
    ],
    code_template=(
        "import numpy as np\n"
        "\n"
        "def {fn_name}(obs: np.ndarray) -> int:\n"
        '    """均值回归策略（ma_period={ma_period}, dev_threshold={dev_threshold},\n'
        "    rsi_oversold={rsi_oversold}, rsi_overbought={rsi_overbought}）\n"
        "\n"
        "    观测向量布局：\n"
        "    [daily_ret, log_ret, ma5_dev, ma20_dev, rsi_norm, vol_z, range, position, cash]\n"
        "    说明：obs[3] 为价格相对 {ma_period} 日均线的偏离（近似）；\n"
        "    实际偏离度由 ma5/ma20 偏离组合近似计算。\n"
        '    """\n'
        "    ma5_dev = float(obs[2])\n"
        "    ma20_dev = float(obs[3])\n"
        "    rsi = float(obs[4]) * 100.0\n"
        "    position = float(obs[7])\n"
        "\n"
        "    # 合成中长期偏离度：取两个均线偏离的加权均值作为回归偏离度量\n"
        "    dev = 0.3 * ma5_dev + 0.7 * ma20_dev\n"
        "\n"
        "    # 超卖买入：价格明显低于均线（dev < -dev_threshold）且 RSI 低位\n"
        "    if dev < -{dev_threshold} and rsi < {rsi_oversold} and position < 0.3:\n"
        "        return 1\n"
        "\n"
        "    # 卖出：价格回归均线附近（dev > 0）或 RSI 进入高位（超买）\n"
        "    if (dev > 0 or rsi > {rsi_overbought}) and position > 0.1:\n"
        "        return 2\n"
        "\n"
        "    return 0\n"
    ),
    use_case="震荡/盘整行情，捕捉价格过度偏离后的回归机会",
    risk_note="单边趋势行情中逆势买入容易持续亏损；偏离阈值设置需结合标的波动率",
)


# =========================================================================
# 全部模板列表（供注册用）
# =========================================================================
ALL_RULE_TEMPLATES: List[StrategyTemplate] = [
    MA_CROSS_TEMPLATE,
    RSI_TEMPLATE,
    MACD_TEMPLATE,
    BOLLINGER_TEMPLATE,
    MA_VOLUME_TEMPLATE,
    MOMENTUM_TEMPLATE,
    ATR_TREND_TEMPLATE,
    MEAN_REVERSION_TEMPLATE,
]


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    import ast
    import logging
    import sys
    import os

    # 直接运行文件时，确保项目根目录在 sys.path 中
    _project_root = os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("rule_templates_test")

    from strategies.templates.base import TemplateManager

    # 注册所有模板
    mgr = TemplateManager()
    for tpl in ALL_RULE_TEMPLATES:
        mgr.register(tpl)
    log.info(f"已注册 {len(ALL_RULE_TEMPLATES)} 个规则策略模板")

    # 逐个验证：参数填充 + 语法校验 + 回测跑通
    from agents.env import make_synthetic_df
    from strategies.backtest import run_backtest

    df = make_synthetic_df(n=300, seed=42)
    log.info(f"合成数据: {len(df)} 行")

    for tpl in ALL_RULE_TEMPLATES:
        log.info(f"--- 测试模板: {tpl.template_id} ({tpl.name}) ---")

        # 1. 默认参数填充
        code = mgr.fill_template(tpl.template_id,
                                 fn_name=f"policy_{tpl.template_id}")
        log.info(f"  代码长度: {len(code)} 字符")

        # 2. 语法校验
        ast.parse(code)
        log.info("  语法校验: PASS")

        # 3. 动态执行 + 回测
        namespace: dict = {}
        exec(code, namespace)
        policy_fn = namespace[f"policy_{tpl.template_id}"]

        metrics = run_backtest(df, policy_fn, window=1)
        log.info(
            f"  回测: 总收益={metrics['total_return']:+.2%}, "
            f"夏普={metrics['sharpe']:.3f}, "
            f"最大回撤={metrics['max_drawdown']:+.2%}, "
            f"交易次数={metrics['n_trades']}"
        )

    log.info("=== rule_templates.py 冒烟测试通过 ===")
