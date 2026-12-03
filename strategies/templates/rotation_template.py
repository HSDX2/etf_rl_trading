"""ETF 轮动策略模板（category = "rotation"）

提供 ETF 轮动策略的配置模板，生成的配置字典可直接传入
:func:`strategies.rotation.run_rotation_backtest`。

轮动策略从 ETF 池中按因子打分，定期选 Top N 持有，
适合在多只 ETF 之间进行行业 / 风格轮动。
"""
from __future__ import annotations

import logging
import os as _os
import sys as _sys
from typing import List

# 直接运行本文件时（如 `python strategies/templates/rotation_template.py`），
# 确保项目根目录在 sys.path 中，使 `strategies` 包可被导入。
if __name__ == "__main__":
    _project_root = _os.path.dirname(_os.path.dirname(
        _os.path.dirname(_os.path.abspath(__file__))))
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)

from strategies.templates.base import StrategyTemplate

logger = logging.getLogger(__name__)


# =========================================================================
# ETF 轮动模板
# =========================================================================
ROTATION_TEMPLATE = StrategyTemplate(
    template_id="rotation_basic",
    name="ETF 因子轮动",
    category="rotation",
    description=(
        "基于多因子打分的 ETF 轮动策略。对 ETF 池按指定因子计算得分，"
        "定期（周度 / 月度）调仓至 Top N 标的，赚取轮动收益。"
    ),
    params=[
        {"name": "etf_codes", "type": "list",
         "default": ["510300", "510500", "159915", "588000"],
         "description": "ETF 代码列表（轮动池）",
         "min": None, "max": None},
        {"name": "top_n", "type": "int", "default": 1,
         "description": "每次调仓持有 Top N 只 ETF",
         "min": 1, "max": 20},
        {"name": "rebalance_freq", "type": "str", "default": "weekly",
         "description": "调仓频率：daily / weekly / monthly",
         "min": None, "max": None},
        {"name": "factor", "type": "str", "default": "momentum_20",
         "description": "主因子：momentum_20 / trend / low_vol / rsi / macd / bias",
         "min": None, "max": None},
    ],
    code_template=(
        "{{\n"
        '    "template_id": "rotation_basic",\n'
        '    "etf_codes": {etf_codes},\n'
        '    "top_n": {top_n},\n'
        '    "rebalance_freq": "{rebalance_freq}",\n'
        '    "factor": "{factor}",\n'
        '    "factor_weights": {{\n'
        '        "{factor}": 1.0,\n'
        "    }},\n"
        '    "weight_method": "equal",\n'
        '    "min_score": 0.3,\n'
        '    "stop_loss": 0.1,\n'
        "}}\n"
    ),
    use_case="行业轮动 / 风格轮动，适合在多只 ETF 间捕捉强势板块",
    risk_note=(
        "因子失效风险：历史表现好的因子未来可能失效；"
        "调仓频率过高会增加交易成本；"
        "极端行情下所有 ETF 同涨同跌，轮动效果减弱"
    ),
)


# 全部轮动模板列表（供注册用）
ALL_ROTATION_TEMPLATES: List[StrategyTemplate] = [
    ROTATION_TEMPLATE,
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
    log = logging.getLogger("rotation_template_test")

    from strategies.templates.base import TemplateManager

    mgr = TemplateManager()
    for tpl in ALL_ROTATION_TEMPLATES:
        mgr.register(tpl)
    log.info(f"已注册 {len(ALL_ROTATION_TEMPLATES)} 个轮动策略模板")

    # 1. 默认参数填充
    code = mgr.fill_template("rotation_basic")
    log.info("生成的配置字符串:\n" + code)

    # 2. 验证生成的是合法 Python 表达式（dict）
    config = eval(code)  # noqa: S307 - 测试用，可控输入
    assert isinstance(config, dict)
    assert "etf_codes" in config
    assert "top_n" in config
    assert "rebalance_freq" in config
    assert "factor" in config
    log.info(f"配置字典解析成功: {list(config.keys())}")
    log.info(f"  etf_codes={config['etf_codes']}, "
             f"top_n={config['top_n']}, "
             f"rebalance_freq={config['rebalance_freq']}, "
             f"factor={config['factor']}")

    # 3. 自定义参数
    custom_code = mgr.fill_template("rotation_basic", {
        "etf_codes": ["510300", "159915", "512760"],
        "top_n": 2,
        "rebalance_freq": "monthly",
        "factor": "trend",
    })
    custom_config = eval(custom_code)  # noqa: S307
    assert custom_config["top_n"] == 2
    assert len(custom_config["etf_codes"]) == 3
    assert custom_config["factor"] == "trend"
    log.info(f"自定义参数验证通过: top_n={custom_config['top_n']}, "
             f"factor={custom_config['factor']}")

    # 4. 参数校验 - 非法 top_n
    try:
        mgr.validate_params("rotation_basic", {"top_n": 0})
        log.error("非法 top_n 未被拦截！")
    except ValueError as e:
        log.info(f"非法 top_n 正确拦截: {e}")

    log.info("=== rotation_template.py 冒烟测试通过 ===")
