"""网格交易策略模板（category = "grid"）

提供网格交易策略的配置模板，生成的配置字典可直接传入
:func:`strategies.grid.generate_grid` 和
:func:`strategies.grid.run_grid_backtest`。

与规则策略模板不同，网格模板不生成 PolicyFn 函数，而是生成
一个配置字典（dict），包含网格上下界、网格数、方向等参数。
"""
from __future__ import annotations

import logging
import os as _os
import sys as _sys
from typing import List

# 直接运行本文件时（如 `python strategies/templates/grid_template.py`），
# 确保项目根目录在 sys.path 中，使 `strategies` 包可被导入。
if __name__ == "__main__":
    _project_root = _os.path.dirname(_os.path.dirname(
        _os.path.dirname(_os.path.abspath(__file__))))
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)

from strategies.templates.base import StrategyTemplate

logger = logging.getLogger(__name__)


# =========================================================================
# 网格交易模板
# =========================================================================
GRID_TEMPLATE = StrategyTemplate(
    template_id="grid_basic",
    name="等距网格交易",
    category="grid",
    description=(
        "经典等距网格交易策略。在指定价格区间内均匀布设网格，"
        "价格每跌一格买入一份，每涨一格卖出一份，赚取震荡差价。"
        "适合震荡市 / 横盘整理行情。"
    ),
    params=[
        {"name": "lower_price", "type": "float", "default": 0.8,
         "description": "网格下界（支撑位）", "min": 0.01, "max": 10000.0},
        {"name": "upper_price", "type": "float", "default": 1.2,
         "description": "网格上界（阻力位）", "min": 0.01, "max": 10000.0},
        {"name": "grid_count", "type": "int", "default": 10,
         "description": "网格数量（将区间等分成 N 格）", "min": 2, "max": 200},
        {"name": "direction", "type": "str", "default": "long",
         "description": "交易方向：long=做多网格 / short=做空网格 / both=双向",
         "min": None, "max": None},
    ],
    code_template=(
        "{{\n"
        '    "template_id": "grid_basic",\n'
        '    "lower": {lower_price},\n'
        '    "upper": {upper_price},\n'
        '    "n_grids": {grid_count},\n'
        '    "direction": "{direction}",\n'
        '    "step": ({upper_price} - {lower_price}) / {grid_count},\n'
        '    "grid_pct": (({upper_price} - {lower_price}) / {grid_count}) / {lower_price},\n'
        "}}\n"
    ),
    use_case="震荡市 / 横盘整理，价格在区间内反复波动",
    risk_note=(
        "单边趋势行情中会出现「一边倒」：上涨时空仓踏空，下跌时满仓被套；"
        "需严格控制网格区间和总仓位"
    ),
)


# 全部网格模板列表（供注册用）
ALL_GRID_TEMPLATES: List[StrategyTemplate] = [
    GRID_TEMPLATE,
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
    log = logging.getLogger("grid_template_test")

    from strategies.templates.base import TemplateManager

    mgr = TemplateManager()
    for tpl in ALL_GRID_TEMPLATES:
        mgr.register(tpl)
    log.info(f"已注册 {len(ALL_GRID_TEMPLATES)} 个网格策略模板")

    # 1. 默认参数填充
    code = mgr.fill_template("grid_basic")
    log.info("生成的配置字符串:\n" + code)

    # 2. 验证生成的是合法 Python 表达式（dict）
    config = eval(code)  # noqa: S307 - 测试用，可控输入
    assert isinstance(config, dict)
    assert "lower" in config
    assert "upper" in config
    assert "n_grids" in config
    assert "direction" in config
    log.info(f"配置字典解析成功: {list(config.keys())}")
    log.info(f"  lower={config['lower']}, upper={config['upper']}, "
             f"n_grids={config['n_grids']}, direction={config['direction']}")

    # 3. 自定义参数
    custom_code = mgr.fill_template("grid_basic", {
        "lower_price": 2.0,
        "upper_price": 3.0,
        "grid_count": 20,
        "direction": "long",
    })
    custom_config = eval(custom_code)  # noqa: S307
    assert custom_config["n_grids"] == 20
    assert custom_config["lower"] == 2.0
    log.info(f"自定义参数验证通过: n_grids={custom_config['n_grids']}")

    # 4. 验证可直接传给 generate_grid
    from strategies.grid import generate_grid
    grid_result = generate_grid(
        lower=custom_config["lower"],
        upper=custom_config["upper"],
        n_grids=custom_config["n_grids"],
    )
    log.info(f"网格生成成功: {len(grid_result['levels'])} 个点位, "
             f"step={grid_result['step']:.4f}")

    log.info("=== grid_template.py 冒烟测试通过 ===")
