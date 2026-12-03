"""策略模板系统（Strategy Templates）

AI 策略生成器的核心组件之一：提供可参数化的策略模板，
支持规则策略、网格策略、轮动策略三大类。

使用方式
--------
>>> from strategies.templates import default_manager
>>> code = default_manager.fill_template("ma_cross", {"short_period": 5})
>>> config = default_manager.fill_template("grid_basic", {"lower_price": 2.0})

模块结构
--------
- :mod:`strategies.templates.base`        基类与模板管理器
- :mod:`strategies.templates.rule_templates`  7 个规则策略模板
- :mod:`strategies.templates.grid_template`   网格交易模板
- :mod:`strategies.templates.rotation_template` ETF 轮动模板
"""
from __future__ import annotations

import os as _os
import sys as _sys

# 直接运行 __init__.py 时（如 `python strategies/templates/__init__.py`），
# 确保项目根目录在 sys.path 中，使 `strategies` 包可被导入。
if __name__ == "__main__":
    _project_root = _os.path.dirname(_os.path.dirname(
        _os.path.dirname(_os.path.abspath(__file__))))
    if _project_root not in _sys.path:
        _sys.path.insert(0, _project_root)

from strategies.templates.base import StrategyTemplate, TemplateManager
from strategies.templates.rule_templates import (
    ALL_RULE_TEMPLATES,
    MA_CROSS_TEMPLATE,
    RSI_TEMPLATE,
    MACD_TEMPLATE,
    BOLLINGER_TEMPLATE,
    MA_VOLUME_TEMPLATE,
    MOMENTUM_TEMPLATE,
    ATR_TREND_TEMPLATE,
    MEAN_REVERSION_TEMPLATE,
)
from strategies.templates.grid_template import (
    ALL_GRID_TEMPLATES,
    GRID_TEMPLATE,
)
from strategies.templates.rotation_template import (
    ALL_ROTATION_TEMPLATES,
    ROTATION_TEMPLATE,
)


# =========================================================================
# 默认模板管理器实例（全局单例）
# =========================================================================
def _build_default_manager() -> TemplateManager:
    """构建并返回注册了全部模板的默认管理器"""
    mgr = TemplateManager()

    # 注册规则策略模板
    for tpl in ALL_RULE_TEMPLATES:
        mgr.register(tpl)

    # 注册网格策略模板
    for tpl in ALL_GRID_TEMPLATES:
        mgr.register(tpl)

    # 注册轮动策略模板
    for tpl in ALL_ROTATION_TEMPLATES:
        mgr.register(tpl)

    return mgr


# 全局默认实例
default_manager: TemplateManager = _build_default_manager()


__all__ = [
    # 基类
    "StrategyTemplate",
    "TemplateManager",
    # 默认管理器
    "default_manager",
    # 规则模板（全部 8 个）
    "MA_CROSS_TEMPLATE",
    "RSI_TEMPLATE",
    "MACD_TEMPLATE",
    "BOLLINGER_TEMPLATE",
    "MA_VOLUME_TEMPLATE",
    "MOMENTUM_TEMPLATE",
    "ATR_TREND_TEMPLATE",
    "MEAN_REVERSION_TEMPLATE",
    "ALL_RULE_TEMPLATES",
    # 网格模板
    "GRID_TEMPLATE",
    "ALL_GRID_TEMPLATES",
    # 轮动模板
    "ROTATION_TEMPLATE",
    "ALL_ROTATION_TEMPLATES",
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
    log = logging.getLogger("templates_init_test")

    log.info(f"默认管理器已注册模板数: {len(default_manager.list_all())}")

    # 按类别统计
    for cat in ("rule", "grid", "rotation"):
        templates = default_manager.list_by_category(cat)
        log.info(f"  {cat} 类别: {len(templates)} 个")
        for t in templates:
            log.info(f"    - {t.template_id}: {t.name}")

    # 验证所有规则模板能生成合法代码
    rule_templates = default_manager.list_by_category("rule")
    log.info(f"\n验证 {len(rule_templates)} 个规则模板的代码生成...")
    for tpl in rule_templates:
        code = default_manager.fill_template(
            tpl.template_id, fn_name=f"test_{tpl.template_id}"
        )
        ast.parse(code)
        log.info(f"  ✓ {tpl.template_id}: 语法 OK")

    # 验证网格 / 轮动模板能生成合法 dict 表达式
    for cat in ("grid", "rotation"):
        templates = default_manager.list_by_category(cat)
        log.info(f"\n验证 {len(templates)} 个 {cat} 模板的配置生成...")
        for tpl in templates:
            code = default_manager.fill_template(tpl.template_id)
            config = eval(code)  # noqa: S307
            assert isinstance(config, dict)
            log.info(f"  ✓ {tpl.template_id}: 配置 OK, keys={list(config.keys())}")

    # 快速回测验证：MA 金叉死叉在合成数据上跑通
    log.info("\n快速回测验证: MA 金叉死叉策略")
    from agents.env import make_synthetic_df
    from strategies.backtest import run_backtest

    df = make_synthetic_df(n=300, seed=42)
    code = default_manager.fill_template("ma_cross", fn_name="ma_policy")
    namespace: dict = {}
    exec(code, namespace)
    policy_fn = namespace["ma_policy"]

    metrics = run_backtest(df, policy_fn, window=1)
    log.info(
        f"  总收益={metrics['total_return']:+.2%}, "
        f"夏普={metrics['sharpe']:.3f}, "
        f"交易次数={metrics['n_trades']}"
    )

    log.info("\n=== strategies/templates/__init__.py 冒烟测试通过 ===")
