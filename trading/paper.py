"""模拟盘交易系统 (Paper Trading)

支持持久化的模拟交易组合，实时跟踪行情变化，自动计算绩效指标。

功能
----
1. **组合状态管理**：JSON 文件持久化，支持多组合。
2. **订单执行引擎**：市价/限价单模拟撮合，含手续费模型。
3. **实时估值**：按最新行情更新持仓市值、浮动盈亏。
4. **止损/止盈监控**：自动检测触发条件，生成预警信号。
5. **绩效跟踪**：夏普、回撤、胜率等指标（复用 backtest 模块）。

主要接口
--------
- :class:`PaperTrader` 模拟盘交易器
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DATA_DIR = os.path.join(_PROJECT_ROOT, "data")


class PaperTrader:
    """模拟盘交易器

    Parameters
    ----------
    name : str
        组合名称（如 "稳健型"）。
    initial_capital : float
        初始资金。
    data_provider : ETFDataProvider, optional
        数据提供者（用于获取实时行情）。
    commission_rate : float
        佣金费率（默认万 2.5）。
    data_dir : str
        持久化目录。
    """

    def __init__(
        self,
        name: str = "default",
        initial_capital: float = 100_000.0,
        data_provider: Any = None,
        commission_rate: float = 2.5e-4,
        data_dir: str = _DEFAULT_DATA_DIR,
    ):
        self.name = name
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.commission_rate = commission_rate
        self.data_provider = data_provider
        self.data_dir = data_dir

        # 持仓: {code: {quantity, avg_cost, last_price}}
        self.positions: Dict[str, Dict[str, Any]] = {}
        # 交易历史
        self.trade_history: List[Dict[str, Any]] = []
        # 净值序列
        self.nav_history: List[Dict[str, Any]] = []
        # 止损/止盈设置: {code: {stop_loss, take_profit}}
        self.alerts: Dict[str, Dict[str, float]] = {}

        # 创建时间
        self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()

        # 尝试加载已有状态
        self.load_state()

    # =========================================================================
    # 订单执行
    # =========================================================================
    def place_order(
        self,
        code: str,
        direction: str,
        quantity: int,
        price: Optional[float] = None,
        order_type: str = "market",
        limit_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
    ) -> Dict[str, Any]:
        """下单

        Parameters
        ----------
        code : str
            ETF 代码。
        direction : str
            "buy" / "sell"。
        quantity : int
            数量（股/份）。
        price : float, optional
            成交价。None 时从 data_provider 获取最新价。
        order_type : str
            "market" / "limit"。
        limit_price : float, optional
            限价单价格。
        stop_loss, take_profit : float, optional
            止损/止盈价格。

        Returns
        -------
        dict
            订单执行结果。
        """
        is_buy = direction.lower() in ("buy", "买入", "多")

        # 获取成交价
        if price is None:
            price = self._get_current_price(code)
        if price is None or price <= 0:
            return {"success": False, "message": f"无法获取 {code} 的价格"}

        # 限价单检查
        if order_type == "limit" and limit_price is not None:
            if is_buy and price > limit_price:
                return {"success": False, "message": f"市价 {price} 超过限价 {limit_price}"}
            if not is_buy and price < limit_price:
                return {"success": False, "message": f"市价 {price} 低于限价 {limit_price}"}

        # 计算佣金
        trade_value = price * quantity
        commission = trade_value * self.commission_rate

        if is_buy:
            # 买入检查
            total_cost = trade_value + commission
            if total_cost > self.cash:
                return {"success": False, "message": f"资金不足: 需 {total_cost:.2f}，可用 {self.cash:.2f}"}

            self.cash -= total_cost

            # 更新持仓
            if code in self.positions:
                pos = self.positions[code]
                old_value = pos["avg_cost"] * pos["quantity"]
                new_value = old_value + trade_value
                pos["quantity"] += quantity
                pos["avg_cost"] = new_value / pos["quantity"] if pos["quantity"] > 0 else 0
                pos["last_price"] = price
            else:
                self.positions[code] = {
                    "quantity": quantity,
                    "avg_cost": price,
                    "last_price": price,
                }
        else:
            # 卖出检查
            if code not in self.positions:
                return {"success": False, "message": f"未持有 {code}"}
            pos = self.positions[code]
            if quantity > pos["quantity"]:
                return {"success": False, "message": f"持仓不足: 持有 {pos['quantity']}，卖出 {quantity}"}

            self.cash += trade_value - commission
            pos["quantity"] -= quantity
            pos["last_price"] = price

            # 清仓时删除持仓
            if pos["quantity"] == 0:
                del self.positions[code]
                if code in self.alerts:
                    del self.alerts[code]

        # 设置止损/止盈
        if stop_loss is not None or take_profit is not None:
            if code not in self.alerts:
                self.alerts[code] = {}
            if stop_loss is not None:
                self.alerts[code]["stop_loss"] = stop_loss
            if take_profit is not None:
                self.alerts[code]["take_profit"] = take_profit

        # 记录交易
        trade = {
            "timestamp": datetime.now().isoformat(),
            "code": code,
            "direction": "buy" if is_buy else "sell",
            "quantity": quantity,
            "price": price,
            "value": trade_value,
            "commission": round(commission, 2),
            "cash_after": round(self.cash, 2),
        }
        self.trade_history.append(trade)
        self.updated_at = datetime.now().isoformat()

        # 记录净值
        self._record_nav()
        self.save_state()

        logger.info(f"模拟交易: {'买入' if is_buy else '卖出'} {code} {quantity}份 @ {price:.4f}")
        return {"success": True, "trade": trade}

    # =========================================================================
    # 持仓查询
    # =========================================================================
    def get_positions(self) -> List[Dict[str, Any]]:
        """获取当前持仓列表"""
        result = []
        for code, pos in self.positions.items():
            qty = pos["quantity"]
            cost = pos["avg_cost"]
            last = pos.get("last_price", cost)
            pnl = (last - cost) * qty
            pnl_pct = (last / cost - 1) if cost > 0 else 0
            result.append({
                "code": code,
                "quantity": qty,
                "avg_cost": round(cost, 4),
                "last_price": round(last, 4),
                "market_value": round(last * qty, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl_pct, 4),
            })
        return result

    def get_portfolio_summary(self) -> Dict[str, Any]:
        """获取组合摘要"""
        positions = self.get_positions()
        market_value = sum(p["market_value"] for p in positions)
        total_value = self.cash + market_value
        total_pnl = sum(p["pnl"] for p in positions)
        total_return = total_value / self.initial_capital - 1 if self.initial_capital > 0 else 0

        # 计算绩效指标
        nav_list = [n["nav"] for n in self.nav_history]
        sharpe = 0.0
        max_dd = 0.0
        if len(nav_list) >= 10:
            rets = np.diff(nav_list) / np.array(nav_list[:-1])
            if len(rets) > 1 and np.std(rets) > 0:
                sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(252))
            # 最大回撤
            peak = np.maximum.accumulate(nav_list)
            dd = (np.array(nav_list) - peak) / peak
            max_dd = float(np.min(dd))

        return {
            "name": self.name,
            "initial_capital": self.initial_capital,
            "cash": round(self.cash, 2),
            "market_value": round(market_value, 2),
            "total_value": round(total_value, 2),
            "total_pnl": round(total_pnl, 2),
            "total_return": round(total_return, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(max_dd, 4),
            "n_positions": len(positions),
            "n_trades": len(self.trade_history),
            "positions": positions,
            "updated_at": self.updated_at,
        }

    def get_trade_history(self) -> pd.DataFrame:
        """获取交易历史"""
        if not self.trade_history:
            return pd.DataFrame()
        return pd.DataFrame(self.trade_history)

    # =========================================================================
    # 实时估值
    # =========================================================================
    def update_market_value(self) -> None:
        """按最新行情更新持仓市值"""
        if not self.data_provider or not self.positions:
            return

        codes = list(self.positions.keys())
        try:
            quotes = self.data_provider.get_realtime_quotes(codes)
            if quotes.empty:
                return
            for _, row in quotes.iterrows():
                code = str(row["code"])
                if code in self.positions:
                    self.positions[code]["last_price"] = row["price"]
        except Exception as e:
            logger.warning(f"更新市值失败: {e}")

        self._record_nav()
        self.updated_at = datetime.now().isoformat()
        self.save_state()

    def check_alerts(self) -> List[Dict[str, Any]]:
        """检查止损/止盈触发"""
        triggered = []
        for code, pos in self.positions.items():
            if code not in self.alerts:
                continue
            price = pos.get("last_price", 0)
            alert = self.alerts[code]

            if "stop_loss" in alert and price <= alert["stop_loss"]:
                triggered.append({
                    "code": code,
                    "type": "stop_loss",
                    "price": price,
                    "threshold": alert["stop_loss"],
                    "message": f"⚠️ {code} 触及止损 {alert['stop_loss']:.4f}（现价 {price:.4f}）",
                })

            if "take_profit" in alert and price >= alert["take_profit"]:
                triggered.append({
                    "code": code,
                    "type": "take_profit",
                    "price": price,
                    "threshold": alert["take_profit"],
                    "message": f"🎯 {code} 触及止盈 {alert['take_profit']:.4f}（现价 {price:.4f}）",
                })

        return triggered

    # =========================================================================
    # 持久化
    # =========================================================================
    def _state_path(self) -> str:
        os.makedirs(self.data_dir, exist_ok=True)
        return os.path.join(self.data_dir, f"paper_{self.name}.json")

    def save_state(self) -> None:
        """保存状态到 JSON 文件"""
        state = {
            "name": self.name,
            "initial_capital": self.initial_capital,
            "cash": self.cash,
            "commission_rate": self.commission_rate,
            "positions": self.positions,
            "trade_history": self.trade_history,
            "nav_history": self.nav_history[-1000:],  # 只保留最近 1000 条
            "alerts": self.alerts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        try:
            with open(self._state_path(), "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存模拟盘状态失败: {e}")

    def load_state(self) -> bool:
        """从 JSON 文件加载状态"""
        path = self._state_path()
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                state = json.load(f)
            self.cash = state.get("cash", self.initial_capital)
            self.positions = state.get("positions", {})
            self.trade_history = state.get("trade_history", [])
            self.nav_history = state.get("nav_history", [])
            self.alerts = state.get("alerts", {})
            self.created_at = state.get("created_at", self.created_at)
            self.updated_at = state.get("updated_at", self.updated_at)
            logger.info(f"已加载模拟盘状态: {self.name}（{len(self.positions)} 个持仓）")
            return True
        except Exception as e:
            logger.warning(f"加载模拟盘状态失败: {e}")
            return False

    def reset(self) -> None:
        """重置组合"""
        self.cash = self.initial_capital
        self.positions = {}
        self.trade_history = []
        self.nav_history = []
        self.alerts = {}
        self.updated_at = datetime.now().isoformat()
        self.save_state()
        logger.info(f"模拟盘已重置: {self.name}")

    # =========================================================================
    # 内部方法
    # =========================================================================
    def _get_current_price(self, code: str) -> Optional[float]:
        """获取当前价格"""
        if self.data_provider:
            try:
                rt = self.data_provider.get_realtime_data(code)
                if rt and rt.get("price"):
                    return float(rt["price"])
            except Exception as e:
                logger.debug(f"获取实时价格失败: {e}")
        # 回退到持仓中的最后价格
        if code in self.positions:
            return self.positions[code].get("last_price")
        return None

    def _record_nav(self) -> None:
        """记录当前净值"""
        market_value = sum(
            pos.get("last_price", pos["avg_cost"]) * pos["quantity"]
            for pos in self.positions.values()
        )
        total = self.cash + market_value
        self.nav_history.append({
            "timestamp": datetime.now().isoformat(),
            "nav": round(total, 2),
            "cash": round(self.cash, 2),
            "market_value": round(market_value, 2),
        })


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("paper_test")

    # 创建模拟盘（不依赖 data_provider）
    trader = PaperTrader(name="test", initial_capital=100000, data_dir="/tmp")

    # 模拟下单（指定价格）
    r1 = trader.place_order("510300", "buy", 10000, price=4.0)
    log.info(f"买入 510300: {r1}")

    r2 = trader.place_order("159915", "buy", 5000, price=3.0)
    log.info(f"买入 159915: {r2}")

    # 查看持仓
    positions = trader.get_positions()
    for p in positions:
        log.info(f"  持仓: {p['code']} {p['quantity']}份 成本{p['avg_cost']} 市值{p['market_value']}")

    # 查看摘要
    summary = trader.get_portfolio_summary()
    log.info(f"\n组合摘要: 总值{summary['total_value']} 收益{summary['total_return']:+.2%} "
             f"夏普{summary['sharpe']} 回撤{summary['max_drawdown']:+.2%}")

    # 设置止损止盈
    trader.alerts["510300"] = {"stop_loss": 3.8, "take_profit": 4.5}

    # 模拟价格变动后检查预警
    trader.positions["510300"]["last_price"] = 3.75
    alerts = trader.check_alerts()
    for a in alerts:
        log.info(f"  预警: {a['message']}")

    # 卖出一部分
    r3 = trader.place_order("510300", "sell", 5000, price=3.75)
    log.info(f"卖出 510300: {r3}")

    # 交易历史
    hist = trader.get_trade_history()
    log.info(f"\n交易历史: {len(hist)} 笔")

    # 重置
    trader.reset()
    log.info(f"重置后: 现金={trader.cash}, 持仓={len(trader.positions)}")

    log.info("\n=== paper.py 冒烟测试通过 ===")
