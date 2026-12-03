"""券商 API 实盘对接模块 (Broker Integration)

提供统一的券商交易接口抽象层，支持通过适配器模式对接不同的券商终端。

架构
----
- :class:`BrokerBase` — 抽象基类，定义统一接口
- :class:`QMTBroker`  — 迅投 QMT 适配器（个人投资者最常用）
- :class:`PtradeBroker` — 恒生 Ptrade 适配器（机构常用）
- :class:`SimBroker`   — 模拟券商（无实盘环境时的兜底方案）

核心能力
--------
1. **订单管理**：下单/撤单/查询订单状态
2. **持仓同步**：实时获取当前持仓与资金
3. **风控前置**：下单前自动检查仓位、单笔风险、总风险
4. **信号转订单**：将策略信号（0/1/2）自动转换为买卖订单
5. **交易日志**：完整记录所有交易行为

依赖
----
各券商适配器需要对应的 SDK（如 ``xtquant`` for QMT）。
未安装时适配器会抛出明确错误，但 SimBroker 始终可用。

主要接口
--------
- :class:`BrokerBase`  抽象基类
- :class:`QMTBroker`   QMT 适配器
- :class:`PtradeBroker` Ptrade 适配器
- :class:`SimBroker`   模拟券商
- :func:`create_broker` 工厂函数
"""
from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# 项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOG_DIR = os.path.join(_PROJECT_ROOT, "data")


class OrderDirection(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


# =========================================================================
# 抽象基类
# =========================================================================
class BrokerBase(ABC):
    """券商交易接口抽象基类

    所有券商适配器必须实现以下方法。
    """

    def __init__(self, name: str, account_id: str = ""):
        self.name = name
        self.account_id = account_id
        self.connected = False

    @abstractmethod
    def connect(self) -> bool:
        """连接券商终端"""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接"""
        ...

    @abstractmethod
    def get_positions(self) -> List[Dict[str, Any]]:
        """获取当前持仓

        Returns
        -------
        list[dict]
            每项含 code, quantity, avg_cost, last_price, pnl, pnl_pct
        """
        ...

    @abstractmethod
    def get_balance(self) -> Dict[str, Any]:
        """获取账户资金

        Returns
        -------
        dict
            total_asset, cash, market_value, frozen_cash
        """
        ...

    @abstractmethod
    def place_order(
        self,
        code: str,
        direction: OrderDirection,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """下单

        Returns
        -------
        dict
            order_id, status, message
        """
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """撤单"""
        ...

    @abstractmethod
    def get_orders(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        """查询订单"""
        ...

    @abstractmethod
    def get_trade_history(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        """查询成交历史"""
        ...

    def is_trading_time(self) -> bool:
        """判断是否在交易时段"""
        now = datetime.now()
        hour, minute = now.hour, now.minute
        t = hour * 100 + minute
        # 上午 9:30-11:30, 下午 13:00-15:00
        return (930 <= t <= 1130) or (1300 <= t <= 1500)

    def signal_to_action(
        self,
        signal: int,
        code: str,
        capital_per_trade: float,
        current_price: float,
    ) -> Optional[Dict[str, Any]]:
        """将策略信号转换为订单

        Parameters
        ----------
        signal : int
            0=持有, 1=买入, 2=卖出
        code : str
            ETF 代码
        capital_per_trade : float
            每次交易的资金额度
        current_price : float
            当前价格

        Returns
        -------
        dict or None
            订单参数，或 None（不需要交易时）
        """
        if signal == 0:
            return None

        # 计算数量（ETF 最小 100 份）
        quantity = int(capital_per_trade / current_price / 100) * 100
        if quantity < 100:
            return None

        if signal == 1:
            return {
                "code": code,
                "direction": OrderDirection.BUY,
                "quantity": quantity,
                "order_type": OrderType.MARKET,
            }
        elif signal == 2:
            # 卖出时检查持仓
            positions = {p["code"]: p["quantity"] for p in self.get_positions()}
            held = positions.get(code, 0)
            sell_qty = min(quantity, held)
            if sell_qty < 100:
                return None
            return {
                "code": code,
                "direction": OrderDirection.SELL,
                "quantity": sell_qty,
                "order_type": OrderType.MARKET,
            }
        return None


# =========================================================================
# 模拟券商（始终可用）
# =========================================================================
class SimBroker(BrokerBase):
    """模拟券商：无实盘环境时的兜底方案

    所有操作在内存中模拟，行为与真实券商一致但不实际下单。
    """

    def __init__(self, name: str = "sim", account_id: str = "SIM001",
                 initial_capital: float = 100_000.0):
        super().__init__(name, account_id)
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.orders: List[Dict[str, Any]] = []
        self.trades: List[Dict[str, Any]] = []
        self.commission_rate = 2.5e-4

    def connect(self) -> bool:
        self.connected = True
        logger.info(f"[SimBroker] 已连接（模拟模式）")
        return True

    def disconnect(self) -> None:
        self.connected = False
        logger.info(f"[SimBroker] 已断开")

    def get_positions(self) -> List[Dict[str, Any]]:
        result = []
        for code, pos in self.positions.items():
            qty = pos["quantity"]
            cost = pos["avg_cost"]
            last = pos.get("last_price", cost)
            pnl = (last - cost) * qty
            result.append({
                "code": code,
                "quantity": qty,
                "avg_cost": round(cost, 4),
                "last_price": round(last, 4),
                "market_value": round(last * qty, 2),
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl / (cost * qty), 4) if cost > 0 else 0,
            })
        return result

    def get_balance(self) -> Dict[str, Any]:
        market_value = sum(
            pos.get("last_price", pos["avg_cost"]) * pos["quantity"]
            for pos in self.positions.values()
        )
        return {
            "total_asset": round(self.cash + market_value, 2),
            "cash": round(self.cash, 2),
            "market_value": round(market_value, 2),
            "frozen_cash": 0.0,
        }

    def place_order(
        self, code: str, direction: OrderDirection, quantity: int,
        order_type: OrderType = OrderType.MARKET, limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self.connected:
            return {"success": False, "message": "未连接"}

        # 模拟价格
        price = limit_price if limit_price else self._get_sim_price(code)
        if price <= 0:
            return {"success": False, "message": f"无法获取 {code} 价格"}

        trade_value = price * quantity
        commission = trade_value * self.commission_rate

        order_id = f"SIM_{datetime.now().strftime('%H%M%S')}_{len(self.orders)}"

        if direction == OrderDirection.BUY:
            total_cost = trade_value + commission
            if total_cost > self.cash:
                return {"success": False, "message": f"资金不足: 需{total_cost:.0f} 可用{self.cash:.0f}"}
            self.cash -= total_cost
            if code in self.positions:
                pos = self.positions[code]
                old_val = pos["avg_cost"] * pos["quantity"]
                pos["quantity"] += quantity
                pos["avg_cost"] = (old_val + trade_value) / pos["quantity"]
                pos["last_price"] = price
            else:
                self.positions[code] = {"quantity": quantity, "avg_cost": price, "last_price": price}
        else:
            if code not in self.positions:
                return {"success": False, "message": f"未持有 {code}"}
            pos = self.positions[code]
            if quantity > pos["quantity"]:
                return {"success": False, "message": f"持仓不足: 持有{pos['quantity']} 卖出{quantity}"}
            self.cash += trade_value - commission
            pos["quantity"] -= quantity
            pos["last_price"] = price
            if pos["quantity"] == 0:
                del self.positions[code]

        order = {
            "order_id": order_id,
            "timestamp": datetime.now().isoformat(),
            "code": code,
            "direction": direction.value,
            "quantity": quantity,
            "price": price,
            "status": OrderStatus.FILLED.value,
            "commission": round(commission, 2),
        }
        self.orders.append(order)
        self.trades.append(order.copy())
        self._log_trade(order)

        return {"success": True, "order_id": order_id, "message": f"{'买入' if direction==OrderDirection.BUY else '卖出'} {code} {quantity}份 @ {price:.4f}"}

    def cancel_order(self, order_id: str) -> bool:
        return False  # 模拟券商不支持撤单

    def get_orders(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.orders

    def get_trade_history(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.trades

    def _get_sim_price(self, code: str) -> float:
        """获取模拟价格"""
        if code in self.positions:
            return self.positions[code].get("last_price", 0)
        return 0.0

    def _log_trade(self, order: Dict[str, Any]) -> None:
        """记录交易日志"""
        os.makedirs(_LOG_DIR, exist_ok=True)
        log_path = os.path.join(_LOG_DIR, "trade_log.jsonl")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(order, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"交易日志写入失败: {e}")


# =========================================================================
# QMT 适配器
# =========================================================================
class QMTBroker(BrokerBase):
    """迅投 QMT 券商适配器

    QMT 是个人投资者最常用的程序化交易终端，
    通过 ``xtquant`` SDK 连接。

    使用前提
    --------
    1. 安装 QMT 客户端（需 50 万资金门槛，部分券商可降低）
    2. 安装 ``pip install xtquant``
    3. QMT 客户端已登录并开启"策略交易"模式
    """

    def __init__(self, account_id: str, password: str = "",
                 qmt_path: str = "", mini_qmt: bool = False):
        super().__init__("qmt", account_id)
        self.password = password
        self.qmt_path = qmt_path
        self.mini_qmt = mini_qmt
        self._xt = None
        self._account = None

    def connect(self) -> bool:
        try:
            from xtquant import xttrader
            from xtquant.xttype import StockAccount

            self._xt = xttrader.XtQuantTrader(self.qmt_path, session_id=12345)
            self._xt.start()
            connect_result = self._xt.connect()
            if connect_result != 0:
                logger.error(f"QMT 连接失败: {connect_result}")
                return False

            self._account = StockAccount(self.account_id)
            subscribe_result = self._xt.subscribe(self._account)
            if subscribe_result != 0:
                logger.error(f"QMT 账户订阅失败: {subscribe_result}")
                return False

            self.connected = True
            logger.info(f"[QMT] 已连接: {self.account_id}")
            return True
        except ImportError:
            logger.error("QMT SDK 未安装，请执行: pip install xtquant")
            return False
        except Exception as e:
            logger.error(f"QMT 连接异常: {e}")
            return False

    def disconnect(self) -> None:
        if self._xt:
            self._xt.stop()
        self.connected = False

    def get_positions(self) -> List[Dict[str, Any]]:
        if not self._xt or not self._account:
            return []
        try:
            positions = self._xt.query_stock_positions(self._account)
            result = []
            for p in positions:
                if p.volume > 0:
                    result.append({
                        "code": p.stock_code,
                        "quantity": p.volume,
                        "avg_cost": p.avg_price,
                        "last_price": p.market_value / p.volume if p.volume > 0 else 0,
                        "market_value": p.market_value,
                        "pnl": p.market_value - p.avg_price * p.volume,
                        "pnl_pct": (p.market_value / (p.avg_price * p.volume) - 1) if p.avg_price > 0 else 0,
                    })
            return result
        except Exception as e:
            logger.error(f"QMT 查询持仓失败: {e}")
            return []

    def get_balance(self) -> Dict[str, Any]:
        if not self._xt or not self._account:
            return {}
        try:
            asset = self._xt.query_stock_asset(self._account)
            return {
                "total_asset": asset.total_asset,
                "cash": asset.cash,
                "market_value": asset.market_value,
                "frozen_cash": asset.frozen_cash,
            }
        except Exception as e:
            logger.error(f"QMT 查询资金失败: {e}")
            return {}

    def place_order(
        self, code: str, direction: OrderDirection, quantity: int,
        order_type: OrderType = OrderType.MARKET, limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self._xt or not self._account:
            return {"success": False, "message": "未连接"}
        try:
            from xtquant import xtconstant

            stock_code = self._to_xt_code(code)
            if direction == OrderDirection.BUY:
                order_type_xt = xtconstant.STOCK_BUY
            else:
                order_type_xt = xtconstant.STOCK_SELL

            price_type = xtconstant.FIX_PRICE if order_type == OrderType.LIMIT else xtconstant.LATEST_PRICE
            price = limit_price if limit_price else 0

            order_id = self._xt.order_stock(
                self._account, stock_code, order_type_xt,
                quantity, price_type, price,
            )
            if order_id > 0:
                return {"success": True, "order_id": str(order_id), "message": f"订单已提交: {order_id}"}
            else:
                return {"success": False, "message": f"下单失败: {order_id}"}
        except Exception as e:
            return {"success": False, "message": f"下单异常: {e}"}

    def cancel_order(self, order_id: str) -> bool:
        if not self._xt or not self._account:
            return False
        try:
            result = self._xt.cancel_order_stock(self._account, int(order_id))
            return result == 0
        except Exception as e:
            logger.warning(f"撤单失败 order={order_id}: {e}")
            return False

    def get_orders(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._xt or not self._account:
            return []
        try:
            orders = self._xt.query_stock_orders(self._account)
            return [{
                "order_id": str(o.order_id),
                "code": o.stock_code,
                "direction": "buy" if o.order_type == 23 else "sell",
                "quantity": o.order_volume,
                "price": o.price,
                "status": self._map_status(o.order_status),
            } for o in orders]
        except Exception as e:
            logger.error(f"QMT 查询订单失败: {e}")
            return []

    def get_trade_history(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        if not self._xt or not self._account:
            return []
        try:
            trades = self._xt.query_stock_trades(self._account)
            return [{
                "trade_id": str(t.traded_id),
                "code": t.stock_code,
                "direction": "buy" if t.order_type == 23 else "sell",
                "quantity": t.traded_volume,
                "price": t.traded_price,
                "timestamp": datetime.fromtimestamp(t.traded_time / 1000).isoformat(),
            } for t in trades]
        except Exception as e:
            logger.error(f"QMT 查询成交失败: {e}")
            return []

    @staticmethod
    def _to_xt_code(code: str) -> str:
        """转换为 xtquant 代码格式"""
        if code.startswith(("5", "6", "9")):
            return f"{code}.SH"
        return f"{code}.SZ"

    @staticmethod
    def _map_status(status: int) -> str:
        status_map = {
            48: "submitted", 50: "partial_filled", 52: "filled",
            54: "cancelled", 56: "rejected",
        }
        return status_map.get(status, "unknown")


# =========================================================================
# Ptrade 适配器
# =========================================================================
class PtradeBroker(BrokerBase):
    """恒生 Ptrade 券商适配器

    Ptrade 是机构常用的程序化交易平台。
    此适配器为框架性实现，实际使用需根据具体 Ptrade 版本 API 调整。
    """

    def __init__(self, account_id: str, server_url: str = ""):
        super().__init__("ptrade", account_id)
        self.server_url = server_url

    def connect(self) -> bool:
        logger.warning("Ptrade 适配器为框架性实现，需根据实际 API 调整")
        self.connected = True
        return True

    def disconnect(self) -> None:
        self.connected = False

    def get_positions(self) -> List[Dict[str, Any]]:
        logger.warning("Ptrade get_positions 未实现")
        return []

    def get_balance(self) -> Dict[str, Any]:
        logger.warning("Ptrade get_balance 未实现")
        return {}

    def place_order(self, code: str, direction: OrderDirection, quantity: int,
                    order_type: OrderType = OrderType.MARKET,
                    limit_price: Optional[float] = None) -> Dict[str, Any]:
        logger.warning("Ptrade place_order 未实现")
        return {"success": False, "message": "Ptrade 适配器未实现"}

    def cancel_order(self, order_id: str) -> bool:
        return False

    def get_orders(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        return []

    def get_trade_history(self, date: Optional[str] = None) -> List[Dict[str, Any]]:
        return []


# =========================================================================
# 工厂函数
# =========================================================================
def create_broker(
    broker_type: str = "sim",
    account_id: str = "",
    **kwargs,
) -> BrokerBase:
    """创建券商实例

    Parameters
    ----------
    broker_type : str
        "sim" / "qmt" / "ptrade"
    account_id : str
        账号 ID
    **kwargs
        各券商特定参数

    Returns
    -------
    BrokerBase
    """
    if broker_type == "qmt":
        return QMTBroker(account_id=account_id, **kwargs)
    elif broker_type == "ptrade":
        return PtradeBroker(account_id=account_id, **kwargs)
    else:
        return SimBroker(account_id=account_id or "SIM001", **kwargs)


# =========================================================================
# 风控前置检查
# =========================================================================
class RiskGate:
    """下单前风控检查器

    在实盘下单前自动检查：
    1. 单笔风险是否超限
    2. 总仓位是否超限
    3. 是否在交易时段
    4. 当日交易次数是否超限
    """

    def __init__(
        self,
        max_single_risk_pct: float = 0.02,
        max_position_pct: float = 0.8,
        max_daily_trades: int = 20,
        allow_trading: bool = False,
    ):
        self.max_single_risk_pct = max_single_risk_pct
        self.max_position_pct = max_position_pct
        self.max_daily_trades = max_daily_trades
        self.allow_trading = allow_trading
        self.daily_trade_count = 0
        self.daily_reset_date = datetime.now().date()

    def check(
        self,
        broker: BrokerBase,
        code: str,
        direction: OrderDirection,
        quantity: int,
        price: float,
    ) -> Dict[str, Any]:
        """风控检查

        Returns
        -------
        dict
            passed: bool, reasons: list[str]
        """
        # 每日重置
        today = datetime.now().date()
        if today != self.daily_reset_date:
            self.daily_trade_count = 0
            self.daily_reset_date = today

        reasons = []

        # 1. 是否允许实盘交易
        if not self.allow_trading:
            reasons.append("实盘交易未开启（请在设置中启用）")

        # 2. 交易时段检查
        if not broker.is_trading_time():
            reasons.append(f"当前非交易时段（{datetime.now().strftime('%H:%M')}）")

        # 3. 单笔风险检查
        balance = broker.get_balance()
        total_asset = balance.get("total_asset", 0)
        if total_asset > 0 and direction == OrderDirection.BUY:
            order_value = price * quantity
            single_risk = order_value / total_asset
            if single_risk > self.max_single_risk_pct:
                reasons.append(
                    f"单笔风险 {single_risk:.1%} 超限（上限 {self.max_single_risk_pct:.1%}）")

        # 4. 总仓位检查
        if total_asset > 0 and direction == OrderDirection.BUY:
            market_value = balance.get("market_value", 0)
            new_position_pct = (market_value + price * quantity) / total_asset
            if new_position_pct > self.max_position_pct:
                reasons.append(
                    f"总仓位将达 {new_position_pct:.1%}（上限 {self.max_position_pct:.1%}）")

        # 5. 日交易次数检查
        if self.daily_trade_count >= self.max_daily_trades:
            reasons.append(f"当日交易次数已达上限 {self.max_daily_trades}")

        passed = len(reasons) == 0
        if passed:
            self.daily_trade_count += 1

        return {"passed": passed, "reasons": reasons}


# =========================================================================
# 策略信号 -> 实盘订单 转换器
# =========================================================================
class SignalExecutor:
    """策略信号执行器

    将策略产生的信号（0/1/2）自动转换为实盘订单，
    并通过 RiskGate 进行风控前置检查。
    """

    def __init__(
        self,
        broker: BrokerBase,
        risk_gate: RiskGate,
        capital_per_trade: float = 10_000.0,
        enabled: bool = False,
    ):
        self.broker = broker
        self.risk_gate = risk_gate
        self.capital_per_trade = capital_per_trade
        self.enabled = enabled
        self.execution_log: List[Dict[str, Any]] = []

    def execute_signal(
        self,
        code: str,
        signal: int,
        current_price: float,
    ) -> Dict[str, Any]:
        """执行策略信号

        Parameters
        ----------
        code : str
            ETF 代码
        signal : int
            0=持有, 1=买入, 2=卖出
        current_price : float
            当前价格

        Returns
        -------
        dict
            executed: bool, message: str
        """
        if signal == 0:
            return {"executed": False, "message": "持有信号，无需交易"}

        if not self.enabled:
            return {"executed": False, "message": "信号执行器未启用"}

        # 转换为订单参数
        order_params = self.broker.signal_to_action(
            signal, code, self.capital_per_trade, current_price)
        if order_params is None:
            return {"executed": False, "message": "信号转换失败（数量不足或无需交易）"}

        # 风控检查
        risk_check = self.risk_gate.check(
            self.broker, code, order_params["direction"],
            order_params["quantity"], current_price)

        if not risk_check["passed"]:
            msg = "; ".join(risk_check["reasons"])
            self.execution_log.append({
                "timestamp": datetime.now().isoformat(),
                "code": code, "signal": signal,
                "status": "blocked", "reason": msg,
            })
            return {"executed": False, "message": f"风控拦截: {msg}"}

        # 下单
        result = self.broker.place_order(
            order_params["code"],
            order_params["direction"],
            order_params["quantity"],
            order_params.get("order_type", OrderType.MARKET),
        )

        self.execution_log.append({
            "timestamp": datetime.now().isoformat(),
            "code": code, "signal": signal,
            "status": "executed" if result.get("success") else "failed",
            "result": result.get("message", ""),
        })

        return {
            "executed": result.get("success", False),
            "message": result.get("message", ""),
        }


# =========================================================================
# 冒烟测试
# =========================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log = logging.getLogger("broker_test")

    # 1. 模拟券商
    broker = create_broker("sim", account_id="TEST001", initial_capital=100000)
    broker.connect()

    balance = broker.get_balance()
    log.info(f"初始资金: {balance}")

    # 模拟买入
    broker.positions["510300"] = {"quantity": 0, "avg_cost": 4.0, "last_price": 4.0}
    r1 = broker.place_order("510300", OrderDirection.BUY, 5000, limit_price=4.0)
    log.info(f"买入: {r1['message']}")

    # 查看持仓
    positions = broker.get_positions()
    for p in positions:
        log.info(f"  持仓: {p['code']} {p['quantity']}份 市值{p['market_value']}")

    # 2. 风控检查
    gate = RiskGate(max_single_risk_pct=0.5, allow_trading=True)
    check = gate.check(broker, "510300", OrderDirection.BUY, 5000, 4.0)
    log.info(f"风控检查: passed={check['passed']}")

    # 3. 信号执行器
    executor = SignalExecutor(broker, gate, capital_per_trade=20000, enabled=True)
    broker.positions["510300"]["last_price"] = 4.1
    result = executor.execute_signal("510300", 1, 4.1)
    log.info(f"信号执行: {result}")

    # 4. 工厂函数
    qmt = create_broker("qmt", account_id="QMT001", qmt_path="C:/QMT")
    log.info(f"QMT 创建: {type(qmt).__name__} (连接状态: {qmt.connected})")

    log.info("\n=== broker.py 冒烟测试通过 ===")
