"""ETF 量化交易系统 - FastAPI 后端 API

将现有 Python 分析模块封装为 RESTful API，供 Flutter 移动端调用。

启动
----
    cd etf_rl_trading
    pip install fastapi uvicorn
    python -m api.server

API 端点
--------
- GET  /api/realtime/{code}       实时行情
- GET  /api/history/{code}        历史 K 线
- GET  /api/intraday/{code}       分钟级数据
- POST /api/backtest              策略回测
- POST /api/optimize              参数寻优
- GET  /api/portfolio/summary     组合摘要
- POST /api/paper/order           模拟盘下单
- GET  /api/paper/positions       模拟盘持仓
- POST /api/broker/connect        券商连接
- POST /api/broker/order          实盘下单
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

# 确保项目根目录在 sys.path 中
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    raise ImportError("请安装 FastAPI: pip install fastapi uvicorn")

# 导入项目模块
from data.data_loader import ETFDataProvider
from config.settings import get_settings
from analysis.portfolio import compare_optimization_methods, compute_returns
from analysis.attribution import brinson_attribution, time_attribution
from analysis.strategy_optimizer import (
    optimize_rule_strategy,
    optimize_grid_strategy,
    optimize_rotation_strategy,
)
from trading.paper import PaperTrader
from trading.broker import create_broker, OrderDirection, RiskGate

from config.logging_setup import setup_logging
setup_logging(level="INFO", log_file=os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs", "api.log"))
logger = logging.getLogger("api")

# =========================================================================
# FastAPI 应用
# =========================================================================
app = FastAPI(
    title="ETF 量化交易系统 API",
    description="为移动端提供 ETF 分析、回测、交易等接口",
    version="2.0.0",
)

# 全局设置（须在 CORS 中间件之前定义）
settings = get_settings()

# CORS 配置（允许移动端访问；生产环境通过 CORS_ALLOW_ORIGINS 限定白名单）
_cors_origins = [
    o.strip()
    for o in settings.CORS_ALLOW_ORIGINS.split(",")
    if o.strip()
] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局数据提供者
provider = ETFDataProvider(use_cache=settings.USE_CACHE)

# 模拟盘实例
paper_trader = PaperTrader(
    name="mobile",
    initial_capital=settings.PAPER_INITIAL_CAPITAL,
    data_provider=provider,
    data_dir=settings.PAPER_TRADING_DIR,
)


# =========================================================================
# Pydantic 模型
# =========================================================================
class BacktestRequest(BaseModel):
    code: str
    strategy: str = "ma_cross"
    days: int = 365

class OptimizeRequest(BaseModel):
    code: str
    strategy_type: str = "rule"
    n_trials: int = 30
    objective: str = "sharpe"

class OrderRequest(BaseModel):
    code: str
    direction: str  # "buy" / "sell"
    quantity: int
    price: Optional[float] = None

class BrokerConnectRequest(BaseModel):
    broker_type: str = "sim"
    account_id: str = ""


# =========================================================================
# 行情数据 API
# =========================================================================
@app.get("/api/realtime/{code}")
async def get_realtime(code: str):
    """获取 ETF 实时行情"""
    data = provider.get_realtime_data(code)
    if not data:
        raise HTTPException(status_code=404, detail=f"未找到 {code} 的实时行情")
    return data


@app.get("/api/history/{code}")
async def get_history(
    code: str,
    days: int = Query(365, ge=30, le=3650),
):
    """获取 ETF 历史 K 线"""
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    df = provider.get_history_data(code, start_date=start)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"未找到 {code} 的历史数据")
    # 转换为 JSON 友好的格式
    records = df.to_dict(orient="records")
    for r in records:
        if "date" in r:
            r["date"] = str(r["date"])[:10]
    return {"code": code, "count": len(records), "data": records}


@app.get("/api/intraday/{code}")
async def get_intraday(
    code: str,
    period: str = Query("5", regex="^(1|5|15|30|60)$"),
):
    """获取 ETF 分钟级 K 线"""
    try:
        df = provider.get_intraday_data(code, period=period)
        if df.empty:
            return {"code": code, "count": 0, "data": []}
        records = df.to_dict(orient="records")
        for r in records:
            if "datetime" in r:
                r["datetime"] = str(r["datetime"])
        return {"code": code, "count": len(records), "data": records}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/quotes")
async def get_quotes(codes: str = Query("510300,159915,588000")):
    """批量获取实时行情"""
    code_list = [c.strip() for c in codes.split(",")]
    try:
        df = provider.get_realtime_quotes(code_list)
        if df.empty:
            return {"codes": code_list, "data": []}
        return {"codes": code_list, "data": df.to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 策略回测 API
# =========================================================================
@app.post("/api/backtest")
async def run_backtest(req: BacktestRequest):
    """运行策略回测"""
    from strategies.backtest import run_backtest, buy_hold_policy, ma_cross_policy, make_rsi_policy

    start = (datetime.now() - timedelta(days=req.days)).strftime("%Y-%m-%d")
    df = provider.get_history_data(req.code, start_date=start)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"未找到 {req.code} 的历史数据")

    strategies = {
        "buy_hold": buy_hold_policy,
        "ma_cross": ma_cross_policy,
        "rsi": make_rsi_policy(30, 70),
    }

    policy = strategies.get(req.strategy, ma_cross_policy)

    try:
        result = run_backtest(df, policy, window=5)
        return {
            "code": req.code,
            "strategy": req.strategy,
            "total_return": result["total_return"],
            "sharpe": result["sharpe"],
            "max_drawdown": result["max_drawdown"],
            "volatility": result["volatility"],
            "win_rate": result["win_rate"],
            "n_trades": result["n_trades"],
            "final_net_worth": result["final_net_worth"],
            "net_curve": result["net_curve"][-100:],  # 只返回最近 100 个点
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 参数寻优 API
# =========================================================================
@app.post("/api/optimize")
async def optimize_strategy(req: OptimizeRequest):
    """策略参数自动寻优"""
    start = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
    df = provider.get_history_data(req.code, start_date=start)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"未找到 {req.code} 的历史数据")

    try:
        if req.strategy_type == "rule":
            result = optimize_rule_strategy(df, n_trials=req.n_trials, objective=req.objective)
        elif req.strategy_type == "grid":
            result = optimize_grid_strategy(df, n_trials=req.n_trials, objective=req.objective)
        else:
            result = optimize_rule_strategy(df, n_trials=req.n_trials, objective=req.objective)

        return {
            "code": req.code,
            "strategy_type": req.strategy_type,
            "best_params": result.get("best_params", {}),
            "best_objective": result.get("best_objective", 0),
            "n_trials": result.get("n_trials", 0),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 模拟盘 API
# =========================================================================
@app.get("/api/paper/summary")
async def paper_summary():
    """获取模拟盘摘要"""
    return paper_trader.get_portfolio_summary()


@app.get("/api/paper/positions")
async def paper_positions():
    """获取模拟盘持仓"""
    return {"positions": paper_trader.get_positions()}


@app.post("/api/paper/order")
async def paper_order(req: OrderRequest):
    """模拟盘下单"""
    result = paper_trader.place_order(
        req.code,
        req.direction,
        req.quantity,
        price=req.price,
    )
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("message", "下单失败"))
    return result


@app.get("/api/paper/history")
async def paper_history():
    """获取模拟盘交易历史"""
    df = paper_trader.get_trade_history()
    if df.empty:
        return {"trades": []}
    return {"trades": df.to_dict(orient="records")}


# =========================================================================
# 券商实盘 API
# =========================================================================
@app.post("/api/broker/connect")
async def broker_connect(req: BrokerConnectRequest):
    """连接券商"""
    try:
        broker = create_broker(req.broker_type, account_id=req.account_id)
        if broker.connect():
            return {"success": True, "message": f"{broker.name} 连接成功"}
        else:
            return {"success": False, "message": f"{broker.name} 连接失败"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 组合优化 API
# =========================================================================
@app.get("/api/portfolio/optimize")
async def portfolio_optimize(codes: str = Query("510300,510500,159915")):
    """组合优化"""
    code_list = [c.strip() for c in codes.split(",")]
    dfs = {}
    for code in code_list:
        start = (datetime.now() - timedelta(days=730)).strftime("%Y-%m-%d")
        df = provider.get_history_data(code, start_date=start)
        if not df.empty:
            dfs[code] = df

    if len(dfs) < 2:
        raise HTTPException(status_code=400, detail="至少需要 2 只 ETF 数据")

    returns_df = compute_returns(dfs)
    if returns_df.empty:
        raise HTTPException(status_code=400, detail="收益率数据不足")

    try:
        result = compare_optimization_methods(returns_df)
        return {
            "codes": code_list,
            "methods": {
                name: {
                    "weights": r["weights"],
                    "return": r["return"],
                    "volatility": r["volatility"],
                    "sharpe": r["sharpe"],
                }
                for name, r in result["methods"].items()
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# =========================================================================
# 健康检查
# =========================================================================
@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "version": "2.0.0",
    }


# =========================================================================
# 启动
# =========================================================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
