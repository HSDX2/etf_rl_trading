# HTTP API 说明

后端基于 **FastAPI**，把 Python 业务模块封装为 REST 接口，供第三方前端、脚本或其他程序调用。

## 启动

```bash
python -m api.server
# 或
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

- 默认监听：`0.0.0.0:8000`
- 交互式文档：<http://127.0.0.1:8000/docs>（Swagger UI）、`/redoc`
- 健康检查：`GET /api/health`

## 通用约定

| 项 | 说明 |
| --- | --- |
| 编码 | 请求 / 响应均为 UTF-8 JSON |
| 时间 | `date` 为 `YYYY-MM-DD`，`datetime` 为 ISO 字符串 |
| 错误 | 非 2xx 返回 `{"detail": "错误描述"}` |
| 跨域 | 由 `CORS_ALLOW_ORIGINS` 控制，逗号分隔；未配置时回退为 `*` |

## 端点总览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查 |
| GET | `/api/realtime/{code}` | 单只 ETF 实时行情 |
| GET | `/api/history/{code}` | 历史日 K 线 |
| GET | `/api/intraday/{code}` | 分钟级 K 线 |
| GET | `/api/quotes` | 批量实时行情 |
| POST | `/api/backtest` | 运行策略回测 |
| POST | `/api/optimize` | 参数自动寻优（Optuna） |
| GET | `/api/paper/summary` | 模拟盘组合摘要 |
| GET | `/api/paper/positions` | 模拟盘持仓 |
| POST | `/api/paper/order` | 模拟盘下单 |
| GET | `/api/paper/history` | 模拟盘成交历史 |
| POST | `/api/broker/connect` | 连接券商终端 |
| GET | `/api/portfolio/optimize` | 组合优化对比 |

---

## 行情

### `GET /api/realtime/{code}`

实时行情快照。

```bash
curl http://127.0.0.1:8000/api/realtime/510300
```

返回行情字段对象（由数据源标准化），如 `code, name, price, change_pct, volume, amount, high, low, open, prev_close, timestamp` 等。找不到时返回 `404`。

### `GET /api/history/{code}`

| 参数 | 类型 | 默认 | 约束 | 说明 |
| --- | --- | --- | --- | --- |
| `code` | path | — | — | ETF 代码，如 `510300` |
| `days` | query | `365` | 30 ~ 3650 | 回溯自然日数 |

```bash
curl "http://127.0.0.1:8000/api/history/510300?days=180"
```

```json
{
  "code": "510300",
  "count": 120,
  "data": [
    {"date": "2026-12-01", "open": 4.12, "high": 4.18, "low": 4.10,
     "close": 4.16, "volume": 12345678, "amount": 5.1e7,
     "ma5": 4.14, "ma20": 4.08, "rsi": 58.3}
  ]
}
```

### `GET /api/intraday/{code}`

| 参数 | 类型 | 默认 | 取值 | 说明 |
| --- | --- | --- | --- | --- |
| `code` | path | — | — | ETF 代码 |
| `period` | query | `5` | `1/5/15/30/60` | 分钟周期 |

返回 `{"code", "count", "data": [...]}`，`data` 元素含 `datetime`。数据源异常时返回 `500`。

### `GET /api/quotes`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `codes` | query | `510300,159915,588000` | 逗号分隔的多个代码 |

```json
{"codes": ["510300", "159915"], "data": [{"code": "510300", "...": "..."}]}
```

---

## 策略

### `POST /api/backtest`

请求体：

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `code` | string | 必填 | ETF 代码 |
| `strategy` | string | `ma_cross` | `buy_hold` / `ma_cross` / `rsi` |
| `days` | int | `365` | 回测区间（自然日） |

```bash
curl -X POST http://127.0.0.1:8000/api/backtest \
  -H "Content-Type: application/json" \
  -d '{"code":"510300","strategy":"ma_cross","days":365}'
```

响应：

```json
{
  "code": "510300",
  "strategy": "ma_cross",
  "total_return": 0.183,
  "sharpe": 1.42,
  "max_drawdown": -0.087,
  "volatility": 0.196,
  "win_rate": 0.54,
  "n_trades": 26,
  "final_net_worth": 118300.0,
  "net_curve": [100000, 100120, ...]
}
```

> `net_curve` 只返回最近 100 个点，避免响应过大。

### `POST /api/optimize`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `code` | string | 必填 | ETF 代码 |
| `strategy_type` | string | `rule` | `rule` / `grid` |
| `n_trials` | int | `30` | Optuna 试验次数 |
| `objective` | string | `sharpe` | 优化目标 |

```json
{
  "code": "510300",
  "strategy_type": "rule",
  "best_params": {"fast": 5, "slow": 20},
  "best_objective": 1.63,
  "n_trials": 30
}
```

---

## 模拟盘

组合文件落在 `PAPER_TRADING_DIR`（默认项目 `data/` 目录），初始资金 `PAPER_INITIAL_CAPITAL`（默认 100000）。

### `GET /api/paper/summary`

返回 `PaperTrader.get_portfolio_summary()` 的结果：总资产、现金、持仓市值、浮动盈亏、收益率等。

### `GET /api/paper/positions`

```json
{"positions": [{"code": "510300", "quantity": 1000, "cost": 4.05, "price": 4.16, "pnl": 110.0}]}
```

### `POST /api/paper/order`

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `code` | string | 是 | ETF 代码 |
| `direction` | string | 是 | `buy` / `sell` |
| `quantity` | int | 是 | 份数 |
| `price` | float | 否 | 不传则按最新价成交 |

下单失败返回 `400` 与原因（资金不足、持仓不足等）。

### `GET /api/paper/history`

```json
{"trades": [{"time": "2026-12-01T10:31:02", "code": "510300", "direction": "buy", "quantity": 1000, "price": 4.12}]}
```

---

## 交易通道

### `POST /api/broker/connect`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `broker_type` | string | `sim` | `sim` / `qmt` / `ptrade` |
| `account_id` | string | `""` | 资金账号 |

```json
{"success": true, "message": "模拟券商 连接成功"}
```

> 实盘通道需要本地终端（QMT / Ptrade）与 `BROKER_ALLOW_LIVE=true`，否则仅模拟通道可用。

---

## 组合

### `GET /api/portfolio/optimize`

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `codes` | query | `510300,510500,159915` | 至少 2 只 ETF |

取近 730 天收益序列，调用 `compare_optimization_methods`（均值-方差 / 风险平价 / Black-Litterman / 最大分散化）并返回各方法的权重与风险收益指标：

```json
{
  "codes": ["510300", "510500", "159915"],
  "methods": {
    "mean_variance": {"weights": {"510300": 0.4}, "return": 0.12, "volatility": 0.15, "sharpe": 0.8}
  }
}
```

---

## 健康检查

### `GET /api/health`

```json
{"status": "ok", "timestamp": "2026-12-03T11:20:00", "version": "2.0.0"}
```

---

## 客户端调用示例（Python）

```python
import requests

BASE = "http://127.0.0.1:8000"

quote = requests.get(f"{BASE}/api/realtime/510300").json()
hist = requests.get(f"{BASE}/api/history/510300", params={"days": 250}).json()
bt = requests.post(f"{BASE}/api/backtest", json={"code": "510300", "strategy": "ma_cross"}).json()
print(quote, hist["count"], bt["sharpe"])
```
