# ETF 量化交易系统 · etf_rl_trading

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-1.37%2B-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-green">
</p>

面向 A 股 ETF 的一体化量化研究与交易系统：**行情数据 → 技术分析 → 因子库 → 策略生成 → 回测与寻优 → 风险管理 → 模拟 / 实盘交易 → 可视化驾驶舱**。

> ⚠️ 本项目仅用于量化研究与技术学习，**不构成任何投资建议**。实盘交易风险自负。

---

## ✨ 功能特性

| 领域 | 能力 |
| --- | --- |
| **行情数据** | Akshare（免 Token）/ Tushare 双数据源，Redis 缓存实时与历史行情，支持分钟级数据 |
| **技术分析** | K 线形态识别、多时间框架共振、资金流向评分、支撑/阻力位、ATR 风险计划、绩效日历、Brinson 归因、多标的相对强度、板块轮动热力图、ETF 折溢价套利 |
| **因子研究** | 动量 / 趋势 / 波动 / 量价 / 估值质量五类因子库，IC/IR 分析、因子预处理、多因子打分与选股、walk-forward 验证 |
| **策略体系** | 网格交易、ETF 轮动（因子打分 Top N）、7 个规则模板、强化学习（PPO / A2C）、自然语言生成策略 |
| **回测与寻优** | 基于 Gym 环境的统一回测器、多策略对比、Optuna 贝叶斯参数寻优、walk-forward 与显著性检验 |
| **风险管理** | ATR 动态止损止盈、凯利仓位、分批建仓、移动止损、VaR、压力测试、蒙特卡洛模拟、组合优化（均值-方差 / 风险平价 / Black-Litterman / 最大分散化） |
| **交易执行** | JSON 持久化模拟盘、券商适配层（模拟 / QMT / Ptrade）、风控闸门、信号执行器、多渠道消息推送（企业微信 / Server 酱 / Bark） |
| **展示层** | Streamlit 量化驾驶舱（多 Tab 交互）、FastAPI 后端（REST + OpenAPI 文档） |

---

## 🏗 系统架构

```
┌───────────────────────────────────────────────────────────┐
│  展示层   Streamlit 量化驾驶舱 (app/)                            │
├───────────────────────────────────────────────────────────┤
│  接口层   FastAPI REST 服务 (api/server.py)                  │
├───────────────────────────────────────────────────────────┤
│  业务层   strategies/  回测 · 网格 · 轮动 · 模板             │
│           agents/      Gym 环境 · RL 训练 · 策略适配          │
│           analysis/    技术分析 · 因子 · 风险 · AI 报告       │
│           trading/     模拟盘 · 券商适配 · 通知               │
├───────────────────────────────────────────────────────────┤
│  数据层   data/ETFDataProvider                              │
│           akshare / tushare  →  Redis 缓存                   │
└───────────────────────────────────────────────────────────┘
```

数据流：`数据源 → ETFDataProvider（缓存）→ 指标/因子 → 策略信号 → 回测/风控 → 交易执行 → 报告与可视化`。

---

## 📁 目录结构

```
etf_rl_trading/
├── main.py                     # 入口：数据管道自检（行情/历史 K 线/指标）
├── config/                     # 全局配置与日志
│   ├── settings.py             #   环境变量 → Settings 单例
│   └── logging_setup.py        #   统一日志格式与轮转
├── data/
│   └── data_loader.py          # ETFDataProvider：双数据源 + Redis 缓存
├── agents/                     # 强化学习
│   ├── env.py                  #   ETFTradingEnv（Gymnasium 接口）
│   └── model.py                #   PPO/A2C 训练、加载、rl_policy 适配
├── strategies/                 # 策略与回测
│   ├── backtest.py             #   env-backtester 与策略对比
│   ├── grid.py                 #   网格交易
│   ├── rotation.py             #   轮动引擎（打分/择时/组合/检验）
│   └── templates/              #   可参数化策略模板（规则/网格/轮动）
├── analysis/                   # 分析层
│   ├── patterns.py             #   K 线形态
│   ├── multi_timeframe.py      #   多周期共振
│   ├── fund_flow.py            #   资金流与情绪评分
│   ├── support_resistance.py   #   支撑/阻力
│   ├── risk_manager.py         #   风险计划 / VaR / 压力测试
│   ├── performance.py          #   绩效日历
│   ├── attribution.py          #   Brinson 归因
│   ├── comparative.py          #   多标的对比与 RS
│   ├── portfolio.py            #   组合优化器
│   ├── arbitrage.py            #   折溢价套利
│   ├── sector_heatmap.py       #   板块轮动热力图
│   ├── alerts.py               #   条件预警
│   ├── strategy_optimizer.py   #   Optuna 参数寻优
│   ├── factor_analysis.py      #   IC / IR 因子有效性
│   ├── multi_factor_selection.py # 多因子选股
│   ├── ai_report.py            #   AI 结构化分析报告
│   ├── ai_strategy_generator.py#   自然语言策略生成
│   └── factors/                #   因子库（基础 / 引擎 / 指标 / 各类因子）
├── trading/                    # 交易层
│   ├── paper.py                #   模拟盘（JSON 持久化）
│   ├── broker.py               #   券商抽象层 + 风控闸门
│   └── notifications.py        #   企业微信 / Server 酱 / Bark
├── api/
│   └── server.py               # FastAPI 服务（见 docs/API.md）
├── app/                        # Streamlit 驾驶舱
│   ├── dashboard.py            #   主界面与各 Tab
│   ├── tabs_ai_strategy.py     #   AI 策略 Tab
│   └── tabs_factor.py          #   因子分析 Tab
├── docs/                       # 项目文档
├── screenshots/                # 界面截图
├── requirements.txt            # 主依赖
├── requirements-rl.txt         # 强化学习可选依赖
└── .env.example                # 配置模板
```

---

## 🚀 快速开始

### 1. 环境要求

- Python **3.10+**（使用了 `dataclass`、`from __future__ import annotations` 等特性）
- Redis（可选，用于行情缓存；不装则自动降级为直连）

### 2. 安装

```bash
git clone https://github.com/HSDX2/etf_rl_trading.git
cd etf_rl_trading

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
# 需要训练 RL 策略时额外安装
pip install -r requirements-rl.txt
```

### 3. 配置

```bash
# Windows
copy .env.example .env
# macOS / Linux
cp .env.example .env
```

最小可用配置（全部有默认值，可直接跑）：

```ini
DATA_SOURCE=akshare          # akshare 免 Token；tushare 需填 TUSHARE_TOKEN
REDIS_URL=redis://localhost:6379/0
DEFAULT_ETF_CODE=510300      # 沪深300ETF
```

完整配置项见 **[docs/CONFIG.md](docs/CONFIG.md)**。

### 4. 运行

```bash
# ① 数据管道自检：拉取行情、历史 K 线、计算指标
python main.py

# ② Streamlit 量化驾驶舱
streamlit run app/dashboard.py

# ③ FastAPI 后端（默认 http://127.0.0.1:8000，交互文档 /docs）
python -m api.server
```

### 5. 移动端（独立项目）

移动端是一个**完全独立的 Flutter 项目**，不依赖本仓库的代码、服务或数据目录，单独维护与发布：

**[HSDX2/etf_quant_mobile](https://github.com/HSDX2/etf_quant_mobile)**（MIT 许可）

---

## 🖼 界面预览

| 总览 | 技术分析 |
| --- | --- |
| ![总览](screenshots/page_overview.png) | ![技术分析](screenshots/page_3_technical.png) |

| AI 报告 | 回测 |
| --- | --- |
| ![AI 报告](screenshots/page_4_ai_report.png) | ![回测](screenshots/page_5_backtest.png) |

---

## 🧩 核心模块

| 模块 | 关键入口 | 说明 |
| --- | --- | --- |
| 数据 | `data.ETFDataProvider` | `get_realtime_quote` / 历史 K 线 / 分钟数据；Redis 缓存可配 TTL |
| 回测 | `strategies.backtest.run_backtest` | 任意 `obs -> action` 策略函数在 Gym 环境中跑完整 episode |
| 网格 | `strategies.grid.run_grid_backtest` | 支撑阻力自动布网，支持手续费与资金约束 |
| 轮动 | `strategies.rotation.run_rotation_backtest` | 因子打分选 Top N，支持调仓频率、权重优化、walk-forward |
| RL | `agents.model.train_agent` | PPO / A2C 训练，`rl_policy` 可直接接入回测器 |
| 组合 | `analysis.portfolio` | 四种优化器 + 方法对比 |
| 风控 | `analysis.risk_manager.risk_plan` | 止损 / 止盈 / 仓位一体化输出 |
| 交易 | `trading.paper.PaperTrader` | 模拟盘下单、持仓、历史与绩效 |
| 券商 | `trading.broker.create_broker` | Sim / QMT / Ptrade 适配，`RiskGate` 拦截超限订单 |
| 通知 | `trading.notifications.NotificationManager` | 企业微信 Webhook、Server 酱、Bark |
| AI | `analysis.ai_strategy_generator` | OpenAI 兼容 LLM，自然语言 → 策略 → 验证 → 回测 |

---

## 📈 策略体系

| 类型 | 入口 | 适用场景 |
| --- | --- | --- |
| 规则策略 | `strategies/templates/rule_templates.py` | MA 交叉、RSI、布林带等 7 个经典模板 |
| 网格交易 | `strategies/grid.py` | 震荡市高抛低吸，按支撑阻力自动布网 |
| 轮动策略 | `strategies/rotation.py` | 多 ETF 因子打分轮动，定期调仓 |
| 强化学习 | `agents/model.py` | PPO / A2C 端到端学习仓位决策 |
| 自然语言 | `analysis/ai_strategy_generator.py` | LLM 生成策略配置并自动校验回测 |

所有策略统一到 `PolicyFn = Callable[[np.ndarray], int]` 或模板配置，可共用同一套回测与风控管线。

---

## 📚 文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 分层架构、数据流、扩展点、设计取舍 |
| [docs/API.md](docs/API.md) | FastAPI 全部端点、请求/响应示例 |
| [docs/CONFIG.md](docs/CONFIG.md) | 全部环境变量与默认值 |

---

## ⚠️ 免责声明

1. 本项目为个人量化研究项目，代码与文档仅用于技术交流与学习。
2. 所有策略、回测结果、AI 生成的建议均**不构成投资建议**；历史回测不代表未来收益。
3. 涉及券商实盘接口（QMT / Ptrade）时，请自行确认账户权限与合规要求，默认 `BROKER_ALLOW_LIVE=false`，需显式开启。
4. 行情数据来自第三方公开接口（Akshare / Tushare / 东方财富 / 新浪财经），其准确性、可用性与频率限制由数据源决定。

## 📄 许可

本项目基于 [MIT License](LICENSE) 开源，© 2026 etf_rl_trading contributors。

可自由使用、修改、分发（含商业用途），保留版权声明与许可声明即可。

> 移动端为独立项目，采用同一 MIT 许可：[HSDX2/etf_quant_mobile](https://github.com/HSDX2/etf_quant_mobile)。
