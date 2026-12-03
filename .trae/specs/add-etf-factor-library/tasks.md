# Tasks

- [x] Task 1: 构建因子库基础框架
  - [x] SubTask 1.1: 设计因子基类（FactorBase），定义统一接口：计算、元数据、名称、类别
  - [x] SubTask 1.2: 设计因子注册机制（装饰器注册，自动发现所有因子）
  - [x] SubTask 1.3: 实现因子批量计算引擎（输入 ETF 列表 + 因子列表 → 因子矩阵）
  - [x] SubTask 1.4: 实现因子预处理工具（标准化 Z-Score/Rank、Winsorize 缩尾、缺失值处理）
  - [x] SubTask 1.5: 实现因子中性化工具（市值中性、行业中性，使用滞后数据避免未来函数）

- [x] Task 2: 实现动量类因子（10+）
  - [x] SubTask 2.1: 近 N 日收益率因子（5/10/20/60/120/250日）
  - [x] SubTask 2.2: 动量加速度因子（收益率变化率）
  - [x] SubTask 2.3: 相对强弱 RS 因子（相对沪深300的超额收益）
  - [x] SubTask 2.4: 动量稳定性因子（收益/波动率）
  - [x] SubTask 2.5: 52周新高距离因子
  - [x] SubTask 2.6: 均线偏离度因子（MA5/MA20/MA60 偏离率）
  - [x] SubTask 2.7: 编写单元测试验证每个因子计算正确

- [x] Task 3: 实现波动率类因子（8+）
  - [x] SubTask 3.1: 近 N 日波动率因子（标准差，5/10/20/60日）
  - [x] SubTask 3.2: ATR 百分比因子（ATR/收盘价）
  - [x] SubTask 3.3: 下行波动率因子
  - [x] SubTask 3.4: 最大回撤因子（近 N 日）
  - [x] SubTask 3.5: 波动率变化率因子
  - [x] SubTask 3.6: 真实波幅均值因子
  - [x] SubTask 3.7: 编写单元测试验证每个因子计算正确

- [x] Task 4: 实现成交量/资金流类因子（10+）
  - [x] SubTask 4.1: 成交量均线比因子（量比）
  - [x] SubTask 4.2: 量价相关性因子
  - [x] SubTask 4.3: OBV 趋势因子（OBV 斜率）
  - [x] SubTask 4.4: CMF 资金流量因子
  - [x] SubTask 4.5: 威廉累积派发因子
  - [x] SubTask 4.6: 成交量 Z-Score 因子
  - [x] SubTask 4.7: 资金流向评分因子（复用 fund_flow 模块）
  - [x] SubTask 4.8: 编写单元测试验证每个因子计算正确

- [x] Task 5: 实现趋势类因子（8+）
  - [x] SubTask 5.1: MACD 柱状图因子
  - [x] SubTask 5.2: RSI 因子（复用已有 RSI 计算）
  - [x] SubTask 5.3: 布林带位置因子（%b）
  - [x] SubTask 5.4: ADX 趋势强度因子
  - [x] SubTask 5.5: CCI 顺势指标因子
  - [x] SubTask 5.6: 均线排列评分因子（多头/空头排列程度）
  - [x] SubTask 5.7: 趋势持续天数因子
  - [x] SubTask 5.8: 编写单元测试验证每个因子计算正确

- [x] Task 6: 实现估值类和质量类因子（10+）
  - [x] SubTask 6.1: PE 估值分位因子（基于 ETF 持仓 PE 聚合）
  - [x] SubTask 6.2: PB 估值分位因子
  - [x] SubTask 6.3: 股息率因子
  - [x] SubTask 6.4: 估值历史分位因子
  - [x] SubTask 6.5: 持仓 ROE 均值因子
  - [x] SubTask 6.6: 持仓营收增长率因子
  - [x] SubTask 6.7: 持仓质量评分因子
  - [x] SubTask 6.8: 编写单元测试（数据不可用时优雅降级）

- [x] Task 7: 实现因子分析模块
  - [x] SubTask 7.1: 实现 IC 计算函数（Pearson/Spearman 相关系数）
  - [x] SubTask 7.2: 实现 IR 计算（IC 均值 / IC 标准差）
  - [x] SubTask 7.3: 实现 IC 时序分析（IC 均值、IC 胜率、IC 衰减）
  - [x] SubTask 7.4: 实现分层回测（按因子值分组，等权组合回测）
  - [x] SubTask 7.5: 实现因子相关性矩阵计算
  - [x] SubTask 7.6: 实现多空组合收益计算
  - [x] SubTask 7.7: 编写单元测试

- [x] Task 8: 实现多因子选股模块
  - [x] SubTask 8.1: 实现多因子打分函数（因子加权求和）
  - [x] SubTask 8.2: 支持三种加权方式：等权、自定义权重、风险平价
  - [x] SubTask 8.3: 实现 ETF 排名和 Top N 选择
  - [x] SubTask 8.4: 实现因子得分雷达图数据准备
  - [x] SubTask 8.5: 实现因子选股回测（定期调仓 + 因子排序）
  - [x] SubTask 8.6: 实现 Walk-Forward 滚动验证
  - [x] SubTask 8.7: 编写单元测试

- [x] Task 9: Streamlit 因子分析界面
  - [x] SubTask 9.1: 在 dashboard.py 新增"因子分析"Tab（含 3 个子页面）
  - [x] SubTask 9.2: 因子库浏览页面（分类列表 + 因子详情 + 历史走势）
  - [x] SubTask 9.3: 因子分析页面（IC/IR 分析 + 分层回测 + 相关性热力图）
  - [x] SubTask 9.4: 多因子选股页面（因子选择 + 权重配置 + ETF 排名 + 雷达图）
  - [x] SubTask 9.5: 选股策略回测结果展示（净值曲线 + 指标对比 + 持仓明细）
  - [x] SubTask 9.6: 编写界面冒烟测试

- [x] Task 10: 配置与集成
  - [x] SubTask 10.1: 在 settings.py 中添加因子相关配置（默认因子池、缓存设置）
  - [x] SubTask 10.2: 编写模块整体冒烟测试
  - [x] SubTask 10.3: 更新 requirements.txt（如需新增依赖）
  - [x] SubTask 10.4: 编写使用文档（docstring 形式）

# Task Dependencies
- Task 2-6 依赖 Task 1（所有因子基于基础框架）
- Task 2-6 之间可并行开发
- Task 7 依赖 Task 2-6（需要因子计算能力）
- Task 8 依赖 Task 1 和 Task 7（需要因子计算 + 分析基础）
- Task 9 依赖 Task 7 和 Task 8（界面依赖分析和选股功能）
- Task 10 与 Task 1 可并行
