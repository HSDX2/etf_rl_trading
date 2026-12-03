# Tasks

- [x] Task 1: 构建策略模板系统
  - [x] SubTask 1.1: 设计策略模板数据结构（模板ID、名称、描述、参数定义、代码模板、适用场景）
  - [x] SubTask 1.2: 实现 10+ 策略模板（MA金叉死叉、RSI超买超卖、MACD、布林带、双均线+成交量、动量突破、均值回归、网格交易、ETF轮动、ATR止损趋势跟踪）
  - [x] SubTask 1.3: 实现模板加载器和参数填充器
  - [x] SubTask 1.4: 编写单元测试验证每个模板可运行

- [x] Task 2: 实现 LLM 策略生成核心模块
  - [x] SubTask 2.1: 设计 LLM 调用接口（支持 OpenAI 兼容格式，可配置模型和 API Key）
  - [x] SubTask 2.2: 实现意图解析（从自然语言提取策略类型、参数、条件）
  - [x] SubTask 2.3: 实现模板匹配 + 参数填充逻辑
  - [x] SubTask 2.4: 实现策略代码生成函数（返回 PolicyFn 或策略配置）
  - [x] SubTask 2.5: 实现策略解释生成（自然语言说明策略逻辑）

- [x] Task 3: 实现策略自动验证器
  - [x] SubTask 3.1: 实现语法检查（AST parse + 基本语义检查）
  - [x] SubTask 3.2: 实现快速冒烟回测（用合成数据跑一次完整回测）
  - [x] SubTask 3.3: 实现自动修复机制（失败时将错误反馈给 LLM 重试，最多 3 次）
  - [x] SubTask 3.4: 实现验证结果封装（通过/失败/错误信息/建议）

- [x] Task 4: 实现多轮对话管理
  - [x] SubTask 4.1: 设计对话状态数据结构（当前策略、历史消息、参数变更记录）
  - [x] SubTask 4.2: 实现参数调整解析（如"把 RSI 改成 25/75"）
  - [x] SubTask 4.3: 实现条件增删解析（如"加上成交量过滤"）
  - [x] SubTask 4.4: 实现策略版本管理（每次修改生成新版本，可回退）

- [x] Task 5: Streamlit AI 策略生成界面
  - [x] SubTask 5.1: 在 dashboard.py 新增"AI 策略"Tab
  - [x] SubTask 5.2: 实现聊天式对话界面（输入框 + 消息气泡）
  - [x] SubTask 5.3: 实现策略代码展示（语法高亮 + 复制按钮）
  - [x] SubTask 5.4: 实现策略解释展示（结构化卡片）
  - [x] SubTask 5.5: 实现一键回测按钮 + 结果展示
  - [x] SubTask 5.6: 实现历史策略列表（侧边栏，可切换/删除）
  - [x] SubTask 5.7: 实现策略保存/加载（本地 JSON 文件）

- [x] Task 6: 配置与集成
  - [x] SubTask 6.1: 在 settings.py 中添加 LLM 配置项（API Key、模型、Base URL）
  - [x] SubTask 6.2: 在 .env.example 中添加 LLM 相关配置示例
  - [x] SubTask 6.3: 编写模块冒烟测试
  - [x] SubTask 6.4: 更新 requirements.txt（如需新增依赖）

# Task Dependencies
- Task 2 依赖 Task 1（需要模板系统作为生成基础）
- Task 3 依赖 Task 2（需要生成策略后才能验证）
- Task 4 依赖 Task 2（多轮对话基于生成能力）
- Task 5 依赖 Task 2、Task 3、Task 4（界面依赖所有核心功能）
- Task 6 与 Task 1 可并行
