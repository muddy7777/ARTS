# 实验计划 v2.0—当前实现差距审计

日期：2026-07-20

## 权威基准

- 当前唯一实验计划：
  `/Users/fq/Documents/research/llm-adaptive-assessment-review/doc/innovation1_method_experiment_plan.md`
- 计划版本：v2.0，方法简称 CARS（Cost-Aware Relative-Reward Search）
- EQPR 论文：Cheng et al., *From Objectives to Questions: A Planning-based
  Framework for Educational Mathematical Question Generation*, ACL 2025
- EQPR 官方仓库：`doublecheng12/QuestionAgent`
- 本次审计的官方代码提交：
  `9b776c027295e4ff844255540dc17a56b6539d00`

## 总结

当前仓库实现的是“CAT v5 对简化本地 EQPR”的开发比较，不能直接回答
计划 v2.0 的 H1（相对打分）或 H2（成本感知选择），也不能称为官方 EQPR
忠实复现。

现有 CQ50 结果 `CAT=7.12, EQPR=7.14` 仅说明旧的单点绝对分搜索版本与
简化本地 EQPR 接近；它不构成 CARS 效果证据。

## 逐项差距

| 计划要求 | 当前状态 | 证据判断 |
|---|---|---|
| 官方 EQPR 状态 | 本地节点只保存结构化候选题 | 不一致。官方节点联合保存出题思路与题目 |
| 官方 EQPR 轨迹 Reflection | 本地只输入当前题和当前 Critic direction | 不一致。官方输入根到当前节点的完整轨迹 |
| 官方 EQPR 输出策略 | 本地全树直接取最高绝对分 | 不一致。论文/官方实现先选最高平均奖励路径，再在路径中选节点 |
| 官方参数 | 本地开发参数为迭代 2、深度 2 | 不一致。论文为迭代 4、最大深度 3、`c=2.5` |
| 相对节点价值 | 尚未进入 CAT 搜索 | 缺失；本轮新增独立 setwise 试验组件 |
| 融合确定性校验 | 已有 schema、文本重复、数值形式唯一性/答案一致性 | 部分实现；大量复杂题输出 abstain |
| 题面—形式一致性 | 只有单一生成形式表示 | 缺少独立二次解析与随机数值实例检验 |
| LLM 正确性回退 | 无独立回退验证器 | 缺失 |
| 成本感知选择 | 有路径 token 惩罚、动态停止 | 部分实现，但未做等总 token 的固定策略对照 |
| 独立审核 | 最终仍用同源 Qwen EQPR Critic | 不满足 v2.0 的信息隔离要求 |
| Structured Self-Refine | 已有类型化 Patch 线性基线 | 已实现基础版本，但尚未和树搜索做等预算比较 |
| 对抗集 | 仅 7 个基础确定性验证案例 | 覆盖不足，未达到计划中的明显/隐蔽错误矩阵 |

## 为什么先做奖励机制候选池试验

v2.0 的执行顺序要求先验证奖励和审核器，再投入搜索。为此先运行一个廉价
CQ10 候选池试验：

1. 每个契约固定 5 个已有候选：Direct、Structured Self-Refine、
   Best-of-N、简化本地 EQPR、CAT v5；
2. 单点绝对分选择复用已有 Qwen EQPR Critic 分数；
3. 同一候选池由 Qwen setwise 评价器乱序排序两次；首选不一致时增加一次；
4. 分别比较：
   - `setwise raw` vs `absolute raw`，隔离相对打分效应；
   - `setwise + deterministic fusion` vs
     `absolute + deterministic fusion`，在相同融合规则下比较；
5. 选择不一致时，由 DeepSeek 对两题进行双顺序盲法配对审核；
6. 全部 setwise 与独立审核 token 单独计入。

该试验只能判断“相对评价是否出现值得继续的选择信号”，不能证明完整 CARS
或树搜索有效。若相对选择没有独立审核优势，应按止损规则优先简化打分方案；
若有信号，再把相对价值接入官方对齐后的搜索。

## 已新增的可复查组件

- `src/cat_gap/relative_scoring.py`
- `tests/test_relative_scoring.py`
- `configs/cars_reward_pilot.yaml`
- `scripts/run_cars_reward_pilot.py`

离线状态：26 项测试通过；CQ10 的 10 个契约均能加载 5 个候选及其已有绝对
评分，共 50 个候选实例。

## EQPR 搜索状态的论文—代码核对结论

教育目标不是 MCTS 中被迭代改写的状态。论文将状态定义为当前版本的题目
`q_t`，将教育目标 `O` 作为固定条件传给 Reflection；官方主分支实现虽然把
节点字段命名为 `thought`，但这个字符串实际同时包含 `<thought>出题思路</thought>`
和 `<question>题目</question>`。每次 Reflection 也同时输出优化后的出题思路和
优化后的题目。

因此准确表述是：**EQPR 在固定教育目标约束下，联合搜索“出题思路 + 实际
题目”的版本轨迹**。不能表述为“只迭代教学目标”，也不宜简化为“只迭代
教学目标的抽象规划、最后才生成题目”。

## CQ10 相对奖励候选池预实验

固定候选池上的相对排序与单点绝对评分在 10 题中有 8 题选择不同。

- Qwen setwise 两次排序的首选一致率为 6/10；发生分歧的 4 题增加第三次排序。
- 双顺序成对盲审出现明显顺序偏差，不能作为主要结论。
- 改用 DeepSeek 对两个获选题分别进行单题盲审后，8 个分歧样本为：
  相对奖励 2 胜、绝对评分 0 胜、6 平，平均分差 `+0.375`。
- 单次 setwise 全集评分消耗 42,685 tokens，比 50 次单点评分的 60,027 tokens
  少 28.9%；但为处理排序不稳定而采用的重复共识协议消耗 100,331 tokens，
  比单点评分高 67.1%。
- 50 个候选中 49 个无确定性 hard failure；唯一 hard-failure 候选也未影响最终
  选择，因此本轮没有实际检验“相对奖励 + 确定性融合”的增益。

当前判断：相对奖励有初步正向质量信号，但尚未证明；重复排序协议的稳定性和
成本尚不满足计划要求。下一步应先扩大独立奖励验证样本并降低位置偏差，不能
直接据此宣称完整 CARS 优于 EQPR。

## 验证器与审核器 v2 先导结果

新增 18 个开发期先导案例（4 个正常、14 个错误、10 类错误）。在审核器可见
形式表示并被要求“先独立复算、后题面—形式对账”时：

- 确定性验证检出 `4/14`，误接收 `10/14`；
- DeepSeek 独立审核检出 `13/14`，误接收 `1/14`；
- 融合检出 `14/14`，4 个正常题均未误拒；
- 独立审核消耗 11,945 tokens / 18 calls。

两者呈现机制互补：确定性验证发现了 LLM 漏掉的 `1/2` 与 `0.5` 等价选项；
LLM 发现确定性数值求解无法覆盖的缺条件、单位、知识污染、认知层级和近重复。
但样本小且标签尚未经人工专家冻结，因此仅支持继续研究分级融合验证，不能据此
宣布 H5 正式成立。详细报告见 `reports/verifier_auditor_v2_pilot.md`。

## 父节点锚定相对奖励 CQ10 止损结果

实现独立实验变体 `cars_parent_anchored`，每次将父节点与新子节点放入一次
setwise 排序，以子节点相对父节点的名次变化作为边奖励。

在修复“最终选择重复惩罚已发生 token 成本”的实现错误后，v4 结果仍为：

- 独立单题盲审：本地受控 EQPR 10.0，父锚 CARS 9.8；
- 配对：CARS 0 胜、1 负、9 平；
- token：347,545 vs 269,705，CARS **增加 28.9%**；
- 调用：82 vs 100，CARS 减少 18%。

这说明 setwise 批量评价降低调用数，但完整候选集合使单次输入更长，未降低
token。更根本地，父锚局部奖励不具跨深度传递性：孙节点战胜较差父节点并不
表示它优于根节点或全局 incumbent。按计划止损规则，父锚路径奖励不应进入
50 题实验。详细报告见 `reports/cars_parent_anchor_cq10_pilot.md`。

## 全局 incumbent 止损结果

进一步实现 `cars_incumbent_anchored`：每轮新子节点直接挑战当前全局最佳题，
没有挑战者胜出则提前停止。CQ10 结果：

- 独立单题盲审：EQPR 10.0，incumbent CARS 9.9；
- 配对：CARS 0 胜、1 负、9 平；
- 成功结果 token：271,045 vs 269,705（CARS `+0.5%`）；
- 成功结果调用：76 vs 100（CARS `-24%`）；
- 计入一次损坏 JSON 和一次超时后的重试，CARS 实际 ledger 为 332,631
  tokens / 91 calls，token 相对 EQPR `+23.3%`。

全局 incumbent 修复了父锚的非传递问题，并显著降低调用数，但仍没有质量胜题，
也没有降低成功轨迹 token。当前树内相对奖励未通过止损门。综合结论见
`reports/experiment_plan_v2_exploration_conclusion.md`。
