# Implementation Status

更新日期：2026-07-19

## 已完成

- 冻结契约 JSON Schema v1.0 及规范化算术先导契约；
- 契约语义校验、唯一哈希和 acceptance policy 越权检查；
- 候选题、证据等级、三态验证结果、证据强度、成本与审核决定模型；
- 受限 AST 数值表达式求值，不执行模型产生的任意代码；
- Schema、答案唯一性、答案—形式表示一致性的确定性验证；
- 确定性 `abstain` 后的盲二次解析与独立 LLM 软验证回退；
- 候选级 setwise 缺陷反馈、每轮真随机匿名 ID、乱序复评与分歧加评；
- 不以总 Token 为硬上限的动态 PUCT 节点选择与连续无增益停止；
- 七维 0–4 冻结量表的盲推—对账终评，避免直接请求单一 0–10 总分；
- 未覆盖硬要求、软要求、预测测量属性与真实试测属性的显式 `abstain`；
- 缺陷到类型化 Patch 的映射和字段修改范围保护；
- Direct 与 Structured Self-Refine 基线接口；
- OpenAI-compatible JSON 客户端和 Token/调用/时延账本；
- 冻结对抗样例、审计汇总和 CLI；
- 21 个单元测试。
- 固定的 EduMath-CQ 10 题开发集、隔离 gold 文件和可恢复批量运行入口；
- 生成与反思默认使用阿里云百炼 `qwen3.5-122b-a10b`；独立验证与终评使用
  `qwen3.7-plus-2026-05-26`，两者均关闭思考模式。
- 关闭思考、4 worker 并行、断点续跑及生成配置哈希；
- CQ10 Direct 开发运行完成，结果见
  `reports/edumath_cq10_direct_development.md`。
- Plan-then-Generate、Structured Self-Refine、Best-of-3、开发版 EQPR 和
  CAT-Gap Repair Search 均完成 CQ10；
- 统一 EQPR Critic 评分与 Token 对比完成，见
  `reports/edumath_cq10_method_comparison.md`。
- CAT Compact Patch v2 完成 Token 优化与 CQ10 重跑，见
  `reports/cat_token_optimization.md`。
- CQ50 六方法生成与 300 项统一评分完成，见
  `reports/edumath_cq50_method_comparison.md`；
- 完成 CAT v2 方法偏移审计，并实现 Evidence-complete Patch v3：
  完整契约语义、联动 Patch、独立 LLM 硬要求回退、软证据 review、
  两轮无增益、词典序硬门控选择和三类预算检查，见
  `docs/CAT_METHOD_ALIGNMENT_V3.md`。
- CAT v3 CQ50 重测完成：平均分 6.64、硬门控通过率 82%、
  总 Token 464,620；相对 EQPR 节省 50.8% Token，但平均分低 0.50，
  未达到质量非劣目标，已按约定暂停，见
  `reports/edumath_cq50_cat_v3_retest.md`。
- CAT v4 已与 EQPR 复用根生成、树节点、UCT 路径选择、回传和基础
  EQPR Critic；仅保留证据门控、类型化 Patch、成本效用、动态停止和
  硬门控选择作为改进变量，见 `docs/EQPR_CAT_CONTROLLED_BOUNDARY.md`。
- Patch 触发条件已收紧为显式 `fail`；本地验证的 `abstain`
  不再被当作缺陷，也不会单独启动修复轮。
- CAT v5 取消硬门控作为搜索准入条件和 LLM 硬验证回退：每个节点均使用
  EQPR Critic，确定性 `fail` 作为奖励惩罚及 Patch 依据，`abstain` 对奖励
  中性；无明确 `fail` 时复用 EQPR 整题反思继续 MCTS。

## 2026-07-19 本地审计结果

- 对抗样例数：6；
- 错误样例检出率：1.0；
- 金标准误报率：0.0；
- 硬验证 abstain 率：0.2857；
- 当前结果只验证本地确定性管线，不构成验证器已经通过实验1门槛的证据。

## 尚未实现

- 题面到形式表示的独立二次解析与随机数值实例检验；
- 多维软质量向量、评价分歧与不确定性聚合；
- 盲属性推断和生成侧隔离的最终审核器；
- 父题—子题修改对及人工金标准；
- 数据许可、模板簇/题目家族切分与近重复索引；
- 自由 Self-Refine（按当前开发实验约定剔除）；
- 多维 Softmin、不确定性聚合与深度标度实验（CAT 已使用缺陷动作先验和
  成本感知利用值的 PUCT）。

## 必须在下一阶段冻结的决策

1. 搜索评价器、独立解析/审核器分别使用哪些异构模型；
2. 最终大规模实验是否加入 XES3G5M/Eedi，以及许可状态；
3. 首批确定性形式表示是否扩展到方程、概率与几何专用表示。
4. CQ50 契约的 `max_calls=4` 是否提高到至少 10，以允许深度 2、
   分支 2 的真实树搜索；若保持 4，则该条件只能称为动态线性修复。

以上决策会改变 API 成本、信息隔离条件、确定性验证覆盖率和主张范围，
不应由实现代码自行默认。
