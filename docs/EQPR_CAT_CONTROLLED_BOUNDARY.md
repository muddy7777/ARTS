# EQPR—CAT 受控实现边界（v5）

日期：2026-07-19

## 目的

CAT v5 以开发版 EQPR 为对照。除预先声明的 CAT 改进机制外，两种方法必须
复用同一实现，避免把提示词删减、搜索拓扑变化或未声明的启发式误当成方法收益。

## 强制共享部分

| 环节 | 共享实现 | 一致性要求 |
|---|---|---|
| 根候选生成 | `generate_search_root()` | 完全相同的 `direct_generation_messages()` |
| 树节点状态 | `SearchNode` | 相同的父子关系、深度、访问次数和值累计字段 |
| 路径选择 | `select_search_path()` | 相同的树遍历实现；CAT 只覆盖已声明的 PUCT 探索项 |
| 奖励回传 | `backpropagate_search_reward()` | 沿同一路径更新 visits 与 value_sum |
| 基础软质量评价 | `score_with_eqpr_critic()` | 每个节点都使用完全相同的 EQPR Critic prompt |
| 无明确验证失败时的扩展 | `eqpr_reflection_messages()` | 使用与 EQPR 完全相同的整题反思动作 |
| 运行参数 | 配置文件 | `iterations=2`、深度 2、分支宽度 2、探索系数 2.5 |
| 外部最终评分 | `scoring.protocol=eqpr_critic` | 所有方法继续使用同一评分器 |

`tests/test_experimental_methods.py` 包含回归测试，直接比较 EQPR 与 CAT 的
根生成及基础 Critic 消息是否逐字相同。

## 只允许 CAT 改变的部分

1. **确定性验证奖励**：对能够可靠执行的结构、重复选项、唯一答案和答案一致性
   检查记录 `pass/fail`；无法执行时的 `abstain` 对搜索奖励计零，不作门控，
   也不调用 LLM 冒充确定性验证。
2. **失败驱动 Patch**：只有明确 `fail` 才把 EQPR 整题反思替换为类型化局部
   Patch；完整契约语义保留，未修改字段由程序合并。没有 `fail` 时继续使用
   EQPR 原反思动作，保证 MCTS 不会失活。
3. **Critic—验证—成本融合 PUCT**：节点质量奖励为
   `EQPR Critic分 - 4 × 明确确定性失败数`，搜索效用再减去路径 Token 成本；
   `abstain` 不加分也不扣分。探索项在 Patch 分支使用缺陷—动作映射先验。
4. **动态停止与预算**：质量阈值、语义去重、连续无效修复、Token/调用/时延
   预算可以提前停止搜索。
5. **最终选择**：直接比较融合搜索效用，不再先按 `gate_passed` 过滤候选。
   确定性失败通过奖励惩罚影响排序，而不是成为一票否决。

以上五项就是 CAT 相对 EQPR 的改进变量。根提示词压缩、另写搜索路径算法、
取消回传或改变基础 Critic 均不在允许范围内。

## 配置与结果隔离

- `edumath_cq50_cat_v3.yaml` 保留历史 v3 参数和结果来源标记；当前代码已经
  升级为 v5，精确复现 v3 还需要对应的历史代码版本，不能只靠该配置。
- 当前 CAT 配置使用 `critic_verification_fusion_v5` 协议。
- runner protocol version 已提升到 5，`--resume` 不会误用旧协议输出。

本次只完成实现对齐和离线验证，未调用任何模型 API。v5 的效果和 Token
非劣性必须由新的冻结实验结果决定，不能从代码结构直接推出。
