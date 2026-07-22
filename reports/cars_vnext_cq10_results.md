# CARS vNext CQ10 架构优化实验

## Material Passport

- Experiment ID: `cars_vnext_cq10_v2`
- Status: COMPLETED
- Date: 2026-07-22
- Dataset: EduMath-CQ，冻结 CQ50 的前 10 道题
- Generation model: `qwen3.5-122b-a10b`，`enable_thinking=false`
- Final auditor: `qwen3.7-plus-2026-05-26`，`enable_thinking=false`
- Candidate method: `cars_incumbent_anchored`
- Frozen baseline: `outputs/cars_eqpr_cq50_final_v2/eqpr`
- Output: `outputs/cars_vnext_cq10_v2`

## 实现变更

1. 搜索期确定性验证为 `abstain` 时不再调用独立 LLM；只把本地证据交给 Setwise。最终独立终评不变。
2. 候选出现显式 `fail` 后，在进入搜索树和 Setwise 前执行原子化局部 Patch；复验仍失败则拒绝准入。
3. 多个同时失败项合并为一个 Patch 请求，允许需要联动的字段在一次调用中共同修改。
4. Patch 原样返回或修复不完整时，把剩余失败证据反馈给下一轮；最多执行配置规定的 2 轮。
5. Setwise 默认只执行一次；仅当首轮胜者自报置信度低于 0.8 时执行第二次，重复胜者分歧时才执行第三次。

## 正确性验证

- 单元测试：51/51 通过。
- 正式生成：10/10 完成，0 运行失败，0 本地 reject。
- 搜索树节点：40。
- fail 节点进入树：0。
- 即时 Patch：1 个候选、2 轮，复验成功后准入。
- Setwise 比较组：30；实际全部只执行 1 次。
- 搜索期独立 LLM 验证调用：0。

## 成本结果

| 方法 | Calls | Tokens | 相对 EQPR calls | 相对 EQPR tokens |
|---|---:|---:|---:|---:|
| 冻结 EQPR | 105 | 329,631 | — | — |
| 旧 CARS | 240 | 967,151 | +128.6% | +193.4% |
| CARS vNext | 91 | 420,941 | -13.3% | +27.7% |

相对旧 CARS，vNext 的 calls 下降 62.1%，tokens 下降 56.5%。相对 EQPR，vNext 调用次数已经更少，但由于 CARS 的完整轨迹和 Setwise 候选集合提示较长，tokens 仍高 27.7%。

## 最终质量与胜率

独立绝对终评在同一轮中重新评测冻结 EQPR 与 vNext CARS：

| 指标 | EQPR | CARS vNext |
|---|---:|---:|
| 平均分 | 8.7500 | 9.3125 |
| 中位数 | 9.75 | 9.75 |
| Hard errors | 1 | 0 |
| 总 tokens | 329,631 | 420,941 |
| 总 calls | 105 | 91 |

- 按绝对分数逐题比较：CARS 4 胜、EQPR 3 胜、3 平。
- 平均分差（CARS - EQPR）：+0.5625。
- Bootstrap 95% CI：[-0.825, 2.5375]。样本量只有 10，区间跨 0，不能宣称稳定显著优势。
- 盲化双顺序 pairwise：CARS 6 胜、EQPR 2 胜、2 平。
- Pairwise 全样本 win rate：60%；决胜局 win rate：75%。

EQPR 的均分受到一道硬错误题（1.125 分）明显影响，因此 pairwise 结果比单独比较均值更有解释力。

## 与旧 CARS 的架构消融

使用相同 10 道题的历史独立终评分数：

- 旧 CARS 均分：9.625。
- CARS vNext 均分：9.3125。
- vNext - 旧 CARS：-0.3125。
- 逐题：vNext 1 胜、2 负、7 平。

因此，本轮修改显著降低成本并消除了 fail 信息在树中的传播，但没有证明质量优于旧 CARS；当前观测是小幅退化。

## 低分题诊断

1. `edumath-cq-5ed5697c...`：6.75 分。二次不等式计算正确，但“销量单位为千辆、利润阈值为万元”的量级处理不严谨，情境失真。
2. `edumath-cq-6306a312...`：8.375 分。约数和题数学正确，但与合同中的“基本初等函数”教学目标错配。

两项均属于软语义质量问题，确定性验证无法识别。单次 Setwise 对胜者给出了足够高的自报置信度，因而没有触发复评，说明“只按自报置信度决定重复”不够可靠。

## 结论与下一步

本轮可保留的改动是：搜索期移除独立 LLM fallback、fail 即时 Patch 后准入、原子化多字段修复。自适应 Setwise 的方向正确，但触发条件需要改为风险条件，而不是只看模型自报置信度。建议下一轮在胜者反馈包含缺陷、目标对齐或单位/情境风险、或搜索过早出现 `no_novel_children` 时追加一次 Setwise；其余情况仍保持一次，从而避免恢复旧 CARS 的固定双评成本。
