# CAT-Gap Repair Search

面向 CAT 题库结构化缺口的需求驱动、成本感知候选题生成实验。

## 研究边界

- 输入：冻结的结构化缺口需求契约。
- 输出：候选题、预测测量属性、验证证据、修复轨迹、成本记录与独立审核决定。
- 硬保证仅覆盖可机器验证属性；真实难度、区分度和信息量必须经试测确认。
- 树搜索是待验证机制。若等预算下不优于 Structured Self-Refine，则按止损规则改用动态迭代修复。

## 实验顺序

1. 实验 0：数据、契约与 EQPR 复现审计。
2. 实验 1：冻结对抗集上的验证器与审核器有效性。
3. 实验 3：深度标度及等 Token 预算下对比 Structured Self-Refine。
4. 实验 2：通过搜索价值门槛后再运行完整等预算主实验。
5. 实验 4：跨需求类型、人工盲评与分层消融。

## 目录

- `configs/`：冻结配置、预算和模型设置。
- `data/`：数据清单、契约、对抗集及数据版本记录。
- `docs/`：设计说明、协议和决策记录。
- `outputs/`：可再生成的运行输出，不提交大文件。
- `reports/`：审计与实验结果报告。
- `scripts/`：数据处理和实验入口。
- `src/`：方法、基线、验证器和审核器实现。
- `tests/`：单元测试及冻结验证样例。

当前执行基准：
`../llm-adaptive-assessment-review/doc/innovation1_method_experiment_plan.md`

## 本地运行

EduMath-CQ 原始题目、由题库生成的 contracts/gold 文件和实验输出均保留在本地，不纳入 Git 存档。运行正式配置前，需要按配置中的路径准备获授权的数据文件；仓库只保存方法代码、测试样例、正式实验配置和必要的数据 ID 清单。

```bash
python3 -m pytest -q

PYTHONPATH=src python3 -m cat_gap.cli validate-contract \
  --contract data/contracts/pilot_arithmetic_001.json

PYTHONPATH=src python3 -m cat_gap.cli audit-adversarial \
  --contract data/contracts/pilot_arithmetic_001.json \
  --cases data/adversarial/verifier_cases_v1.jsonl \
  --output-dir outputs/verifier_audit_v1
```

真实模型运行只从环境变量读取密钥。示例配置默认读取
`DEEPSEEK_API_KEY`，仓库内不得保存密钥。

```bash
PYTHONPATH=src python3 -m cat_gap.cli run-baseline \
  --config configs/pilot.yaml \
  --method direct \
  --item-id pilot-arithmetic-001-direct-seed42
```

当前实现状态和待冻结决策见 `docs/IMPLEMENTATION_STATUS.md`。

## EduMath-CQ 开发集

CQ10 和 CQ50 都是开发测试集，不用于最终大规模方法比较。生成侧只读取契约，
原题、答案和解析存放在独立 gold 文件中。

```bash
python3 scripts/prepare_edumath_cq10.py

PYTHONPATH=src python3 -m cat_gap.cli run-development \
  --config configs/edumath_cq10.yaml \
  --method direct \
  --limit 10 \
  --workers 4 \
  --resume
```

默认生成模型为阿里云百炼 `qwen3.5-397b-a17b`，关闭思考模式并使用
4 个并发 worker。`--resume` 会复用已经
写入 `outputs/` 的成功结果，API 中断后无需重新生成已完成题目。

统一 EQPR Critic 评分：

```bash
PYTHONPATH=src python3 -m cat_gap.cli score-development \
  --config configs/edumath_cq10.yaml \
  --methods direct plan_then_generate structured_self_refine \
    best_of_n eqpr cat_gap_repair_search \
  --workers 4 \
  --resume
```

开发对比报告保留在本地 `reports/` 目录，不纳入代码存档。

扩大后的 CQ50 运行使用冻结配置 `configs/edumath_cq50.yaml`：

```bash
PYTHONPATH=src python3 -m cat_gap.cli run-development \
  --config configs/edumath_cq50.yaml \
  --method cat_gap_repair_search \
  --limit 50 \
  --workers 4 \
  --resume

PYTHONPATH=src python3 -m cat_gap.cli score-development \
  --config configs/edumath_cq50.yaml \
  --methods direct plan_then_generate structured_self_refine \
    best_of_n eqpr cat_gap_repair_search \
  --workers 4 \
  --resume

python3 scripts/analyze_cq50_results.py
```

CQ50 完整对比与 CAT 失效机制分析报告保留在本地 `reports/` 目录，不纳入代码存档。
