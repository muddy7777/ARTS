from __future__ import annotations

import json

from .diagnosis import PatchRequest
from .models import CandidateItem, GapContract, VerificationReport


def direct_generation_messages(contract: GapContract, item_id: str) -> list[dict[str, str]]:
    system = (
        "你是教育测量题目生成器。严格依据契约生成一道候选题。"
        "不要声称文本预测等于真实测量参数。只输出合法 JSON object。"
    )
    user = f"""
候选题 id: {item_id}
需求契约:
{json.dumps(contract.to_dict(), ensure_ascii=False, indent=2)}

输出字段必须是：
{{
  "id": "{item_id}",
  "contract_id": "{contract.id}",
  "stem": "题干",
  "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
  "answer": "A-D之一",
  "rationale": "解析",
  "formal_representation": {{
    "kind": "numeric_expression；若当前题无法安全表示为数值计算则填unsupported",
    "expression": "numeric_expression时，只含数值、变量及+-*/**；否则为空字符串",
    "symbols": {{"变量名": 数值}},
    "tolerance": 1e-9
  }},
  "declared_attributes": {{"knowledge": [], "difficulty_proxy": ""}},
  "metadata": {{
    "thought": "说明如何把教育目标转化为该题的出题思路；它与实际题目共同构成搜索状态"
  }}
}}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def structured_patch_messages(
    contract: GapContract,
    item: CandidateItem,
    report: VerificationReport,
    patch: PatchRequest,
) -> list[dict[str, str]]:
    system = (
        "你是受约束的候选题局部修复器。只能修改 allowed_fields，"
        "必须原样保留 protected_fields。只输出完整、合法的候选题 JSON object。"
    )
    user = f"""
契约:
{json.dumps(contract.to_dict(), ensure_ascii=False, indent=2)}

当前候选题:
{json.dumps(item.to_dict(), ensure_ascii=False, indent=2)}

验证报告:
{json.dumps(report.to_dict(), ensure_ascii=False, indent=2)}

Patch:
{json.dumps({
    "patch_type": patch.patch_type.value,
    "target_codes": patch.target_codes,
    "allowed_fields": patch.allowed_fields,
    "protected_fields": patch.protected_fields,
}, ensure_ascii=False, indent=2)}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
