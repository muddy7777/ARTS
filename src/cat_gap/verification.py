from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from typing import Any, Callable

from .models import (
    CandidateItem,
    EvidenceLevel,
    EvidenceStrength,
    FindingStatus,
    GapContract,
    Requirement,
    VerificationFinding,
    VerificationReport,
)


class UnsafeExpression(ValueError):
    pass


_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def verify_candidate(item: CandidateItem, contract: GapContract) -> VerificationReport:
    requirement_map = {requirement.id: requirement for requirement in contract.requirements}
    findings = [
        _verify_schema(item, contract, requirement_map.get("schema")),
        _verify_unique_answer(item, contract, requirement_map.get("unique_answer")),
        _verify_answer_consistency(
            item, contract, requirement_map.get("answer_consistency")
        ),
    ]
    covered = {finding.requirement_id for finding in findings}
    for requirement in contract.requirements:
        if requirement.id not in covered:
            findings.append(_unresolved_requirement(requirement))
    path = _verification_path(findings)
    return VerificationReport(
        item_id=item.id,
        contract_id=contract.id,
        findings=findings,
        verification_path=path,
    )


def _verify_schema(
    item: CandidateItem,
    contract: GapContract,
    requirement: Requirement | None,
) -> VerificationFinding:
    requirement = requirement or _implicit_hard_requirement(
        "schema", "候选题字段和题型结构合法"
    )
    expected_labels = ["A", "B", "C", "D"] if contract.item_format == "mcq-4" else []
    actual_labels = sorted(item.options)
    required_text = {
        "id": item.id,
        "contract_id": item.contract_id,
        "stem": item.stem,
        "answer": item.answer,
        "rationale": item.rationale,
    }
    missing = [name for name, value in required_text.items() if not str(value).strip()]
    errors: list[str] = []
    if item.contract_id != contract.id:
        errors.append("contract_id_mismatch")
    if expected_labels and actual_labels != expected_labels:
        errors.append("invalid_option_labels")
    if expected_labels and item.answer not in item.options:
        errors.append("answer_not_in_options")
    if missing:
        errors.append("missing_required_text")
    return _hard_finding(
        code="schema",
        requirement=requirement,
        passed=not errors,
        message="候选题结构合法" if not errors else "候选题结构不合法",
        location="item",
        evidence={
            "errors": errors,
            "missing_fields": missing,
            "expected_option_labels": expected_labels,
            "actual_option_labels": actual_labels,
        },
    )


def _verify_unique_answer(
    item: CandidateItem,
    contract: GapContract,
    requirement: Requirement | None,
) -> VerificationFinding:
    requirement = requirement or _implicit_hard_requirement(
        "unique_answer", "候选题只有一个正确答案"
    )
    if not bool(contract.answer_contract.get("unique", False)):
        return _hard_finding(
            code="unique_answer",
            requirement=requirement,
            passed=True,
            message="契约不要求唯一答案",
            location="answer_contract.unique",
            evidence={"required": False},
        )
    duplicate_values = [
        value
        for value, count in Counter(_normalize(value) for value in item.options.values()).items()
        if value and count > 1
    ]
    if duplicate_values:
        return _hard_finding(
            code="unique_answer",
            requirement=requirement,
            passed=False,
            message="选项中存在等文本重复值，无法保证答案唯一",
            location="options",
            evidence={"duplicate_normalized_values": duplicate_values},
        )
    result = _solve_formal(item)
    if result["status"] == "abstain":
        return VerificationFinding(
            code="unique_answer",
            requirement_id=requirement.id,
            evidence_level=requirement.evidence_level,
            status=FindingStatus.ABSTAIN,
            evidence_strength=EvidenceStrength.ABSTAIN,
            message=str(result["message"]),
            location="formal_representation",
            evidence=result,
        )
    correct_labels = result["correct_labels"]
    return _hard_finding(
        code="unique_answer",
        requirement=requirement,
        passed=len(correct_labels) == 1,
        message=(
            "形式求解得到唯一正确选项"
            if len(correct_labels) == 1
            else "形式求解未得到唯一正确选项"
        ),
        location="options",
        evidence=result,
    )


def _verify_answer_consistency(
    item: CandidateItem,
    contract: GapContract,
    requirement: Requirement | None,
) -> VerificationFinding:
    requirement = requirement or _implicit_hard_requirement(
        "answer_consistency", "声明答案与形式求解结果一致"
    )
    result = _solve_formal(item)
    if result["status"] == "abstain":
        return VerificationFinding(
            code="answer_consistency",
            requirement_id=requirement.id,
            evidence_level=requirement.evidence_level,
            status=FindingStatus.ABSTAIN,
            evidence_strength=EvidenceStrength.ABSTAIN,
            message=str(result["message"]),
            location="formal_representation",
            evidence=result,
        )
    correct_labels = result["correct_labels"]
    passed = correct_labels == [item.answer]
    return _hard_finding(
        code="answer_consistency",
        requirement=requirement,
        passed=passed,
        message=(
            "声明答案与形式求解一致" if passed else "声明答案与形式求解结果不一致"
        ),
        location="answer",
        evidence={**result, "declared_answer": item.answer},
    )


def _solve_formal(item: CandidateItem) -> dict[str, Any]:
    formal = item.formal_representation
    if formal is None:
        return {
            "status": "abstain",
            "message": "缺少机器可校验形式表示",
            "correct_labels": [],
        }
    if formal.kind != "numeric_expression":
        return {
            "status": "abstain",
            "message": f"暂不支持形式表示类型: {formal.kind}",
            "kind": formal.kind,
            "correct_labels": [],
        }
    try:
        expected = safe_numeric_eval(formal.expression, formal.symbols)
    except (UnsafeExpression, ArithmeticError, ValueError) as exc:
        return {
            "status": "abstain",
            "message": f"形式表达式无法安全求值: {exc}",
            "kind": formal.kind,
            "correct_labels": [],
        }
    correct_labels: list[str] = []
    unparsable_options: list[str] = []
    option_tolerances: dict[str, float] = {}
    for label, option in sorted(item.options.items()):
        try:
            value = safe_numeric_eval(option, {})
        except (UnsafeExpression, ArithmeticError, ValueError):
            unparsable_options.append(label)
            continue
        tolerance = max(
            formal.tolerance, _display_rounding_tolerance(option)
        )
        option_tolerances[label] = tolerance
        if math.isclose(
            value,
            expected,
            rel_tol=formal.tolerance,
            abs_tol=tolerance,
        ):
            correct_labels.append(label)
    if unparsable_options:
        return {
            "status": "abstain",
            "message": "至少一个选项不是受支持的数值表达式",
            "kind": formal.kind,
            "expected_value": expected,
            "unparsable_options": unparsable_options,
            "correct_labels": correct_labels,
            "option_tolerances": option_tolerances,
        }
    return {
        "status": "pass",
        "message": "确定性数值表达式求值完成",
        "kind": formal.kind,
        "expected_value": expected,
        "correct_labels": correct_labels,
        "option_tolerances": option_tolerances,
    }


def _display_rounding_tolerance(option: str) -> float:
    """Return half a unit in the last explicitly displayed decimal place."""

    value = option.strip()
    if not re.fullmatch(r"[+-]?(?:\d+\.\d+|\d+\.)", value):
        return 0.0
    decimal_places = len(value.split(".", 1)[1])
    return 0.5 * 10 ** (-decimal_places)


def safe_numeric_eval(expression: str, symbols: dict[str, Any] | Any) -> float:
    if not expression.strip():
        raise UnsafeExpression("empty expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpression("invalid syntax") from exc
    try:
        symbol_values = {
            str(name): float(value) for name, value in dict(symbols).items()
        }
    except (TypeError, ValueError) as exc:
        raise UnsafeExpression("symbol values must be numeric scalars") from exc

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in symbol_values:
            return symbol_values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise UnsafeExpression("exponent too large")
            return float(_BINARY_OPERATORS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return float(_UNARY_OPERATORS[type(node.op)](evaluate(node.operand)))
        raise UnsafeExpression(f"unsupported node: {type(node).__name__}")

    value = evaluate(tree)
    if not math.isfinite(value) or abs(value) > 1e15:
        raise UnsafeExpression("result outside safe numeric range")
    return value


def _unresolved_requirement(requirement: Requirement) -> VerificationFinding:
    messages = {
        EvidenceLevel.SOFT_OBSERVABLE: "需要独立模型或人工审核",
        EvidenceLevel.PREDICTED_PSYCHOMETRIC: "需要隔离目标值的独立属性预测",
        EvidenceLevel.REQUIRES_PRETEST: "必须通过真实学生试测确认",
        EvidenceLevel.HARD_VERIFIABLE: "尚未实现该硬要求的确定性验证器",
    }
    return VerificationFinding(
        code=f"requirement:{requirement.id}",
        requirement_id=requirement.id,
        evidence_level=requirement.evidence_level,
        status=FindingStatus.ABSTAIN,
        evidence_strength=EvidenceStrength.ABSTAIN,
        message=messages[requirement.evidence_level],
        location=f"requirements.{requirement.id}",
        evidence={"target": requirement.target},
    )


def _hard_finding(
    *,
    code: str,
    requirement: Requirement,
    passed: bool,
    message: str,
    location: str,
    evidence: dict[str, Any],
) -> VerificationFinding:
    return VerificationFinding(
        code=code,
        requirement_id=requirement.id,
        evidence_level=requirement.evidence_level,
        status=FindingStatus.PASS if passed else FindingStatus.FAIL,
        evidence_strength=EvidenceStrength.HARD,
        message=message,
        location=location,
        evidence=evidence,
    )


def _implicit_hard_requirement(identifier: str, description: str) -> Requirement:
    return Requirement(
        id=identifier,
        description=description,
        evidence_level=EvidenceLevel.HARD_VERIFIABLE,
    )


def _verification_path(findings: list[VerificationFinding]) -> str:
    if any(finding.evidence_strength == EvidenceStrength.SOFT_INDEPENDENT for finding in findings):
        return "hybrid"
    if any(
        finding.evidence_level == EvidenceLevel.HARD_VERIFIABLE
        and finding.status == FindingStatus.ABSTAIN
        for finding in findings
    ):
        return "deterministic-abstain"
    return "deterministic"


def _normalize(value: str) -> str:
    return "".join(value.split()).casefold()
