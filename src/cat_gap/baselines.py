from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .diagnosis import PatchRequest, diagnose
from .llm import JSONClient, LLMError
from .models import CandidateItem, GapContract, UsageCost, VerificationReport
from .prompts import (
    direct_generation_messages,
    self_refine_feedback_messages,
    self_refine_revision_messages,
    structured_patch_messages,
)
from .verification import verify_candidate


@dataclass
class MethodResult:
    method: str
    item: CandidateItem
    report: VerificationReport
    cost: UsageCost
    trace: list[dict[str, Any]]
    termination_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "item": self.item.to_dict(),
            "verification": self.report.to_dict(),
            "cost": self.cost.to_dict(),
            "trace": self.trace,
            "termination_reason": self.termination_reason,
        }


class DirectGenerator:
    name = "direct"

    def __init__(self, client: JSONClient):
        self.client = client

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        response = self.client.complete_json(direct_generation_messages(contract, item_id))
        item = CandidateItem.from_dict(response.payload)
        report = verify_candidate(item, contract)
        return MethodResult(
            method=self.name,
            item=item,
            report=report,
            cost=response.usage,
            trace=[{"stage": "generate", "model": response.model, "cost": response.usage.to_dict()}],
            termination_reason="single_pass_complete",
        )


class SelfRefine:
    """Standard full-item Self-Refine loop without tools or verifier triggering."""

    name = "self_refine"

    def __init__(self, client: JSONClient, max_rounds: int = 2):
        self.client = client
        self.max_rounds = max_rounds

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        initial = self.client.complete_json(direct_generation_messages(contract, item_id))
        item = CandidateItem.from_dict(initial.payload)
        total_cost = UsageCost()
        total_cost.add(initial.usage)
        trace: list[dict[str, Any]] = [
            {"stage": "generate", "model": initial.model, "cost": initial.usage.to_dict()}
        ]
        termination_reason = "max_rounds"

        for round_index in range(1, self.max_rounds + 1):
            feedback_response = self.client.complete_json(
                self_refine_feedback_messages(contract, item, round_index)
            )
            total_cost.add(feedback_response.usage)
            should_refine = bool(feedback_response.payload.get("should_refine", True))
            feedback = str(feedback_response.payload.get("feedback", "")).strip()
            trace.append(
                {
                    "stage": "feedback",
                    "round": round_index,
                    "should_refine": should_refine,
                    "feedback": feedback,
                    "model": feedback_response.model,
                    "cost": feedback_response.usage.to_dict(),
                }
            )
            if not should_refine:
                termination_reason = "feedback_satisfied"
                break
            if not feedback:
                termination_reason = "empty_feedback"
                break

            try:
                revision_response = self.client.complete_json(
                    self_refine_revision_messages(
                        contract, item, feedback, round_index
                    )
                )
            except LLMError as exc:
                failed_usage = getattr(exc, "usage", None)
                if isinstance(failed_usage, UsageCost):
                    total_cost.add(failed_usage)
                trace.append(
                    {
                        "stage": "refine_failed",
                        "round": round_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "cost": (
                            failed_usage.to_dict()
                            if isinstance(failed_usage, UsageCost)
                            else UsageCost().to_dict()
                        ),
                    }
                )
                termination_reason = "revision_failed_keep_previous"
                break
            revised_payload = deepcopy(revision_response.payload)
            revised_payload["id"] = item.id
            revised_payload["contract_id"] = contract.id
            revised = CandidateItem.from_dict(revised_payload)
            item = revised
            total_cost.add(revision_response.usage)
            trace.append(
                {
                    "stage": "refine",
                    "round": round_index,
                    "model": revision_response.model,
                    "cost": revision_response.usage.to_dict(),
                }
            )

        report = verify_candidate(item, contract)
        return MethodResult(
            method=self.name,
            item=item,
            report=report,
            cost=total_cost,
            trace=trace,
            termination_reason=termination_reason,
        )


class StructuredSelfRefine:
    name = "structured_self_refine"

    def __init__(self, client: JSONClient, max_rounds: int = 2):
        self.client = client
        self.max_rounds = max_rounds

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        initial = self.client.complete_json(direct_generation_messages(contract, item_id))
        item = CandidateItem.from_dict(initial.payload)
        total_cost = UsageCost()
        total_cost.add(initial.usage)
        trace: list[dict[str, Any]] = [
            {"stage": "generate", "model": initial.model, "cost": initial.usage.to_dict()}
        ]
        report = verify_candidate(item, contract)
        termination_reason = "max_rounds"

        for round_index in range(self.max_rounds):
            if report.gate_passed:
                termination_reason = "hard_gate_passed"
                break
            patches = diagnose(report)
            if not patches:
                termination_reason = "no_supported_patch"
                break
            patch = patches[0]
            if _would_exceed_budget(contract, total_cost, extra_calls=1):
                termination_reason = "budget_exhausted"
                break
            before = deepcopy(item)
            response = self.client.complete_json(
                structured_patch_messages(contract, item, report, patch)
            )
            revised = CandidateItem.from_dict(response.payload)
            _enforce_patch_scope(before, revised, patch)
            item = revised
            total_cost.add(response.usage)
            report = verify_candidate(item, contract)
            trace.append(
                {
                    "stage": "patch",
                    "round": round_index + 1,
                    "patch_type": patch.patch_type.value,
                    "target_codes": list(patch.target_codes),
                    "model": response.model,
                    "cost": response.usage.to_dict(),
                    "decision": report.decision.value,
                }
            )
        else:
            if report.gate_passed:
                termination_reason = "hard_gate_passed"

        return MethodResult(
            method=self.name,
            item=item,
            report=report,
            cost=total_cost,
            trace=trace,
            termination_reason=termination_reason,
        )


def _enforce_patch_scope(
    before: CandidateItem, after: CandidateItem, patch: PatchRequest
) -> None:
    before_dict = before.to_dict()
    after_dict = after.to_dict()
    changed = {
        field
        for field in before_dict
        if before_dict.get(field) != after_dict.get(field)
    }
    forbidden_changes = changed - set(patch.allowed_fields)
    if forbidden_changes:
        raise ValueError(
            "Patch modified fields outside its declared scope: "
            + ", ".join(sorted(forbidden_changes))
        )
    protected_changes = changed & set(patch.protected_fields)
    if protected_changes:
        raise ValueError(
            "Patch modified protected fields: " + ", ".join(sorted(protected_changes))
        )


def _would_exceed_budget(
    contract: GapContract, cost: UsageCost, *, extra_calls: int
) -> bool:
    return cost.calls + extra_calls > contract.budget.max_calls or (
        cost.total_tokens >= contract.budget.max_total_tokens
    )
