from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .models import FindingStatus, VerificationReport


class PatchType(str, Enum):
    REPAIR_FAILURES = "repair_failures"
    NORMALIZE_SCHEMA = "normalize_schema"
    ALIGN_ANSWER = "align_answer"
    REBUILD_DISTRACTORS = "rebuild_distractors"
    CONTENT_ALIGNMENT = "content_alignment"
    COGNITIVE_LEVEL = "cognitive_level"
    DIFFICULTY_PROXY = "difficulty_proxy"
    CONTEXT_FAIRNESS = "context_fairness"
    REDUCE_DUPLICATION = "reduce_duplication"
    CLARIFY_LANGUAGE = "clarify_language"


@dataclass(frozen=True)
class PatchRequest:
    patch_type: PatchType
    target_codes: tuple[str, ...]
    allowed_fields: tuple[str, ...]
    protected_fields: tuple[str, ...]


def diagnose(report: VerificationReport) -> list[PatchRequest]:
    failing_codes = {
        finding.code
        for finding in report.findings
        if finding.status == FindingStatus.FAIL
    }
    requests: list[PatchRequest] = []
    if "schema" in failing_codes:
        requests.append(
            PatchRequest(
                PatchType.NORMALIZE_SCHEMA,
                ("schema",),
                (
                    "stem",
                    "options",
                    "answer",
                    "rationale",
                    "formal_representation",
                ),
                ("contract_id", "declared_attributes"),
            )
        )
    if "unique_answer" in failing_codes:
        requests.append(
            PatchRequest(
                PatchType.REBUILD_DISTRACTORS,
                ("unique_answer",),
                ("options", "answer", "rationale"),
                ("stem", "formal_representation", "declared_attributes"),
            )
        )
    if "answer_consistency" in failing_codes:
        requests.append(
            PatchRequest(
                PatchType.ALIGN_ANSWER,
                ("answer_consistency",),
                ("options", "answer", "rationale", "formal_representation"),
                ("stem", "declared_attributes"),
            )
        )
    if any(code.endswith("target_knowledge") for code in failing_codes):
        requests.append(
            PatchRequest(
                PatchType.CONTENT_ALIGNMENT,
                ("requirement:target_knowledge",),
                (
                    "stem",
                    "options",
                    "answer",
                    "rationale",
                    "formal_representation",
                ),
                ("contract_id",),
            )
        )
    if any(code.endswith("cognitive_level") for code in failing_codes):
        requests.append(
            PatchRequest(
                PatchType.COGNITIVE_LEVEL,
                ("requirement:cognitive_level",),
                (
                    "stem",
                    "options",
                    "answer",
                    "rationale",
                    "formal_representation",
                ),
                ("contract_id",),
            )
        )
    if any(code.endswith("difficulty_proxy") for code in failing_codes):
        requests.append(
            PatchRequest(
                PatchType.DIFFICULTY_PROXY,
                ("requirement:difficulty_proxy",),
                (
                    "stem",
                    "options",
                    "answer",
                    "rationale",
                    "formal_representation",
                ),
                ("contract_id",),
            )
        )
    if any(
        code.endswith("context_alignment") or code.endswith("fairness")
        for code in failing_codes
    ):
        requests.append(
            PatchRequest(
                PatchType.CONTEXT_FAIRNESS,
                ("requirement:context_alignment",),
                ("stem", "rationale"),
                ("options", "answer", "formal_representation", "contract_id"),
            )
        )
    if any(code.endswith("novelty") for code in failing_codes):
        requests.append(
            PatchRequest(
                PatchType.REDUCE_DUPLICATION,
                ("requirement:novelty",),
                ("stem", "options", "rationale"),
                ("answer", "formal_representation", "contract_id"),
            )
        )
    return requests


def merge_patch_requests(requests: list[PatchRequest]) -> PatchRequest:
    """Merge simultaneous deterministic failures into one atomic repair."""

    if not requests:
        raise ValueError("cannot merge an empty patch request list")
    target_codes = tuple(
        dict.fromkeys(
            code for request in requests for code in request.target_codes
        )
    )
    allowed_fields = tuple(
        dict.fromkeys(
            field for request in requests for field in request.allowed_fields
        )
    )
    allowed = set(allowed_fields)
    protected_fields = tuple(
        field
        for field in dict.fromkeys(
            field
            for request in requests
            for field in request.protected_fields
        )
        if field not in allowed
    )
    return PatchRequest(
        PatchType.REPAIR_FAILURES,
        target_codes,
        allowed_fields,
        protected_fields,
    )
