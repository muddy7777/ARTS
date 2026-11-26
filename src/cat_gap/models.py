from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Mapping


class StrEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class EvidenceLevel(StrEnum):
    HARD_VERIFIABLE = "hard-verifiable"
    SOFT_OBSERVABLE = "soft-observable"
    PREDICTED_PSYCHOMETRIC = "predicted-psychometric"
    REQUIRES_PRETEST = "requires-pretest"


class FindingStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ABSTAIN = "abstain"


class EvidenceStrength(StrEnum):
    HARD = "hard"
    SOFT_INDEPENDENT = "soft-independent"
    ABSTAIN = "abstain"


class AuditDecision(StrEnum):
    ACCEPT = "accept"
    REVIEW = "review"
    REJECT = "reject"


@dataclass(frozen=True)
class Requirement:
    id: str
    description: str
    evidence_level: EvidenceLevel
    target: Any = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Requirement":
        return cls(
            id=str(data["id"]),
            description=str(data["description"]),
            evidence_level=EvidenceLevel(str(data["evidence_level"])),
            target=data.get("target"),
        )


@dataclass(frozen=True)
class Budget:
    max_total_tokens: int
    max_calls: int
    max_latency_ms: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Budget":
        return cls(
            max_total_tokens=int(data["max_total_tokens"]),
            max_calls=int(data["max_calls"]),
            max_latency_ms=(
                int(data["max_latency_ms"]) if data.get("max_latency_ms") is not None else None
            ),
        )


@dataclass(frozen=True)
class GapContract:
    id: str
    version: str
    target_population: str
    domain: str
    item_format: str
    content_constraints: Mapping[str, Any]
    cognitive_level: str
    answer_contract: Mapping[str, Any]
    rationale_contract: Mapping[str, Any]
    distractor_contract: Mapping[str, Any]
    context_constraints: Mapping[str, Any]
    novelty_constraints: Mapping[str, Any]
    acceptance_policy: Mapping[str, Any]
    budget: Budget
    requirements: tuple[Requirement, ...]
    cat_extension: Mapping[str, Any] = field(default_factory=dict)
    natural_language_notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GapContract":
        return cls(
            id=str(data["id"]),
            version=str(data["version"]),
            target_population=str(data["target_population"]),
            domain=str(data["domain"]),
            item_format=str(data["item_format"]),
            content_constraints=dict(data["content_constraints"]),
            cognitive_level=str(data["cognitive_level"]),
            answer_contract=dict(data["answer_contract"]),
            rationale_contract=dict(data["rationale_contract"]),
            distractor_contract=dict(data["distractor_contract"]),
            context_constraints=dict(data["context_constraints"]),
            novelty_constraints=dict(data["novelty_constraints"]),
            acceptance_policy=dict(data["acceptance_policy"]),
            budget=Budget.from_dict(data["budget"]),
            requirements=tuple(Requirement.from_dict(row) for row in data["requirements"]),
            cat_extension=dict(data.get("cat_extension", {})),
            natural_language_notes=str(data.get("natural_language_notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return _enum_values(asdict(self))


@dataclass(frozen=True)
class FormalRepresentation:
    kind: str
    expression: str = ""
    symbols: Mapping[str, Any] = field(default_factory=dict)
    tolerance: float = 1e-9

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FormalRepresentation":
        return cls(
            kind=str(data.get("kind", "")),
            expression=str(data.get("expression", "")),
            symbols=dict(data.get("symbols", {})),
            tolerance=_coerce_tolerance(data.get("tolerance", 1e-9)),
        )


def _coerce_tolerance(value: Any) -> float:
    """Normalize a model-emitted tolerance without rejecting the whole item."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else 1e-9
    try:
        tolerance = float(value)
    except (TypeError, ValueError):
        return 1e-9
    return tolerance if tolerance >= 0 else 1e-9


@dataclass
class CandidateItem:
    id: str
    contract_id: str
    stem: str
    options: dict[str, str]
    answer: str
    rationale: str
    formal_representation: FormalRepresentation | None
    declared_attributes: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CandidateItem":
        formal = data.get("formal_representation")
        return cls(
            id=str(data["id"]),
            contract_id=str(data["contract_id"]),
            stem=str(data["stem"]),
            options={str(key): str(value) for key, value in dict(data.get("options", {})).items()},
            answer=str(data["answer"]),
            rationale=str(data["rationale"]),
            formal_representation=(
                FormalRepresentation.from_dict(formal) if isinstance(formal, Mapping) else None
            ),
            declared_attributes=dict(data.get("declared_attributes", {})),
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self, *, include_declared_attributes: bool = True) -> dict[str, Any]:
        result = _enum_values(asdict(self))
        if not include_declared_attributes:
            result.pop("declared_attributes", None)
        return result


@dataclass(frozen=True)
class VerificationFinding:
    code: str
    requirement_id: str
    evidence_level: EvidenceLevel
    status: FindingStatus
    evidence_strength: EvidenceStrength
    message: str
    location: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _enum_values(asdict(self))


@dataclass
class VerificationReport:
    item_id: str
    contract_id: str
    findings: list[VerificationFinding]
    verification_path: str

    @property
    def hard_failures(self) -> list[VerificationFinding]:
        return [
            finding
            for finding in self.findings
            if finding.status == FindingStatus.FAIL
            and finding.evidence_level == EvidenceLevel.HARD_VERIFIABLE
        ]

    @property
    def abstentions(self) -> list[VerificationFinding]:
        return [finding for finding in self.findings if finding.status == FindingStatus.ABSTAIN]

    @property
    def gate_passed(self) -> bool:
        hard_abstentions = [
            finding
            for finding in self.abstentions
            if finding.evidence_level == EvidenceLevel.HARD_VERIFIABLE
        ]
        return not self.hard_failures and not hard_abstentions

    @property
    def decision(self) -> AuditDecision:
        if self.hard_failures:
            return AuditDecision.REJECT
        if self.abstentions or any(
            finding.evidence_strength == EvidenceStrength.SOFT_INDEPENDENT
            for finding in self.findings
        ):
            return AuditDecision.REVIEW
        return AuditDecision.ACCEPT

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "contract_id": self.contract_id,
            "verification_path": self.verification_path,
            "gate_passed": self.gate_passed,
            "decision": self.decision.value,
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass
class UsageCost:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    latency_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "UsageCost") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls
        self.latency_ms += other.latency_ms

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "latency_ms": self.latency_ms,
        }


def _enum_values(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _enum_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_enum_values(item) for item in value]
    return value
