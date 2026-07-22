from __future__ import annotations

from collections import defaultdict
from typing import Any

from .models import CandidateItem, EvidenceLevel, FindingStatus, GapContract
from .verification import verify_candidate


def run_adversarial_audit(
    cases: list[dict[str, Any]], contract: GapContract
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in cases:
        item = CandidateItem.from_dict(case["item"])
        report = verify_candidate(item, contract)
        observed = sorted(
            {
                finding.code
                for finding in report.findings
                if finding.evidence_level == EvidenceLevel.HARD_VERIFIABLE
                and finding.status != FindingStatus.PASS
            }
        )
        expected = sorted(str(code) for code in case.get("expected_error_codes", []))
        detected = bool(expected) and all(code in observed for code in expected)
        rows.append(
            {
                "case_id": str(case["case_id"]),
                "expected_error_codes": expected,
                "observed_error_codes": observed,
                "detected": detected,
                "false_positive": not expected and bool(observed),
                "verification": report.to_dict(),
            }
        )
    return rows, summarize_adversarial_audit(rows)


def summarize_adversarial_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gold = [row for row in rows if not row["expected_error_codes"]]
    adversarial = [row for row in rows if row["expected_error_codes"]]
    detected = [row for row in adversarial if row["detected"]]
    false_positives = [row for row in gold if row["false_positive"]]
    abstained = [
        row
        for row in rows
        if any(
            finding["status"] == "abstain"
            and finding["evidence_level"] == "hard-verifiable"
            for finding in row["verification"]["findings"]
        )
    ]
    error_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"expected": 0, "detected": 0}
    )
    for row in adversarial:
        for code in row["expected_error_codes"]:
            error_counts[code]["expected"] += 1
            if code in row["observed_error_codes"]:
                error_counts[code]["detected"] += 1
    per_error = {
        code: {
            **counts,
            "detection_rate": counts["detected"] / counts["expected"],
        }
        for code, counts in sorted(error_counts.items())
    }
    return {
        "n_cases": len(rows),
        "n_gold": len(gold),
        "n_adversarial": len(adversarial),
        "error_case_detection_rate": len(detected) / max(1, len(adversarial)),
        "gold_false_positive_rate": len(false_positives) / max(1, len(gold)),
        "hard_abstain_rate": len(abstained) / max(1, len(rows)),
        "undetected_case_ids": [
            row["case_id"] for row in adversarial if not row["detected"]
        ],
        "false_positive_case_ids": [row["case_id"] for row in false_positives],
        "per_error": per_error,
    }

