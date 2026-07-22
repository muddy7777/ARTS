from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


CORE_10 = [79, 305, 470, 36, 88, 100, 434, 370, 420, 136]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select a frozen, metadata-diverse 50-item EduMath-CQ development set."
    )
    parser.add_argument(
        "--source",
        default="/Users/fq/Documents/research/dataset/test_questions_q1_new.json",
    )
    parser.add_argument(
        "--output", default="data/manifests/edumath_cq50_v1.json"
    )
    parser.add_argument("--size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = json.loads(Path(args.source).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("EduMath-CQ source must be a JSON array")
    if args.size < len(CORE_10):
        raise ValueError(f"size must be at least {len(CORE_10)}")

    selected = list(CORE_10)
    concept_counts: Counter[str] = Counter()
    bloom_counts: Counter[str] = Counter()
    length_counts: Counter[str] = Counter()
    for index in selected:
        update_counts(rows[index], concept_counts, bloom_counts, length_counts)

    remaining = set(range(len(rows))) - set(selected)
    while len(selected) < args.size:
        next_index = max(
            remaining,
            key=lambda index: (
                diversity_score(
                    rows[index],
                    concept_counts,
                    bloom_counts,
                    length_counts,
                ),
                deterministic_tiebreak(index, args.seed),
            ),
        )
        selected.append(next_index)
        remaining.remove(next_index)
        update_counts(
            rows[next_index], concept_counts, bloom_counts, length_counts
        )

    manifest = {
        "name": "edumath_cq50_development_v1",
        "dataset": "EduMath-CQ",
        "source_path": str(Path(args.source).resolve()),
        "source_split": "test",
        "selection_date": "2026-07-19",
        "purpose": (
            "development comparison; larger than CQ10 but not final multi-seed evidence"
        ),
        "selection_method": (
            "Preserve the frozen hard/diverse CQ10, then greedily add 40 rows using "
            "only generation-visible metadata: inverse-frequency concept coverage, "
            "Bloom-level balance, and context-length-stratum balance. Gold question, "
            "answer, and analysis are not used for selection."
        ),
        "seed": args.seed,
        "source_indices": selected,
        "expected_count": len(selected),
        "core_10_indices": CORE_10,
        "selection_summary": {
            "unique_concepts": len(concept_counts),
            "bloom_counts": dict(sorted(bloom_counts.items())),
            "context_length_counts": dict(sorted(length_counts.items())),
        },
        "leakage_policy": {
            "generation_input": "contract only",
            "hidden_from_generation": [
                "gold_question",
                "gold_answer",
                "gold_analysis",
            ],
            "gold_use": "evaluation and audit only",
        },
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} indices to {target}")


def diversity_score(
    row: dict[str, Any],
    concept_counts: Counter[str],
    bloom_counts: Counter[str],
    length_counts: Counter[str],
) -> float:
    needs = dict(row.get("needs") or {})
    concepts = clean_list(needs.get("concepts", []))
    bloom = str(needs.get("bloom_level", "")).strip() or "未标注"
    length_bin = context_length_bin(str(needs.get("context", "")))
    concept_score = sum(1.0 / (1 + concept_counts[concept]) for concept in concepts)
    concept_score /= max(1, len(concepts))
    bloom_score = 0.8 / (1 + bloom_counts[bloom])
    length_score = 0.5 / (1 + length_counts[length_bin])
    multi_concept_bonus = min(len(concepts), 5) * 0.03
    return concept_score + bloom_score + length_score + multi_concept_bonus


def update_counts(
    row: dict[str, Any],
    concept_counts: Counter[str],
    bloom_counts: Counter[str],
    length_counts: Counter[str],
) -> None:
    needs = dict(row.get("needs") or {})
    concept_counts.update(clean_list(needs.get("concepts", [])))
    bloom_counts[str(needs.get("bloom_level", "")).strip() or "未标注"] += 1
    length_counts[context_length_bin(str(needs.get("context", "")))] += 1


def context_length_bin(context: str) -> str:
    length = len(context.strip())
    if length < 45:
        return "short"
    if length < 90:
        return "medium"
    return "long"


def clean_list(values: Any) -> list[str]:
    return [str(value).strip() for value in values if str(value).strip()]


def deterministic_tiebreak(index: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{index}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


if __name__ == "__main__":
    main()

