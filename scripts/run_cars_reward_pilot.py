from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from cat_gap.eqpr_scoring import objective_payload
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost
from cat_gap.relative_scoring import (
    SetwiseRanking,
    aggregate_setwise_rankings,
    score_setwise,
)
from cat_gap.verification import verify_candidate


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def stable_int(value: str) -> int:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:16], 16)


def load_candidates(
    config: dict[str, Any],
    contract: GapContract,
) -> list[dict[str, Any]]:
    rows = []
    for source in config["candidate_sources"]:
        result = read_json(
            resolve(source["result_root"]) / contract.id / "result.json"
        )
        score = read_json(
            resolve(source["score_root"]) / f"{contract.id}.json"
        )
        item = CandidateItem.from_dict(result["item"])
        rows.append(
            {
                "source": str(source["name"]),
                "item": item,
                "absolute_score": float(score["score"]),
                "absolute_scoring_cost": score["scoring_cost"],
                "hard_failure_count": len(
                    verify_candidate(item, contract).hard_failures
                ),
            }
        )
    return rows


def opaque_candidates(
    rows: list[dict[str, Any]],
    *,
    seed: int,
) -> tuple[list[tuple[str, CandidateItem]], dict[str, dict[str, Any]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    mapping: dict[str, dict[str, Any]] = {}
    candidates = []
    for index, row in enumerate(shuffled, start=1):
        candidate_id = f"C{index}"
        candidates.append((candidate_id, row["item"]))
        mapping[candidate_id] = {
            key: value for key, value in row.items() if key != "item"
        }
    return candidates, mapping


def pairwise_audit_messages(
    contract: GapContract,
    candidates: list[tuple[str, CandidateItem]],
) -> list[dict[str, str]]:
    payload = [
        {
            "candidate_id": candidate_id,
            "question": item.stem,
            "options": item.options,
            "answer": item.answer,
            "rationale": item.rationale,
        }
        for candidate_id, item in candidates
    ]
    return [
        {
            "role": "system",
            "content": (
                "CARS_INDEPENDENT_PAIR_AUDIT: 你是独立数学教育审核员。"
                "不知道候选来自何种方法或模型。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请盲审两个候选，选择数学正确性、教育目标满足度和教学质量总体更好的一个。
候选顺序和编号随机，不得因位置或篇幅偏好；若实质相当则输出 TIE。

<objective_json>
{json.dumps(objective_payload(contract), ensure_ascii=False, indent=2)}
</objective_json>
<candidates_json>
{json.dumps(payload, ensure_ascii=False, indent=2)}
</candidates_json>

输出：
{{"winner_id": "输入candidate_id之一或TIE", "reason": "100字以内依据"}}
""",
        },
    ]


def audit_selection_pair(
    *,
    contract: GapContract,
    absolute_item: CandidateItem,
    relative_item: CandidateItem,
    audit_client: OpenAICompatibleJSONClient,
    repeats: int,
) -> dict[str, Any]:
    if absolute_item.to_dict() == relative_item.to_dict():
        return {
            "selection_changed": False,
            "rows": [],
            "cost": UsageCost().to_dict(),
            "verdict": "TIE",
        }
    pair = [("ABS", absolute_item), ("REL", relative_item)]
    rows = []
    cost = UsageCost()
    for repeat in range(repeats):
        ordered_pair = list(pair)
        if repeat % 2:
            ordered_pair.reverse()
        response = audit_client.complete_json(
            pairwise_audit_messages(contract, ordered_pair)
        )
        cost.add(response.usage)
        winner = str(response.payload.get("winner_id", "TIE")).upper()
        if winner not in {"ABS", "REL", "TIE"}:
            raise ValueError(
                f"independent auditor returned invalid winner: {winner}"
            )
        rows.append(
            {
                "winner_id": winner,
                "reason": str(response.payload.get("reason", "")),
                "usage": response.usage.to_dict(),
            }
        )
    votes = Counter(row["winner_id"] for row in rows)
    if votes["ABS"] == votes["REL"]:
        verdict = "TIE"
    else:
        verdict = "REL" if votes["REL"] > votes["ABS"] else "ABS"
    return {
        "selection_changed": True,
        "rows": rows,
        "cost": cost.to_dict(),
        "verdict": verdict,
    }


def run_contract(
    config: dict[str, Any],
    contract: GapContract,
    setwise_client: OpenAICompatibleJSONClient,
    audit_client: OpenAICompatibleJSONClient,
) -> dict[str, Any]:
    seed = int(config["experiment"]["seed"]) ^ stable_int(contract.id)
    rows = load_candidates(config, contract)
    candidates, mapping = opaque_candidates(rows, seed=seed)
    item_by_id = dict(candidates)

    absolute_raw_winner_id = max(
        mapping,
        key=lambda candidate_id: (
            mapping[candidate_id]["absolute_score"],
            candidate_id,
        ),
    )
    absolute_fused_winner_id = max(
        mapping,
        key=lambda candidate_id: (
            mapping[candidate_id]["absolute_score"]
            - float(config["setwise"]["hard_failure_penalty"])
            * mapping[candidate_id]["hard_failure_count"],
            candidate_id,
        ),
    )

    rankings: list[SetwiseRanking] = []
    repeats = int(config["setwise"]["repeats"])
    for repeat in range(repeats):
        ordered = list(candidates)
        random.Random(seed + repeat + 1).shuffle(ordered)
        rankings.append(score_setwise(setwise_client, contract, ordered))
    if (
        bool(config["setwise"].get("tie_break_repeat", True))
        and len({ranking.winner_id for ranking in rankings}) > 1
    ):
        ordered = list(candidates)
        random.Random(seed + repeats + 1).shuffle(ordered)
        rankings.append(score_setwise(setwise_client, contract, ordered))

    setwise_raw_winner_id, setwise_raw_values = aggregate_setwise_rankings(
        contract,
        candidates,
        rankings,
        hard_failure_penalty=0.0,
    )
    setwise_fused_winner_id, setwise_fused_values = aggregate_setwise_rankings(
        contract,
        candidates,
        rankings,
        hard_failure_penalty=float(
            config["setwise"]["hard_failure_penalty"]
        ),
    )

    audit_repeats = int(config["independent_audit"]["repeats"])
    comparisons = {
        "relative_only": audit_selection_pair(
            contract=contract,
            absolute_item=item_by_id[absolute_raw_winner_id],
            relative_item=item_by_id[setwise_raw_winner_id],
            audit_client=audit_client,
            repeats=audit_repeats,
        ),
        "relative_plus_fusion": audit_selection_pair(
            contract=contract,
            absolute_item=item_by_id[absolute_fused_winner_id],
            relative_item=item_by_id[setwise_fused_winner_id],
            audit_client=audit_client,
            repeats=audit_repeats,
        ),
    }

    setwise_cost = UsageCost()
    for ranking in rankings:
        setwise_cost.add(ranking.usage)
    absolute_cost = UsageCost()
    for row in rows:
        absolute_cost.add(
            UsageCost(
                prompt_tokens=int(
                    row["absolute_scoring_cost"]["prompt_tokens"]
                ),
                completion_tokens=int(
                    row["absolute_scoring_cost"]["completion_tokens"]
                ),
                calls=int(row["absolute_scoring_cost"]["calls"]),
                latency_ms=int(
                    row["absolute_scoring_cost"]["latency_ms"]
                ),
            )
        )

    return {
        "contract_id": contract.id,
        "opaque_mapping": mapping,
        "absolute_raw_winner_id": absolute_raw_winner_id,
        "absolute_raw_winner_source": mapping[absolute_raw_winner_id]["source"],
        "absolute_fused_winner_id": absolute_fused_winner_id,
        "absolute_fused_winner_source": mapping[absolute_fused_winner_id]["source"],
        "setwise_raw_winner_id": setwise_raw_winner_id,
        "setwise_raw_winner_source": mapping[setwise_raw_winner_id]["source"],
        "setwise_fused_winner_id": setwise_fused_winner_id,
        "setwise_fused_winner_source": mapping[setwise_fused_winner_id]["source"],
        "setwise_rankings": [ranking.to_dict() for ranking in rankings],
        "setwise_raw_values": setwise_raw_values,
        "setwise_fused_values": setwise_fused_values,
        "absolute_scoring_cost": absolute_cost.to_dict(),
        "setwise_scoring_cost": setwise_cost.to_dict(),
        "comparisons": comparisons,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    contrasts = {}
    for contrast in ("relative_only", "relative_plus_fusion"):
        changed = [
            row["comparisons"][contrast]
            for row in rows
            if row["comparisons"][contrast]["selection_changed"]
        ]
        verdicts = Counter(row["verdict"] for row in changed)
        contrasts[contrast] = {
            "selection_changed": len(changed),
            "independent_relative_wins": verdicts["REL"],
            "independent_absolute_wins": verdicts["ABS"],
            "independent_ties": verdicts["TIE"],
        }
    return {
        "n": len(rows),
        "contrasts": contrasts,
        "absolute_scoring_tokens": sum(
            row["absolute_scoring_cost"]["total_tokens"] for row in rows
        ),
        "absolute_scoring_calls": sum(
            row["absolute_scoring_cost"]["calls"] for row in rows
        ),
        "setwise_scoring_tokens": sum(
            row["setwise_scoring_cost"]["total_tokens"] for row in rows
        ),
        "setwise_scoring_calls": sum(
            row["setwise_scoring_cost"]["calls"] for row in rows
        ),
        "independent_audit_tokens": sum(
            comparison["cost"]["total_tokens"]
            for row in rows
            for comparison in row["comparisons"].values()
        ),
        "independent_audit_calls": sum(
            comparison["cost"]["calls"]
            for row in rows
            for comparison in row["comparisons"].values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="configs/cars_reward_pilot.yaml"
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    contracts = [
        GapContract.from_dict(row)
        for row in read_jsonl(resolve(config["experiment"]["contracts_path"]))
    ][: args.limit]
    output_root = resolve(config["experiment"]["output_directory"])
    setwise_client = OpenAICompatibleJSONClient(config["setwise"])
    audit_client = OpenAICompatibleJSONClient(config["independent_audit"])

    rows = []
    for index, contract in enumerate(contracts, start=1):
        output_path = output_root / "items" / f"{contract.id}.json"
        if args.resume and output_path.exists():
            row = read_json(output_path)
        else:
            row = run_contract(
                config, contract, setwise_client, audit_client
            )
            write_json(output_path, row)
        rows.append(row)
        changed = {
            name: comparison["selection_changed"]
            for name, comparison in row["comparisons"].items()
        }
        verdicts = {
            name: comparison["verdict"]
            for name, comparison in row["comparisons"].items()
        }
        print(
            f"[{index}/{len(contracts)}] {contract.id}: "
            f"changed={changed} audit={verdicts}",
            flush=True,
        )
    summary = summarize(rows)
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
