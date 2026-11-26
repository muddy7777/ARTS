from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from cat_gap.contracts import load_contract
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost


ROOT = Path(__file__).resolve().parents[1]
PAIRWISE_PROTOCOL_VERSION = 3
PAIRWISE_CONTRACT_ONLY_PROTOCOL_VERSION = 4


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def dictionary_hash(value: dict[str, Any]) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_config(
    config: dict[str, Any],
    *,
    usage_context: dict[str, str],
) -> dict[str, Any]:
    resolved = dict(config)
    for key in ("env_file", "usage_ledger_path"):
        if resolved.get(key):
            resolved[key] = str(resolve(str(resolved[key])))
    resolved["usage_context"] = usage_context
    return resolved


def wilson_interval(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )
    return [center - margin, center + margin]


def _candidate_payload(item: CandidateItem) -> dict[str, Any]:
    return {
        "question": item.stem,
        "options": item.options,
        "answer": item.answer,
        "rationale": item.rationale,
        "formal_representation": (
            None
            if item.formal_representation is None
            else {
                "kind": item.formal_representation.kind,
                "expression": item.formal_representation.expression,
                "symbols": dict(item.formal_representation.symbols),
                "tolerance": item.formal_representation.tolerance,
            }
        ),
    }


def pairwise_messages(
    contract: GapContract,
    first: CandidateItem,
    second: CandidateItem,
    reference_question: str | None,
) -> list[dict[str, str]]:
    objective = {
        "target_knowledge": list(
            contract.content_constraints.get("target_knowledge", [])
        ),
        "forbidden_knowledge": list(
            contract.content_constraints.get("forbidden_knowledge", [])
        ),
        "cognitive_level": contract.cognitive_level,
        "context": contract.context_constraints.get("required_context", ""),
        "target_population": contract.target_population,
    }
    if reference_question is None:
        comparison_instruction = """
比较 A 与 B 在同一教育目标下哪一道更适合准入。先独立复算，再比较：数学正确性、
答案与解析一致性、目标知识实际使用、认知层级、干扰项、完整清晰度。若一题存在
明确数学错误或目标知识不对齐，不能选它。若没有可靠优势，输出 tie。不得因篇幅、
位置、标签或对某种常见题型的熟悉程度产生偏好。
"""
        reference_block = ""
    else:
        comparison_instruction = """
比较 A 与 B 在同一教育目标下哪一道更适合准入。先独立复算，再比较：数学正确性、
答案与解析一致性、目标知识实际使用、认知层级、干扰项、完整清晰度、与参考题的
近重复。若一题存在明确数学错误、目标知识不对齐或近重复，不能选它。若没有可靠
优势，输出 tie。不得因篇幅、位置或标签偏好。
"""
        reference_block = f"""
<reference_question>
{reference_question}
</reference_question>
"""
    return [
        {
            "role": "system",
            "content": (
                "CARS_BLIND_PAIRWISE_AUDIT: 你是严格的独立数学教育审核员。"
                "你不知道候选来自何种方法，A/B 顺序随机。只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
{comparison_instruction}

<objective_json>
{json.dumps(objective, ensure_ascii=False, indent=2)}
</objective_json>
{reference_block}
<candidate_A>
{json.dumps(_candidate_payload(first), ensure_ascii=False, indent=2)}
</candidate_A>
<candidate_B>
{json.dumps(_candidate_payload(second), ensure_ascii=False, indent=2)}
</candidate_B>

输出：
{{"winner":"A/B/tie", "confidence":0到1, "reason":"150字以内的可核查依据"}}
""",
        },
    ]


def compare_one(
    client: OpenAICompatibleJSONClient,
    contract: GapContract,
    baseline: CandidateItem,
    candidate: CandidateItem,
    reference_question: str | None,
    *,
    baseline_name: str,
    candidate_name: str,
) -> dict[str, Any]:
    orders = [
        (baseline_name, baseline, candidate_name, candidate),
        (candidate_name, candidate, baseline_name, baseline),
    ]
    votes: list[dict[str, Any]] = []
    usage = UsageCost()
    for first_name, first, second_name, second in orders:
        response = client.complete_json(
            pairwise_messages(contract, first, second, reference_question)
        )
        usage.add(response.usage)
        winner = str(response.payload.get("winner", "tie")).lower()
        if winner not in {"a", "b", "tie"}:
            raise ValueError(f"invalid pairwise winner: {winner}")
        mapped = (
            first_name if winner == "a" else second_name if winner == "b" else "tie"
        )
        votes.append(
            {
                "order": [first_name, second_name],
                "winner": mapped,
                "confidence": float(response.payload.get("confidence", 0)),
                "reason": str(response.payload.get("reason", "")),
            }
        )
    winners = [vote["winner"] for vote in votes]
    verdict = winners[0] if winners[0] == winners[1] else "tie"
    return {
        "winner": verdict,
        "votes": votes,
        "usage": usage.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--candidate-method", default="cars_incumbent_anchored")
    parser.add_argument("--baseline-method", default="eqpr")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--baseline-output-root",
        default="",
        help="Optional frozen output directory from which baseline results are read.",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--contract-ids-file",
        default="",
        help="Optional newline-delimited contract ids to compare.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    contracts = {
        row["id"]: GapContract.from_dict(row)
        for row in read_jsonl(resolve(config["experiment"]["contracts_path"]))
    }
    if args.contract_ids_file:
        selected_ids = {
            line.strip()
            for line in resolve(args.contract_ids_file).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        }
        missing_ids = sorted(selected_ids - set(contracts))
        if missing_ids:
            raise ValueError(
                "Contract ids not found in experiment data: "
                + ", ".join(missing_ids)
            )
        contracts = {
            contract_id: contracts[contract_id]
            for contract_id in sorted(selected_ids)
        }
    gold = {
        str(row["contract_id"]): str(row.get("gold_question", ""))
        for row in read_jsonl(resolve(config["experiment"]["gold_path"]))
    }
    pairwise_directory = (
        "pairwise_winrate"
        if args.baseline_method == "eqpr"
        else f"pairwise_winrate_vs_{args.baseline_method}"
    )
    output_root = resolve(config["outputs"]["directory"]) / pairwise_directory
    baseline_output_root = (
        resolve(args.baseline_output_root)
        if args.baseline_output_root
        else resolve(config["outputs"]["directory"])
    )
    scoring_fingerprint = {
        "pairwise_protocol_version": PAIRWISE_PROTOCOL_VERSION,
        "model_config": {
            key: value
            for key, value in config["scoring"].items()
            if key not in {"env_file", "usage_ledger_path"}
        },
        "candidate_method": args.candidate_method,
        "baseline_method": args.baseline_method,
        "order_protocol": "both_orders_unanimous_else_tie",
        "reference_policy": "gold_question_visible_to_judge_only",
    }
    scoring_config_hash = dictionary_hash(scoring_fingerprint)

    def run_one(contract_id: str) -> dict[str, Any]:
        path = output_root / f"{contract_id}.json"
        baseline_result = read_json(
            baseline_output_root
            / args.baseline_method
            / contract_id
            / "result.json"
        )
        candidate_result = read_json(
            resolve(config["outputs"]["directory"])
            / args.candidate_method
            / contract_id
            / "result.json"
        )
        baseline_item_hash = dictionary_hash(baseline_result["item"])
        candidate_item_hash = dictionary_hash(candidate_result["item"])
        if args.resume and path.exists():
            existing = read_json(path)
            if (
                existing.get("scoring_config_hash")
                == scoring_config_hash
                and existing.get("baseline_item_hash") == baseline_item_hash
                and existing.get("candidate_item_hash")
                == candidate_item_hash
            ):
                return existing
        baseline = CandidateItem.from_dict(baseline_result["item"])
        candidate = CandidateItem.from_dict(candidate_result["item"])
        client = OpenAICompatibleJSONClient(
            model_config(
                config["scoring"],
                usage_context={
                    "experiment": str(config["experiment"]["name"]),
                    "method": args.candidate_method,
                    "contract_id": contract_id,
                    "item_id": candidate.id,
                    "client_role": "blind_pairwise",
                },
            )
        )
        row = {
            "contract_id": contract_id,
            "candidate_method": args.candidate_method,
            "baseline_method": args.baseline_method,
            "scoring_config": scoring_fingerprint,
            "scoring_config_hash": scoring_config_hash,
            "baseline_item_hash": baseline_item_hash,
            "candidate_item_hash": candidate_item_hash,
            "comparison": compare_one(
                client,
                contracts[contract_id],
                baseline,
                candidate,
                gold.get(contract_id, ""),
                baseline_name=args.baseline_method,
                candidate_name="cars",
            ),
        }
        write_json(path, row)
        return row

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_one, contract_id): contract_id
            for contract_id in contracts
        }
        for index, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            try:
                row = future.result()
            except Exception as error:
                failures.append(
                    {
                        "contract_id": futures[future],
                        "error_type": type(error).__name__,
                        "message": str(error),
                    }
                )
                print(
                    f"[{index}/{len(futures)}] {futures[future]}: failed",
                    flush=True,
                )
                continue
            rows.append(row)
            print(
                f"[{index}/{len(futures)}] {row['contract_id']}: "
                f"{row['comparison']['winner']}",
                flush=True,
            )
    rows.sort(key=lambda row: row["contract_id"])
    counts = Counter(row["comparison"]["winner"] for row in rows)
    cost = UsageCost()
    for row in rows:
        usage = row["comparison"]["usage"]
        cost.add(
            UsageCost(
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                calls=int(usage.get("calls", 0)),
                latency_ms=int(usage.get("latency_ms", 0)),
            )
        )
    summary = {
        "pairwise_protocol_version": PAIRWISE_PROTOCOL_VERSION,
        "scoring_config_hash": scoring_config_hash,
        "candidate_method": args.candidate_method,
        "baseline_method": args.baseline_method,
        "expected_n": len(contracts),
        "n": len(rows),
        # Pairwise ballots use the blinded display label "cars", whereas the
        # filesystem/method identifier is e.g. "cars_incumbent_anchored".
        "cars_wins": counts["cars"],
        "baseline_wins": counts[args.baseline_method],
        "eqpr_wins": (
            counts["eqpr"] if args.baseline_method == "eqpr" else 0
        ),
        "ties": counts["tie"],
        "cars_win_rate_all": counts["cars"] / max(1, len(rows)),
        "cars_win_rate_decisive": counts["cars"]
        / max(1, counts["cars"] + counts[args.baseline_method]),
        "cars_win_rate_decisive_wilson_95_ci": wilson_interval(
            counts["cars"],
            counts["cars"] + counts[args.baseline_method],
        ),
        "order_consistent": sum(
            row["comparison"]["votes"][0]["winner"]
            == row["comparison"]["votes"][1]["winner"]
            for row in rows
        ),
        "order_consistency_rate": sum(
            row["comparison"]["votes"][0]["winner"]
            == row["comparison"]["votes"][1]["winner"]
            for row in rows
        )
        / max(1, len(rows)),
        "pairwise_cost": cost.to_dict(),
        "failed_items": len(failures),
        "failures": failures,
    }
    write_json(output_root / "rows.json", rows)
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
