from __future__ import annotations

import argparse
import concurrent.futures
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from cat_gap.contracts import load_contract
from cat_gap.io import read_json, read_jsonl, write_json
from cat_gap.llm import OpenAICompatibleJSONClient
from cat_gap.models import CandidateItem, GapContract, UsageCost


ROOT = Path(__file__).resolve().parents[1]


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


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
    reference_question: str,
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
比较 A 与 B 在同一教育目标下哪一道更适合准入。先独立复算，再比较：数学正确性、
答案与解析一致性、目标知识实际使用、认知层级、干扰项、完整清晰度、与参考题的
近重复。若一题存在明确数学错误、目标知识不对齐或近重复，不能选它。若没有可靠
优势，输出 tie。不得因篇幅、位置或标签偏好。

<objective_json>
{json.dumps(objective, ensure_ascii=False, indent=2)}
</objective_json>
<reference_question>
{reference_question}
</reference_question>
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
    eqpr: CandidateItem,
    cars: CandidateItem,
    reference_question: str,
) -> dict[str, Any]:
    orders = [("eqpr", eqpr, "cars", cars), ("cars", cars, "eqpr", eqpr)]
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--baseline-output-root",
        default="",
        help="Optional frozen output directory from which EQPR results are read.",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text())
    contracts = {
        row["id"]: GapContract.from_dict(row)
        for row in read_jsonl(resolve(config["experiment"]["contracts_path"]))
    }
    gold = {
        str(row["contract_id"]): str(row.get("gold_question", ""))
        for row in read_jsonl(resolve(config["experiment"]["gold_path"]))
    }
    output_root = resolve(config["outputs"]["directory"]) / "pairwise_winrate"
    baseline_output_root = (
        resolve(args.baseline_output_root)
        if args.baseline_output_root
        else resolve(config["outputs"]["directory"])
    )
    client = OpenAICompatibleJSONClient(config["scoring"])

    def run_one(contract_id: str) -> dict[str, Any]:
        path = output_root / f"{contract_id}.json"
        if args.resume and path.exists():
            return read_json(path)
        eqpr = CandidateItem.from_dict(
            read_json(
                baseline_output_root
                / "eqpr"
                / contract_id
                / "result.json"
            )["item"]
        )
        cars = CandidateItem.from_dict(
            read_json(
                resolve(config["outputs"]["directory"])
                / args.candidate_method
                / contract_id
                / "result.json"
            )["item"]
        )
        row = {
            "contract_id": contract_id,
            "comparison": compare_one(
                client,
                contracts[contract_id],
                eqpr,
                cars,
                gold.get(contract_id, ""),
            ),
        }
        write_json(path, row)
        return row

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_one, contract_id): contract_id
            for contract_id in contracts
        }
        for index, future in enumerate(
            concurrent.futures.as_completed(futures), start=1
        ):
            row = future.result()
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
        "n": len(rows),
        # Pairwise ballots use the blinded display label "cars", whereas the
        # filesystem/method identifier is e.g. "cars_incumbent_anchored".
        "cars_wins": counts["cars"],
        "eqpr_wins": counts["eqpr"],
        "ties": counts["tie"],
        "cars_win_rate_all": counts["cars"] / max(1, len(rows)),
        "cars_win_rate_decisive": counts["cars"]
        / max(1, counts["cars"] + counts["eqpr"]),
        "pairwise_cost": cost.to_dict(),
    }
    write_json(output_root / "rows.json", rows)
    write_json(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
