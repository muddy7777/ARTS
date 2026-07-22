from copy import deepcopy
from pathlib import Path

import pytest

from cat_gap.contracts import load_contract
from cat_gap.io import read_jsonl
from cat_gap.llm import SequenceJSONClient
from cat_gap.models import CandidateItem
from cat_gap.relative_scoring import (
    aggregate_setwise_rankings,
    score_setwise,
    score_setwise_consensus,
    select_fused_setwise_winner,
    setwise_critic_messages,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "configs/contract.schema.v1.json"
CONTRACT_PATH = ROOT / "data/contracts/pilot_arithmetic_001.json"
CASES = ROOT / "data/adversarial/verifier_cases_v1.jsonl"


def candidate(case_index: int) -> CandidateItem:
    return CandidateItem.from_dict(deepcopy(read_jsonl(CASES)[case_index]["item"]))


def test_setwise_prompt_uses_opaque_ids_and_complete_questions() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    messages = setwise_critic_messages(
        contract,
        [("C7", candidate(0)), ("C2", candidate(1))],
    )
    prompt = "\n".join(message["content"] for message in messages)
    assert "C7" in prompt and "C2" in prompt
    assert "某数的3倍加2等于14" in prompt
    assert "candidate_id" in prompt
    assert "位置或编号" in prompt


def test_setwise_ranking_requires_exact_candidate_ids() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    with pytest.raises(ValueError, match="exactly"):
        score_setwise(
            SequenceJSONClient(
                [{"ranking": ["C1", "UNKNOWN"], "reason": "invalid"}]
            ),
            contract,
            [("C1", candidate(0)), ("C2", candidate(1))],
        )


def test_deterministic_failure_can_override_relative_preference() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    candidates = [("BROKEN", candidate(1)), ("VALID", candidate(0))]
    ranking = score_setwise(
        SequenceJSONClient(
            [{"ranking": ["BROKEN", "VALID"], "reason": "surface preference"}]
        ),
        contract,
        candidates,
    )
    assert ranking.winner_id == "BROKEN"
    assert (
        select_fused_setwise_winner(
            contract,
            candidates,
            ranking,
            hard_failure_penalty=4.0,
        )
        == "VALID"
    )


def test_aggregate_rankings_uses_borda_consensus() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    candidates = [
        ("A", candidate(0)),
        ("B", candidate(0)),
        ("C", candidate(0)),
    ]
    client = SequenceJSONClient(
        [
            {"ranking": ["A", "B", "C"]},
            {"ranking": ["B", "A", "C"]},
            {"ranking": ["B", "C", "A"]},
        ]
    )
    rankings = [
        score_setwise(client, contract, candidates)
        for _ in range(3)
    ]
    winner, values = aggregate_setwise_rankings(
        contract, candidates, rankings
    )
    assert winner == "B"
    assert values["B"] > values["A"] > values["C"]


def test_consensus_randomizes_ids_and_returns_candidate_feedback() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)

    class InspectingClient:
        model = "inspect"

        def __init__(self):
            self.id_sets = []

        def complete_json(self, messages):
            import json

            from cat_gap.llm import LLMResponse
            from cat_gap.models import UsageCost

            content = messages[-1]["content"]
            raw = content.split("<candidate_set_json>", 1)[1].split(
                "</candidate_set_json>", 1
            )[0]
            rows = json.loads(raw)
            ids = [row["candidate_id"] for row in rows]
            self.id_sets.append(ids)
            return LLMResponse(
                payload={
                    "ranking": ids,
                    "evaluations": {
                        candidate_id: {
                            "defects": [f"defect-{index}"],
                            "direction": f"direction-{index}",
                            "confidence": 0.8,
                        }
                        for index, candidate_id in enumerate(ids)
                    },
                },
                model=self.model,
                usage=UsageCost(calls=1),
            )

    client = InspectingClient()
    consensus = score_setwise_consensus(
        client,
        contract,
        [("anchor", candidate(0)), ("child", candidate(1))],
        repeats=2,
        tie_break_repeat=False,
        seed=7,
    )
    assert len(client.id_sets) == 2
    assert client.id_sets[0] != client.id_sets[1]
    assert all(
        not any(value in {"anchor", "child"} for value in id_set)
        for id_set in client.id_sets
    )
    assert set(consensus.feedback) == {"anchor", "child"}
    assert consensus.usage.calls == 2


class AdaptiveConsensusClient:
    model = "adaptive-consensus-test"

    def __init__(self, winners: list[str], confidences: list[float]):
        self.winners = winners
        self.confidences = confidences
        self.calls = 0

    def complete_json(self, messages):
        import json

        from cat_gap.llm import LLMResponse
        from cat_gap.models import UsageCost

        rows = json.loads(
            messages[-1]["content"]
            .split("<candidate_set_json>", 1)[1]
            .split("</candidate_set_json>", 1)[0]
        )
        desired_answer = self.winners[self.calls]
        confidence = self.confidences[self.calls]
        self.calls += 1
        ordered = sorted(
            rows,
            key=lambda row: row["answer"] != desired_answer,
        )
        return LLMResponse(
            payload={
                "ranking": [row["candidate_id"] for row in ordered],
                "evaluations": {
                    row["candidate_id"]: {
                        "defects": [],
                        "direction": "test",
                        "confidence": confidence,
                    }
                    for row in rows
                },
            },
            model=self.model,
            usage=UsageCost(calls=1),
        )


def test_adaptive_consensus_accepts_one_high_confidence_ranking() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    client = AdaptiveConsensusClient(["B"], [0.9])
    consensus = score_setwise_consensus(
        client,
        contract,
        [("valid", candidate(0)), ("broken", candidate(1))],
        repeats=2,
        adaptive_repeat=True,
        min_winner_confidence=0.8,
    )
    assert client.calls == 1
    assert consensus.repeats == 1


def test_adaptive_consensus_repeats_low_confidence_ranking() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    client = AdaptiveConsensusClient(["B", "B"], [0.3, 0.9])
    consensus = score_setwise_consensus(
        client,
        contract,
        [("valid", candidate(0)), ("broken", candidate(1))],
        repeats=2,
        adaptive_repeat=True,
        min_winner_confidence=0.8,
    )
    assert client.calls == 2
    assert consensus.repeats == 2


def test_adaptive_consensus_uses_tiebreak_only_for_winner_disagreement() -> None:
    contract = load_contract(CONTRACT_PATH, SCHEMA)
    client = AdaptiveConsensusClient(
        ["B", "C", "B"], [0.3, 0.9, 0.9]
    )
    consensus = score_setwise_consensus(
        client,
        contract,
        [("valid", candidate(0)), ("broken", candidate(1))],
        repeats=2,
        adaptive_repeat=True,
        min_winner_confidence=0.8,
        tie_break_repeat=True,
    )
    assert client.calls == 3
    assert consensus.repeats == 3
