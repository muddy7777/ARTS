from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass, field
from typing import Any

from .baselines import MethodResult
from .diagnosis import PatchRequest, diagnose, merge_patch_requests
from .eqpr_scoring import CriticScore, objective_payload, score_with_eqpr_critic
from .llm import JSONClient
from .layered_verification import (
    LayeredVerification,
    verify_with_independent_fallback,
)
from .models import (
    CandidateItem,
    FormalRepresentation,
    GapContract,
    UsageCost,
    VerificationReport,
)
from .prompts import direct_generation_messages
from .verification import verify_candidate
from .relative_scoring import score_setwise_consensus


def _item_from_response(
    payload: dict[str, Any],
    *,
    parent: CandidateItem | None = None,
    item_id: str | None = None,
    contract_id: str | None = None,
) -> CandidateItem:
    nested = (
        payload.get("item")
        or payload.get("candidate")
        or (
            payload.get("question")
            if isinstance(payload.get("question"), dict)
            else None
        )
    )
    data = dict(nested) if isinstance(nested, dict) else dict(payload)
    thought = str(
        data.pop("question_design_thought", "")
        or data.pop("thought", "")
        or payload.get("question_design_thought", "")
        or payload.get("thought", "")
    ).strip()
    if isinstance(nested, dict) and isinstance(payload.get("metadata"), dict):
        data.setdefault("metadata", dict(payload["metadata"]))
    # A reflection edge may return only changed fields even when the prompt
    # requests the full schema. Missing fields mean "unchanged from parent";
    # explicit values, including null formal evidence, still take precedence.
    # Root generation remains strict because it has no parent to inherit from.
    if parent is not None:
        parent_data = parent.to_dict()
        for field_name in (
            "stem",
            "answer",
            "rationale",
            "formal_representation",
        ):
            data.setdefault(field_name, parent_data[field_name])
        data["options"] = {
            **parent.options,
            **dict(data.get("options") or {}),
        }
        data["declared_attributes"] = {
            **parent.declared_attributes,
            **dict(data.get("declared_attributes") or {}),
        }
        data["metadata"] = {
            **parent.metadata,
            **dict(data.get("metadata") or {}),
        }
        data["id"] = parent.id
        data["contract_id"] = parent.contract_id
    if item_id is not None:
        data.setdefault("id", item_id)
    if contract_id is not None:
        data.setdefault("contract_id", contract_id)
    item = CandidateItem.from_dict(data)
    if thought:
        item.metadata["thought"] = thought
    return item


class PlanThenGenerate:
    name = "plan_then_generate"

    def __init__(self, client: JSONClient):
        self.client = client

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        cost = UsageCost()
        plan_response = self.client.complete_json(plan_messages(contract))
        cost.add(plan_response.usage)
        generation = self.client.complete_json(
            plan_generation_messages(contract, item_id, plan_response.payload)
        )
        cost.add(generation.usage)
        item = _item_from_response(generation.payload)
        report = verify_candidate(item, contract)
        return MethodResult(
            method=self.name,
            item=item,
            report=report,
            cost=cost,
            trace=[
                {
                    "stage": "plan",
                    "model": plan_response.model,
                    "plan": plan_response.payload,
                    "cost": plan_response.usage.to_dict(),
                },
                {
                    "stage": "generate",
                    "model": generation.model,
                    "cost": generation.usage.to_dict(),
                },
            ],
            termination_reason="plan_and_generate_complete",
        )


class BestOfN:
    name = "best_of_n"

    def __init__(self, client: JSONClient, n: int = 3):
        if n < 2:
            raise ValueError("BestOfN requires n >= 2")
        self.client = client
        self.n = n

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        cost = UsageCost()
        candidates: list[tuple[CandidateItem, CriticScore]] = []
        trace: list[dict[str, Any]] = []
        for candidate_index in range(self.n):
            response = self.client.complete_json(
                direct_generation_messages(
                    contract, f"{item_id}-candidate{candidate_index + 1}"
                )
            )
            cost.add(response.usage)
            item = _item_from_response(response.payload)
            score = score_with_eqpr_critic(self.client, contract, item)
            cost.add(score.usage)
            candidates.append((item, score))
            trace.append(
                {
                    "stage": "candidate",
                    "candidate_index": candidate_index,
                    "score": score.to_dict(),
                    "generation_cost": response.usage.to_dict(),
                }
            )
        best_item, best_score = max(candidates, key=lambda pair: pair[1].score)
        best_item.id = item_id
        return MethodResult(
            method=self.name,
            item=best_item,
            report=verify_candidate(best_item, contract),
            cost=cost,
            trace=trace,
            termination_reason=f"selected_best_of_{self.n}_score_{best_score.score}",
        )


@dataclass
class SearchNode:
    node_id: int
    item: CandidateItem
    critic: CriticScore
    generation_cost: UsageCost
    parent_id: int | None = None
    depth: int = 0
    visits: int = 0
    value_sum: float = 0.0
    children: list[int] = field(default_factory=list)
    report: VerificationReport | None = None
    cumulative_tokens: int = 0
    action: str = "initial_generation"
    prior: float = 1.0
    relative_edge_reward: float = 0.0
    path_relative_reward: float = 0.0
    relative_rank: int | None = None
    relative_group_size: int | None = None
    comparison_anchor_id: int | None = None
    validation: LayeredVerification | None = None
    setwise_repeats_used: int | None = None
    repair_history: list[dict[str, Any]] = field(default_factory=list)
    risk_flags: tuple[str, ...] = ()
    unmet_targets: tuple[str, ...] = ()
    unit_consistent: bool | None = None
    unit_evidence: str = ""
    recommended_action: str = "holistic"
    used_actions: list[str] = field(default_factory=list)
    expansion_attempts: int = 0
    duplicate_attempts: int = 0
    saturated: bool = False
    final_selection_rank: int | None = None
    final_selection_repeats: int | None = None
    root_generation_attempts: int = 1
    rejected_root_attempts: list[dict[str, Any]] = field(
        default_factory=list
    )

    @property
    def mean_value(self) -> float:
        return self.value_sum / self.visits if self.visits else self.score

    @property
    def score(self) -> float:
        return self.critic.score

    @property
    def direction(self) -> str:
        return self.critic.direction

    @property
    def design_thought(self) -> str:
        return str(self.item.metadata.get("thought", "")).strip()


def search_trajectory(
    nodes: dict[int, SearchNode], node_id: int
) -> list[dict[str, Any]]:
    trajectory: list[dict[str, Any]] = []
    current: SearchNode | None = nodes[node_id]
    while current is not None:
        trajectory.append(
            {
                "node_id": current.node_id,
                "depth": current.depth,
                "design_thought": current.design_thought,
                "question": current.item.stem,
                "options": current.item.options,
                "answer": current.item.answer,
                "rationale": current.item.rationale,
                "critic_score": current.score,
                "critic_direction": current.direction,
            }
        )
        current = (
            nodes[current.parent_id]
            if current.parent_id is not None
            else None
        )
    return list(reversed(trajectory))


def has_explicit_failures(report: VerificationReport) -> bool:
    return any(finding.status.value == "fail" for finding in report.findings)


def generate_search_root(
    client: JSONClient,
    contract: GapContract,
    item_id: str,
    cost: UsageCost,
) -> tuple[CandidateItem, UsageCost]:
    response = client.complete_json(direct_generation_messages(contract, item_id))
    cost.add(response.usage)
    return (
        _item_from_response(
            response.payload,
            item_id=item_id,
            contract_id=contract.id,
        ),
        response.usage,
    )


def select_search_path(
    nodes: dict[int, SearchNode],
    *,
    depth_limit: int,
    exploration_weight: float,
    exploitation_value: Any = None,
    exploration_bonus: Any = None,
) -> list[int]:
    value = exploitation_value or (lambda node: node.mean_value)
    path = [0]
    current = nodes[0]
    while current.children and current.depth < depth_limit:
        parent_visits = max(1, current.visits)

        def uct(node_id: int) -> float:
            child = nodes[node_id]
            exploration = (
                float(exploration_bonus(current, child, exploration_weight))
                if exploration_bonus is not None
                else exploration_weight
                * math.sqrt(
                    math.log(parent_visits + 1) / max(1, child.visits)
                )
            )
            return float(value(child)) + exploration

        selected_id = max(current.children, key=uct)
        path.append(selected_id)
        current = nodes[selected_id]
    return path


def backpropagate_search_reward(
    nodes: dict[int, SearchNode],
    path: list[int],
    reward: float,
) -> None:
    for node_id in path:
        nodes[node_id].visits += 1
        nodes[node_id].value_sum += reward


def structured_relative_reward(
    *,
    rank_delta: float,
    failure_delta: int,
    validation_delta: float,
    risk_delta: int,
    unmet_delta: int,
    deterministic_failure_penalty: float,
    material_risk_penalty: float,
    unmet_target_penalty: float,
) -> float:
    """Combine relative quality and process evidence into one edge reward."""

    return (
        5.0 * rank_delta
        - deterministic_failure_penalty * failure_delta
        + validation_delta
        - material_risk_penalty * risk_delta
        - unmet_target_penalty * unmet_delta
    )


class EQPR:
    name = "eqpr"

    def __init__(
        self,
        client: JSONClient,
        *,
        iterations: int = 2,
        depth_limit: int = 2,
        expand_width: int = 2,
        exploration_weight: float = 2.5,
    ):
        self.client = client
        self.iterations = iterations
        self.depth_limit = depth_limit
        self.expand_width = expand_width
        self.exploration_weight = exploration_weight

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        cost = UsageCost()
        root_item, initial_usage = generate_search_root(
            self.client, contract, item_id, cost
        )
        root_score = score_with_eqpr_critic(self.client, contract, root_item)
        cost.add(root_score.usage)
        nodes = {
            0: SearchNode(
                node_id=0,
                item=root_item,
                critic=root_score,
                generation_cost=initial_usage,
                cumulative_tokens=cost.total_tokens,
            )
        }
        next_id = 1

        for _ in range(self.iterations):
            path = self._select(nodes)
            leaf = nodes[path[-1]]
            if leaf.depth < self.depth_limit:
                for branch in range(self.expand_width):
                    response = self.client.complete_json(
                        eqpr_reflection_messages(
                            contract,
                            leaf.item,
                            leaf.direction,
                            branch,
                            trajectory=search_trajectory(
                                nodes, leaf.node_id
                            ),
                        )
                    )
                    cost.add(response.usage)
                    child_item = _item_from_response(
                        response.payload, parent=leaf.item
                    )
                    critic = score_with_eqpr_critic(self.client, contract, child_item)
                    cost.add(critic.usage)
                    child = SearchNode(
                        node_id=next_id,
                        item=child_item,
                        critic=critic,
                        generation_cost=response.usage,
                        parent_id=leaf.node_id,
                        depth=leaf.depth + 1,
                        cumulative_tokens=cost.total_tokens,
                    )
                    nodes[next_id] = child
                    leaf.children.append(next_id)
                    next_id += 1
                best_child_id = max(leaf.children, key=lambda node_id: nodes[node_id].score)
                path.append(best_child_id)
            reward = nodes[path[-1]].score
            backpropagate_search_reward(nodes, path, reward)

        selected = max(nodes.values(), key=lambda node: node.score)
        selected.item.id = item_id
        trace = [
            {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "depth": node.depth,
                "score": node.score,
                "design_thought": node.design_thought,
                "direction": node.direction,
                "visits": node.visits,
                "mean_value": node.mean_value,
                "children": node.children,
            }
            for node in nodes.values()
        ]
        return MethodResult(
            method=self.name,
            item=selected.item,
            report=verify_candidate(selected.item, contract),
            cost=cost,
            trace=trace,
            termination_reason=f"selected_node_{selected.node_id}_score_{selected.score}",
        )

    def _select(self, nodes: dict[int, SearchNode]) -> list[int]:
        return select_search_path(
            nodes,
            depth_limit=self.depth_limit,
            exploration_weight=self.exploration_weight,
        )


class CATGapRepairSearch:
    name = "cat_gap_repair_search"

    def __init__(
        self,
        client: JSONClient,
        *,
        setwise_client: JSONClient | None = None,
        iterations: int = 2,
        depth_limit: int = 2,
        branch_width: int = 2,
        exploration_weight: float = 2.5,
        cost_penalty: float = 0.0001,
        deterministic_failure_penalty: float = 4.0,
        score_threshold: float = 8.0,
        min_utility_gain: float = 0.1,
        no_gain_patience: int = 2,
        enforce_contract_call_budget: bool = True,
        enforce_contract_token_budget: bool = True,
        enforce_contract_latency_budget: bool = True,
        max_total_tokens_override: int | None = None,
        verification_client: JSONClient | None = None,
        setwise_repeats: int = 2,
        setwise_tie_break_repeat: bool = True,
        setwise_adaptive_repeat: bool = False,
        setwise_min_winner_confidence: float = 0.8,
        setwise_repeat_on_material_risk: bool = False,
        min_consensus_agreement: float = 2 / 3,
        max_immediate_patch_rounds: int = 2,
        max_root_generation_attempts: int = 1,
        progressive_widening: bool = False,
        progressive_widening_k: float = 1.0,
        progressive_widening_alpha: float = 0.5,
        max_children_per_node: int | None = None,
        max_duplicate_attempts: int = 2,
        max_critical_duplicate_attempts: int = 0,
        use_typed_actions: bool = False,
        material_risk_penalty: float = 0.0,
        unmet_target_penalty: float = 0.0,
        use_structured_process_evidence: bool = True,
        critical_risk_penalty: float = 0.0,
        final_setwise_candidates: int = 1,
        final_setwise_repeats: int = 2,
        final_setwise_adaptive_repeat: bool = False,
        max_risk_resolution_iterations: int = 0,
    ):
        self.client = client
        self.setwise_client = setwise_client or client
        self.iterations = iterations
        self.depth_limit = depth_limit
        self.branch_width = branch_width
        self.exploration_weight = exploration_weight
        self.cost_penalty = cost_penalty
        self.deterministic_failure_penalty = deterministic_failure_penalty
        self.score_threshold = score_threshold
        self.min_utility_gain = min_utility_gain
        self.no_gain_patience = no_gain_patience
        self.enforce_contract_call_budget = enforce_contract_call_budget
        self.enforce_contract_token_budget = enforce_contract_token_budget
        self.enforce_contract_latency_budget = enforce_contract_latency_budget
        self.max_total_tokens_override = max_total_tokens_override
        self.verification_client = verification_client
        self.setwise_repeats = setwise_repeats
        self.setwise_tie_break_repeat = setwise_tie_break_repeat
        self.setwise_adaptive_repeat = setwise_adaptive_repeat
        self.setwise_min_winner_confidence = setwise_min_winner_confidence
        self.setwise_repeat_on_material_risk = (
            setwise_repeat_on_material_risk
        )
        self.min_consensus_agreement = min_consensus_agreement
        self.max_immediate_patch_rounds = max_immediate_patch_rounds
        self.max_root_generation_attempts = max(
            1, max_root_generation_attempts
        )
        self.progressive_widening = progressive_widening
        self.progressive_widening_k = progressive_widening_k
        self.progressive_widening_alpha = progressive_widening_alpha
        self.max_children_per_node = (
            max_children_per_node
            if max_children_per_node is not None
            else branch_width
        )
        self.max_duplicate_attempts = max_duplicate_attempts
        self.max_critical_duplicate_attempts = (
            max_critical_duplicate_attempts
        )
        self.use_typed_actions = use_typed_actions
        self.material_risk_penalty = material_risk_penalty
        self.unmet_target_penalty = unmet_target_penalty
        self.use_structured_process_evidence = (
            use_structured_process_evidence
        )
        self.critical_risk_penalty = critical_risk_penalty
        self.final_setwise_candidates = final_setwise_candidates
        self.final_setwise_repeats = final_setwise_repeats
        self.final_setwise_adaptive_repeat = (
            final_setwise_adaptive_repeat
        )
        self.max_risk_resolution_iterations = max(
            0, max_risk_resolution_iterations
        )

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        cost = UsageCost()
        root_item, initial_usage = generate_search_root(
            self.client, contract, item_id, cost
        )
        root_report = verify_candidate(root_item, contract)
        root_report, root_critic = self._evaluate_candidate(
            contract, root_item, root_report, cost
        )
        root = SearchNode(
            node_id=0,
            item=root_item,
            critic=root_critic,
            generation_cost=initial_usage,
            report=root_report,
            depth=0,
            cumulative_tokens=cost.total_tokens,
        )
        nodes = {0: root}
        next_id = 1
        seen = {candidate_fingerprint(root_item)}
        termination_reason = "iterations"
        no_gain_rounds = 0

        for _ in range(self.iterations):
            current_best = max(nodes.values(), key=self._rank_key)
            if self._quality_reward(current_best) >= self.score_threshold:
                termination_reason = "quality_threshold"
                break
            budget_reason = self._budget_reason(contract, cost)
            if budget_reason:
                termination_reason = budget_reason
                break
            path = self._select(nodes)
            parent = nodes[path[-1]]
            if parent.depth >= self.depth_limit:
                backpropagate_search_reward(nodes, path, self._utility(parent))
                termination_reason = "depth_limit"
                break
            assert parent.report is not None
            patches = diagnose(parent.report)
            use_typed_patches = bool(patches)
            branch_count = (
                min(self.branch_width, len(patches))
                if use_typed_patches
                else self.branch_width
            )
            branch_priors = (
                normalized_patch_priors(patches[:branch_count])
                if use_typed_patches
                else [1.0 / branch_count] * branch_count
            )
            children: list[SearchNode] = []
            for branch in range(branch_count):
                if self._budget_reason(contract, cost):
                    break
                patch_usage = UsageCost()
                item: CandidateItem | None = None
                if use_typed_patches:
                    patch = patches[branch]
                    messages = cat_patch_messages(
                        contract,
                        parent.item,
                        parent.report.to_dict(),
                        patch,
                        parent.critic.direction,
                        branch,
                    )
                    for patch_attempt in range(2):
                        if self._budget_reason(contract, cost):
                            break
                        response = self.client.complete_json(messages)
                        cost.add(response.usage)
                        patch_usage.add(response.usage)
                        try:
                            item = apply_candidate_patch(
                                parent.item, response.payload, patch
                            )
                            break
                        except ValueError:
                            if patch_attempt == 1:
                                raise
                            import json

                            messages = [
                                *messages,
                                {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        response.payload,
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    )[:2000],
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        "上一个响应违反 Patch Schema。重新只输出 "
                                        '{"changes":{...}}；changes 的键必须来自 '
                                        "allowed_fields，不得包含 item、contract_id "
                                        "或未修改字段。"
                                    ),
                                },
                            ]
                    action = patch.patch_type.value
                else:
                    response = self.client.complete_json(
                        eqpr_reflection_messages(
                            contract,
                            parent.item,
                            parent.direction,
                            branch,
                            trajectory=search_trajectory(
                                nodes, parent.node_id
                            ),
                        )
                    )
                    cost.add(response.usage)
                    patch_usage.add(response.usage)
                    item = _item_from_response(
                        response.payload, parent=parent.item
                    )
                    action = "eqpr_reflection"
                if item is None:
                    break
                fingerprint = candidate_fingerprint(item)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                report = verify_candidate(item, contract)
                report, critic = self._evaluate_candidate(
                    contract, item, report, cost
                )
                child = SearchNode(
                    node_id=next_id,
                    item=item,
                    critic=critic,
                    generation_cost=patch_usage,
                    report=report,
                    parent_id=parent.node_id,
                    depth=parent.depth + 1,
                    cumulative_tokens=(
                        parent.cumulative_tokens
                        + patch_usage.total_tokens
                        + critic.usage.total_tokens
                    ),
                    action=action,
                    prior=branch_priors[branch],
                )
                children.append(child)
                nodes[next_id] = child
                parent.children.append(next_id)
                next_id += 1
                if self._budget_reason(contract, cost):
                    break
            if not children:
                termination_reason = (
                    self._budget_reason(contract, cost) or "no_novel_children"
                )
                break
            best_child = max(children, key=self._rank_key)
            path.append(best_child.node_id)
            backpropagate_search_reward(nodes, path, self._utility(best_child))
            if not self._has_utility_gain(parent, best_child):
                no_gain_rounds += 1
            else:
                no_gain_rounds = 0
            if no_gain_rounds >= self.no_gain_patience:
                termination_reason = "no_utility_gain_patience"
                break

        best = max(nodes.values(), key=self._rank_key)
        best.item.id = item_id
        assert best.report is not None
        best.report.item_id = item_id
        trace = [
            {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "depth": node.depth,
                "score": node.score,
                "design_thought": node.design_thought,
                "quality_reward": self._quality_reward(node),
                "search_utility": self._utility(node),
                "direction": node.direction,
                "visits": node.visits,
                "mean_value": node.mean_value,
                "children": node.children,
                "action": node.action,
                "prior": node.prior,
                "patch_type": (
                    node.action
                    if node.action
                    not in {"initial_generation", "eqpr_reflection"}
                    else None
                ),
                "gate_passed": (
                    None if node.report is None else node.report.gate_passed
                ),
                "decision": (
                    None if node.report is None else node.report.decision.value
                ),
                "generation_cost": node.generation_cost.to_dict(),
                "cumulative_tokens": node.cumulative_tokens,
            }
            for node in nodes.values()
        ]
        return MethodResult(
            method=self.name,
            item=best.item,
            report=best.report,
            cost=cost,
            trace=trace,
            termination_reason=(
                f"{termination_reason}:selected_depth_{best.depth}"
                f"_score_{best.critic.score}"
            ),
        )

    def _evaluate_candidate(
        self,
        contract: GapContract,
        item: CandidateItem,
        report: VerificationReport,
        cost: UsageCost,
    ) -> tuple[VerificationReport, CriticScore]:
        critic = score_with_eqpr_critic(self.client, contract, item)
        cost.add(critic.usage)
        return report, critic

    def _select(self, nodes: dict[int, SearchNode]) -> list[int]:
        return select_search_path(
            nodes,
            depth_limit=self.depth_limit,
            exploration_weight=self.exploration_weight,
            exploitation_value=self._tree_exploitation,
            exploration_bonus=self._puct_exploration,
        )

    def _tree_exploitation(self, candidate: SearchNode) -> float:
        return candidate.mean_value if candidate.visits else self._utility(candidate)

    @staticmethod
    def _puct_exploration(
        parent: SearchNode, child: SearchNode, exploration_weight: float
    ) -> float:
        return (
            exploration_weight
            * child.prior
            * math.sqrt(max(1, parent.visits))
            / (1 + child.visits)
        )

    def _utility(self, candidate: SearchNode) -> float:
        return (
            self._quality_reward(candidate)
            - self.cost_penalty * candidate.cumulative_tokens
        )

    def _quality_reward(self, candidate: SearchNode) -> float:
        assert candidate.report is not None
        deterministic_penalty = (
            self.deterministic_failure_penalty
            * len(candidate.report.hard_failures)
        )
        return candidate.critic.score - deterministic_penalty

    def _rank_key(self, candidate: SearchNode) -> float:
        return self._utility(candidate)

    def _has_utility_gain(
        self, parent: SearchNode, child: SearchNode
    ) -> bool:
        return self._utility(child) >= self._utility(parent) + self.min_utility_gain

    def _budget_reason(
        self, contract: GapContract, cost: UsageCost
    ) -> str | None:
        if self.enforce_contract_token_budget:
            token_limit = (
                self.max_total_tokens_override
                if self.max_total_tokens_override is not None
                else contract.budget.max_total_tokens
            )
            if cost.total_tokens >= token_limit:
                return "token_budget"
        if (
            self.enforce_contract_call_budget
            and cost.calls >= contract.budget.max_calls
        ):
            return "call_budget"
        if (
            self.enforce_contract_latency_budget
            and contract.budget.max_latency_ms is not None
            and cost.latency_ms >= contract.budget.max_latency_ms
        ):
            return "latency_budget"
        return None


class CARSParentAnchored(CATGapRepairSearch):
    """Experimental CARS value definition using the parent as a local anchor.

    The setwise critic ranks the parent and all newly generated children in one
    opaque, randomized set. Each edge receives a signed improvement reward
    relative to the parent's rank. Path values therefore remain comparable
    across expansion groups without introducing an absolute LLM score.
    """

    name = "cars_parent_anchored"
    anchor_mode = "parent"

    def run(self, contract: GapContract, item_id: str) -> MethodResult:
        cost = UsageCost()
        rejected_root_attempts: list[dict[str, Any]] = []
        for root_attempt in range(self.max_root_generation_attempts):
            root_item, initial_usage = generate_search_root(
                self.client, contract, item_id, cost
            )
            root_report = verify_candidate(root_item, contract)
            root_item, root_report, root_repair_history = (
                self._repair_before_admission(
                    contract,
                    root_item,
                    root_report,
                    cost,
                    initial_usage,
                    direction="修复初始候选中的确定性验证失败。",
                    branch=root_attempt,
                )
            )
            if not has_explicit_failures(root_report):
                break
            rejected_root_attempts.append(
                {
                    "attempt": root_attempt + 1,
                    "hard_failure_count": len(
                        root_report.hard_failures
                    ),
                    "repair_history": root_repair_history,
                }
            )
        if has_explicit_failures(root_report):
            root_item.id = item_id
            root_report.item_id = item_id
            return MethodResult(
                method=self.name,
                item=root_item,
                report=root_report,
                cost=cost,
                trace=[
                    {
                        "stage": "root_admission_rejected",
                        "hard_failure_count": len(root_report.hard_failures),
                        "repair_history": root_repair_history,
                        "rejected_root_attempts": rejected_root_attempts,
                    }
                ],
                termination_reason="unrepaired_root_failure",
            )
        root_validation = verify_with_independent_fallback(
            None,
            contract,
            root_item,
            root_report,
        )
        # The absolute root critic is used only to obtain the first reflection
        # direction. It is not used as the CARS tree value.
        root_critic = score_with_eqpr_critic(
            self.client, contract, root_item
        )
        cost.add(root_critic.usage)
        root = SearchNode(
            node_id=0,
            item=root_item,
            critic=root_critic,
            generation_cost=initial_usage,
            report=root_report,
            depth=0,
            cumulative_tokens=cost.total_tokens,
            path_relative_reward=0.0,
            validation=root_validation,
            repair_history=root_repair_history,
            root_generation_attempts=len(rejected_root_attempts) + 1,
            rejected_root_attempts=rejected_root_attempts,
        )
        nodes = {0: root}
        next_id = 1
        seen = {candidate_fingerprint(root_item)}
        termination_reason = "iterations"
        no_gain_rounds = 0

        total_iteration_limit = (
            self.iterations + self.max_risk_resolution_iterations
        )
        for iteration in range(total_iteration_limit):
            if iteration >= self.iterations:
                current_best = max(
                    nodes.values(), key=self._final_rank
                )
                if self._critical_risk_count(current_best) == 0:
                    termination_reason = "critical_risk_resolved"
                    break
            budget_reason = self._budget_reason(contract, cost)
            if budget_reason:
                termination_reason = budget_reason
                break
            path = self._select_relative(nodes)
            if not path:
                termination_reason = "tree_exhausted"
                break
            parent = nodes[path[-1]]
            if parent.depth >= self.depth_limit:
                raise RuntimeError(
                    "relative selector returned a non-expandable depth-limit node"
                )
            assert parent.report is not None
            if has_explicit_failures(parent.report):
                raise RuntimeError("a deterministic-fail node entered the CARS tree")
            branch_count = (
                1 if self.progressive_widening else self.branch_width
            )
            generated: list[
                tuple[
                    CandidateItem,
                    VerificationReport,
                    UsageCost,
                    str,
                    float,
                    list[dict[str, Any]],
                ]
            ] = []
            for branch in range(branch_count):
                if self._budget_reason(contract, cost):
                    break
                item: CandidateItem | None = None
                action_focus = "holistic"
                action_prior = 1.0 / branch_count
                generation_usage = UsageCost()
                duplicate_attempt_limit = max(
                    self.max_duplicate_attempts,
                    (
                        self.max_critical_duplicate_attempts
                        if self._critical_risk_count(parent) > 0
                        else 0
                    ),
                )
                for _ in range(duplicate_attempt_limit + 1):
                    action_focus, action_prior = self._next_reflection_action(
                        parent
                    )
                    parent.used_actions.append(action_focus)
                    parent.expansion_attempts += 1
                    response = self.client.complete_json(
                        eqpr_reflection_messages(
                            contract,
                            parent.item,
                            parent.direction,
                            parent.expansion_attempts - 1,
                            trajectory=search_trajectory(
                                nodes, parent.node_id
                            ),
                            action_focus=(
                                action_focus
                                if self.use_typed_actions
                                else None
                            ),
                            unmet_targets=(
                                parent.unmet_targets
                                if self.use_structured_process_evidence
                                else ()
                            ),
                        )
                    )
                    cost.add(response.usage)
                    generation_usage.add(response.usage)
                    candidate = _item_from_response(
                        response.payload, parent=parent.item
                    )
                    fingerprint = candidate_fingerprint(candidate)
                    if fingerprint not in seen:
                        item = candidate
                        seen.add(fingerprint)
                        break
                    parent.duplicate_attempts += 1
                if item is None:
                    parent.saturated = True
                    continue
                action = (
                    f"eqpr_reflection:{action_focus}"
                    if self.use_typed_actions
                    else "eqpr_reflection"
                )
                report = verify_candidate(item, contract)
                item, report, repair_history = self._repair_before_admission(
                    contract,
                    item,
                    report,
                    cost,
                    generation_usage,
                    direction=parent.direction,
                    branch=branch,
                )
                if has_explicit_failures(report):
                    continue
                repaired_fingerprint = candidate_fingerprint(item)
                if repaired_fingerprint != fingerprint:
                    if repaired_fingerprint in seen:
                        continue
                    seen.add(repaired_fingerprint)
                    action += "+repair_failures"
                generated.append(
                    (
                        item,
                        report,
                        generation_usage,
                        action,
                        action_prior,
                        repair_history,
                    )
                )
            if not generated:
                budget_reason = self._budget_reason(contract, cost)
                if budget_reason:
                    termination_reason = budget_reason
                    break
                # A duplicate or irreparable proposal saturates only this
                # state. Other expandable nodes remain eligible.
                if self._select_relative(nodes):
                    termination_reason = "local_state_saturated"
                    continue
                termination_reason = "tree_exhausted"
                break

            anchor = (
                parent
                if self.anchor_mode == "parent"
                else max(nodes.values(), key=self._final_rank)
            )
            validations: list[LayeredVerification] = []
            for item, report, _, _, _, _ in generated:
                validation = verify_with_independent_fallback(
                    None,
                    contract,
                    item,
                    report,
                )
                validations.append(validation)
            seed_text = (
                f"{contract.id}:{item_id}:{iteration}:"
                f"{parent.node_id}:{anchor.node_id}:{self.anchor_mode}"
            )
            seed = int(
                hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16],
                16,
            )
            canonical_rows = [("anchor", anchor.item)]
            canonical_rows.extend(
                (f"child:{index}", row[0])
                for index, row in enumerate(generated)
            )
            evidence_by_id = {
                "anchor": (
                    anchor.validation.to_dict()
                    if anchor.validation is not None
                    else {}
                )
            }
            evidence_by_id.update(
                {
                    f"child:{index}": validation.to_dict()
                    for index, validation in enumerate(validations)
                }
            )
            consensus = score_setwise_consensus(
                self.setwise_client,
                contract,
                canonical_rows,
                evidence_by_id=evidence_by_id,
                repeats=self.setwise_repeats,
                tie_break_repeat=self.setwise_tie_break_repeat,
                adaptive_repeat=self.setwise_adaptive_repeat,
                min_winner_confidence=(
                    self.setwise_min_winner_confidence
                ),
                repeat_on_material_risk=(
                    self.setwise_repeat_on_material_risk
                ),
                seed=seed,
            )
            cost.add(consensus.usage)
            position = {
                candidate_id: rank
                for rank, candidate_id in enumerate(consensus.ranking)
            }
            group_size = len(canonical_rows)
            expansion_tokens = (
                sum(row[2].total_tokens for row in generated)
                + sum(validation.usage.total_tokens for validation in validations)
                + consensus.usage.total_tokens
            )
            children: list[SearchNode] = []
            assert anchor.report is not None
            anchor_failures = len(anchor.report.hard_failures)
            anchor_validation_reward = (
                anchor.validation.reward
                if anchor.validation is not None
                else 0.0
            )
            anchor_feedback = consensus.feedback["anchor"]
            if self.use_structured_process_evidence:
                anchor.risk_flags = tuple(
                    dict.fromkeys(
                        (*anchor.risk_flags, *anchor_feedback.risk_flags)
                    )
                )
                anchor.unmet_targets = tuple(
                    dict.fromkeys(
                        (
                            *anchor.unmet_targets,
                            *anchor_feedback.unmet_targets,
                        )
                    )
                )
                anchor.unit_consistent = anchor_feedback.unit_consistent
                anchor.unit_evidence = anchor_feedback.unit_evidence
                if anchor_feedback.recommended_action != "holistic":
                    anchor.recommended_action = (
                        anchor_feedback.recommended_action
                    )
                anchor_risk_count = len(anchor_feedback.risk_flags)
                anchor_unmet_count = len(anchor_feedback.unmet_targets)
            else:
                anchor_risk_count = 0
                anchor_unmet_count = 0
            for generated_index, (
                item,
                report,
                generation_usage,
                action,
                prior,
                repair_history,
            ) in enumerate(generated):
                candidate_id = f"child:{generated_index}"
                rank_delta = (
                    position["anchor"] - position[candidate_id]
                ) / max(1, group_size - 1)
                failure_delta = len(report.hard_failures) - anchor_failures
                validation = validations[generated_index]
                validation_delta = (
                    validation.reward - anchor_validation_reward
                )
                candidate_feedback = consensus.feedback[candidate_id]
                risk_delta = (
                    len(candidate_feedback.risk_flags)
                    - anchor_risk_count
                    if self.use_structured_process_evidence
                    else 0
                )
                unmet_delta = (
                    len(candidate_feedback.unmet_targets)
                    - anchor_unmet_count
                    if self.use_structured_process_evidence
                    else 0
                )
                anchor_delta = structured_relative_reward(
                    rank_delta=rank_delta,
                    failure_delta=failure_delta,
                    validation_delta=validation_delta,
                    risk_delta=risk_delta,
                    unmet_delta=unmet_delta,
                    deterministic_failure_penalty=(
                        self.deterministic_failure_penalty
                    ),
                    material_risk_penalty=self.material_risk_penalty,
                    unmet_target_penalty=self.unmet_target_penalty,
                )
                global_relative_reward = (
                    anchor.path_relative_reward + anchor_delta
                )
                edge_reward = (
                    global_relative_reward
                    - parent.path_relative_reward
                )
                direction = candidate_feedback.direction
                critic = CriticScore(
                    score=edge_reward,
                    direction=direction or "保持当前质量并探索有效改进。",
                    usage=UsageCost(),
                    model="setwise-relative",
                )
                child = SearchNode(
                    node_id=next_id,
                    item=item,
                    critic=critic,
                    generation_cost=generation_usage,
                    report=report,
                    parent_id=parent.node_id,
                    depth=parent.depth + 1,
                    cumulative_tokens=(
                        parent.cumulative_tokens + expansion_tokens
                    ),
                    action=action,
                    prior=prior,
                    relative_edge_reward=edge_reward,
                    path_relative_reward=global_relative_reward,
                    relative_rank=position[candidate_id] + 1,
                    relative_group_size=group_size,
                    comparison_anchor_id=anchor.node_id,
                    validation=validation,
                    setwise_repeats_used=consensus.repeats,
                    repair_history=repair_history,
                    risk_flags=(
                        candidate_feedback.risk_flags
                        if self.use_structured_process_evidence
                        else ()
                    ),
                    unmet_targets=(
                        candidate_feedback.unmet_targets
                        if self.use_structured_process_evidence
                        else ()
                    ),
                    unit_consistent=(
                        candidate_feedback.unit_consistent
                        if self.use_structured_process_evidence
                        else None
                    ),
                    unit_evidence=(
                        candidate_feedback.unit_evidence
                        if self.use_structured_process_evidence
                        else ""
                    ),
                    recommended_action=(
                        candidate_feedback.recommended_action
                        if self.use_structured_process_evidence
                        else "holistic"
                    ),
                )
                nodes[next_id] = child
                parent.children.append(next_id)
                children.append(child)
                next_id += 1

            best_child = max(
                children, key=self._relative_utility
            )
            path.append(best_child.node_id)
            backpropagate_search_reward(
                nodes, path, self._relative_utility(best_child)
            )
            gain_reference = (
                parent if self.anchor_mode == "parent" else anchor
            )
            if (
                best_child.path_relative_reward
                < gain_reference.path_relative_reward
                + self.min_utility_gain
                and consensus.winner_agreement
                >= self.min_consensus_agreement
                and not consensus.feedback[
                    consensus.ranking[0]
                ].risk_flags
            ):
                no_gain_rounds += 1
            else:
                no_gain_rounds = 0
            if no_gain_rounds >= self.no_gain_patience:
                termination_reason = "no_relative_gain_patience"
                break

        # Search cost controls expansion and stopping. Once that cost has
        # already been incurred, subtracting it again from final-node quality
        # can make the method return a known-broken cheap root instead of a
        # successfully repaired child. Use cost only as a tie-breaker here.
        best = max(nodes.values(), key=self._final_rank)
        finalists = sorted(
            nodes.values(), key=self._final_rank, reverse=True
        )[: self.final_setwise_candidates]
        if len(finalists) > 1:
            finalist_rows = [
                (f"node:{node.node_id}", node.item)
                for node in finalists
            ]
            finalist_evidence = {
                f"node:{node.node_id}": (
                    node.validation.to_dict()
                    if node.validation is not None
                    else {}
                )
                for node in finalists
            }
            final_seed = int(
                hashlib.sha256(
                    f"{contract.id}:{item_id}:final".encode("utf-8")
                ).hexdigest()[:16],
                16,
            )
            final_consensus = score_setwise_consensus(
                self.setwise_client,
                contract,
                finalist_rows,
                evidence_by_id=finalist_evidence,
                repeats=self.final_setwise_repeats,
                tie_break_repeat=True,
                adaptive_repeat=self.final_setwise_adaptive_repeat,
                min_winner_confidence=(
                    self.setwise_min_winner_confidence
                ),
                repeat_on_material_risk=True,
                seed=final_seed,
            )
            cost.add(final_consensus.usage)
            finalist_by_id = {
                f"node:{node.node_id}": node for node in finalists
            }
            best = finalist_by_id[final_consensus.ranking[0]]
            for rank, candidate_id in enumerate(
                final_consensus.ranking, start=1
            ):
                finalist = finalist_by_id[candidate_id]
                finalist.final_selection_rank = rank
                finalist.final_selection_repeats = (
                    final_consensus.repeats
                )
        best.item.id = item_id
        assert best.report is not None
        best.report.item_id = item_id
        trace = [
            {
                "node_id": node.node_id,
                "parent_id": node.parent_id,
                "depth": node.depth,
                "design_thought": node.design_thought,
                "question": node.item.stem,
                "answer": node.item.answer,
                "absolute_root_score": (
                    node.score if node.node_id == 0 else None
                ),
                "relative_edge_reward": node.relative_edge_reward,
                "path_relative_reward": node.path_relative_reward,
                "search_utility": self._relative_utility(node),
                "critical_risk_count": self._critical_risk_count(node),
                "risk_adjusted_path_reward": (
                    node.path_relative_reward
                    - self.critical_risk_penalty
                    * self._critical_risk_count(node)
                ),
                "relative_rank": node.relative_rank,
                "relative_group_size": node.relative_group_size,
                "comparison_anchor_id": node.comparison_anchor_id,
                "direction": node.direction,
                "visits": node.visits,
                "mean_value": node.mean_value,
                "children": node.children,
                "action": node.action,
                "prior": node.prior,
                "hard_failure_count": len(
                    node.report.hard_failures
                ),
                "layered_validation": (
                    None
                    if node.validation is None
                    else node.validation.to_dict()
                ),
                "setwise_repeats_used": node.setwise_repeats_used,
                "repair_history": node.repair_history,
                "risk_flags": list(node.risk_flags),
                "unmet_targets": list(node.unmet_targets),
                "unit_consistent": node.unit_consistent,
                "unit_evidence": node.unit_evidence,
                "recommended_action": node.recommended_action,
                "used_actions": list(node.used_actions),
                "expansion_attempts": node.expansion_attempts,
                "duplicate_attempts": node.duplicate_attempts,
                "saturated": node.saturated,
                "final_selection_rank": node.final_selection_rank,
                "final_selection_repeats": node.final_selection_repeats,
                "root_generation_attempts": (
                    node.root_generation_attempts
                    if node.node_id == 0
                    else None
                ),
                "rejected_root_attempts": (
                    node.rejected_root_attempts
                    if node.node_id == 0
                    else []
                ),
                "generation_cost": node.generation_cost.to_dict(),
                "cumulative_tokens": node.cumulative_tokens,
            }
            for node in nodes.values()
        ]
        return MethodResult(
            method=self.name,
            item=best.item,
            report=best.report,
            cost=cost,
            trace=trace,
            termination_reason=(
                f"{termination_reason}:selected_depth_{best.depth}"
                f"_relative_{best.path_relative_reward:.3f}"
            ),
        )

    def _repair_before_admission(
        self,
        contract: GapContract,
        item: CandidateItem,
        report: VerificationReport,
        cost: UsageCost,
        generation_usage: UsageCost,
        *,
        direction: str,
        branch: int,
    ) -> tuple[CandidateItem, VerificationReport, list[dict[str, Any]]]:
        """Repair deterministic failures immediately, before tree admission."""

        import json

        history: list[dict[str, Any]] = []
        for repair_round in range(self.max_immediate_patch_rounds):
            requests = diagnose(report)
            if not requests:
                break
            patch = merge_patch_requests(requests)
            messages = cat_patch_messages(
                contract,
                item,
                report.to_dict(),
                patch,
                direction,
                branch,
            )
            repaired: CandidateItem | None = None
            before_fingerprint = candidate_fingerprint(item)
            before_failures = [
                finding.code
                for finding in report.findings
                if finding.status.value == "fail"
            ]
            schema_error = ""
            for schema_attempt in range(2):
                response = self.client.complete_json(messages)
                cost.add(response.usage)
                generation_usage.add(response.usage)
                try:
                    repaired = apply_candidate_patch(
                        item, response.payload, patch
                    )
                    break
                except ValueError as error:
                    schema_error = str(error)
                    if schema_attempt == 1:
                        break
                    messages = [
                        *messages,
                        {
                            "role": "assistant",
                            "content": json.dumps(
                                response.payload,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            )[:2000],
                        },
                        {
                            "role": "user",
                            "content": (
                                "上一个响应违反 Patch Schema。重新只输出 "
                                '{"changes":{...}}；键只能来自 allowed_fields。'
                            ),
                        },
                    ]
            if repaired is None:
                history.append(
                    {
                        "round": repair_round + 1,
                        "target_codes": list(patch.target_codes),
                        "before_failures": before_failures,
                        "after_failures": before_failures,
                        "changed": False,
                        "schema_error": schema_error,
                    }
                )
                # An invalid local patch is not allowed to corrupt the state
                # or abort the whole search. Keep the explicit failure so the
                # candidate is rejected by admission control.
                break
            item = repaired
            report = verify_candidate(item, contract)
            after_fingerprint = candidate_fingerprint(item)
            history.append(
                {
                    "round": repair_round + 1,
                    "target_codes": list(patch.target_codes),
                    "before_failures": before_failures,
                    "after_failures": [
                        finding.code
                        for finding in report.findings
                        if finding.status.value == "fail"
                    ],
                    "changed": after_fingerprint != before_fingerprint,
                }
            )
            if has_explicit_failures(report):
                remaining = ", ".join(
                    history[-1]["after_failures"]
                )
                direction = (
                    direction
                    + "；上一轮局部修复后仍存在确定性失败："
                    + remaining
                    + "。必须根据最新验证证据实际更改相关字段，"
                    "不得原样返回。"
                )
        remaining_failures = {
            finding.code
            for finding in report.findings
            if finding.status.value == "fail"
        }
        selected_option = str(
            item.options.get(item.answer, "")
        ).strip()
        normalized_selected_option = "".join(
            selected_option.split()
        )
        normalized_rationale = "".join(item.rationale.split())
        rationale_supports_declared_option = (
            len(normalized_selected_option) >= 2
            and normalized_selected_option in normalized_rationale
        )
        if (
            remaining_failures
            and remaining_failures
            <= {"unique_answer", "answer_consistency"}
            and item.formal_representation is not None
            and item.formal_representation.kind != "unsupported"
            and rationale_supports_declared_option
        ):
            previous_expression = (
                item.formal_representation.expression
            )
            item.formal_representation = FormalRepresentation(
                kind="unsupported",
                expression="",
                symbols={},
                tolerance=item.formal_representation.tolerance,
            )
            report = verify_candidate(item, contract)
            history.append(
                {
                    "round": "formal_evidence_demotion",
                    "target_codes": sorted(remaining_failures),
                    "before_failures": sorted(remaining_failures),
                    "after_failures": [
                        finding.code
                        for finding in report.findings
                        if finding.status.value == "fail"
                    ],
                    "changed": True,
                    "previous_expression": previous_expression,
                    "reason": (
                        "LLM patch failed to reconcile auxiliary formal "
                        "evidence with the natural-language item"
                    ),
                }
            )
        return item, report, history

    def _relative_utility(self, candidate: SearchNode) -> float:
        return (
            candidate.path_relative_reward
            - self.critical_risk_penalty
            * self._critical_risk_count(candidate)
            - self.cost_penalty * candidate.cumulative_tokens
        )

    @staticmethod
    def _critical_risk_count(candidate: SearchNode) -> int:
        critical = {
            "mathematical_correctness",
            "answer_consistency",
            "out_of_scope",
            "difficulty_mismatch",
        }
        return len(critical.intersection(candidate.risk_flags))

    def _final_rank(
        self, candidate: SearchNode
    ) -> tuple[float, float, int]:
        assert candidate.report is not None
        return (
            -float(len(candidate.report.hard_failures)),
            candidate.path_relative_reward
            - self.critical_risk_penalty
            * self._critical_risk_count(candidate),
            -candidate.cumulative_tokens,
        )

    def _child_capacity(self, node: SearchNode) -> int:
        if not self.progressive_widening:
            return self.branch_width
        capacity = math.ceil(
            self.progressive_widening_k
            * max(1, node.visits) ** self.progressive_widening_alpha
        )
        return max(1, min(self.max_children_per_node, capacity))

    @staticmethod
    def _next_reflection_action(
        node: SearchNode,
    ) -> tuple[str, float]:
        risk_to_action = {
            "objective_alignment": "objective_alignment",
            "cognitive_depth": "cognitive_depth",
            "distractor_quality": "distractor_quality",
            "clarity": "clarity",
            "context_units": "context_units",
            "near_duplicate": "novelty",
            "out_of_scope": "objective_alignment",
            "difficulty_mismatch": "cognitive_depth",
            "mathematical_correctness": "holistic",
            "answer_consistency": "holistic",
        }
        ordered: list[str] = [node.recommended_action]
        ordered.extend(
            risk_to_action[risk]
            for risk in node.risk_flags
            if risk in risk_to_action
        )
        ordered.extend(
            [
                "holistic",
                "objective_alignment",
                "context_units",
                "cognitive_depth",
                "distractor_quality",
                "clarity",
                "novelty",
            ]
        )
        unique = list(dict.fromkeys(ordered))
        action = next(
            (value for value in unique if value not in node.used_actions),
            "novelty",
        )
        if action == node.recommended_action:
            return action, 0.45
        if action in {
            risk_to_action[risk]
            for risk in node.risk_flags
            if risk in risk_to_action
        }:
            return action, 0.25
        return action, 0.10

    def _select_relative(
        self, nodes: dict[int, SearchNode]
    ) -> list[int]:
        def can_add_child(node: SearchNode) -> bool:
            if node.depth >= self.depth_limit or node.saturated:
                return False
            if not self.progressive_widening:
                return not node.children
            return len(node.children) < self._child_capacity(node)

        def expandable(node_id: int) -> bool:
            node = nodes[node_id]
            if can_add_child(node):
                return True
            return any(expandable(child_id) for child_id in node.children)

        if not expandable(0):
            return []
        path = [0]
        current = nodes[0]
        while True:
            if can_add_child(current):
                return path
            eligible = [
                child_id
                for child_id in current.children
                if expandable(child_id)
            ]
            if not eligible:
                return []

            def puct(node_id: int) -> float:
                child = nodes[node_id]
                exploitation = (
                    child.mean_value
                    if child.visits
                    else self._relative_utility(child)
                )
                return exploitation + self._puct_exploration(
                    current,
                    child,
                    self.exploration_weight,
                )

            selected_id = max(eligible, key=puct)
            path.append(selected_id)
            current = nodes[selected_id]


class CARSIncumbentAnchored(CARSParentAnchored):
    """Experimental global incumbent-versus-challenger setwise search."""

    name = "cars_incumbent_anchored"
    anchor_mode = "incumbent"


def plan_messages(contract: GapContract) -> list[dict[str, str]]:
    import json

    return [
        {
            "role": "system",
            "content": "你是高中数学命题规划专家，只输出 JSON object。",
        },
        {
            "role": "user",
            "content": f"""
根据需求契约制定一道四选一题的命题蓝图，不要生成最终题目。
{json.dumps(objective_payload(contract), ensure_ascii=False, indent=2)}
输出：
{{"knowledge_targets":[],"reasoning_steps":[],"context_plan":"","answer_strategy":"","distractor_plan":[]}}
""",
        },
    ]


def plan_generation_messages(
    contract: GapContract, item_id: str, plan: dict[str, Any]
) -> list[dict[str, str]]:
    import json

    messages = direct_generation_messages(contract, item_id)
    messages[-1]["content"] += (
        "\n必须遵循以下冻结蓝图：\n"
        + json.dumps(plan, ensure_ascii=False, indent=2)
    )
    return messages


def eqpr_reflection_messages(
    contract: GapContract,
    item: CandidateItem,
    direction: str,
    branch: int,
    *,
    trajectory: list[dict[str, Any]] | None = None,
    action_focus: str | None = None,
    unmet_targets: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    import json

    state = {
        "design_thought": str(item.metadata.get("thought", "")).strip(),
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
    history = trajectory if trajectory is not None else [state]
    focus_instructions = {
        "holistic": "综合检查并改进当前最重要的质量短板。",
        "objective_alignment": "优先改进知识点、能力与认知层级对教育目标的契合。",
        "context_units": "优先检查并改进情境真实性、数量级、单位和条件完整性。",
        "cognitive_depth": "优先提升所需推理深度，避免只做表层代入或机械计算。",
        "distractor_quality": "优先改进干扰项，使其对应真实且彼此不同的错误路径。",
        "clarity": "优先消除题干、选项和解析中的歧义与表达缺口。",
        "novelty": "在保持教育目标不变的前提下探索与已有轨迹实质不同的题目设计。",
    }
    focus_text = (
        "\n本次类型化探索动作："
        + focus_instructions.get(action_focus, focus_instructions["holistic"])
        + "\n全局质量不变量：若使用单位或数量级，题干必须给出完整且相容的单位，"
        "解析须从原始单位独立换算；不得在解析中临时添加题干未声明的比例约定，"
        "也不得依靠整体缩放后极值点巧合不变来掩盖量纲错误。"
        if action_focus is not None
        else ""
    )
    unmet_text = (
        "\n上一轮尚无实际使用证据的目标知识点："
        + json.dumps(list(unmet_targets), ensure_ascii=False)
        + "。新题必须让这些知识点在正确解法中发挥不可替代的作用，"
        "不能只在题干或解析中出现术语。"
        if unmet_targets
        else ""
    )
    return [
        {
            "role": "system",
            "content": (
                "EQPR_REFLECTION: 你是高中数学题目反思与优化专家。"
                "在固定教育目标下联合优化出题思路和实际题目，只输出 JSON object。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请根据固定教育目标、当前联合状态、Critic 反馈和从根节点到当前节点的完整轨迹，
生成一个更好的四选一题目。教育目标不得改写；出题思路和实际题目必须一起更新。
分支编号：{branch}
教育目标：{json.dumps(objective_payload(contract), ensure_ascii=False)}
当前联合状态：{json.dumps(state, ensure_ascii=False)}
Critic反馈：{direction}
{focus_text}
{unmet_text}
完整轨迹：{json.dumps(history, ensure_ascii=False)}
不得复述原始数据题目。只输出以下扁平 JSON Schema，不得把题目放进 question、
item 或 candidate 嵌套字段，不得省略任何字段：
{{
  "id": "{item.id}",
  "contract_id": "{item.contract_id}",
  "stem": "优化后的完整题干",
  "options": {{"A":"...","B":"...","C":"...","D":"..."}},
  "answer": "A-D之一",
  "rationale": "与答案一致的完整解析",
  "formal_representation": {{
    "kind": "numeric_expression或unsupported",
    "expression": "可安全求值的表达式；unsupported时为空",
    "symbols": {{}},
    "tolerance": 1e-9
  }},
  "declared_attributes": {{"knowledge":[],"difficulty_proxy":""}},
  "metadata": {{"thought":"优化后的出题思路"}}
}}
""",
        },
    ]


def cat_patch_messages(
    contract: GapContract,
    item: CandidateItem,
    report: dict[str, Any],
    patch: PatchRequest,
    direction: str,
    branch: int,
) -> list[dict[str, str]]:
    import json

    compact = lambda value: json.dumps(
        value, ensure_ascii=False, separators=(",", ":")
    )
    system = (
        "你是 CAT 题库候选题的类型化局部修复器。目标是在不破坏已满足要求的前提下，"
        "修复指定缺陷，而不是重新自由命题。你必须先独立复算数学关系，保证题干、选项、"
        "答案、解析和形式表示相互一致；若一个数学修复需要多个字段联动，必须在 "
        "allowed_fields 范围内原子化地一起修改。只输出 {\"changes\":{...}} JSON，"
        "不得输出完整题目、Markdown、解释或未修改字段。"
    )
    payload = {
        "contract": cat_contract_payload(contract),
        "item": compact_candidate(item),
        "defects": compact_defects(report, patch.target_codes),
        "already_satisfied": compact_passed_findings(report),
        "action": {
            "type": patch.patch_type.value,
            "target_codes": list(patch.target_codes),
            "allowed_fields": list(patch.allowed_fields),
            "protected_fields": list(patch.protected_fields),
            "branch": branch,
        },
        "critic_direction": direction,
        "output_contract": {
            "shape": {"changes": {"allowed_field": "replacement_value"}},
            "options": "若修改 options，必须返回完整 A/B/C/D 映射",
            "formal_representation": (
                "若修改，返回完整 kind/expression/symbols/tolerance；"
                "无法可靠形式化时使用 kind=unsupported"
            ),
        },
    }
    user = (
        "根据完整契约和验证证据执行最小充分修复。不要为了缩短输出省略必要的联动字段。"
        "changes 的键只能来自 allowed_fields，protected_fields 和已通过要求必须保持。输入："
        + compact(payload)
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def apply_candidate_patch(
    parent: CandidateItem,
    payload: dict[str, Any],
    patch: PatchRequest,
) -> CandidateItem:
    from copy import deepcopy

    changes = payload.get("changes")
    if not isinstance(changes, dict):
        raise ValueError("CAT patch response must contain a changes object")
    allowed = set(patch.allowed_fields)
    unknown = set(changes) - allowed
    if unknown:
        raise ValueError(
            "CAT patch changed fields outside allowed scope: "
            + ", ".join(sorted(unknown))
        )
    result = deepcopy(parent)
    for field, value in changes.items():
        if field == "options":
            result.options = {
                str(key): str(option) for key, option in dict(value).items()
            }
        elif field == "formal_representation":
            from .models import FormalRepresentation

            result.formal_representation = (
                FormalRepresentation.from_dict(value)
                if isinstance(value, dict)
                else None
            )
        elif field in {"stem", "answer", "rationale"}:
            setattr(result, field, str(value))
        else:
            raise ValueError(f"Unsupported patch field: {field}")
    notes = list(result.metadata.get("patches", []))
    notes.append(
        {
            "type": patch.patch_type.value,
            "changed_fields": sorted(changes),
        }
    )
    result.metadata = {**result.metadata, "patches": notes}
    return result


def cat_contract_payload(contract: GapContract) -> dict[str, Any]:
    """Return the complete semantic contract without dropping repair constraints."""
    return contract.to_dict()


def compact_contract(contract: GapContract) -> dict[str, Any]:
    """Backward-compatible alias; compact means JSON layout, not field deletion."""
    return cat_contract_payload(contract)


def compact_candidate(item: CandidateItem) -> dict[str, Any]:
    return {
        "stem": item.stem,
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


def compact_defects(
    report: dict[str, Any], target_codes: tuple[str, ...]
) -> list[dict[str, Any]]:
    target = set(target_codes)
    defects = []
    for finding in report.get("findings", []):
        if finding.get("status") == "pass":
            continue
        code = str(finding.get("code", ""))
        if target and code not in target and finding.get("requirement_id") not in target:
            continue
        defects.append(dict(finding))
    return defects


def compact_passed_findings(report: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "code": finding.get("code"),
            "requirement_id": finding.get("requirement_id"),
            "message": finding.get("message"),
        }
        for finding in report.get("findings", [])
        if finding.get("status") == "pass"
    ]


def candidate_fingerprint(item: CandidateItem) -> str:
    import hashlib
    import json

    canonical = json.dumps(
        compact_candidate(item),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def normalized_patch_priors(patches: list[PatchRequest]) -> list[float]:
    """Map diagnosed actions to PUCT priors without another model call."""
    if not patches:
        return []
    raw = [1.0 for _ in patches]
    total = sum(raw)
    return [value / total for value in raw]
