from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .audit import run_adversarial_audit
from .baselines import DirectGenerator, SelfRefine, StructuredSelfRefine
from .contracts import contract_hash, load_contract
from .contracts import validate_contract
from .io import read_json, read_jsonl, write_json, write_jsonl
from .llm import OpenAICompatibleJSONClient
from .models import CandidateItem, UsageCost
from .verification import verify_candidate
from .experimental_methods import (
    BestOfN,
    CARSIncumbentAnchored,
    CARSParentAnchored,
    CATGapRepairSearch,
    EQPR,
    PlanThenGenerate,
)
from .eqpr_scoring import score_with_eqpr_critic


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHOD_NAMES = [
    "direct",
    "plan_then_generate",
    "self_refine",
    "structured_self_refine",
    "best_of_n",
    "eqpr",
    "cat_gap_repair_search",
    "cars_parent_anchored",
    "cars_incumbent_anchored",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="CAT-Gap Repair Search experiment CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-contract")
    validate.add_argument("--contract", required=True)
    validate.add_argument(
        "--schema", default=str(PROJECT_ROOT / "configs/contract.schema.v1.json")
    )

    verify = subparsers.add_parser("verify-item")
    verify.add_argument("--contract", required=True)
    verify.add_argument("--item", required=True)
    verify.add_argument(
        "--schema", default=str(PROJECT_ROOT / "configs/contract.schema.v1.json")
    )

    audit = subparsers.add_parser("audit-adversarial")
    audit.add_argument("--contract", required=True)
    audit.add_argument("--cases", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument(
        "--schema", default=str(PROJECT_ROOT / "configs/contract.schema.v1.json")
    )

    run = subparsers.add_parser("run-baseline")
    run.add_argument("--config", required=True)
    run.add_argument(
        "--method", choices=METHOD_NAMES, required=True
    )
    run.add_argument("--item-id", required=True)

    development = subparsers.add_parser("run-development")
    development.add_argument("--config", required=True)
    development.add_argument(
        "--method", choices=METHOD_NAMES, required=True
    )
    development.add_argument("--limit", type=int, default=0)
    development.add_argument("--resume", action="store_true")
    development.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel workers; 0 uses experiment.parallel_workers from config",
    )

    scoring = subparsers.add_parser("score-development")
    scoring.add_argument("--config", required=True)
    scoring.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_NAMES,
        default=METHOD_NAMES,
    )
    scoring.add_argument("--workers", type=int, default=0)
    scoring.add_argument("--resume", action="store_true")
    scoring.add_argument(
        "--contract-ids-file",
        default="",
        help="Optional newline-delimited contract ids to score.",
    )

    args = parser.parse_args()
    if args.command == "validate-contract":
        contract = load_contract(args.contract, args.schema)
        print(
            json.dumps(
                {"valid": True, "contract_id": contract.id, "sha256": contract_hash(contract)},
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "verify-item":
        contract = load_contract(args.contract, args.schema)
        item = CandidateItem.from_dict(read_json(args.item))
        print(json.dumps(verify_candidate(item, contract).to_dict(), ensure_ascii=False, indent=2))
    elif args.command == "audit-adversarial":
        contract = load_contract(args.contract, args.schema)
        rows, summary = run_adversarial_audit(read_jsonl(args.cases), contract)
        output_dir = Path(args.output_dir)
        write_jsonl(output_dir / "cases.jsonl", rows)
        write_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "run-baseline":
        result = _run_baseline(args.config, args.method, args.item_id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "run-development":
        summary = _run_development(
            args.config,
            args.method,
            limit=args.limit,
            resume=args.resume,
            workers=args.workers,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "score-development":
        summary = _score_development(
            args.config,
            args.methods,
            workers=args.workers,
            resume=args.resume,
            contract_ids_file=args.contract_ids_file,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


def _run_baseline(config_path: str, method_name: str, item_id: str) -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    root = config_file.parent.parent
    contract_config = config["contract"]
    contract = load_contract(
        _resolve(root, contract_config["input_path"]),
        _resolve(root, contract_config["schema_path"]),
    )
    usage_context = {
        "experiment": str(config.get("experiment", {}).get("name", "single")),
        "method": method_name,
        "item_id": item_id,
    }
    client = OpenAICompatibleJSONClient(
        _model_config(
            config["generation"], root, usage_context=usage_context
        )
    )
    runner = _make_runner(
        method_name,
        client,
        config,
        root=root,
        usage_context=usage_context,
    )
    result = runner.run(contract, item_id)
    output_dir = _resolve(root, config["outputs"]["directory"]) / method_name / item_id
    write_json(output_dir / "result.json", result.to_dict())
    return result.to_dict()


def _run_development(
    config_path: str,
    method_name: str,
    *,
    limit: int,
    resume: bool,
    workers: int,
) -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    root = config_file.parent.parent
    experiment = config["experiment"]
    contract_rows = read_jsonl(_resolve(root, experiment["contracts_path"]))
    if limit > 0:
        contract_rows = contract_rows[:limit]
    schema = read_json(_resolve(root, config["contract"]["schema_path"]))
    contracts = [validate_contract(row, schema) for row in contract_rows]

    output_root = _resolve(root, config["outputs"]["directory"]) / method_name
    generation_config = _public_model_config(config["generation"])
    generation_config_hash = _dictionary_hash(generation_config)
    execution_config = {
        "runner_protocol_version": 11,
        "method": method_name,
        "method_config": config.get(method_name, {}),
        "generation_config": generation_config,
        "verification_config": _public_model_config(
            config.get("verification", {})
        ),
        "search_scoring_config": _public_model_config(
            config.get("search_scoring", {})
        ),
    }
    execution_config_hash = _dictionary_hash(execution_config)
    result_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    pending: list[tuple[int, Any, str, Path]] = []
    for index, contract in enumerate(contracts):
        item_id = f"{contract.id}-{method_name}-seed{experiment['seed']}"
        result_path = output_root / contract.id / "result.json"
        if resume and result_path.exists():
            existing = read_json(result_path)
            if existing.get("execution_config_hash") == execution_config_hash:
                result_rows.append(existing)
                continue
        pending.append((index, contract, item_id, result_path))

    worker_count = workers or int(experiment.get("parallel_workers", 1))
    if worker_count < 1:
        raise ValueError("workers must be at least 1")

    def execute_one(
        task: tuple[int, Any, str, Path]
    ) -> tuple[str, dict[str, Any]]:
        index, contract, item_id, result_path = task
        usage_context = {
            "experiment": str(experiment["name"]),
            "method": method_name,
            "item_id": item_id,
            "contract_id": contract.id,
        }
        try:
            client = OpenAICompatibleJSONClient(
                _model_config(
                    config["generation"],
                    root,
                    usage_context=usage_context,
                )
            )
            runner = _make_runner(
                method_name,
                client,
                config,
                root=root,
                usage_context=usage_context,
            )
            result = runner.run(contract, item_id).to_dict()
        except Exception as exc:
            failure = {
                "contract_id": contract.id,
                "item_id": item_id,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            write_json(output_root / contract.id / "failure.json", failure)
            return "failure", failure
        result["run_index"] = index
        result["contract_hash"] = contract_hash(contract)
        result["generation_config"] = generation_config
        result["generation_config_hash"] = generation_config_hash
        result["execution_config"] = execution_config
        result["execution_config_hash"] = execution_config_hash
        write_json(result_path, result)
        stale_failure = output_root / contract.id / "failure.json"
        if stale_failure.exists():
            stale_failure.unlink()
        return "result", result

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(execute_one, task): task[1].id for task in pending
            }
            for completed, future in enumerate(
                concurrent.futures.as_completed(future_map), start=1
            ):
                kind, payload = future.result()
                if kind == "result":
                    result_rows.append(payload)
                else:
                    failures.append(payload)
                print(
                    f"[{completed}/{len(pending)}] {future_map[future]}: {kind}",
                    flush=True,
                )

    for failure in failures:
        failure["recorded_partial_cost"] = _ledger_usage_for_item(
            config,
            root,
            experiment_name=str(experiment["name"]),
            method_name=method_name,
            item_id=failure["item_id"],
        ).to_dict()
        write_json(
            output_root / failure["contract_id"] / "failure.json",
            failure,
        )

    summary = _summarize_development(
        experiment_name=str(experiment["name"]),
        method_name=method_name,
        expected=len(contracts),
        results=result_rows,
        failures=failures,
        generation_config=generation_config,
        generation_config_hash=generation_config_hash,
        execution_config=execution_config,
        execution_config_hash=execution_config_hash,
    )
    write_json(output_root / "summary.json", summary)
    return summary


def _summarize_development(
    *,
    experiment_name: str,
    method_name: str,
    expected: int,
    results: list[dict[str, Any]],
    failures: list[dict[str, str]],
    generation_config: dict[str, Any],
    generation_config_hash: str,
    execution_config: dict[str, Any],
    execution_config_hash: str,
) -> dict[str, Any]:
    decisions = {"accept": 0, "review": 0, "reject": 0}
    total_tokens = 0
    total_calls = 0
    total_latency_ms = 0
    for result in results:
        decision = result["verification"]["decision"]
        decisions[decision] = decisions.get(decision, 0) + 1
        total_tokens += int(result["cost"]["total_tokens"])
        total_calls += int(result["cost"]["calls"])
        total_latency_ms += int(result["cost"]["latency_ms"])
    failed_usage = UsageCost()
    for failure in failures:
        partial = dict(failure.get("recorded_partial_cost", {}))
        failed_usage.add(
            UsageCost(
                prompt_tokens=int(partial.get("prompt_tokens", 0)),
                completion_tokens=int(partial.get("completion_tokens", 0)),
                calls=int(partial.get("calls", 0)),
                latency_ms=int(partial.get("latency_ms", 0)),
            )
        )
    return {
        "experiment": experiment_name,
        "method": method_name,
        "generation_config": generation_config,
        "generation_config_hash": generation_config_hash,
        "execution_config": execution_config,
        "execution_config_hash": execution_config_hash,
        "expected_items": expected,
        "completed_items": len(results),
        "failed_items": len(failures),
        "decisions": decisions,
        "completed_result_tokens": total_tokens,
        "completed_result_calls": total_calls,
        "failed_partial_cost": failed_usage.to_dict(),
        "total_tokens": total_tokens + failed_usage.total_tokens,
        "total_calls": total_calls + failed_usage.calls,
        "total_latency_ms": total_latency_ms + failed_usage.latency_ms,
        "failures": failures,
    }


def _ledger_usage_for_item(
    config: dict[str, Any],
    root: Path,
    *,
    experiment_name: str,
    method_name: str,
    item_id: str,
) -> UsageCost:
    total = UsageCost()
    seen_paths: set[Path] = set()
    for section_name in ("generation", "verification", "search_scoring"):
        section = config.get(section_name)
        if not isinstance(section, dict) or not section.get("usage_ledger_path"):
            continue
        path = _resolve(root, str(section["usage_ledger_path"]))
        if path in seen_paths or not path.exists():
            continue
        seen_paths.add(path)
        for row in read_jsonl(path):
            context = dict(row.get("context") or {})
            if (
                context.get("experiment") != experiment_name
                or context.get("method") != method_name
                or context.get("item_id") != item_id
            ):
                continue
            usage = dict(row.get("usage") or {})
            total.add(
                UsageCost(
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    calls=int(usage.get("calls", 0)),
                    latency_ms=int(usage.get("latency_ms", 0)),
                )
            )
    return total


def _model_config(
    config: dict[str, Any],
    root: Path,
    *,
    usage_context: dict[str, str] | None = None,
) -> dict[str, Any]:
    resolved = dict(config)
    if resolved.get("env_file"):
        resolved["env_file"] = str(_resolve(root, str(resolved["env_file"])))
    if resolved.get("usage_ledger_path"):
        resolved["usage_ledger_path"] = str(
            _resolve(root, str(resolved["usage_ledger_path"]))
        )
    if usage_context:
        resolved["usage_context"] = dict(usage_context)
    return resolved


def _public_model_config(config: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "protocol",
        "provider",
        "base_url",
        "api_key_env",
        "model",
        "temperature",
        "max_tokens",
        "max_json_retries",
        "repair_max_tokens",
        "timeout_seconds",
        "max_request_retries",
        "request_retry_backoff_seconds",
        "extra_body",
    }
    return {key: config[key] for key in sorted(allowed) if key in config}


def _dictionary_hash(value: dict[str, Any]) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _make_runner(
    method_name: str,
    client: OpenAICompatibleJSONClient,
    config: dict[str, Any],
    *,
    root: Path,
    usage_context: dict[str, str] | None = None,
) -> Any:
    verification_client = (
        OpenAICompatibleJSONClient(
            _model_config(
                config["verification"],
                root,
                usage_context={
                    **(usage_context or {}),
                    "client_role": "verification",
                },
            )
        )
        if isinstance(config.get("verification"), dict)
        else None
    )
    setwise_client = (
        OpenAICompatibleJSONClient(
            _model_config(
                config["search_scoring"],
                root,
                usage_context={
                    **(usage_context or {}),
                    "client_role": "search_scoring",
                },
            )
        )
        if isinstance(config.get("search_scoring"), dict)
        else None
    )
    if method_name == "direct":
        return DirectGenerator(client)
    if method_name == "plan_then_generate":
        return PlanThenGenerate(client)
    if method_name == "self_refine":
        return SelfRefine(
            client, max_rounds=int(config["self_refine"]["max_rounds"])
        )
    if method_name == "structured_self_refine":
        return StructuredSelfRefine(
            client, max_rounds=int(config["structured_self_refine"]["max_rounds"])
        )
    if method_name == "best_of_n":
        return BestOfN(client, n=int(config["best_of_n"]["n"]))
    if method_name == "eqpr":
        section = config["eqpr"]
        return EQPR(
            client,
            iterations=int(section["iterations"]),
            depth_limit=int(section["depth_limit"]),
            expand_width=int(section["expand_width"]),
            exploration_weight=float(section["exploration_weight"]),
        )
    if method_name == "cat_gap_repair_search":
        section = config["cat_gap_repair_search"]
        return CATGapRepairSearch(
            client,
            iterations=int(section.get("iterations", 2)),
            depth_limit=int(section["depth_limit"]),
            branch_width=int(section["branch_width"]),
            exploration_weight=float(section.get("exploration_weight", 2.5)),
            cost_penalty=float(section["cost_penalty"]),
            deterministic_failure_penalty=float(
                section.get("deterministic_failure_penalty", 4.0)
            ),
            score_threshold=float(section["score_threshold"]),
            min_utility_gain=float(section["min_utility_gain"]),
            no_gain_patience=int(section.get("no_gain_patience", 2)),
            enforce_contract_call_budget=bool(
                section.get("enforce_contract_call_budget", True)
            ),
            max_total_tokens_override=(
                int(section["max_total_tokens_override"])
                if section.get("max_total_tokens_override") is not None
                else None
            ),
        )
    if method_name == "cars_parent_anchored":
        section = config["cars_parent_anchored"]
        return CARSParentAnchored(
            client,
            setwise_client=setwise_client,
            iterations=int(section.get("iterations", 2)),
            depth_limit=int(section["depth_limit"]),
            branch_width=int(section["branch_width"]),
            exploration_weight=float(
                section.get("exploration_weight", 2.5)
            ),
            cost_penalty=float(section["cost_penalty"]),
            deterministic_failure_penalty=float(
                section.get("deterministic_failure_penalty", 4.0)
            ),
            score_threshold=float(
                section.get("score_threshold", 100.0)
            ),
            min_utility_gain=float(section["min_utility_gain"]),
            no_gain_patience=int(section.get("no_gain_patience", 2)),
            enforce_contract_call_budget=bool(
                section.get("enforce_contract_call_budget", False)
            ),
            enforce_contract_token_budget=bool(
                section.get("enforce_contract_token_budget", False)
            ),
            enforce_contract_latency_budget=bool(
                section.get("enforce_contract_latency_budget", False)
            ),
            max_total_tokens_override=(
                int(section["max_total_tokens_override"])
                if section.get("max_total_tokens_override") is not None
                else None
            ),
            verification_client=verification_client,
            setwise_repeats=int(section.get("setwise_repeats", 2)),
            setwise_tie_break_repeat=bool(
                section.get("setwise_tie_break_repeat", True)
            ),
            setwise_adaptive_repeat=bool(
                section.get("setwise_adaptive_repeat", False)
            ),
            setwise_min_winner_confidence=float(
                section.get("setwise_min_winner_confidence", 0.8)
            ),
            setwise_repeat_on_material_risk=bool(
                section.get("setwise_repeat_on_material_risk", False)
            ),
            min_consensus_agreement=float(
                section.get("min_consensus_agreement", 2 / 3)
            ),
            max_immediate_patch_rounds=int(
                section.get("max_immediate_patch_rounds", 2)
            ),
            max_root_generation_attempts=int(
                section.get("max_root_generation_attempts", 1)
            ),
            progressive_widening=bool(
                section.get("progressive_widening", False)
            ),
            progressive_widening_k=float(
                section.get("progressive_widening_k", 1.0)
            ),
            progressive_widening_alpha=float(
                section.get("progressive_widening_alpha", 0.5)
            ),
            max_children_per_node=int(
                section.get("max_children_per_node", section["branch_width"])
            ),
            max_duplicate_attempts=int(
                section.get("max_duplicate_attempts", 2)
            ),
            max_critical_duplicate_attempts=int(
                section.get("max_critical_duplicate_attempts", 0)
            ),
            use_typed_actions=bool(
                section.get(
                    "use_typed_actions",
                    section.get("progressive_widening", False),
                )
            ),
            material_risk_penalty=float(
                section.get("material_risk_penalty", 0.0)
            ),
            unmet_target_penalty=float(
                section.get("unmet_target_penalty", 0.0)
            ),
            use_structured_process_evidence=bool(
                section.get("use_structured_process_evidence", True)
            ),
            critical_risk_penalty=float(
                section.get("critical_risk_penalty", 0.0)
            ),
            final_setwise_candidates=int(
                section.get("final_setwise_candidates", 1)
            ),
            final_setwise_repeats=int(
                section.get("final_setwise_repeats", 2)
            ),
            final_setwise_adaptive_repeat=bool(
                section.get("final_setwise_adaptive_repeat", False)
            ),
            max_risk_resolution_iterations=int(
                section.get("max_risk_resolution_iterations", 0)
            ),
        )
    if method_name == "cars_incumbent_anchored":
        section = config["cars_incumbent_anchored"]
        return CARSIncumbentAnchored(
            client,
            setwise_client=setwise_client,
            iterations=int(section.get("iterations", 2)),
            depth_limit=int(section["depth_limit"]),
            branch_width=int(section["branch_width"]),
            exploration_weight=float(
                section.get("exploration_weight", 2.5)
            ),
            cost_penalty=float(section["cost_penalty"]),
            deterministic_failure_penalty=float(
                section.get("deterministic_failure_penalty", 4.0)
            ),
            score_threshold=float(
                section.get("score_threshold", 100.0)
            ),
            min_utility_gain=float(section["min_utility_gain"]),
            no_gain_patience=int(section.get("no_gain_patience", 1)),
            enforce_contract_call_budget=bool(
                section.get("enforce_contract_call_budget", False)
            ),
            enforce_contract_token_budget=bool(
                section.get("enforce_contract_token_budget", False)
            ),
            enforce_contract_latency_budget=bool(
                section.get("enforce_contract_latency_budget", False)
            ),
            max_total_tokens_override=(
                int(section["max_total_tokens_override"])
                if section.get("max_total_tokens_override") is not None
                else None
            ),
            verification_client=verification_client,
            setwise_repeats=int(section.get("setwise_repeats", 2)),
            setwise_tie_break_repeat=bool(
                section.get("setwise_tie_break_repeat", True)
            ),
            setwise_adaptive_repeat=bool(
                section.get("setwise_adaptive_repeat", False)
            ),
            setwise_min_winner_confidence=float(
                section.get("setwise_min_winner_confidence", 0.8)
            ),
            setwise_repeat_on_material_risk=bool(
                section.get("setwise_repeat_on_material_risk", False)
            ),
            min_consensus_agreement=float(
                section.get("min_consensus_agreement", 2 / 3)
            ),
            max_immediate_patch_rounds=int(
                section.get("max_immediate_patch_rounds", 2)
            ),
            max_root_generation_attempts=int(
                section.get("max_root_generation_attempts", 1)
            ),
            progressive_widening=bool(
                section.get("progressive_widening", False)
            ),
            progressive_widening_k=float(
                section.get("progressive_widening_k", 1.0)
            ),
            progressive_widening_alpha=float(
                section.get("progressive_widening_alpha", 0.5)
            ),
            max_children_per_node=int(
                section.get("max_children_per_node", section["branch_width"])
            ),
            max_duplicate_attempts=int(
                section.get("max_duplicate_attempts", 2)
            ),
            max_critical_duplicate_attempts=int(
                section.get("max_critical_duplicate_attempts", 0)
            ),
            use_typed_actions=bool(
                section.get(
                    "use_typed_actions",
                    section.get("progressive_widening", False),
                )
            ),
            material_risk_penalty=float(
                section.get("material_risk_penalty", 0.0)
            ),
            unmet_target_penalty=float(
                section.get("unmet_target_penalty", 0.0)
            ),
            use_structured_process_evidence=bool(
                section.get("use_structured_process_evidence", True)
            ),
            critical_risk_penalty=float(
                section.get("critical_risk_penalty", 0.0)
            ),
            final_setwise_candidates=int(
                section.get("final_setwise_candidates", 1)
            ),
            final_setwise_repeats=int(
                section.get("final_setwise_repeats", 2)
            ),
            final_setwise_adaptive_repeat=bool(
                section.get("final_setwise_adaptive_repeat", False)
            ),
            max_risk_resolution_iterations=int(
                section.get("max_risk_resolution_iterations", 0)
            ),
        )
    raise ValueError(f"Unknown method: {method_name}")


def _score_development(
    config_path: str,
    methods: list[str],
    *,
    workers: int,
    resume: bool,
    contract_ids_file: str = "",
) -> dict[str, Any]:
    config_file = Path(config_path).resolve()
    with config_file.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a mapping")
    root = config_file.parent.parent
    experiment = config["experiment"]
    schema = read_json(_resolve(root, config["contract"]["schema_path"]))
    contract_rows = read_jsonl(_resolve(root, experiment["contracts_path"]))
    if contract_ids_file:
        selected_ids = {
            line.strip()
            for line in Path(contract_ids_file).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        }
        contract_rows = [
            row for row in contract_rows if str(row["id"]) in selected_ids
        ]
        observed_ids = {str(row["id"]) for row in contract_rows}
        missing_ids = sorted(selected_ids - observed_ids)
        if missing_ids:
            raise ValueError(
                "Contract ids not found in experiment data: "
                + ", ".join(missing_ids)
            )
    contracts = {
        row["id"]: validate_contract(row, schema)
        for row in contract_rows
    }
    output_root = _resolve(root, config["outputs"]["directory"])
    scoring_config = _public_model_config(config["scoring"])
    scoring_config_hash = _dictionary_hash(scoring_config)
    worker_count = workers or int(experiment.get("parallel_workers", 1))
    score_root = output_root / "eqpr_critic_scores"
    tasks: list[tuple[str, str, dict[str, Any], Path]] = []
    score_rows: list[dict[str, Any]] = []
    scoring_failures: list[dict[str, str]] = []

    for method in methods:
        for contract_id, contract in contracts.items():
            result_path = output_root / method / contract_id / "result.json"
            if not result_path.exists():
                continue
            score_path = score_root / method / f"{contract_id}.json"
            generation_result = read_json(result_path)
            item_hash = _dictionary_hash(generation_result["item"])
            if resume and score_path.exists():
                existing = read_json(score_path)
                if (
                    existing.get("scoring_config_hash") == scoring_config_hash
                    and existing.get("item_hash") == item_hash
                ):
                    score_rows.append(existing)
                    continue
            tasks.append((method, contract_id, generation_result, score_path))

    def score_one(
        task: tuple[str, str, dict[str, Any], Path]
    ) -> dict[str, Any]:
        method, contract_id, generation_result, score_path = task
        item = CandidateItem.from_dict(generation_result["item"])
        item_hash = _dictionary_hash(generation_result["item"])
        scoring_context = {
            "experiment": str(experiment["name"]),
            "method": method,
            "item_id": str(generation_result.get("item_id", item.id)),
            "contract_id": contract_id,
            "client_role": "final_scoring",
        }
        client = OpenAICompatibleJSONClient(
            _model_config(
                config["scoring"],
                root,
                usage_context=scoring_context,
            )
        )
        critic = score_with_eqpr_critic(client, contracts[contract_id], item)
        row = {
            "method": method,
            "contract_id": contract_id,
            "item_id": item.id,
            "item_hash": item_hash,
            "score": critic.score,
            "direction": critic.direction,
            "scoring_model": critic.model,
            "scoring_cost": critic.usage.to_dict(),
            "scoring_config": scoring_config,
            "scoring_config_hash": scoring_config_hash,
            "generation_cost": generation_result["cost"],
            "hard_gate_passed": generation_result["verification"]["gate_passed"],
            "decision": generation_result["verification"]["decision"],
        }
        write_json(score_path, row)
        return row

    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(score_one, task): f"{task[0]}:{task[1]}"
                for task in tasks
            }
            for completed, future in enumerate(
                concurrent.futures.as_completed(future_map), start=1
            ):
                try:
                    score_rows.append(future.result())
                    status = "scored"
                except Exception as exc:
                    scoring_failures.append(
                        {
                            "task": future_map[future],
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    status = "failed"
                print(
                    f"[{completed}/{len(tasks)}] {future_map[future]}: {status}",
                    flush=True,
                )

    summary = _summarize_scores(
        score_rows, methods, scoring_config_hash, scoring_failures
    )
    write_json(score_root / "comparison_summary.json", summary)
    write_jsonl(score_root / "all_scores.jsonl", sorted(
        score_rows, key=lambda row: (row["method"], row["contract_id"])
    ))
    return summary


def _summarize_scores(
    rows: list[dict[str, Any]],
    methods: list[str],
    scoring_config_hash: str,
    failures: list[dict[str, str]],
) -> dict[str, Any]:
    comparison: dict[str, Any] = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        if not method_rows:
            continue
        generation_tokens = sum(
            int(row["generation_cost"]["total_tokens"]) for row in method_rows
        )
        scoring_tokens = sum(
            int(row["scoring_cost"]["total_tokens"]) for row in method_rows
        )
        generation_calls = sum(
            int(row["generation_cost"]["calls"]) for row in method_rows
        )
        scoring_calls = sum(
            int(row["scoring_cost"]["calls"]) for row in method_rows
        )
        comparison[method] = {
            "n": len(method_rows),
            "mean_eqpr_critic_score": sum(row["score"] for row in method_rows)
            / len(method_rows),
            "generation_tokens": generation_tokens,
            "scoring_tokens": scoring_tokens,
            "total_tokens": generation_tokens + scoring_tokens,
            "generation_calls": generation_calls,
            "scoring_calls": scoring_calls,
            "total_calls": generation_calls + scoring_calls,
            "tokens_per_item": (generation_tokens + scoring_tokens)
            / len(method_rows),
        }
    return {
        "scoring_protocol": "eqpr_critic_0_to_10",
        "scoring_config_hash": scoring_config_hash,
        "scoring_failures": failures,
        "methods": comparison,
    }


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


if __name__ == "__main__":
    main()
