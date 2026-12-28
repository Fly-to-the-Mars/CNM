"""Measure how adverse executions affect reliability in a different context."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .algorithm.eef import EEFNavigator, load_eef_checkpoint
from dataclasses import replace
from .algorithm.memory import CNMLibrary, CNMPlanner, ExecutionEvent
from .algorithm.protocol import MODULES
from .algorithm.reconfigurable_protocol import reconfigurable_tasks
from .algorithm.rollout import RolloutPerturbation, run_physical_rollout
from .config import EnvConfig
from .env import CNMSwarmEnv
from .run_reconfigurable_individual_cnm import (
    ACQUISITION_SEEDS,
    POLICY_SEEDS,
    _checkpoint,
    _direct_record,
    _stable_seed,
    _write_csv,
    _write_json,
    execute_task,
    plan_task,
)


ADVERSE_CONTEXT = "east_dynamic_actuation_loss"
QUERY_CONTEXT = "east_nominal"


def _adverse_event(
    model: Any,
    library: CNMLibrary,
    record_id: str,
    policy_seed: int,
    acquisition_seed: int,
    repeat: int,
    output: Path,
    env: CNMSwarmEnv,
) -> tuple[ExecutionEvent, dict[str, Any]]:
    record = library.records[record_id]
    definition = MODULES[record.role]
    placed = CNMPlanner(library).place(record, np.asarray(definition.anchor), 1)
    seed = _stable_seed("context-ablation", policy_seed, acquisition_seed, record.role, repeat)
    log_path = output / "telemetry" / record.role / f"attempt_{repeat:02d}.jsonl"
    result = run_physical_rollout(
        env,
        EEFNavigator(model),
        [[placed]],
        speed=0.94,
        max_steps=150,
        waypoint_tolerance=0.07,
        perturbation=RolloutPerturbation(action_scale=0.0, delay_steps=2, ray_dropout=0.30),
        seed=seed, contexts=[ADVERSE_CONTEXT], libraries=[library], logical_time=float(60+repeat),
        step_log=log_path,
        start_velocities=np.asarray((placed.entry.mean[3:6],)),
        start_yaws=np.asarray((placed.entry.mean[6],)),
        enforce_interface_terminal_state=True,
    )
    event = ExecutionEvent.from_dict(result.execution_events[0])
    return event, {
        "policy_seed": policy_seed,
        "acquisition_seed": acquisition_seed,
        "record_id": record_id,
        "role": record.role,
        "repeat": repeat,
        "context": ADVERSE_CONTEXT,
        "event_id": event.event_id,
        "event_success": event.success,
        "prediction_error": event.prediction_error,
        **result.to_dict(),
    }


def _collapse_context(library: CNMLibrary) -> CNMLibrary:
    """Remove context labels while preserving every outcome and provenance field."""

    payload = library.to_dict()
    payload.pop("digest", None)
    payload["events"] = []
    for record_payload in payload["records"]:
        record_payload["evidence_event_ids"] = []
    collapsed = CNMLibrary.from_dict(payload)
    for original in sorted(library.events.values(), key=lambda item: item.event_id):
        event = replace(original, context=QUERY_CONTEXT)
        if not collapsed.add_event(event):
            raise RuntimeError("context-collapsed event rejected")
    return collapsed


def _evaluate_condition(
    model: Any,
    library: CNMLibrary,
    task: Any,
    condition: str,
    seed: int,
    output: Path,
) -> dict[str, Any]:
    path, diagnostics = plan_task("cnm", library, task, logical_time=90.)
    cnm_supported = bool(path)
    physical = execute_task(model, library, task, "cnm_"+condition, path, output, seed, logical_time=90.)
    return {
        "condition": condition,
        "cnm_supported": cnm_supported,
        "selected_chain_reliability": diagnostics.get("selected_chain_reliability"),
        "planner_reason": diagnostics.get("reason"),
        "fallback_used": not cnm_supported,
        **physical,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/depth_context"))
    parser.add_argument("--individual-run", type=Path, default=Path("runs/depth_individual"))
    parser.add_argument("--eef-run", type=Path, default=Path("runs/depth_s2"))
    parser.add_argument(
        "--adverse-repeats",
        type=int,
        default=30,
        help="Independent actuation-loss attempts per response (default 30).",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy-limit", type=int)
    parser.add_argument("--acquisition-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    previous_summary_path = args.output / "statistical_summary.json"
    previous_elapsed = 0.0
    if args.resume and previous_summary_path.exists():
        previous_elapsed = float(
            json.loads(previous_summary_path.read_text(encoding="utf-8")).get("elapsed_seconds", 0.0)
        )
    policies = POLICY_SEEDS[:1] if args.smoke else POLICY_SEEDS
    acquisitions = ACQUISITION_SEEDS[:1] if args.smoke else ACQUISITION_SEEDS
    adverse_repeats = 2 if args.smoke else args.adverse_repeats
    if args.policy_limit:
        policies = policies[: args.policy_limit]
    if args.acquisition_limit:
        acquisitions = acquisitions[: args.acquisition_limit]
    task = next(task for task in reconfigurable_tasks() if task.task_id == "R19_ABCD_new_placement")
    started = time.perf_counter()
    adverse_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    for policy_seed in policies:
        model, checkpoint = load_eef_checkpoint(
            _checkpoint(args.eef_run, policy_seed), device=args.device, allow_source_rebind=False
        )
        manifests = json.loads((args.individual_run / "frozen_stack_manifests.json").read_text(encoding="utf-8"))
        manifest = next(item for item in manifests if item["policy_seed"] == policy_seed)
        if manifest["policy_sha256"] != checkpoint["immutable_sha256"]:
            raise ValueError("the memory and policy were produced by different stacks")
        for acquisition_seed in acquisitions:
            cell_output = args.output / "cells" / f"policy_{policy_seed}" / f"acq_{acquisition_seed}"
            bundle_path = cell_output / "cell_results.json"
            source = args.individual_run / "cells" / f"policy_{policy_seed}" / f"acq_{acquisition_seed}" / "private_memory.json"
            library = CNMLibrary.from_dict(json.loads(source.read_text(encoding="utf-8")))
            if library.immutable_hash != manifest["frozen_stack_sha256"]:
                raise ValueError("incompatible memory snapshot")
            signature = [library.digest(), adverse_repeats, task.task_id]
            if args.resume and bundle_path.exists():
                bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                if not bundle.get("complete") or bundle.get("signature") != signature:
                    raise ValueError("incompatible context ablation resume bundle")
                adverse_rows.extend(bundle["adverse_attempts"])
                trial_rows.extend(bundle["evaluation"])
                continue
            cell_adverse: list[dict[str, Any]] = []
            env = CNMSwarmEnv(EnvConfig(num_drones=1, ray_count=model.config.ray_count, neighbor_k=0, episode_seconds=8.0))
            try:
                for record in sorted(library.records.values(), key=lambda item: item.role):
                    for repeat in range(adverse_repeats):
                        _, row = _adverse_event(
                            model, library, record.record_id, policy_seed, acquisition_seed,
                            repeat, cell_output, env,
                        )
                        cell_adverse.append(row)
            finally:
                env.close()
            contextual = library
            collapsed = _collapse_context(library)
            seed = _stable_seed("context-evaluation", policy_seed, acquisition_seed, task.task_id)
            cell_trials = []
            for condition, candidate in (("context_conditioned", contextual), ("context_removed", collapsed)):
                reliabilities = [candidate.reliability(record.record_id, QUERY_CONTEXT, 90.0) for record in candidate.records.values()]
                row = _evaluate_condition(model, candidate, task, condition, seed, cell_output)
                cell_trials.append({
                    "policy_seed": policy_seed,
                    "acquisition_seed": acquisition_seed,
                    "task_id": task.task_id,
                    "adverse_context": ADVERSE_CONTEXT,
                    "query_context": QUERY_CONTEXT,
                    "adverse_events": len(cell_adverse),
                    "adverse_failures": sum(not item["event_success"] for item in cell_adverse),
                    "mean_record_reliability": float(np.mean(reliabilities)),
                    "policy_weights_updated": False,
                    "frozen_stack_sha256": candidate.immutable_hash,
                    **row,
                })
            _write_json(bundle_path, {"complete": True, "signature": signature, "adverse_attempts": cell_adverse, "evaluation": cell_trials})
            adverse_rows.extend(cell_adverse)
            trial_rows.extend(cell_trials)
            print(json.dumps({"stage": "cell", "policy_seed": policy_seed, "acquisition_seed": acquisition_seed}), flush=True)
    _write_csv(args.output / "trials" / "adverse_attempts.csv", adverse_rows)
    _write_csv(args.output / "trials" / "context_ablation_trials.csv", trial_rows)
    conditions: dict[str, Any] = {}
    for condition in ("context_conditioned", "context_removed"):
        rows = [row for row in trial_rows if row["condition"] == condition]
        conditions[condition] = {
            "cells": len(rows),
            "cnm_support": float(np.mean([bool(row["cnm_supported"]) for row in rows])),
            "physical_completion": float(np.mean([bool(row["success"]) for row in rows])),
            "fallback_rate": float(np.mean([bool(row["fallback_used"]) for row in rows])),
            "mean_record_reliability": float(np.mean([float(row["mean_record_reliability"]) for row in rows])),
        }
    aggregation_elapsed = time.perf_counter() - started
    cell_bundles = list((args.output / "cells").glob("policy_*/acq_*/cell_results.json"))
    artifact_span = (
        max(path.stat().st_mtime for path in cell_bundles) - args.output.stat().st_ctime
        if cell_bundles else 0.0
    )
    summary = {
        "schema_version": 1,
        "status": "smoke_measured_simulation" if args.smoke else "measured_simulation",
        "policy_seeds": list(policies),
        "acquisition_seeds": list(acquisitions),
        "adverse_repeats_per_record": adverse_repeats,
        "registered_task": task.task_id,
        "stress_protocol": {
            "perturbation": "zero actuation with two-step delay and 30% ray dropout",
            "attempts_per_record": adverse_repeats,
            "planner_threshold_modified": False,
        },
        "all_adverse_attempts_retained": True,
        "adverse_failures": sum(not row["event_success"] for row in adverse_rows),
        "adverse_attempts": len(adverse_rows),
        "conditions": conditions,
        "elapsed_seconds": max(aggregation_elapsed, artifact_span, previous_elapsed),
        "aggregation_elapsed_seconds": aggregation_elapsed,
    }
    _write_json(args.output / "statistical_summary.json", summary)
    _write_json(args.output / "run_manifest.json", {
        "arguments": vars(args) | {
            "output": str(args.output), "individual_run": str(args.individual_run), "eef_run": str(args.eef_run)
        },
        "summary": summary,
    })
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
