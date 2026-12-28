"""Carry one memory across repeated flights with a frozen execution policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .algorithm.eef import load_eef_checkpoint, model_sha256
from .algorithm.experience import CompilerConfig
from .algorithm.frozen import build_frozen_stack_manifest
from .algorithm.memory import CNMLibrary
from .algorithm.reconfigurable_protocol import reconfigurable_tasks
from .run_reconfigurable_individual_cnm import (
    _checkpoint, _stable_seed, _write_csv, _write_json, execute_task, plan_task,
)


def repeat_deployments(model, memory, task, output, *, deployments, seed):
    """Reinitialize transient state, preserve A and advance the same evidence clock."""
    if deployments < 1:
        raise ValueError("positive deployment count required")
    identity = model_sha256(model, model.config)
    manifest = build_frozen_stack_manifest(
        policy_sha256=identity, policy_config=model.config, planner_config=memory.config,
        compiler_config=CompilerConfig(), calibration_version=model.config.calibration_version,
    )
    if manifest.frozen_stack_sha256 != memory.immutable_hash:
        raise ValueError("initial memory was acquired with a different frozen stack")
    _write_json(output / "frozen_stack.json", manifest.to_dict())
    rows = []
    now = max(50., max((event.logical_time for event in memory.events.values()), default=0.)+1.)
    _write_json(output / "memory_00.json", memory.to_dict())
    for index in range(1, deployments+1):
        before = memory.digest()
        trial_seed = _stable_seed("persistent", seed, task.task_id, index)
        path, _ = plan_task("cnm", memory, task, logical_time=now)
        result = execute_task(model, memory, task, f"cnm_deployment_{index:02d}", path,
                              output, trial_seed, write_back=True, logical_time=now)
        if model_sha256(model, model.config) != identity:
            raise RuntimeError("policy, calibration or deployment sources changed during execution")
        _write_json(output / f"memory_{index:02d}.json", memory.to_dict())
        _write_json(output / f"trial_{index:02d}.json", result)
        rows.append(dict(deployment=index, task_id=task.task_id, reset_seed=trial_seed,
                         logical_start=now, success=result["success"], fallback=result["local_fallback"],
                         time_on_success=result["completion_time"] if result["success"] else None,
                         mean_speed=result["mean_speed"], peak_speed=result["peak_speed"],
                         records=len(memory.records), events=len(memory.events),
                         before=before, after=memory.digest(), frozen_stack=memory.immutable_hash))
        now += result["completion_time"] + 1.
    _write_csv(output / "deployments.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eef-run", type=Path, default=Path("runs/depth_s2"))
    parser.add_argument("--individual-run", type=Path, default=Path("runs/depth_individual"))
    parser.add_argument("--output", type=Path, default=Path("runs/depth_persistent"))
    parser.add_argument("--policy-seed", type=int, default=17)
    parser.add_argument("--acquisition-seed", type=int, default=1301)
    parser.add_argument("--task", choices=[task.task_id for task in reconfigurable_tasks()],
                        default="R08_ACB_explicit")
    parser.add_argument("--deployments", type=int, default=8)
    args = parser.parse_args()
    checkpoint = _checkpoint(args.eef_run, args.policy_seed)
    model, _ = load_eef_checkpoint(checkpoint)
    source = (args.individual_run / "cells" / f"policy_{args.policy_seed}"
              / f"acq_{args.acquisition_seed}" / "private_memory.json")
    memory = CNMLibrary.from_dict(json.loads(source.read_text(encoding="utf-8")))
    task = next(t for t in reconfigurable_tasks() if t.task_id == args.task)
    rows = repeat_deployments(model, memory, task, args.output, deployments=args.deployments,
                              seed=args.acquisition_seed)
    print(json.dumps(dict(deployments=len(rows), successes=sum(r["success"] for r in rows),
                          events=len(memory.events))))


if __name__ == "__main__":
    main()
