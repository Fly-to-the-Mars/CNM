"""Demonstrate experience formation, closed-loop composition and selective sharing."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .algorithm.depth_eef import DepthConfig, DepthPolicy, training_batch
from .algorithm.eef import model_sha256
from .algorithm.experience import CompilerConfig
from .algorithm.frozen import build_frozen_stack_manifest
from .algorithm.memory import PlannerConfig
from .algorithm.reconfigurable_protocol import reconfigurable_tasks
from .depth_benchmark import calibrate, calibrate_modules, update
from .run_collective_cnm_experiment import (
    _execute_team, _prepare_condition, _return_execution_evidence,
)
from .run_eef_training_efficiency import _save_policy
from .run_persistent_cnm import repeat_deployments
from .run_reconfigurable_individual_cnm import _write_json, acquire_library, plan_task


def train_policy(seed, steps):
    """Learn a local controller, calibrate the outcome observer, then freeze both."""
    torch.manual_seed(seed)
    config = DepthConfig(training_variant="eef_full")
    model = DepthPolicy(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scenes = torch.Generator().manual_seed(seed)
    calibration = torch.Generator().manual_seed(seed + 20000)
    for _ in range(steps):
        batch = training_batch(config, 16, scenes, "cpu")
        update(model, optimizer, batch, config.training_variant, generator=None)
    calibrate(model, training_batch(config, 24, calibration, "cpu"))
    calibrate_modules(model, seed, repeats=1)
    return model


def labels(roles):
    return " -> ".join(role.rsplit("_", 1)[-1] for role in roles) or "none"


def demonstrate(output, deployments, share):
    seed, steps = 17, 8
    task = next(t for t in reconfigurable_tasks() if t.task_id == "R08_ACB_explicit")
    print("[1/3] Training and calibrating the depth policy", flush=True)
    model = train_policy(seed, steps)
    manifest = build_frozen_stack_manifest(
        policy_sha256=model_sha256(model, model.config), policy_config=model.config,
        planner_config=PlannerConfig(), compiler_config=CompilerConfig(),
        calibration_version=model.config.calibration_version,
    )
    _save_policy(model, output / "policy.pt", seed=seed, iteration=steps)

    def collect(name, acquisition_seed, roles):
        memory, attempts, _ = acquire_library(
            model, manifest.frozen_stack_sha256, seed, acquisition_seed, output / name, roles=roles,
        )
        learned = sorted(r.role for r in memory.records.values())
        agent = name.replace("_", " ").capitalize()
        print(f"  {agent} learned {', '.join(learned) or 'no maneuvers'} in {len(attempts)} flights", flush=True)
        _write_json(output / name / "memory.json", memory.to_dict())
        return memory

    memory = collect("solo", 1301, task.roles)
    print("[2/3] Composing a route from separately acquired maneuvers", flush=True)
    path, diagnostics = plan_task("cnm", memory, task)
    if path:
        print(f"  Planned route   {labels(p.record.role for p in path)}", flush=True)
    else:
        print(f"  No supported route   {diagnostics['reason']}", flush=True)
    previous = len(memory.events)
    flights = repeat_deployments(model, memory, task, output / "solo", deployments=deployments, seed=seed)
    for row in flights:
        status = "completed" if row["success"] else "incomplete"
        mode = "fallback" if row["fallback"] else "CNM"
        print(f"  Flight {row['deployment']}   {mode} {status}   memory events {previous} -> {row['events']}")
        previous = row["events"]

    mode = "selective sharing" if share else "private memories"
    print(f"[3/3] Flying the same route with two robots using {mode}", flush=True)
    # Each robot practices only its assigned maneuvers, independently of the solo flights.
    private = [collect("robot_1", 5001, task.roles[::2]), collect("robot_2", 5102, task.roles[1::2])]
    condition = "selective_circulation" if share else "private_cnm"
    histories, _, transfers = _prepare_condition(private, task, condition, withheld_source="")
    for index, (before, after) in enumerate(zip(private, histories), 1):
        new = sorted(after.records[k].role for k in after.records.keys() - before.records.keys())
        received = ", ".join(new) or "no maneuvers"
        print(f"  Robot {index} received {received}", flush=True)
    result, assignments = _execute_team(model, histories, task, condition, 2, seed, 7103, output / "team")
    feedback = []
    if share:
        feedback, _ = _return_execution_evidence(histories, result, assignments, logical_time=103.)
    _write_json(output / "team" / "flight.json", result)
    _write_json(output / "team" / "exchange.json", dict(transfers=transfers, feedback=feedback))
    for index, history in enumerate(histories, 1):
        _write_json(output / f"robot_{index}" / "updated_memory.json", history.to_dict())
    if model_sha256(model, model.config) != manifest.policy_sha256:
        raise RuntimeError("The policy changed during deployment.")
    print(f"  Robots with a CNM plan   {result['supported_members']}/2")
    print(f"  Robots at the goal       {sum(result['per_drone_success'])}/2")
    print(f"  Events returned          {len(feedback)}")
    print("  Execution policy unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployments", type=int, default=2, help="Number of solo flights (default 2).")
    parser.add_argument("--no-sharing", action="store_true", help="Keep both robots' memories private.")
    parser.add_argument("--output", type=Path, help="Keep the model, memory snapshots and flight logs.")
    args = parser.parse_args()
    if args.deployments < 1:
        parser.error("--deployments must be positive")
    torch.set_num_threads(1)
    if args.output is None:
        with TemporaryDirectory(prefix="cnm-") as folder:
            demonstrate(Path(folder), args.deployments, not args.no_sharing)
    else:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error("choose a new or empty output directory")
        args.output.mkdir(parents=True, exist_ok=True)
        demonstrate(args.output, args.deployments, not args.no_sharing)


if __name__ == "__main__":
    main()
