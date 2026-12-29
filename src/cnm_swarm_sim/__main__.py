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
    REQUEST_BUDGET, SUPPORTED_SIZES, _execute_team, _prepare_condition, _return_execution_evidence,
    check_complementarity,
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


def practice_roles(roles, team_size):
    """Assign each module to independent collectors, keeping every memory incomplete."""
    if team_size not in SUPPORTED_SIZES:
        raise ValueError("unsupported team size")
    if team_size == 2:
        return [roles[::2], roles[1::2]]
    return [(roles[i % len(roles)],) for i in range(team_size)]


def demonstrate(output, deployments, share, team_size=2):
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
    print(f"[3/3] Flying the same route with {team_size} robots using {mode}", flush=True)
    # Each robot practices only its assigned maneuvers, independently of the solo flights.
    private = [collect(f"robot_{i+1}", 5001+101*i, roles)
               for i, roles in enumerate(practice_roles(task.roles, team_size))]
    support = check_complementarity(private, task)
    print(f"  Individual histories supporting all lanes   {sum(d['private_support'] for d in support)}/{team_size}")
    print(f"  Combined histories support all lanes       {support[0]['union_support']}")
    condition = "selective_circulation" if share else "private_cnm"
    histories, _, transfers = _prepare_condition(private, task, condition, withheld_source="")
    members = []
    for index, (before, after) in enumerate(zip(private, histories), 1):
        new = sorted(after.records[k].role for k in after.records.keys() - before.records.keys())
        received = ", ".join(new) or "no maneuvers"
        sent = [t for t in transfers if t["recipient"] == before.owner_robot]
        volume = sum(t["bytes"] for t in sent)
        if volume > REQUEST_BUDGET:
            raise RuntimeError("recipient request budget exceeded")
        members.append(dict(number=index, owner=before.owner_robot, received=new,
                            initial_roles=sorted(r.role for r in before.records.values()),
                            request_bytes=volume))
        print(f"  Robot {index} received {received}", flush=True)
    result, assignments = _execute_team(model, histories, task, condition, team_size, seed, 7103, output / "team")
    feedback = []
    if share:
        feedback, _ = _return_execution_evidence(histories, result, assignments, logical_time=103.)
    for i, (member, assignment) in enumerate(zip(members, assignments)):
        member.update(start=assignment.start.tolist(), goal=assignment.goal.tolist(),
                      reached=result["per_drone_success"][i], checkpoints=result["ordered_checkpoints_reached"][i],
                      planner_reason=result["planner_reasons"][i])
    result.update(team_size=team_size, condition=condition, members=members, task_id=task.task_id,
                  policy_seed=seed, episode_seed=7103, complementarity=support,
                  request_budget=REQUEST_BUDGET, initial_bytes=sum(t["bytes"] for t in transfers),
                  return_bytes=sum(t["bytes"] for t in feedback))
    _write_json(output / "team" / "flight.json", result)
    _write_json(output / "team" / "exchange.json", dict(transfers=transfers, feedback=feedback))
    for index, history in enumerate(histories, 1):
        _write_json(output / f"robot_{index}" / "updated_memory.json", history.to_dict())
    if model_sha256(model, model.config) != manifest.policy_sha256:
        raise RuntimeError("The policy changed during deployment.")
    print(f"  Robots with a CNM plan   {result['supported_members']}/{team_size}")
    print(f"  Robots at the goal       {sum(result['per_drone_success'])}/{team_size}")
    print(f"  Maneuvers transferred    {len(transfers)}")
    print(f"  Events returned          {len(feedback)} ({sum(e['verified'] for e in feedback)} verified)")
    print(f"  Whole team completed     {result['success']}")
    print(f"  Minimum separation       {result['minimum_separation']:.3f} m")
    print(f"  Collision events         {result['collision_events']}")
    print("  Execution policy unchanged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployments", type=int, default=2, help="Number of solo flights (default 2).")
    parser.add_argument("--team-size", choices=SUPPORTED_SIZES, type=int, default=2,
                        help="Number of robots in the shared scene (default 2).")
    parser.add_argument("--no-sharing", action="store_true", help="Keep each robot's memory private.")
    parser.add_argument("--output", type=Path, help="Keep the model, memory snapshots and flight logs.")
    args = parser.parse_args()
    if args.deployments < 1:
        parser.error("--deployments must be positive")
    torch.set_num_threads(1)
    if args.output is None:
        with TemporaryDirectory(prefix="cnm-") as folder:
            demonstrate(Path(folder), args.deployments, not args.no_sharing, args.team_size)
    else:
        if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
            parser.error("choose a new or empty output directory")
        args.output.mkdir(parents=True, exist_ok=True)
        demonstrate(args.output, args.deployments, not args.no_sharing, args.team_size)
        from .replay import write_replay
        print(f"  Offline replay           {write_replay(args.output)}")


if __name__ == "__main__":
    main()
