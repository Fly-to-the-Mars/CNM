"""Train depth policies and evaluate maneuver execution in simulation."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .algorithm.depth_eef import DepthConfig, DepthPolicy, training_batch
from .algorithm.eef import EEFNavigator, model_sha256
from .algorithm.memory import CNMLibrary, CNMPlanner, PlacedRecord
from .algorithm.protocol import MODULES, ROLE_ORDER, make_verified_record
from .algorithm.rollout import RolloutPerturbation, run_physical_rollout
from .config import EnvConfig
from .depth_benchmark import FRONTIER, NOMINAL_PROBE, calibrate, calibrate_modules, evaluate, update
from .env import CNMSwarmEnv


METHODS = (
    "legacy_student",
    "agile_dagger_style",
    "ppo_response",
    "diffphys_nmi_style",
    "eef_full",
)
CHECKPOINTS = (0, 10, 25, 50, 100, 200, 350, 500, 700)
EQUAL_CPU_BUDGET_S = 40.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("depth_s2",), default="depth_s2")
    parser.add_argument("--output", type=Path, default=Path("runs/depth_s2"))
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--validation-samples", type=int, default=512)
    parser.add_argument("--evaluation-samples", type=int, default=256)
    parser.add_argument("--physical-repeats", type=int, default=3)
    parser.add_argument("--cpu-budget-seconds", type=float, default=EQUAL_CPU_BUDGET_S)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-physical", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Use one seed and eight updates.")
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, separators=(",", ":"))
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def _save_policy(model: DepthPolicy, path: Path, *, seed: int, iteration: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = model_sha256(model, model.config)
    torch.save(
        {
            "schema_version": 1,
            "model": model.state_dict(),
            "config": asdict(model.config),
            "seed": seed,
            "iteration": iteration,
            "immutable_sha256": digest,
        },
        path,
    )
    path.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "iteration": iteration,
                "immutable_sha256": digest,
                "config": asdict(model.config),
            }, indent=2, sort_keys=True
        ),
        encoding="utf-8",
    )


def _module_path(role: str, direction: int) -> list[PlacedRecord]:
    context = "east_low" if direction > 0 else "west_low"
    record, _ = make_verified_record(
        role,
        direction,
        origin_robot="eef-benchmark",
        immutable_hash="eef-benchmark-path-v1",
        context=context,
        logical_time=0.0,
    )
    library = CNMLibrary("eef-benchmark", record.immutable_hash)
    library.add_record(record)
    definition = MODULES[role]
    path, diagnostics = CNMPlanner(library).compose(
        (role,),
        (np.asarray(definition.anchor),),
        (np.asarray(definition.structural_key),),
        direction=direction,
        context=context,
        logical_time=0.0,
    )
    if not diagnostics["supported"]:
        raise RuntimeError(diagnostics)
    return path


def _physical(args: argparse.Namespace, models: dict[str, dict[int, DepthPolicy]]) -> list[dict[str, Any]]:
    if args.skip_physical:
        _write_csv(args.output / "trials" / "pybullet_trials.csv", [])
        return []
    deployed_seed = min(models["eef_full"])
    paths = {(role, direction): _module_path(role, direction) for role in ROLE_ORDER for direction in (-1, 1)}
    environment = CNMSwarmEnv(EnvConfig(num_drones=1, ray_count=24, neighbor_k=0, episode_seconds=22.0))
    rows: list[dict[str, Any]] = []
    trial = 0
    try:
        for method in METHODS:
            trial = 0
            navigator_model = models[method][deployed_seed]
            for role in ROLE_ORDER:
                for direction in (-1, 1):
                    for repeat_index in range(args.physical_repeats):
                        result = run_physical_rollout(
                            environment,
                            EEFNavigator(navigator_model),
                            [paths[(role, direction)]],
                            speed=1.75,
                            max_steps=620,
                            waypoint_tolerance=0.30,
                            perturbation=RolloutPerturbation(
                                action_scale=0.84,
                                action_noise=0.05,
                                delay_steps=1,
                                ray_dropout=0.08,
                                ray_noise=0.018,
                                start_position_std=0.09,
                            ),
                            seed=62003 + trial,
                        )
                        rows.append({
                            "method": method,
                            "policy_seed": deployed_seed,
                            "module": role,
                            "direction": direction,
                            "repeat": repeat_index,
                            "commanded_speed_mps": 1.75,
                            "timeout_s": 620 * environment.config.control_timestep,
                            "capped_time_s": result.completion_time if result.success else 620 * environment.config.control_timestep,
                            **result.to_dict(),
                        })
                        trial += 1
            print(json.dumps({"stage": "pybullet", "method": method}), flush=True)
    finally:
        environment.close()
    _write_csv(args.output / "trials" / "pybullet_trials.csv", rows)
    return rows


def run(args: argparse.Namespace) -> None:
    if min(args.iterations, args.batch_size, args.validation_samples, args.evaluation_samples, args.seeds) < 1:
        raise ValueError("positive training and evaluation counts required")
    device = torch.device(args.device)
    models = {method: {} for method in METHODS}
    curves, trials, timed, thresholds, module_rows, frontier = [], [], [], [], [], []
    for method in METHODS:
        for seed_index in range(args.seeds):
            seed = 17+97*seed_index
            torch.manual_seed(seed)
            cfg = DepthConfig(training_variant=method)
            student = DepthPolicy(cfg).to(device)
            optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.learning_rate)
            rng = lambda offset: torch.Generator(device=device).manual_seed(seed+offset)
            training, exploration = rng(0), rng(10000)
            def snapshot():
                return calibrate(deepcopy(student), training_batch(cfg, args.validation_samples, rng(20000), device))
            def metrics(frozen):
                rows = evaluate(frozen, training_batch(cfg, args.validation_samples, rng(30000), device))
                return dict(method=method, seed=seed, iteration=i, training_seconds=elapsed,
                            generated_scenes=i*args.batch_size,
                            cnm_ready_yield=float(np.mean([r["verified"] for r in rows])),
                            safe_completion=float(np.mean([r["success"] for r in rows])))
            elapsed, i, first = 0., 0, None
            next_time = min(5., args.cpu_budget_seconds)
            while True:
                if i <= args.iterations and (i in CHECKPOINTS or i == args.iterations):
                    frozen = snapshot()
                    row = metrics(frozen)
                    curves.append(row)
                    if first is None and row["cnm_ready_yield"] >= 0.30:
                        first = row["generated_scenes"]
                    if i == args.iterations:
                        if not args.skip_physical:
                            module_rows.extend(calibrate_modules(frozen, seed, 1 if args.smoke else 3))
                        models[method][seed] = frozen
                        path = args.output / "training" / method / f"seed_{seed}" / "eef_policy.pt"
                        _save_policy(frozen, path, seed=seed, iteration=i)
                if i >= args.iterations and elapsed >= args.cpu_budget_seconds:
                    break
                # Cache the last completed update before a wall-time boundary.
                before = deepcopy(student) if next_time > elapsed else None
                started = time.perf_counter()
                batch = training_batch(cfg, args.batch_size, training, device)
                update(student, optimizer, batch, method, exploration)
                elapsed_next = elapsed + time.perf_counter()-started
                while elapsed < next_time <= elapsed_next:
                    timed.append(dict(budget_seconds=next_time, **metrics(calibrate(
                        deepcopy(before), training_batch(cfg, args.validation_samples, rng(20000), device)))))
                    if next_time >= args.cpu_budget_seconds:
                        break
                    next_time = min(next_time+5., args.cpu_budget_seconds)
                elapsed, i = elapsed_next, i+1
            thresholds.append(dict(method=method, seed=seed, scenes_at_30_percent=first))
            # Each speed uses paired scene IDs for per-speed and cumulative completion.
            cumulative = np.ones(args.evaluation_samples, dtype=bool)
            for j, speed in enumerate((NOMINAL_PROBE, *FRONTIER)):
                stream = 40000 if j == 0 else 40001
                batch = training_batch(cfg, args.evaluation_samples, rng(stream), device, speed)
                rows = evaluate(models[method][seed], batch)
                trials.extend(dict(method=method, seed=seed, scene_stream=seed+stream,
                                   population="yield" if j == 0 else "frontier", **row) for row in rows)
                if j:
                    successes = np.array([r["success"] for r in rows], dtype=bool)
                    cumulative &= successes
                    frontier.append(dict(method=method, seed=seed, commanded_speed_mps=speed,
                                         attempts=len(rows), successes=int(successes.sum()),
                                         completion=float(successes.mean()),
                                         cumulative_completion=float(cumulative.mean())))
            print(method, seed, "scene budget checkpoint saved", flush=True)
    data = args.output / "trials"
    for name, rows in (("frontier", frontier), ("module_calibration", module_rows), ("training_efficiency", curves), ("time_budget", timed),
                       ("yield_threshold", thresholds), ("final_trials", trials)):
        _write_csv(data / f"{name}.csv", rows)
    physical = _physical(args, models)
    summary = {}
    for method in METHODS:
        held = [t for t in trials if t["method"] == method and t["population"] == "yield"]
        rigid = [t for t in physical if t["method"] == method]
        errors = [t["terminal_error"] for t in held if t["success"]]
        summary[method] = dict(attempts=len(held), safe_responses=len(errors),
                               mean_terminal_error=float(np.mean(errors)) if errors else None, verified=sum(t["verified"] for t in held),
                               interface_ready_yield=float(np.mean([t["verified"] for t in held])),
                               module_calibration_n={k: int(m.module_samples) for k, m in models[method].items()},
                               rigid_body_trials=len(rigid), rigid_body_successes=sum(t["success"] for t in rigid),
                               mean_capped_time_s=float(np.mean([t["capped_time_s"] for t in rigid])) if rigid else None)
    manifest = dict(arguments=vars(args), torch=torch.__version__, python=platform.python_version(),
                    setting="simulation", architecture="depth_s2", commanded_speeds=FRONTIER,
                    nominal_probe=NOMINAL_PROBE, scene_seed_offsets=dict(
                        training=0, calibration=20000, validation=30000, held_out=40000, frontier=40001),
                    summary=summary)
    for name, payload in (("summary", summary), ("run_manifest", manifest)):
        (args.output / f"{name}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.iterations = min(args.iterations, 8)
        args.batch_size = min(args.batch_size, 16)
        args.seeds = 1
        args.validation_samples = min(args.validation_samples, 24)
        args.evaluation_samples = min(args.evaluation_samples, 24)
        args.physical_repeats = 1
        args.cpu_budget_seconds = 0.0
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)


if __name__ == "__main__":
    main()
