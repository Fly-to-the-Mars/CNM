"""Run CNM formation, individual and collective experiments on CPU."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run a small example with one policy seed.")
    parser.add_argument("--output", type=Path, help="Use a new or empty output directory.")
    args = parser.parse_args()
    root = args.output or Path("runs/demo" if args.smoke else "runs/full")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        parser.error(f"{root} is in use. Choose an empty directory with --output.")
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    quick = ["--smoke"] if args.smoke else []
    policy = ["--eef-run", root / "formation"]
    history = [*policy, "--individual-run", root / "individual"]
    jobs = [
        ("formation", "run_eef_training_efficiency", quick),
        ("individual", "run_reconfigurable_individual_cnm", policy + quick),
        ("team", "run_collective_cnm_experiment", policy + quick),
        ("context", "run_context_evidence_ablation", history + quick),
        ("persistent", "run_persistent_cnm", history),
    ]
    started = perf_counter()
    for index, (name, module, options) in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] {name}", flush=True)
        command = [sys.executable, "-m", f"cnm_swarm_sim.{module}", *options, "--output", root / name]
        with (root / f"{name}.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, check=True)
    print(f"Finished in {perf_counter() - started:.1f} s. Simulation logs saved to {root}.")


if __name__ == "__main__":
    main()
