"""Check the network dimensions, verification gates, memory limits and task set."""

from __future__ import annotations

from dataclasses import asdict

from .algorithm.experience import CompilerConfig
from .algorithm.depth_eef import DepthConfig, DepthPolicy
from .algorithm.verification import STD_FLOOR, TOLERANCE
from .algorithm.frozen import build_frozen_stack_manifest
from .algorithm.memory import PlannerConfig
from .algorithm.reconfigurable_protocol import reconfigurable_tasks


def main() -> None:
    planner = PlannerConfig()
    compiler = CompilerConfig()
    manifest = build_frozen_stack_manifest(
        policy_sha256="release-validation-policy",
        policy_config={"backend": "reference-simulation"},
        planner_config=planner,
        compiler_config=compiler,
    )
    model = DepthPolicy(DepthConfig())
    tasks = reconfigurable_tasks()
    acb = [task for task in tasks if task.task_id == "R08_ACB_explicit"]
    checks = {
        "frozen_manifest": bool(manifest.frozen_stack_sha256),
        "bounded_astar": planner.graph_node_budget == 160 and planner.max_depth == 6,
        "three_success_admission": compiler.min_successes == planner.validation_resets == 3,
        "physical_thresholds": (compiler.minimum_clearance == 0.25 and compiler.exit_floor == STD_FLOOR
                                and compiler.maximum_terminal_position_error == TOLERANCE[0]
                                and compiler.maximum_terminal_velocity_error == TOLERANCE[3]
                                and compiler.maximum_terminal_yaw_error == TOLERANCE[6]),
        "candidate_outputs": (model.gru.hidden_size == 192 and model.selection.out_features == 15
                              and model.retention[0].in_features == 222 and model.control[0].in_features == 198),
        "active_capacity": (planner.memory_budget_records == 512 and planner.memory_budget_bytes == 24_000_000),
        "retrieval_and_link": (planner.retrieval_limit == 32 and planner.maximum_bridge_duration == 0.35
                               and planner.connector_threshold == planner.entry_threshold == 14.1),
        "registered_unseen_tasks": len(tasks) == 24 and all(not task.acquisition_order_seen for task in tasks),
        "explicit_acb": len(acb) == 1 and len(acb[0].roles) == 3,
        "serializable_configs": bool(asdict(planner)) and bool(asdict(compiler)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise SystemExit("release validation failed: " + ", ".join(failed))
    print(f"CNM release validation passed: {len(checks)} checks")


if __name__ == "__main__":
    main()
