"""Evaluate experience sharing among robots with complementary histories."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .algorithm.eef import EEFNavigator, load_eef_checkpoint
from .algorithm.experience import CompilerConfig
from .algorithm.frozen import build_frozen_stack_manifest
from .algorithm.memory import CNMLibrary, CNMPlanner, ExecutionEvent, PlannerConfig
from .algorithm.protocol import ROLE_ORDER
from .algorithm.reconfigurable_protocol import ReconfigurableTask, reconfigurable_tasks
from .algorithm.rollout import RolloutPerturbation, run_physical_rollout
from .config import EnvConfig
from .env import CNMSwarmEnv
from .run_reconfigurable_individual_cnm import (
    POLICY_SEEDS,
    _checkpoint,
    _initial_state,
    goal_state,
    _direct_record,
    _stable_seed,
    _write_csv,
    _write_json,
    acquire_library,
    plan_task,
    replan_callback,
)


TEAM_SIZES = (2, 4, 6)
SUPPORTED_SIZES = (*TEAM_SIZES, 8)
REQUEST_BUDGET = 48_000
EPISODE_SEEDS = (7103, 8209, 9311)
COLLECTIVE_TASK_IDS = (
    "R08_ACB_explicit",
    "R14_CDB_position_shift",
    "R22_ABCD_combined",
)
CONDITIONS = (
    "private_cnm",
    "best_history_replication",
    "redundant_histories",
    "one_time_pooling",
    "unrestricted_exchange",
    "feedback_withholding",
    "selective_circulation",
    "source_withholding",
)


def _clone(library: CNMLibrary) -> CNMLibrary:
    return CNMLibrary.from_dict(library.to_dict())


def _team_tasks() -> tuple[ReconfigurableTask, ...]:
    lookup = {task.task_id: task for task in reconfigurable_tasks()}
    return tuple(lookup[task_id] for task_id in COLLECTIVE_TASK_IDS)


def _shift_task(
    task: ReconfigurableTask,
    shift: np.ndarray,
) -> ReconfigurableTask:
    shift = np.asarray(shift, dtype=np.float64)
    if shift.shape != (3,):
        raise ValueError("collective task shift must be a three-dimensional vector")
    return replace(
        task,
        anchors=tuple(anchor + shift for anchor in task.anchors),
        start=task.start + shift,
        goal=task.goal + shift,
        checkpoints=tuple(point + shift for point in task.checkpoints),
    )


def _formation_offsets(team_size: int, task: ReconfigurableTask) -> np.ndarray:
    """Scene-registered lanes that respect each task's corridor width."""

    if team_size == 8:
        # Two columns and four flight levels. In A the suspended obstacle
        # is on the positive-y side of the passage, so bias both lanes away.
        lanes = (-0.235, 0.105) if "offset_gate_A" in task.roles else (-0.18, 0.18)
        return np.asarray([(0., y, z) for z in (-0.57, -0.19, 0.19, 0.57) for y in lanes])

    # In R14, 0.40 m between lane centers keeps both vehicles clear of the pillar.
    if task.task_id == "R14_CDB_position_shift":
        if team_size == 2:
            return np.asarray(((0.0, -0.20, 0.0), (0.0, 0.20, 0.0)))
        if team_size == 4:
            return np.asarray(tuple(
                (0.0, y, z) for z in (-0.40, 0.40) for y in (-0.20, 0.20)
            ))
        if team_size == 6:
            return np.asarray(tuple(
                (0.0, y, z) for z in (-0.30, 0.30, 0.90) for y in (-0.20, 0.20)
            ))

    if team_size == 2:
        return np.asarray(((0.0, -0.16, 0.0), (0.0, 0.16, 0.0)))
    if team_size == 4:
        return np.asarray(tuple(
            (0.0, y, z) for z in (-0.16, 0.16) for y in (-0.16, 0.16)
        ))
    if team_size == 6:
        return np.asarray(tuple(
            (0.0, y, z) for z in (-0.28, 0.0, 0.28) for y in (-0.16, 0.16)
        ))
    raise ValueError(f"unregistered collective team size: {team_size}")


def _scene(task, size, ray_count=24):
    return CNMSwarmEnv(EnvConfig(
        num_drones=size, ray_count=ray_count, neighbor_k=min(5, size-1), episode_seconds=70.,
        scenario="reconfigurable_industrial", reconfigurable_task_id=task.task_id,
        arena_length=32., arena_width=40.,
    ))


def _partition_histories(
    sources: list[CNMLibrary], team_size: int, task: ReconfigurableTask
) -> tuple[list[CNMLibrary], list[dict[str, Any]], str]:
    """Give each actual acquisition source an incomplete private history."""

    histories: list[CNMLibrary] = []
    role_holders: dict[str, int] = {}
    for role_index, role in enumerate(task.roles):
        role_holders[role] = role_index % team_size
    for robot_index in range(team_size):
        source = _clone(sources[robot_index])
        allowed = {role for role, holder in role_holders.items() if holder == robot_index}
        if not allowed:
            # Extra robots retain a real, incomplete single-role history.
            # Reserve the second role for the source-withholding control.
            other_roles = (task.roles[0], *task.roles[2:])
            allowed = {other_roles[robot_index % len(other_roles)] if team_size == 8 else ROLE_ORDER[0]}
        source.delete_records(
            [record_id for record_id, record in source.records.items() if record.role not in allowed],
            reason="registered_complementary_partition",
            logical_time=60.0,
        )
        # A partition cannot retain hidden logs for another robot's history.
        source.events = {eid: e for eid, e in source.events.items() if e.record_id in source.records}
        histories.append(source)
    withheld_source = histories[role_holders[task.roles[1]]].owner_robot
    return histories, check_complementarity(histories, task), withheld_source


def check_complementarity(histories: list[CNMLibrary], task: ReconfigurableTask) -> list[dict[str, Any]]:
    """Probe each history and the union on every lane without distributing the pool."""
    team_size = len(histories)
    assignments = [_shift_task(task, offset) for offset in _formation_offsets(team_size, task)]
    audit = [{"robot": source.owner_robot,
              "private_roles": "+".join(sorted({record.role for record in source.records.values()}))}
             for source in histories]
    pool = _pool(histories, "union_audit")
    env = _scene(task, team_size)
    try:
        def support(history):
            probes = [plan_task("cnm", history, q, env) for q in assignments]
            return all(bool(path) for path, _ in probes), [d["reason"] for _, d in probes]
        union, union_reasons = support(pool)
        for history, row in zip(histories, audit):
            local, local_reasons = support(history)
            row.update(private_support=local, private_reason=local_reasons,
                       union_support=union, union_reason=union_reasons)
    finally:
        env.close()
    return audit


def _pool(libraries: list[CNMLibrary], owner: str) -> CNMLibrary:
    if not libraries:
        raise ValueError("at least one library is required")
    pool = CNMLibrary(owner, libraries[0].immutable_hash, libraries[0].config)
    for library in libraries:
        pool.merge_packet(library.packet(library.records, event_ids=library.events))
    return pool


def _redundant_histories(
    sources: list[CNMLibrary], team_size: int, task: ReconfigurableTask
) -> list[CNMLibrary]:
    """Match record counts with independent, overlapping, incomplete histories."""

    retained_role = task.roles[0]
    histories: list[CNMLibrary] = []
    role_holders = [index % team_size for index in range(len(task.roles))]
    target_counts = [max(1, role_holders.count(index)) for index in range(team_size)]
    for robot_index, source in enumerate(sources[:team_size]):
        history = CNMLibrary(source.owner_robot, source.immutable_hash, source.config)
        for donor in sources[: target_counts[robot_index]]:
            record_ids = [
                record_id for record_id, record in donor.records.items() if record.role == retained_role
            ]
            event_ids = [
                event_id for event_id, event in donor.events.items() if event.record_id in record_ids
            ]
            packet = donor.packet(record_ids, event_ids=event_ids)
            history.merge_packet(packet)
        history.operator_audit.append({
            "operator": "registered_redundant_history_control",
            "retained_role": retained_role,
            "matched_record_count": target_counts[robot_index],
            "logical_time": 60.0,
        })
        histories.append(history)
    return histories


def _prepare_condition(
    private: list[CNMLibrary],
    task: ReconfigurableTask,
    condition: str,
    withheld_source: str,
) -> tuple[list[CNMLibrary], int, list[dict[str, Any]]]:
    histories = [_clone(library) for library in private]
    transfer_rows: list[dict[str, Any]] = []
    bytes_sent = 0
    if condition == "private_cnm":
        return histories, bytes_sent, transfer_rows
    if condition == "best_history_replication":
        best = max(histories, key=lambda item: len({r.role for r in item.records.values()} & set(task.roles)))
        packet = best.packet(best.records, event_ids=best.events)
        size = len(json.dumps(packet, sort_keys=True).encode("utf-8"))
        replicated: list[CNMLibrary] = []
        for recipient in histories:
            empty = CNMLibrary(recipient.owner_robot, recipient.immutable_hash, recipient.config)
            result = empty.merge_packet(packet)
            if recipient.owner_robot == best.owner_robot:
                replicated.append(empty)
                continue
            bytes_sent += size
            transfer_rows.append({"sender": best.owner_robot, "recipient": recipient.owner_robot, "bytes": size, "condition": condition, **result})
            replicated.append(empty)
        return replicated, bytes_sent, transfer_rows

    if condition == "one_time_pooling":
        pool = CNMLibrary("one_time_pooling_pool", histories[0].immutable_hash, histories[0].config)
        for sender in histories:
            upload = sender.packet(sender.records, event_ids=sender.events)
            size = len(json.dumps(upload, sort_keys=True).encode("utf-8"))
            result = pool.merge_packet(upload)
            bytes_sent += size
            transfer_rows.append(dict(sender=sender.owner_robot, recipient=pool.owner_robot,
                                      bytes=size, condition=condition, **result))
        packet = pool.packet(pool.records, event_ids=pool.events)
        size = len(json.dumps(packet, sort_keys=True).encode("utf-8"))
        for recipient in histories:
            result = recipient.merge_packet(packet)
            bytes_sent += size
            transfer_rows.append({"sender": pool.owner_robot, "recipient": recipient.owner_robot, "bytes": size, "condition": condition, **result})
        return histories, bytes_sent, transfer_rows
    if condition == "unrestricted_exchange":
        originals = [_clone(item) for item in histories]
        for sender in originals:
            packet = sender.packet(sender.records, event_ids=sender.events)
            size = len(json.dumps(packet, sort_keys=True).encode("utf-8"))
            for recipient in histories:
                if recipient.owner_robot == sender.owner_robot:
                    continue
                result = recipient.merge_packet(packet)
                bytes_sent += size
                transfer_rows.append({"sender": sender.owner_robot, "recipient": recipient.owner_robot, "bytes": size, "condition": condition, **result})
        return histories, bytes_sent, transfer_rows

    env = _scene(task, len(histories))
    try:
        bytes_sent, transfer_rows = _request_records(env, histories, private, task, condition, withheld_source)
        return histories, bytes_sent, transfer_rows
    finally:
        env.close()


def _request_records(env, histories, private, task, condition, withheld_source):
    bytes_sent, transfer_rows = 0, []
    # Request independently from actual donors, using recipient-local
    # placement and known adjacent interfaces. Never plan on the private union.
    for recipient, offset in zip(histories, _formation_offsets(len(histories), task)):
        query = _shift_task(task, offset)
        if plan_task("cnm", recipient, query, env)[0]:
            continue
        planner = CNMPlanner(recipient)
        known = set(recipient.records)
        remaining = REQUEST_BUDGET
        keys = dict(zip(query.roles, query.structural_keys))
        missing = {r for r in query.roles if not planner.retrieve(r, keys[r], query.context, 50.)}
        # If every role exists, the gap is a connection or end constraint.
        requested = set(missing) or set(query.roles)
        def fits(record):
            idx = query.roles.index(record.role)
            def place(item, j):
                return planner.place(item, query.anchors[j], 1, placement_yaw=query.placement_yaws[j])
            candidate = place(record, idx)
            if np.any(env.center_clearance(candidate.waypoints) < env.config.drone_radius):
                return False
            if idx == 0 and planner.entry_distance(_initial_state(query)[0], candidate) > planner.config.entry_threshold:
                return False
            if idx == len(query.roles)-1:
                from .algorithm.verification import residual
                delta = residual(candidate.exit.mean, goal_state(query))
                if (np.linalg.norm(delta[:3]) > 0.35 or np.linalg.norm(delta[3:6]) > 0.35
                        or abs(delta[6]) > math.radians(12)):
                    return False
            for j in (idx-1, idx+1):
                if not 0 <= j < len(query.roles):
                    continue
                neighbors = planner.retrieve(query.roles[j], query.structural_keys[j], query.context, 50.)
                def distance(other):
                    node = place(other, j)
                    left, right = (node, candidate) if j < idx else (candidate, node)
                    if not env.segment_free(left.exit.mean[:3], right.entry.mean[:3]):
                        return math.inf
                    return planner.connector_distance(left, right)
                if neighbors and min(map(distance, neighbors)) > planner.config.connector_threshold:
                    return False
            return True
        offers = []
        for sender in private:
            if sender.owner_robot == recipient.owner_robot:
                continue
            if condition == "source_withholding" and sender.owner_robot == withheld_source:
                continue
            for record in sender.records.values():
                if record.role not in requested or (condition == "source_withholding" and record.origin_robot == withheld_source):
                    continue
                packet, size = sender.select_for_query(
                    [record.role], query.context, known, 50., remaining, keys,
                    known_events=set(recipient.events), recipient_stack=recipient.immutable_hash,
                    recipient_config=recipient.config,
                    placement_check=lambda r: r.record_id == record.record_id and fits(r),
                )
                if size:
                    offers.append((-packet["selection_audit"][0]["score"], record.record_id,
                                   sender.owner_robot, record, packet, size))
        for _, rid, sender, record, packet, size in sorted(offers, key=lambda x: x[:3]):
            if size > remaining or not fits(record):
                continue
            if missing and record.role not in missing:
                continue
            result = recipient.merge_packet(packet)
            remaining -= size
            bytes_sent += size
            missing.discard(record.role)
            chain, audit = plan_task("cnm", recipient, query, env)
            transfer_rows.append(dict(sender=sender, recipient=recipient.owner_robot, bytes=size,
                                      condition=condition, requested_roles="+".join(sorted(requested)),
                                      selection_mode="recipient_request", record_id=rid, budget_remaining=remaining,
                                      score=packet["selection_audit"][0]["score"], graph_after=audit["reason"],
                                      **result))
            if chain:
                break
    return bytes_sent, transfer_rows


def _execute_team(
    model: Any,
    histories: list[CNMLibrary],
    task: ReconfigurableTask,
    condition: str,
    team_size: int,
    policy_seed: int,
    episode_seed: int,
    output: Path,
) -> tuple[dict[str, Any], list[ReconfigurableTask]]:
    if len(histories) != team_size or len({h.owner_robot for h in histories}) != team_size:
        raise ValueError("each team member needs its own memory and unique owner")
    robot_tasks = [_shift_task(task, offset) for offset in _formation_offsets(team_size, task)]
    env = _scene(task, team_size, model.config.ray_count)
    try:
        velocities, yaws, paths, diagnostics, supported = [], [], [], [], []
        for library, item in zip(histories, robot_tasks):
            _, velocity, yaw = _initial_state(item)
            velocities.append(velocity)
            yaws.append(yaw)
            path, diagnostic = plan_task("cnm", library, item, env)
            supported.append(bool(path))
            paths.append(path or [_direct_record(item, library.immutable_hash, "collective_fallback")])
            diagnostics.append(diagnostic)
        result = run_physical_rollout(
            env,
            EEFNavigator(model),
            paths,
            libraries=histories, contexts=[item.context for item in robot_tasks],
            session_id=f"team-{policy_seed}-{team_size}-{task.task_id}-{episode_seed}-{condition}",
            speed=0.78,
            max_steps=2000,
            waypoint_tolerance=0.42,
            perturbation=RolloutPerturbation(action_noise=0.006),
            # Every communication condition receives the same reset and
            # disturbance realization.  The manipulated variable is access to
            # past experience, not process noise.
            seed=_stable_seed("collective", policy_seed, team_size, episode_seed),
            step_log=(
                output / "telemetry" / f"policy_{policy_seed}" / f"team_{team_size}"
                / f"{task.task_id}_episode_{episode_seed}_{condition}.jsonl"
            ),
            start_positions=np.stack([item.start for item in robot_tasks]),
            start_velocities=np.stack(velocities),
            start_yaws=np.asarray(yaws),
            replan_callbacks=[
                replan_callback(library, item, env) if is_supported else None
                for library, item, is_supported in zip(histories, robot_tasks, supported)
            ],
            enforce_interface_terminal_state=True,
            bridge_position_gain=1.2,
            replan_query_tolerance=0.06,
            ordered_checkpoints=[np.stack(item.checkpoints) for item in robot_tasks],
            checkpoint_tolerance=0.66,
            lane_spacing=0.0,
            goal_states=[goal_state(item) for item in robot_tasks],
            stop_at_final_waypoint=False,
            external_peer_safety=True,
        )
        payload = result.to_dict()
        payload["physical_attempted"] = True
        payload["supported_members"] = sum(supported)
        payload["fallback_members"] = team_size - sum(supported)
        payload["cnm_supported_team"] = all(supported)
        payload["cnm_capability_success"] = bool(result.success and all(supported))
        payload["planner_reasons"] = [item.get("reason") for item in diagnostics]
        return payload, robot_tasks
    finally:
        env.close()


def _return_execution_evidence(
    histories: list[CNMLibrary],
    result: dict[str, Any],
    robot_tasks: list[ReconfigurableTask],
    logical_time: float,
    *,
    unrestricted: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Send only executions actually started, including interruptions and failed bridges."""
    rows = []
    agents = {library.owner_robot: library for library in histories}
    stable, total = True, 0
    for payload in result.get("execution_events", ()):
        event = ExecutionEvent.from_dict(payload)
        sender = agents[event.executor_robot]
        if event.record_id not in sender.records:
            continue
        destinations = list(agents) if unrestricted else [event.origin_robot]
        for destination in destinations:
            if destination not in agents or destination == sender.owner_robot:
                continue
            receiver = agents[destination]
            now = max(logical_time, event.logical_time)
            def score():
                if event.record_id in receiver.records:
                    return receiver.reliability(event.record_id, event.context, now)
                return None
            before = score()
            packet = sender.packet((), event_ids=(event.event_id,))
            size = len(json.dumps(packet, sort_keys=True).encode("utf-8"))
            total += size
            received = receiver.merge_packet(packet)
            if received["rejected"]:
                raise RuntimeError(received)
            after = score()
            # A local idempotence assertion incurs no transmission.
            digest = receiver.digest()
            stable &= receiver.add_event(event) and receiver.digest() == digest
            rows.append(dict(recipient=sender.owner_robot, origin=event.origin_robot,
                             destination=destination, bytes=size, **event.to_dict(),
                             reliability_before=before, reliability_after=after))
    scored = [r for r in rows if r["reliability_before"] is not None]
    return rows, dict(returned_events=len(rows), return_bytes=total, duplicate_return_idempotent=stable,
                      mean_reliability_before=float(np.mean([r["reliability_before"] for r in scored])) if scored else None,
                      mean_reliability_after=float(np.mean([r["reliability_after"] for r in scored])) if scored else None)


def _feedback_pairing_audit(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify that feedback withholding changes only the return-event update."""

    identity = lambda row: (
        row["policy_seed"], row["task_id"], row["team_size"], row["episode_seed"]
    )
    selective = {
        identity(row): row for row in trials if row["condition"] == "selective_circulation"
    }
    withheld = {
        identity(row): row for row in trials if row["condition"] == "feedback_withholding"
    }
    paired_fields = (
        "initial_bytes",
        "success",
        "per_drone_success",
        "collision_events",
        "minimum_clearance",
        "minimum_separation",
        "final_positions",
        "final_velocities",
        "supported_members",
        "selected_record_ids",
    )
    mismatches = [
        {"cell": list(cell), "fields": [field for field in paired_fields if left.get(field) != withheld.get(cell, {}).get(field)]}
        for cell, left in selective.items()
        if cell not in withheld
        or any(left.get(field) != withheld[cell].get(field) for field in paired_fields)
    ]
    return {
        "pairs": len(selective),
        "paired_fields": list(paired_fields),
        "all_preintervention_fields_identical": len(selective) == len(withheld) and not mismatches,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _adverse_return_probe(
    model: Any,
    private: list[CNMLibrary],
    task: ReconfigurableTask,
    withheld_source: str,
    team_size: int,
    policy_seed: int,
    episode_seed: int,
    output: Path,
) -> dict[str, Any] | None:
    """Execute one transferred record under actuation loss and return its evidence.

    The recipient and source start from the same selectively shared snapshot as
    the withholding control.  Only the recipient's measured failure event is
    merged into the source in the return branch.
    """

    histories, byte_count, _ = _prepare_condition(
        private, task, "selective_circulation", withheld_source
    )
    recipient = next((library for library in histories
                      if any(r.origin_robot != library.owner_robot for r in library.records.values())), None)
    if recipient is None:
        return None
    record = next(
        record
        for record in sorted(recipient.records.values(), key=lambda item: item.record_id)
        if record.origin_robot != recipient.owner_robot and record.role in task.roles
    )
    source = next(library for library in histories if library.owner_robot == record.origin_robot)
    withheld_control = _clone(source)
    occurrence = task.roles.index(record.role)
    placed = CNMPlanner(recipient).place(
        record,
        task.anchors[occurrence],
        1,
        placement_yaw=task.placement_yaws[occurrence],
    )
    context = "east_dynamic_actuation_loss"
    logical_time = float(300 + episode_seed % 100)
    recipient_before = recipient.reliability(record.record_id, context, logical_time)
    source_before = source.reliability(record.record_id, context, logical_time)
    withheld_before = withheld_control.reliability(record.record_id, context, logical_time)
    env = CNMSwarmEnv(
        EnvConfig(
            num_drones=1,
            ray_count=model.config.ray_count,
            neighbor_k=0,
            episode_seconds=8.0,
            scenario="reconfigurable_industrial",
            reconfigurable_task_id=task.task_id,
            arena_length=32.0,
            arena_width=40.0,
        )
    )
    log_path = (
        output / "telemetry" / "adverse_return"
        / f"policy_{policy_seed}_{task.task_id}_team_{team_size}_episode_{episode_seed}.jsonl"
    )
    try:
        result = run_physical_rollout(
            env,
            EEFNavigator(model),
            [[placed]],
            speed=0.78,
            max_steps=150,
            waypoint_tolerance=0.07,
            perturbation=RolloutPerturbation(action_scale=0.0, delay_steps=2, ray_dropout=0.30),
            seed=_stable_seed("adverse-return", policy_seed, team_size, episode_seed),
            step_log=log_path, libraries=[recipient], contexts=[context], logical_time=logical_time-5.,
            session_id=f"adverse-{policy_seed}-{task.task_id}-{team_size}-{episode_seed}",
            start_positions=np.asarray((placed.entry.mean[:3],)),
            start_velocities=np.asarray((placed.entry.mean[3:6],)),
            start_yaws=np.asarray((placed.entry.mean[6],)),
            enforce_interface_terminal_state=True,
        )
    finally:
        env.close()
    event = ExecutionEvent.from_dict(result.execution_events[0])
    prediction_error = event.prediction_error
    recipient_added = event.event_id in recipient.events
    packet = recipient.packet((), event_ids=[event.event_id])
    byte_count += len(json.dumps(packet, sort_keys=True).encode("utf-8"))
    source_added = bool(source.merge_packet(packet)["events"])
    source_digest = source.digest()
    source.add_event(event)
    return {
        "policy_seed": policy_seed,
        "team_size": team_size,
        "episode_seed": episode_seed,
        "record_id": record.record_id,
        "origin": record.origin_robot,
        "recipient": recipient.owner_robot,
        "communication_bytes": byte_count,
        "event_id": event.event_id,
        "physical_success": bool(result.success),
        "prediction_error": prediction_error,
        "recipient_event_added": recipient_added,
        "source_event_added": source_added,
        "duplicate_return_idempotent": source.digest() == source_digest,
        "recipient_reliability_before": recipient_before,
        "recipient_reliability_after": recipient.reliability(record.record_id, context, logical_time),
        "source_reliability_before": source_before,
        "source_reliability_after": source.reliability(record.record_id, context, logical_time),
        "withheld_source_reliability_before": withheld_before,
        "withheld_source_reliability_after": withheld_control.reliability(
            record.record_id, context, logical_time
        ),
        "policy_weights_updated": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/depth_collective"))
    parser.add_argument("--acquisition-attempts", type=int, default=5)
    parser.add_argument("--eef-run", type=Path, default=Path("runs/depth_s2"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--policy-limit", type=int)
    parser.add_argument("--episode-limit", type=int)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--team-limit", type=int)
    size.add_argument("--team-size", type=int, choices=SUPPORTED_SIZES,
                      help="Run one team size. The default schedule uses 2, 4 and 6.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    policies = POLICY_SEEDS[:1] if args.smoke else POLICY_SEEDS
    team_sizes = TEAM_SIZES[:1] if args.smoke else TEAM_SIZES
    episodes = EPISODE_SEEDS[:1] if args.smoke else EPISODE_SEEDS
    if args.policy_limit is not None:
        policies = policies[: args.policy_limit]
    if args.team_size is not None:
        team_sizes = (args.team_size,)
    if args.team_limit is not None:
        team_sizes = team_sizes[: args.team_limit]
    if args.episode_limit is not None:
        episodes = episodes[: args.episode_limit]
    tasks = _team_tasks()
    planner_config = PlannerConfig()
    compiler_config = CompilerConfig()
    trials: list[dict[str, Any]] = []
    transfers: list[dict[str, Any]] = []
    complementarity: list[dict[str, Any]] = []
    returned_events: list[dict[str, Any]] = []
    adverse_return_probes: list[dict[str, Any]] = []
    frozen_manifests: list[dict[str, Any]] = []
    started = time.perf_counter()
    for policy_seed in policies:
        model, payload = load_eef_checkpoint(
            _checkpoint(args.eef_run, policy_seed), device=args.device, allow_source_rebind=False
        )
        manifest = build_frozen_stack_manifest(
            policy_sha256=payload["immutable_sha256"],
            policy_config=model.config,
            calibration_version=getattr(model.config, "calibration_version", "legacy-unavailable"),
            planner_config=planner_config,
            compiler_config=compiler_config,
        )
        frozen_manifests.append({"policy_seed": policy_seed, **manifest.to_dict()})
        sources: list[CNMLibrary] = []
        for robot_index in range(max(team_sizes)):
            acquisition_seed = 5001 + 101 * robot_index
            archive = args.output / "acquisition" / f"policy_{policy_seed}" / f"robot_{robot_index}"
            library, acquired, compiled = acquire_library(
                model,
                manifest.frozen_stack_sha256,
                policy_seed,
                acquisition_seed,
                archive,
                attempts=args.acquisition_attempts,
                planner_config=planner_config,
                compiler_config=compiler_config,
            )
            _write_json(archive / "private_memory.json", library.to_dict())
            _write_csv(archive / "acquisition_attempts.csv", acquired)
            _write_csv(archive / "compiler_records.csv", compiled)
            sources.append(library)
        for task in tasks:
            for team_size in team_sizes:
                private, private_audit, withheld_source = _partition_histories(
                    sources[:team_size], team_size, task
                )
                for item in private_audit:
                    complementarity.append({
                        "policy_seed": policy_seed,
                        "team_size": team_size,
                        "task_id": task.task_id,
                        "interface_shift_class": task.interface_shift_class,
                        "withheld_source": withheld_source,
                        **item,
                    })
                for episode_seed in episodes:
                    for condition in CONDITIONS:
                        condition_private = (
                            _redundant_histories(sources, team_size, task)
                            if condition == "redundant_histories"
                            else private
                        )
                        histories, byte_count, transfer_audit = _prepare_condition(
                            condition_private, task, condition, withheld_source
                        )
                        for item in transfer_audit:
                            transfers.append({
                                "policy_seed": policy_seed,
                                "task_id": task.task_id,
                                "team_size": team_size,
                                "episode_seed": episode_seed,
                                **item,
                            })
                        result, robot_tasks = _execute_team(
                            model,
                            histories,
                            task,
                            condition,
                            team_size,
                            policy_seed,
                            episode_seed,
                            args.output,
                        )
                        return_audit = {
                            "returned_events": 0,
                            "duplicate_return_idempotent": True,
                            "mean_reliability_before": None,
                            "mean_reliability_after": None,
                        }
                        if condition in ("selective_circulation", "unrestricted_exchange") and result.get("physical_attempted"):
                            events, return_audit = _return_execution_evidence(
                                histories,
                                result,
                                robot_tasks,
                                logical_time=float(100 + episode_seed % 100),
                                unrestricted=condition == "unrestricted_exchange",
                            )
                            returned_events.extend({
                                "policy_seed": policy_seed,
                                "task_id": task.task_id,
                                "team_size": team_size,
                                "episode_seed": episode_seed,
                                "condition": condition,
                                **event,
                            } for event in events)
                        trials.append({
                            "policy_seed": policy_seed,
                            "team_size": team_size,
                            "episode_seed": episode_seed,
                            "task_id": task.task_id,
                            "interface_shift_class": task.interface_shift_class,
                            "condition": condition,
                            "initial_bytes": byte_count,
                            "return_bytes": return_audit.get("return_bytes", 0),
                            "communication_bytes": byte_count + return_audit.get("return_bytes", 0),
                            "communication_kib": (byte_count + return_audit.get("return_bytes", 0)) / 1024.0,
                            "frozen_stack_sha256": manifest.frozen_stack_sha256,
                            "policy_weights_updated": False,
                            **return_audit,
                            **result,
                        })
                    probe = _adverse_return_probe(
                        model,
                        private,
                        task,
                        withheld_source,
                        team_size,
                        policy_seed,
                        episode_seed,
                        args.output,
                    )
                    if probe is not None:
                        adverse_return_probes.append(probe)

    _write_csv(args.output / "trials" / "collective_trials.csv", trials)
    _write_csv(args.output / "trials" / "transfer_audit.csv", transfers)
    _write_csv(args.output / "trials" / "complementarity_audit.csv", complementarity)
    _write_csv(args.output / "trials" / "execution_return_events.csv", returned_events)
    _write_csv(args.output / "trials" / "adverse_return_probes.csv", adverse_return_probes)
    summary = {
        "schema_version": 1,
        "status": "smoke_measured_simulation" if args.smoke else "measured_simulation",
        "policy_seeds": list(policies),
        "team_sizes": list(team_sizes),
        "episode_seeds": list(episodes),
        "task_ids": [task.task_id for task in tasks],
        "complementarity_verified": all(not bool(row["private_support"]) and bool(row["union_support"]) for row in complementarity),
        "conditions": {},
        "adverse_execution_return": {
            "probes": len(adverse_return_probes),
            "physical_failures": sum(not row["physical_success"] for row in adverse_return_probes),
            "all_events_source_linked": all(
                row["recipient_event_added"] and row["source_event_added"]
                for row in adverse_return_probes
            ),
            "all_failures_lower_source_reliability": all(
                row["source_reliability_after"] < row["source_reliability_before"]
                for row in adverse_return_probes if not row["physical_success"]
            ),
            "withholding_leaves_source_unchanged": all(
                row["withheld_source_reliability_after"]
                == row["withheld_source_reliability_before"]
                for row in adverse_return_probes
            ),
            "all_returns_idempotent": all(
                row["duplicate_return_idempotent"] for row in adverse_return_probes
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    pairing_audit = _feedback_pairing_audit(trials)
    if not pairing_audit["all_preintervention_fields_identical"]:
        raise RuntimeError("feedback-withholding control is not paired with selective circulation")
    summary["feedback_withholding_pairing"] = pairing_audit
    for condition in CONDITIONS:
        rows = [row for row in trials if row["condition"] == condition]
        transfer_subset = [row for row in transfers if row["condition"] == condition]
        total_bytes = sum(int(row["communication_bytes"]) for row in rows)
        admitted_records = sum(int(row.get("records", 0)) for row in transfer_subset)
        member_outcomes = [
            bool(value)
            for row in rows
            for value in row.get("per_drone_success", [])
        ]
        return_subset = [row for row in returned_events if row["condition"] == condition and row["reliability_before"] is not None]
        summary["conditions"][condition] = {
            "episodes": len(rows),
            "whole_team_successes": sum(bool(row.get("success")) for row in rows),
            "whole_team_completion": float(np.mean([bool(row.get("success")) for row in rows])),
            "cnm_capability_successes": sum(
                bool(row.get("cnm_capability_success")) for row in rows
            ),
            "cnm_capability_completion": float(np.mean([
                bool(row.get("cnm_capability_success")) for row in rows
            ])),
            "member_completion": float(np.mean(member_outcomes)) if member_outcomes else 0.0,
            "mean_supported_fraction": float(np.mean([
                int(row.get("supported_members", 0)) / max(int(row["team_size"]), 1)
                for row in rows
            ])),
            "by_team_size": {
                str(size): {"episodes": sum(row["team_size"] == size for row in rows),
                            "successes": sum(row["team_size"] == size and row["success"] for row in rows)}
                for size in team_sizes
            },
            "mean_communication_kib": total_bytes / (1024 * len(rows)),
            "mean_communication_bytes": float(np.mean([row["communication_bytes"] for row in rows])),
            "admitted_records": admitted_records,
            "admitted_records_per_kib": (
                admitted_records / (total_bytes / 1024.0) if total_bytes else 0.0
            ),
            "returned_events": sum(int(row.get("returned_events", 0)) for row in rows),
            "mean_return_reliability_change": (
                float(np.mean([
                    float(row["reliability_after"]) - float(row["reliability_before"])
                    for row in return_subset
                ]))
                if return_subset else None
            ),
        }
    _write_json(args.output / "statistical_summary.json", summary)
    _write_json(args.output / "frozen_stack_manifests.json", frozen_manifests)
    _write_json(args.output / "run_manifest.json", {
        "schema_version": 1,
        "arguments": vars(args) | {"output": str(args.output), "eef_run": str(args.eef_run)},
        "platform": platform.platform(),
        "python": platform.python_version(),
        "summary": summary,
    })
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
