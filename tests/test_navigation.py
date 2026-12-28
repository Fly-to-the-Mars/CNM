"""Behavioral tests for maneuver formation, memory and team navigation."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from cnm_swarm_sim.algorithm.depth_eef import DepthConfig, DepthPolicy, rollout, training_batch
from cnm_swarm_sim.algorithm.eef import load_eef_checkpoint, model_sha256
from cnm_swarm_sim.algorithm.experience import ExperienceCompiler
from cnm_swarm_sim.algorithm.memory import CNMLibrary, CNMPlanner, PlannerConfig
from cnm_swarm_sim.algorithm.protocol import ROLE_ORDER, task_spec
from cnm_swarm_sim.algorithm.verification import verify_execution
from cnm_swarm_sim.depth_benchmark import calibrate, evaluate
from cnm_swarm_sim.run_collective_cnm_experiment import _return_execution_evidence
from cnm_swarm_sim.run_eef_training_efficiency import _save_policy
from test_core_mechanisms import make_library, segment


def test_depth_policy_shapes_and_retention():
    model = DepthPolicy(DepthConfig())
    depth, state, cmd = torch.rand(2, 1, 12, 16), torch.rand(2, 10), torch.rand(2, 12)
    x = depth
    for layer, size in zip((model.depth[:2], model.depth[2:4], model.depth[4:6]),
                           ((32, 6, 8), (64, 4, 6), (128, 2, 4))):
        x = layer(x)
        assert x.shape[1:] == size
    z = model(depth, state, cmd)
    next_step = model(depth, state, cmd, z.state)
    assert z.state.hidden.shape == (2, 192)
    assert z.control.shape == (2, 3, 2)
    assert z.mean.shape == z.std.shape == (2, 7)
    assert z.probability.shape == (2, 15)
    assert torch.allclose(z.probability.sum(1), torch.ones(2))
    assert ((z.retention > 0) & (z.retention < 1)).all()
    a = next_step.retention
    assert torch.allclose(next_step.state.scores, a*z.state.scores + (1-a)*next_step.probability)
    other = model(depth, state, cmd, reference=torch.zeros(2, 6))
    assert not torch.equal(other.control, z.control)
    assert torch.equal(other.probability, z.probability)


def test_gradient_and_no_feasible_target():
    cfg = DepthConfig(response_horizon=4)
    model = DepthPolicy(cfg)
    batch = training_batch(cfg, 4, torch.Generator().manual_seed(12), "cpu")
    batch.radii[0, 0] = 10
    batch.obstacles[0, 0] = batch.position[0]
    r = rollout(model, batch, "eef_full")
    assert not r.feasible[0] and r.imitation[0] == 0
    (r.imitation+r.loss+r.outcome).mean().backward()
    for branch in (model.depth, model.selection, model.retention, model.control, model.outcome):
        assert all(p.grad is not None and p.grad.isfinite().all() for p in branch.parameters())


def test_calibration_is_frozen_and_checkpoint_bound(tmp_path):
    cfg = DepthConfig(response_horizon=3)
    model = DepthPolicy(cfg)
    batch = training_batch(cfg, 5, torch.Generator().manual_seed(123), "cpu")
    calibrate(model, batch)
    digest = model_sha256(model, cfg)
    with pytest.raises(ValueError):
        calibrate(model, batch)
    held = training_batch(cfg, 6, torch.Generator().manual_seed(321), "cpu")
    held.obstacles[0, 0] = held.position[0]
    held.radii[0, 0] = 0.5
    rows = evaluate(model, held)
    assert len(rows) == 6 and not rows[0]["verified"] and rows[0]["terminal_error"] is None
    assert model_sha256(model, cfg) == digest
    path = tmp_path / "model.pt"
    _save_policy(model, path, seed=5, iteration=1)
    loaded, payload = load_eef_checkpoint(path)
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    assert model_sha256(loaded, loaded.config) == digest
    payload["model"]["calibration"][0] += 1.
    torch.save(payload, path)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_eef_checkpoint(path, allow_source_rebind=True)


def check(**overrides):
    args = dict(success=True, command_admissible=True, clearance=0.25,
                measured=np.zeros(7), forecast=np.zeros(7), covariance=np.eye(7))
    return verify_execution(**(args | overrides))


def test_component_gates_wrapped_heading_and_covariance_floor():
    measured = [0.24, 0.24, 0, 0.34, 0.34, 0, math.pi-0.02]
    predicted = [0.]*6 + [-math.pi+0.02]
    assert check(measured=measured, forecast=predicted).verified
    assert check(measured=measured, forecast=predicted, covariance=np.zeros((7, 7))).reason == "covariance_gate"
    assert check(measured=[0.25]+[0.]*6, covariance=np.zeros((7, 7))).mahalanobis == pytest.approx(6.25)
    assert check(measured=[0.251]+[0.]*6).reason == "component_gate"
    assert check(measured=[0.]*6+[math.radians(12.01)]).reason == "component_gate"
    assert check(clearance=0.249).reason == "clearance_gate"
    assert check(command_admissible=False).reason == "command_gate"
    assert check(covariance=-np.eye(7)).reason == "invalid_covariance"
    assert not check(forecast=None).verified
    assert not check(success=False).verified


def test_prospective_compilation_uses_distinct_resets_and_keeps_outcomes():
    compiler = ExperienceCompiler()
    samples = [segment(i) for i in range(5)]
    samples[3].predicted_exit_mean[0] += 0.35
    samples[4].success = False
    compiled = compiler.compile(samples)
    assert [e.success for e in compiled.events] == [True]*4 + [False]
    assert [e.verified for e in compiled.events] == [True]*3 + [False]*2
    assert compiled.record.exit.sample_count == 3
    assert compiled.events[3].forecast[0] == pytest.approx(1.35)
    with pytest.raises(ValueError, match="duplicate"):
        compiler.compile([samples[0]]*3)
    with pytest.raises(ValueError, match="independent"):
        compiler.compile([replace(x, reset_id="one-reset") for x in samples])
    with pytest.raises(ValueError, match="independent"):
        compiler.compile([replace(x, predicted_exit_mean=None, predicted_exit_covariance=None) for x in samples])


def test_finite_support_has_holes_and_wraps():
    library, records = make_library()
    planner = CNMPlanner(library)
    placed = planner.place(records[ROLE_ORDER[0]], np.zeros(3), 1)
    interface = placed.entry
    interface.support_radius[:] = 0.1
    point = interface.mean.copy()
    point[6] = math.pi-0.01
    interface.support_samples = np.stack([point, point])
    interface.support_samples[:, 0] += [1, -1]
    assert not interface.contains(point)
    endpoint = interface.support_samples[0].copy()
    endpoint[6] = -math.pi + 0.01
    assert interface.contains(endpoint)
    assert math.isinf(planner.entry_distance(interface.mean, placed))


def test_registered_uncertainty_rotation_and_goal_constraints():
    library, records = make_library()
    planner = CNMPlanner(library)
    record = records[ROLE_ORDER[0]]
    anchor = np.array([2., 3., 0.])
    placed = planner.place(record, anchor, 1, np.diag([0., 0., 0., 0.04]), placement_yaw=math.pi/2)
    assert np.allclose(placed.exit.mean[3:6], [0., 0.8, 0.])
    assert placed.exit.covariance[3, 3] > record.exit.covariance[4, 4]
    roles, anchors, keys = task_spec(1)
    kwargs = dict(context="east_low", logical_time=10., direction=1)
    path, _ = planner.compose(roles, anchors, keys, **kwargs)
    goal = path[-1].exit.mean.copy()
    assert planner.compose(roles, anchors, keys, goal_state=goal, **kwargs)[0]
    goal[3] += 0.5
    assert not planner.compose(roles, anchors, keys, goal_state=goal, **kwargs)[0]
    assert not planner.compose(roles, anchors, keys, clearance_check=lambda p: False, **kwargs)[0]
    assert not planner.compose(roles, anchors, keys, connector_clearance=lambda a, b: False, **kwargs)[0]


def test_evidence_formula_no_extra_executor_discount_and_no_future_leak():
    library, records = make_library()
    record = records[ROLE_ORDER[0]]
    e = library.events[record.first_event_id]
    library.add_event(replace(e, event_id="second", logical_time=1.))
    library.add_event(replace(e, event_id="future", logical_time=5., success=False))
    alpha, beta = library.posterior_parameters(record.record_id, e.context, 1.)
    assert alpha == pytest.approx(2+math.exp(-1/600))
    assert beta == 1.


def test_transition_evidence_enters_score_and_cost():
    library, records = make_library()
    left, right = [records[r] for r in ROLE_ORDER[:2]]
    args = tuple(x[:2] for x in task_spec())
    def query():
        return CNMPlanner(library).compose(*args, context="east_low", logical_time=10, direction=1)[1]
    before = query()
    e = library.events[right.first_event_id]
    library.add_event(replace(e, event_id="bridge", event_type="transition",
                              previous_record_id=left.record_id, success=False))
    after = query()
    ratio = after["selected_chain_reliability"]/before["selected_chain_reliability"]
    assert ratio < 1
    assert after["cost"]-before["cost"] == pytest.approx(-library.config.reliability_weight*math.log(ratio))
    library.config = replace(library.config, provisional_transition_score=0.)
    assert not CNMPlanner(library).compose(*task_spec(), context="east_low", logical_time=10, direction=1)[0]


def test_budget_and_reconciliation():
    donor, records = make_library()
    assert PlannerConfig().memory_budget_records == 512
    assert PlannerConfig().memory_budget_bytes == 24_000_000
    library = CNMLibrary("new", donor.immutable_hash, PlannerConfig(memory_budget_records=2))
    library.merge_packet(donor.packet(donor.records))
    assert len(library.records) == 2 and len(library.events) == 4
    tiny = CNMLibrary("tiny", donor.immutable_hash, PlannerConfig(memory_budget_bytes=10))
    tiny.merge_packet(donor.packet(donor.records))
    assert tiny.active_bytes() <= 10 and len(tiny.events) == 4
    r = records[ROLE_ORDER[0]]
    event = donor.events[r.first_event_id]
    early = CNMLibrary("a", donor.immutable_hash)
    late = CNMLibrary("a", donor.immutable_hash)
    for item in (early, late):
        if item is early:
            item.add_event(event)
        item.add_record(r)
        item.add_event(event)
    assert early.digest() == late.digest()
    snap = json.loads(json.dumps(early.to_dict()))
    assert early.digest() == CNMLibrary.from_dict(snap).digest()
    snap["events"][0]["success"] = False
    with pytest.raises(ValueError):
        CNMLibrary.from_dict(snap)


def test_local_validation_needs_recipient_resets_and_survives_forwarding():
    result = ExperienceCompiler().compile([segment(i) for i in range(3)])
    source = CNMLibrary("uav0", "fixed-stack")
    source.add_record(result.record)
    for event in result.events:
        source.add_event(event)
    rid = result.record.record_id
    recipient = CNMLibrary("new", source.immutable_hash)
    recipient.merge_packet(source.packet([rid]))
    assert source.validation_status(rid) == "locally_validated"
    assert recipient.validation_status(rid) == "provisional"
    for i in range(3):
        local = replace(result.events[i], event_id=f"local-{i}", executor_robot="new",
                        reset_id=f"independent-{i}", parent_event_id=result.record.first_event_id)
        recipient.add_event(local)
        if i < 2:
            assert recipient.validation_status(rid) == "provisional"
    assert recipient.validation_status(rid) == "locally_validated"
    assert recipient.effective_record(recipient.records[rid]).entry.sample_count == 6
    source.merge_packet(recipient.packet([rid]))
    assert source.effective_record(source.records[rid]).entry.sample_count == 3
    restored = CNMLibrary.from_dict(json.loads(json.dumps(recipient.to_dict())))
    assert restored.validation_status(rid) == "locally_validated"


def test_known_records_receive_only_novel_evidence():
    donor, records = make_library()
    r = records[ROLE_ORDER[0]]
    args = ([r.role], r.context, {r.record_id}, 5., 40000)
    assert donor.select_for_query(*args, known_events={r.first_event_id})[1] == 0
    assert donor.select_for_query(*args, known_events=set(), recipient_stack="different")[1] == 0
    assert donor.select_for_query(*args, known_events=set(), placement_check=lambda r: False)[1] == 0
    packet, size = donor.select_for_query(*args, known_events=set())
    assert size == len(json.dumps(packet, sort_keys=True).encode())
    assert not packet["records"] and len(packet["events"]) == 1
    assert donor.select_for_query(*args[:-1], size-1, known_events=set())[1] == 0


def test_each_failed_return_charged_once_per_send_but_counted_once_in_ledger():
    source, records = make_library()
    record = records[ROLE_ORDER[0]]
    source.owner_robot = record.origin_robot
    recipient = CNMLibrary("recipient", source.immutable_hash)
    recipient.merge_packet(source.packet([record.record_id]))
    failure = replace(source.events[record.first_event_id], event_id="failure", success=False,
                      executor_robot=recipient.owner_robot, reason="interrupted")
    recipient.add_event(failure)
    result = {"execution_events": [failure.to_dict()]}
    def send():
        return _return_execution_evidence([source, recipient], result, [], 5.)
    rows, audit = send()
    assert audit["returned_events"] == 1
    assert audit["return_bytes"] == rows[0]["bytes"] > 0
    assert rows[0]["reliability_before"] > rows[0]["reliability_after"]
    digest = source.digest()
    assert send()[1]["return_bytes"] == audit["return_bytes"]
    assert source.digest() == digest
    assert not _return_execution_evidence([source, recipient], {"selected_record_ids": [[record.record_id]]}, [], 5.)[0]

def test_formation_and_modular_data_use_distinct_seeds_and_schedules():
    from cnm_swarm_sim.run_reconfigurable_individual_cnm import _stable_seed
    for role in ROLE_ORDER:
        calibration = {_stable_seed("module-calibration", 17, role, i) for i in range(3)}
        collection = {_stable_seed("formal-acquisition", 17, 1301, role, i) for i in range(5)}
        assert not calibration.intersection(collection)


def test_novel_acb_graph_control_is_not_rejected_by_role_order():
    from cnm_swarm_sim.run_reconfigurable_individual_cnm import plan_task
    from cnm_swarm_sim.algorithm.reconfigurable_protocol import reconfigurable_tasks
    library, _ = make_library()
    task = next(t for t in reconfigurable_tasks() if t.task_id == "R08_ACB_explicit")
    path, audit = plan_task("equal_information_graph", library, task)
    assert audit["supported"] and [item.record.role for item in path] == list(task.roles)
    assert audit["expanded"] <= library.config.graph_node_budget


def test_camera_and_prospective_interruption_log(tmp_path):
    from cnm_swarm_sim import CNMSwarmEnv, EnvConfig
    from cnm_swarm_sim.algorithm.eef import EEFNavigator
    from cnm_swarm_sim.algorithm.rollout import run_physical_rollout
    from cnm_swarm_sim.run_eef_training_efficiency import _module_path
    env = CNMSwarmEnv(EnvConfig(num_drones=1, neighbor_k=0))
    try:
        model = DepthPolicy(DepthConfig())
        depth = env.depth_image(model.rays.numpy(), model.config.ray_range)
        assert depth.shape == (1, 1, 12, 16)
        assert depth.min() > 0 and depth.max() <= model.config.ray_range
        log = tmp_path / "trial.jsonl"
        result = run_physical_rollout(env, EEFNavigator(model), [_module_path(ROLE_ORDER[0], 1)],
                                      max_steps=2, step_log=log, seed=1)
        start = json.loads(log.with_suffix(".starts.jsonl").read_text())
        event, = result.execution_events
        assert not event["success"] and not event["verified"]
        assert event["reason"] == "timeout" and event["attempt_id"] == start["attempt_id"]
        assert event["duration"] == pytest.approx(2/30)
        assert start["start_step"] == 0 and np.allclose(start["forecast"], event["forecast"])
        assert np.allclose(event["entry_state"], start["entry"])
    finally:
        env.close()


def test_paired_frontier_and_nominal_command():
    from cnm_swarm_sim.depth_benchmark import FRONTIER, NOMINAL_PROBE
    cfg = DepthConfig()
    assert FRONTIER == (4.8, 6.4, 8., 9.2, 9.6)
    assert NOMINAL_PROBE == 8.
    batches = [training_batch(cfg, 8, torch.Generator().manual_seed(40018), "cpu", speed)
               for speed in FRONTIER]
    for b, speed in zip(batches, FRONTIER):
        assert torch.equal(b.obstacles, batches[0].obstacles)
        assert torch.allclose(b.target_speed, torch.full_like(b.target_speed, speed))


def test_module_calibration_prerequisite_and_missing_forecasts():
    from cnm_swarm_sim.depth_benchmark import calibrate_modules
    cfg = DepthConfig(response_horizon=3)
    model = DepthPolicy(cfg)
    with pytest.raises(ValueError, match="fresh response-calibrated"):
        calibrate_modules(model, 17, 1)
    first = segment(0)
    assert first.reset_id
    incomplete = replace(first, predicted_exit_mean=None, predicted_exit_covariance=None)
    compiled = ExperienceCompiler().compile([incomplete, segment(1), segment(2), segment(3)])
    event = compiled.events[0]
    assert event.success and not event.verified and event.prediction_error is None
    assert event.verification_reason == "missing_forecast"
