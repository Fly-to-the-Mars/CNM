"""Collective CNM formation, memory isolation and demo controls."""

import sys

import numpy as np
import pytest

from cnm_swarm_sim import __main__ as demo
from cnm_swarm_sim import run_collective_cnm_experiment as collective
from cnm_swarm_sim.algorithm.memory import CNMLibrary
from cnm_swarm_sim.algorithm.protocol import make_verified_record


@pytest.mark.parametrize("size", [2, 4, 6, 8])
def test_demo_assignments(size):
    task = collective._team_tasks()[0]
    a, c, b = task.roles
    groups = demo.practice_roles(task.roles, size)
    assert len(groups) == size
    assert set().union(*groups) == set(task.roles)
    assert all(set(group) < set(task.roles) for group in groups)
    if size == 2:
        assert groups == [(a, b), (c,)]
    elif size == 8:
        assert groups == [(a,), (c,), (b,), (a,), (c,), (b,), (a,), (c,)]


@pytest.mark.parametrize("task", collective._team_tasks(), ids=lambda task: task.task_id)
def test_eight_lanes(task):
    offsets = collective._formation_offsets(8, task)
    assert offsets.shape == (8, 3)
    assert len(np.unique(offsets[:, 1])) == 2
    assert len(np.unique(offsets[:, 2])) == 4
    distances = np.linalg.norm(offsets[:, None] - offsets[None, :], axis=-1)
    env = collective._scene(task, 8)
    try:
        assert distances[np.triu_indices(8, k=1)].min() > 2 * env.config.drone_radius
        for offset in offsets:
            lane = collective._shift_task(task, offset)
            points = np.array([lane.start, *lane.checkpoints, lane.goal])
            original = np.array([task.start, *task.checkpoints, task.goal])
            np.testing.assert_allclose(points, original + offset)
            assert env.center_clearance(points).min() > env.config.drone_radius
    finally:
        env.close()


def test_partition_keeps_single_withheld_source_and_private_logs():
    task = collective._team_tasks()[0]
    sources = []
    for i in range(8):
        source = CNMLibrary(f"robot-{i}", "fixed-stack")
        for role in task.roles:
            record, event = make_verified_record(
                role, 1, origin_robot=source.owner_robot, immutable_hash="fixed-stack",
                context=task.context, logical_time=float(i),
            )
            assert source.add_record(record)
            assert source.add_event(event)
        sources.append(source)
    histories, probes, withheld = collective._partition_histories(sources, 8, task)
    assert all(len(source.records) == 3 for source in sources)
    assert len(probes) == 8
    assert all(not row["private_support"] and len(row["private_reason"]) == 8 for row in probes)
    assert [row["robot"] for row in probes if row["private_roles"] == task.roles[1]] == [withheld]
    private, volume, transfers = collective._prepare_condition(histories, task, "private_cnm", withheld)
    assert volume == 0 and not transfers
    for history in private:
        assert len(history.records) == len(history.events) == 1
        assert all(event.record_id in history.records for event in history.events.values())


@pytest.mark.parametrize("flags,size,share", [
    ([], 2, True),
    (["--team-size", "8"], 8, True),
    (["--team-size", "8", "--no-sharing"], 8, False),
])
def test_demo_cli(monkeypatch, flags, size, share):
    calls = []
    monkeypatch.setattr(sys, "argv", ["demo", *flags])
    monkeypatch.setattr(demo.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(demo, "demonstrate", lambda folder, *args: calls.append(args))
    demo.main()
    assert calls == [(2, share, size)]


def test_batch_team_selection(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["batch", "--team-size", "8"])
    assert collective.parse_args().team_size == 8
    monkeypatch.setattr(sys, "argv", ["batch", "--team-size", "8", "--team-limit", "1"])
    with pytest.raises(SystemExit):
        collective.parse_args()
