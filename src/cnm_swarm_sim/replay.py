"""Build a self-contained, offline replay from a saved CNM demo."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .algorithm.reconfigurable_protocol import task_by_id
from .config import EnvConfig
from .scenarios import reconfigurable_industrial


def replay_data(root: Path) -> dict:
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    flight = read("team/flight.json")
    exchange = read("team/exchange.json")
    task = task_by_id(flight["task_id"])
    members = flight["members"]
    size = flight["team_size"]
    config = EnvConfig(num_drones=size, arena_width=40., arena_length=32.,
                       scenario="reconfigurable_industrial", reconfigurable_task_id=task.task_id)
    scene = reconfigurable_industrial(config, np.random.default_rng(config.seed))
    obstacles = [asdict(ob) for ob in scene.obstacles if ob.module_id in task.roles and ob.visible]

    # Each cell names the owner of the original maneuver. A missing cell means
    # that no such record was available to the robot before its flight.
    records = {}
    owners = {m["owner"]: m["number"] for m in members}
    if len(owners) != size:
        raise ValueError("Expected one distinct owner per robot")
    sources = []
    for m in members:
        memory = read(f"robot_{m['number']}/memory.json")
        for r in memory["records"]:
            records[r["record_id"]] = (r["role"], m["number"])
        sources.append({role: m["number"] for role in m["initial_roles"]})
    for row in exchange["transfers"]:
        role, sender = records[row["record_id"]]
        if owners[row["sender"]] != sender:
            raise ValueError("Record origin does not match transfer")
        sources[owners[row["recipient"]] - 1][role] = sender

    log = (root / "team" / "telemetry" / f"policy_{flight['policy_seed']}" / f"team_{size}"
           / f"{task.task_id}_episode_{flight['episode_seed']}_{flight['condition']}.jsonl")
    frames = []
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            sample = json.loads(line)
            if any(len(sample[key]) != size for key in ("positions", "yaws", "active_record_ids")):
                raise ValueError("Incomplete swarm telemetry")
            robots = []
            for xyz, yaw, rid in zip(sample["positions"], sample["yaws"], sample["active_record_ids"]):
                role = records[rid][0] if rid in records else None
                phase = task.roles.index(role) if role else (-2 if rid.startswith("bridge_to:") else -1)
                robots.append([*map(lambda x: round(x, 5), xyz), round(yaw, 5), phase])
            frames.append([sample["time"], robots])
    if len(frames) != flight["steps"] + 1 or not np.isclose(frames[-1][0], flight["completion_time"]):
        raise ValueError("Unexpected number of flight samples or duration")
    return dict(size=size, condition=flight["condition"], task=task.task_id, frames=frames,
                start=[m["start"] for m in members], goal=[m["goal"] for m in members],
                roles=[role.rsplit("_", 1)[-1] for role in task.roles], obstacles=obstacles,
                sources=[[source.get(role) for role in task.roles] for source in sources],
                transfers=len(exchange["transfers"]), returns=len(exchange["feedback"]),
                verified=sum(bool(e["verified"]) for e in exchange["feedback"]),
                success=flight["per_drone_success"], completed=flight["success"],
                separation=flight["minimum_separation"], collisions=flight["collision_events"],
                planned=flight["supported_members"])


def write_replay(root: Path) -> Path:
    """Embed measurements and geometry directly, without a network or server."""
    payload = json.dumps(replay_data(root), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    path = root / "team" / "replay.html"
    path.write_text(template.replace("__CNM_FLIGHT__", payload.replace("<", "\\u003c")), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(write_replay(parser.parse_args().run))
