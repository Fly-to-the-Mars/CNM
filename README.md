# Compositional Navigation Memory (CNM)

Code for *Bioinspired embodied compositional navigation learning for aerial swarms*.

CNM lets quadrotors learn from flight experience while keeping the execution
policy fixed after training. A robot can combine familiar maneuvers into a new
route and ask a teammate for a maneuver missing from its own memory.

## Installation

Use Python 3.10–3.12. Run the commands from the repository root in an
activated virtual environment. The demo runs on CPU with PyTorch and PyBullet.

```sh
python -m pip install -e ".[train]"
```

## Run the demo

```sh
python -m cnm_swarm_sim
```

The demo generates its own scenes and runs three stages in the terminal.

1. **Form experience.** A recurrent controller learns from depth images and
   the robot’s motion state. After training and calibration, the policy stays
   fixed. The robot practices each maneuver separately and compares predicted
   and measured exit states. At least three independent verified flights are
   required to establish where a maneuver can be reused.
2. **Compose a route.** One robot flies through an offset gate (A), a pillar
   field (C) and a splitter tower (B). The planner uses A* to link maneuvers
   with compatible entry and exit states. It replans from each measured exit
   and carries the updated memory into the next flight.
3. **Share experience.** Two robots practice different parts of the route.
   Robot 1 knows A and B. Robot 2 knows C. Each requests missing maneuvers,
   executes its plan and sends the outcome back to the source.

The terminal shows the planned sequence, how memory changes between flights,
which maneuvers each robot receives and how many robots reach the goal.

## Try a variation

Disable sharing to see which robots can plan the entire route on their own.

```sh
python -m cnm_swarm_sim --no-sharing
```

Run eight solo flights before the team flight. Use a new or empty directory
to keep the controller, memory snapshots and flight logs.

```sh
python -m cnm_swarm_sim --deployments 8 --output runs/example
```

## Implementation

| Component | Code |
| --- | --- |
| Demo and flight sequence | [Entry point](src/cnm_swarm_sim/__main__.py) |
| Embodied experience formation | [Depth policy](src/cnm_swarm_sim/algorithm/depth_eef.py) · [Training and calibration](src/cnm_swarm_sim/depth_benchmark.py) |
| Maneuver memory | [Execution criteria](src/cnm_swarm_sim/algorithm/verification.py) · [Record construction](src/cnm_swarm_sim/algorithm/experience.py) |
| Individual composition | [Planner](src/cnm_swarm_sim/algorithm/memory.py) · [Closed-loop execution](src/cnm_swarm_sim/algorithm/rollout.py) |
| Collective navigation | [Selective exchange and feedback](src/cnm_swarm_sim/run_collective_cnm_experiment.py) |

## Tests

```sh
python -m pip install -e ".[test]"
python -m pytest
```

## License

[MIT](LICENSE) · [Third-party software](THIRD_PARTY_NOTICE.md)
