"""Prospective execution capture and local writeback for Algorithm S1."""

from __future__ import annotations

import math
import numpy as np

from .memory import CNMPlanner, ExecutionEvent
from .verification import verify_execution


def canonical_frame(placed):
    yaw = placed.placement_yaw if math.isfinite(placed.placement_yaw) else (
        0. if placed.direction > 0 else math.pi)
    c, s = math.cos(yaw), math.sin(yaw)
    inverse = np.array(((c, s, 0.), (-s, c, 0.), (0., 0., 1.)))
    jac = np.eye(7)
    jac[:3, :3] = jac[3:6, 3:6] = inverse
    return jac, yaw


def local(placed, value):
    jac, yaw = canonical_frame(placed)
    result = jac @ np.asarray(value, dtype=float)
    result[:3] -= jac[:3, :3] @ placed.anchor
    result[6] = (result[6]-yaw+math.pi) % (2*math.pi)-math.pi
    return result


def maneuver(placed, current, bridge=False):
    target = placed.entry.mean if bridge else placed.exit.mean
    role = ("progress", "pass", "yield", "stop").index(placed.record.command.mode)
    return np.r_[target[:3]-current, target[3:], 0.35 if bridge else placed.record.command.horizon,
                 np.eye(4)[role]]


class AttemptLog:
    def __init__(self, env, navigator, libraries, seed, session, logical_time, contexts=None):
        self.env = env
        self.navigator = navigator
        self.libraries = libraries or [None]*len(env.pos)
        self.contexts = contexts
        self.session = session or f"rollout-{seed}"
        self.reset = str(seed)
        self.logical_time = logical_time
        self.pending = [None]*len(env.pos)
        self.last = [None]*len(env.pos)
        self.events = []
        self.sequence = [0]*len(env.pos)

    def state(self, i):
        return np.r_[self.env.pos[i], self.env.vel[i], self.env.rpy[i, 2]]

    def begin(self, i, placed, step, clearance, cmd, bridge):
        if self.pending[i] is not None:
            return None
        nav, library = self.navigator, self.libraries[i]
        record = placed.record
        jac, _ = canonical_frame(placed)
        if getattr(nav, "last_exit_covariance", None) is not None:
            mean = local(placed, nav.last_exit_mean[i])
            covariance = jac @ nav.last_exit_covariance[i] @ jac.T
            calibration = nav.model.config.calibration_version
            if cmd[7] > nav.model.config.dt * nav.model.config.response_horizon:
                calibration = "module-calibrated" if nav.model.module_samples.item() else "module-development"
        else:
            # A legacy short response observer cannot predict a full module.
            # Missing forecasts may enter the ledger but never pass S3.
            mean, covariance, calibration = None, None, "legacy-unavailable"
        domain = CNMPlanner(library)._command_supported(record) if library else (
            0 < cmd[7] <= 12 and np.linalg.norm(cmd[3:6]) <= 3.0 and np.isfinite(cmd).all())
        if bridge:
            domain = bool(np.isfinite(cmd).all() and 0 < cmd[7] <= 0.35)
        local_cmd = cmd.copy()
        local_cmd[:6] = jac[:6, :6] @ cmd[:6]
        local_cmd[6] = (cmd[6]-canonical_frame(placed)[1]+math.pi) % (2*math.pi)-math.pi
        self.sequence[i] += 1
        snapshot = dict(drone=i, record_id=record.record_id, origin_robot=record.origin_robot,
                        session_id=self.session, reset_id=self.reset,
                        attempt_id=f"{i}-{self.sequence[i]}", start_step=step,
                        command=local_cmd.tolist(), command_admissible=bool(domain),
                        entry=local(placed, self.state(i)).tolist(),
                        forecast=None if mean is None else mean.tolist(),
                        covariance=None if covariance is None else covariance.tolist(),
                        calibration_version=calibration, bridge=bridge,
                        context=self.contexts[i] if self.contexts else record.context)
        self.pending[i] = (placed, snapshot, float(clearance))
        return snapshot

    def observe(self, clearance):
        for i, item in enumerate(self.pending):
            if item:
                self.pending[i] = (*item[:2], min(item[2], float(clearance[i])))

    def finish(self, i, step, success, reason):
        if self.pending[i] is None:
            return
        placed, start, clearance = self.pending[i]
        record, library = placed.record, self.libraries[i]
        self.pending[i] = None
        measured = local(placed, self.state(i))
        check = verify_execution(success=success, command_admissible=start["command_admissible"],
                                 clearance=clearance, measured=measured,
                                 forecast=start["forecast"], covariance=start["covariance"])
        event = ExecutionEvent.create(
            record_id=record.record_id, origin_robot=record.origin_robot,
            executor_robot=library.owner_robot if library else record.origin_robot,
            context=start["context"], logical_time=self.logical_time+step*self.env.config.control_timestep,
            success=success, duration=(step-start["start_step"])*self.env.config.control_timestep,
            min_clearance=clearance, prediction_error=check.normalized_error,
            tracking_error=float(np.linalg.norm(measured[:3] - local(placed, placed.exit.mean)[:3])),
            event_type="transition" if start["bridge"] else "attempt", reason=reason,
            immutable_hash=record.immutable_hash, parent_event_id=record.first_event_id,
            parent_record_ids=(record.record_id, *record.parent_record_ids),
            previous_record_id=(self.last[i] or "") if start["bridge"] else "",
            entry_state=start["entry"], command=start["command"], exit_state=measured,
            forecast=() if start["forecast"] is None else start["forecast"],
            forecast_covariance=() if start["covariance"] is None else np.ravel(start["covariance"]),
            command_admissible=start["command_admissible"], verified=check.verified,
            verification_reason=check.reason, session_id=self.session, attempt_id=start["attempt_id"],
            reset_id=self.reset,
        )
        self.append(i, event)
        if not start["bridge"]:
            self.last[i] = record.record_id

    def direct(self, i, placed, step):
        """A measured entry into the next support is evidence for this directed edge."""
        if self.last[i] is None:
            return
        record = placed.record
        library = self.libraries[i]
        measured = local(placed, self.state(i))
        self.sequence[i] += 1
        self.append(i, ExecutionEvent.create(
            record_id=record.record_id, origin_robot=record.origin_robot,
            executor_robot=library.owner_robot if library else record.origin_robot,
            context=self.contexts[i] if self.contexts else record.context,
            logical_time=self.logical_time+step*self.env.config.control_timestep,
            success=True, duration=0., min_clearance=float(self.env.center_clearance()[i]),
            prediction_error=None, tracking_error=0., event_type="transition", reason="direct_entry",
            immutable_hash=record.immutable_hash, parent_event_id=record.first_event_id,
            previous_record_id=self.last[i], entry_state=measured, exit_state=measured,
            session_id=self.session, attempt_id=f"{i}-{self.sequence[i]}", reset_id=self.reset,
        ))

    def append(self, i, event):
        self.events.append(event.to_dict())
        library = self.libraries[i]
        if library is not None and not library.add_event(event):
            raise ValueError("conflicting execution event")
