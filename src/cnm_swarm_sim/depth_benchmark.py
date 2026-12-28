"""Matched S2/S8 training, calibration and held-out measurements for the depth stack."""

from __future__ import annotations

import json

import numpy as np
import torch

from .algorithm.depth_eef import DepthConfig, DepthPolicy, rollout, state_error, training_batch
from .algorithm.verification import verify_execution


FRONTIER = (4.8, 6.4, 8.0, 9.2, 9.6)
NOMINAL_PROBE = 8.0


def update(model, optimizer, batch, method, generator):
    cfg = model.config
    if method == "ppo_response":
        with torch.no_grad():
            prior = rollout(model, batch, method, generator=generator)
            advantage = (prior.loss.mean()-prior.loss) / prior.loss.std(unbiased=False).clamp_min(1e-6)
    for _ in range(2 if method == "ppo_response" else 1):
        r = rollout(model, batch, method, prior.actions if method == "ppo_response" else None)
        if method == "ppo_response":
            ratio = (r.log_prob-prior.log_prob).clamp(-10, 10).exp()
            objective = -torch.minimum(ratio*advantage, ratio.clamp(0.8, 1.2)*advantage)
        elif method in ("legacy_student", "agile_dagger_style"):
            objective = cfg.lambda_imitation*r.imitation
        elif method == "diffphys_nmi_style":
            objective = cfg.lambda_dynamics*r.loss
        else:
            objective = cfg.lambda_imitation*r.imitation + cfg.lambda_dynamics*r.loss
        # The endpoint observer is supervised against the realized endpoint for all methods.
        loss = (objective + cfg.lambda_nll*r.outcome + 0.01*r.auxiliary).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
    return float(loss.detach())


@torch.no_grad()
def calibrate(model, batch):
    if not model.training or model.calibration_samples.item():
        raise ValueError("calibrate once on a fresh training snapshot")
    r = rollout(model, batch)
    scaled = state_error(r.final, r.forecast.mean) / r.forecast.std
    model.calibration.copy_(scaled.square().mean(0).sqrt().clamp_min(1e-4))
    model.calibration_samples.fill_(len(batch.position))
    model.requires_grad_(False).eval()
    return model


@torch.no_grad()
def evaluate(model, batch):
    cfg = model.config
    if model.training or not model.calibration_samples.item():
        raise ValueError("a frozen, calibrated model is required")
    r = rollout(model, batch)
    actual = r.final.cpu().numpy()
    forecast = r.forecast.mean.cpu().numpy()
    variance = r.forecast.std.square().cpu().numpy()
    goal_error = (r.final[:, :3]+batch.position-batch.target).norm(dim=1)
    completed = ((goal_error <= 0.35) & (r.clearance >= cfg.drone_radius)
                 & (r.separation >= 2*cfg.drone_radius))
    rows = []
    for i in range(len(actual)):
        y = bool(completed[i])
        check = verify_execution(success=y, command_admissible=0<float(batch.target_speed[i])<=cfg.max_speed+1e-6,
                                 clearance=float(r.clearance[i]), measured=actual[i],
                                 forecast=forecast[i], covariance=np.diag(variance[i]))
        rows.append(dict(sample=i, commanded_speed_mps=round(float(batch.target_speed[i]), 5),
                         success=y, verified=check.verified, gate=check.reason,
                         terminal_error=check.normalized_error if y else None,
                         mahalanobis=check.mahalanobis, clearance=float(r.clearance[i]),
                         separation=float(r.separation[i]), goal_error=float(goal_error[i]),
                         measured=actual[i].tolist(), forecast=forecast[i].tolist(),
                         forecast_variance=variance[i].tolist()))
    return rows


@torch.no_grad()
def calibrate_modules(model, seed, repeats):
    """Calibrate only the long-horizon observer on disjoint single-module resets."""
    from .algorithm.eef import EEFNavigator
    from .algorithm.experience import CompilerConfig
    from .algorithm.memory import PlannerConfig
    from .algorithm.protocol import ROLE_ORDER
    from .algorithm.rollout import RolloutPerturbation, run_physical_rollout
    from .algorithm.verification import residual
    from .config import EnvConfig
    from .env import CNMSwarmEnv
    from .run_reconfigurable_individual_cnm import collection_guide, _stable_seed
    if model.training or not model.calibration_samples.item() or model.module_samples.item():
        raise ValueError("module calibration requires a fresh response-calibrated policy")
    env = CNMSwarmEnv(EnvConfig(num_drones=1, neighbor_k=0, episode_seconds=12.))
    errors, scales, rows = [], [], []
    try:
        for role in ROLE_ORDER:
            path = collection_guide(env, role, "calibration", "development", 0., PlannerConfig(), CompilerConfig())
            for repeat in range(repeats):
                reset = _stable_seed("module-calibration", seed, role, repeat)
                result = run_physical_rollout(
                    env, EEFNavigator(model, device=model.calibration.device), [path], seed=reset,
                    speed=0.94, waypoint_tolerance=0.07, max_steps=360,
                    start_velocities=path[0].entry.mean[None, 3:6], start_yaws=path[0].entry.mean[None, 6],
                    enforce_interface_terminal_state=True,
                    perturbation=RolloutPerturbation(start_position_std=0.02, action_noise=0.008,
                                                     delay_steps=repeat % 2),
                )
                event = result.execution_events[0]
                rows.append(dict(seed=seed, method=model.config.training_variant, role=role,
                                 reset=reset, success=result.success, event=json.dumps(event)))
                if result.success:
                    errors.append(residual(event["exit_state"], event["forecast"]))
                    scales.append(np.sqrt(np.diag(np.reshape(event["forecast_covariance"], (7, 7)))))
    finally:
        env.close()
    if len(errors) >= 3:
        bias = np.median(errors, axis=0)
        scale = np.sqrt(np.mean(np.square((errors-bias)/np.maximum(scales, 1e-6)), axis=0))
        model.module_bias.copy_(torch.as_tensor(bias))
        model.module_scale.copy_(torch.as_tensor(scale).clamp_min(1e-4))
        model.module_samples.fill_(len(errors))
    return rows
