"""S2 depth execution stack. Candidate IDs are fixed lateral/vertical offsets."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .eef import EEFConfig, SyntheticBatch, _row_clip, _sample_batch


@dataclass(frozen=True)
class DepthConfig(EEFConfig):
    architecture: str = "depth_s2"
    hidden_dim: int = 192
    candidate_angles: int = 5
    candidate_vertical: int = 3
    max_speed: float = 9.6
    max_accel: float = 12.0
    ray_range: float = 12.0
    dt: float = 1 / 30
    response_horizon: int = 15
    actuator_alpha: float = 0.65
    lambda_interaction: float = 3.0
    learning_rate: float = 0.0003
    safety_distance: float = 0.25
    min_separation: float = 0.32
    candidate_spacing: float = 0.4
    camera_tan_half_fov: float = 1.0
    calibration_version: str = "held-out-rms-v1"


class Transient(NamedTuple):
    hidden: Tensor
    scores: Tensor


class Output(NamedTuple):
    state: Transient
    probability: Tensor
    retention: Tensor
    control: Tensor
    mean: Tensor
    std: Tensor
    reference: Tensor


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def state_error(actual, predicted):
    delta = actual - predicted
    return torch.cat((delta[..., :6], wrap(delta[..., 6:])), -1)


def camera_grid(tan_half_fov=1.0):
    v, u = torch.meshgrid(torch.arange(12), torch.arange(16), indexing="ij")
    return F.normalize(torch.stack((torch.ones_like(u), (7.5-u)*tan_half_fov/8,
                                    (5.5-v)*tan_half_fov/8), -1).float(), dim=-1).reshape(192, 3)


def rotate(points, yaw):
    c, s = yaw.cos(), yaw.sin()
    x, y, z = points.unbind(-1)
    return torch.stack((c*x - s*y, s*x + c*y, z), -1)


def command(displacement, terminal_velocity, heading, horizon, mode):
    """World-aligned displacement, desired terminal motion, time and interaction role."""
    return torch.cat((displacement, terminal_velocity, heading[:, None], horizon[:, None], mode), 1)


class DepthPolicy(nn.Module):
    def __init__(self, config: DepthConfig):
        super().__init__()
        self.config = config
        self.depth = nn.Sequential(
            nn.Conv2d(1, 32, 2, stride=2), nn.LeakyReLU(0.05),
            nn.Conv2d(32, 64, 3), nn.LeakyReLU(0.05),
            nn.Conv2d(64, 128, 3), nn.LeakyReLU(0.05),
            nn.Flatten(), nn.Linear(1024, 192),
        )
        self.state_encoder = nn.Sequential(nn.Linear(10, 192), nn.LeakyReLU(0.05))
        self.gru = nn.GRUCell(192, 192)
        self.selection = nn.Linear(192, 15)
        self.retention = nn.Sequential(nn.Linear(222, 64), nn.LeakyReLU(0.05),
                                       nn.Linear(64, 1), nn.Sigmoid())
        self.control = nn.Sequential(nn.Linear(198, 192), nn.LeakyReLU(0.05), nn.Linear(192, 6))
        # Warm-start the controller with identity tracking of a_ref. The
        # two signs cancel the slope change of LReLU. All weights train.
        with torch.no_grad():
            first, last = self.control[0], self.control[2]
            first.weight[:6].zero_()
            first.bias[:6].zero_()
            last.weight.mul_(0.01)
            last.bias.zero_()
            for i in range(3):
                first.weight[i, 192+i] = 1
                first.weight[i+3, 192+i] = -1
                last.weight[2*i, i] = 1 / 1.05
                last.weight[2*i, i+3] = -1 / 1.05
        # P is separate from the three execution branches. Its 12 command
        # entries include four role indicators. Predict command-relative residuals.
        self.outcome = nn.Sequential(nn.Linear(192+15+12, 128), nn.LeakyReLU(0.05), nn.Linear(128, 14))
        with torch.no_grad():
            self.outcome[-1].weight.mul_(0.01)
            self.outcome[-1].bias.zero_()
        self.register_buffer("calibration", torch.ones(7))
        self.register_buffer("calibration_samples", torch.zeros((), dtype=torch.long))
        self.register_buffer("module_bias", torch.zeros(7))
        self.register_buffer("module_scale", torch.ones(7))
        self.register_buffer("module_samples", torch.zeros((), dtype=torch.long))
        self.register_buffer("rays", camera_grid(config.camera_tan_half_fov))
        self.register_buffer("offsets", config.candidate_spacing * torch.tensor(
            [[0., y, z] for y in range(-2, 3) for z in range(-1, 2)]))

    def initial(self, batch_size):
        return Transient(self.offsets.new_zeros(batch_size, 192), self.offsets.new_full((batch_size, 15), 1/15))

    def candidates(self, state):
        # The ordering of these body-relative steering offsets never changes.
        return _row_clip(state[:, None, 3:6] + rotate(self.offsets[None].expand(len(state), -1, -1),
                                                    state[:, None, 8]), self.config.max_speed)

    def forward(self, depth, state, cmd, transient=None, reference=None):
        if depth.shape != (len(state), 1, 12, 16) or state.shape[1:] != (10,) or cmd.shape != (len(state), 12):
            raise ValueError("expected N x 1 x 12 x 16 depth, N x 10 state and N x 12 command")
        previous = self.initial(len(state)) if transient is None else transient
        fused = F.leaky_relu(self.depth(depth / self.config.ray_range) + self.state_encoder(state), 0.05)
        hidden = self.gru(fused, previous.hidden)
        prob = self.selection(hidden).softmax(-1)
        alpha = self.retention(torch.cat((hidden, prob, previous.scores), -1))
        scores = alpha * previous.scores + (1-alpha) * prob
        if reference is None:
            velocity = (scores[..., None] * self.candidates(state)).sum(1)
            accel = _row_clip(self.config.velocity_kp * (velocity - state[:, :3]), self.config.max_accel)
            reference = torch.cat((accel, velocity), 1)
        control = self.control(torch.cat((hidden, reference), -1)).reshape(-1, 3, 2)
        correction, scale = self.outcome(torch.cat((hidden, scores, cmd), -1)).chunk(2, dim=-1)
        mean = cmd[:, :7] + correction
        std = (F.softplus(scale) + 0.001) * self.calibration
        # Long waypoint commands terminate at a measured waypoint boundary.
        # Their observation calibration is separate from fixed-duration training responses.
        module = cmd[:, 7:8] > self.config.dt*self.config.response_horizon + 1e-6
        mean = torch.where(module, mean + self.module_bias, mean)
        std = torch.where(module, std * self.module_scale, std)
        return Output(Transient(hidden, scores), prob, alpha, control, mean, std, reference)


def training_batch(cfg, n, generator, device, speed=None):
    batch = _sample_batch(cfg, n, generator, device)
    if speed is not None:
        batch.target_speed.fill_(speed)
    # Include both low-speed modular maneuvers and fast rolling starts.
    direction = F.normalize(batch.target - batch.position, dim=1)
    batch.velocity += direction * batch.target_speed * 0.85
    batch.target = batch.position + direction * batch.target_speed * cfg.dt * cfg.response_horizon
    batch.obstacles[:, :, 0] *= 1.8
    return batch


def render_depth(model, batch, position, yaw, time):
    """Gravity-aligned pinhole pixels from scene geometry, without privileged features."""
    cfg = model.config
    rays = rotate(model.rays[None].expand(len(position), -1, -1), yaw[:, None])
    peer = batch.position + batch.peer_state[:, :3] + time * (batch.velocity + batch.peer_state[:, 3:])
    centers = torch.cat((batch.obstacles, peer[:, None]), 1) - position[:, None]
    radii = torch.cat((batch.radii, (batch.peer_state[:, :3].norm(dim=1, keepdim=True)>0)*cfg.drone_radius), 1)
    along = rays @ centers.transpose(1, 2)
    disc = along.square() - (centers.square().sum(2)-radii.square())[:, None]
    valid = (disc > 0) & (along > 0) & (radii[:, None] > 0)
    dist = (along - disc.clamp_min(1e-8).sqrt()).clamp_min(0)
    depth = torch.where(valid, dist, cfg.ray_range).amin(2)
    ground = position[:, 2:3] / (-rays[:, :, 2]).clamp_min(1e-6)
    return torch.minimum(depth, ground).clamp(0, cfg.ray_range).reshape(-1, 1, 12, 16)


def distances(batch, position, time):
    distances = (batch.obstacles - position[:, None]).norm(dim=2) - batch.radii
    obstacle = torch.where(batch.radii > 0, distances, 100.).amin(1)
    peer = batch.position + batch.peer_state[:, :3] + time * (batch.velocity + batch.peer_state[:, 3:])
    separation = torch.where(batch.peer_state[:, :3].norm(dim=1) > 0, (peer-position).norm(dim=1), 100.)
    return torch.minimum(obstacle, position[:, 2]), separation


def costs(cfg, position, velocity, yaw, target, desired, heading, clearance, separation, acc, previous):
    """Six per-sample costs shared by the privileged screen and the student."""
    return (cfg.lambda_progress * (position-target).square().sum(-1)
            + cfg.lambda_clearance * F.softplus(12*(cfg.safety_distance-clearance)).square()/144
            + cfg.lambda_exit * ((velocity-desired).square().sum(-1) + wrap(yaw-heading).square())
            + cfg.lambda_acceleration * acc.square().sum(-1)
            + cfg.lambda_jerk * ((acc-previous)/cfg.dt).square().sum(-1)
            + cfg.lambda_interaction * F.softplus(12*(cfg.min_separation-separation)).square()/144)


@torch.no_grad()
def expert(model, batch, state, position, heading, desired, elapsed, steps, nominal=False):
    """Screen the 15 unrolled feedback candidates and reject infeasible targets."""
    cfg = model.config
    target_v = model.candidates(state)
    pos, vel = position[:, None], state[:, None, :3]
    yaw = state[:, None, 8]
    valid = torch.ones_like(target_v[:, :, 0], dtype=torch.bool)
    score, previous = 0., torch.zeros_like(target_v)
    for k in range(steps):
        acc = cfg.velocity_kp * (target_v - vel)
        valid &= acc.norm(dim=-1) <= cfg.max_accel
        vel = vel + cfg.dt * acc
        pos = pos + cfg.dt * vel
        yaw = yaw + cfg.dt * (3 * wrap(heading[:, None]-yaw)).clamp(-cfg.max_yaw_rate, cfg.max_yaw_rate)
        d = (batch.obstacles[:, None]-pos[:, :, None]).norm(dim=3) - batch.radii[:, None]
        clearance = torch.minimum(torch.where(batch.radii[:, None]>0, d, 100.).amin(2), pos[..., 2])
        peer = batch.position + batch.peer_state[:, :3] + (elapsed+k+1)*cfg.dt*(batch.velocity+batch.peer_state[:, 3:])
        separation = torch.where(batch.peer_state[:, :3].norm(dim=1, keepdim=True)>0,
                                 (peer[:, None]-pos).norm(dim=2), 100.)
        if nominal:
            separation = torch.full_like(separation, 100.)
        valid &= (clearance >= cfg.safety_distance) & (separation >= cfg.min_separation)
        score = score + costs(cfg, pos, vel, yaw, batch.target[:, None], desired[:, None],
                              heading[:, None], clearance, separation, acc, previous)
        previous = acc
    index = score.masked_fill(~valid, math.inf).argmin(1)
    return index, valid.any(1), target_v[torch.arange(len(state), device=index.device), index]


@dataclass
class DepthRollout:
    final: Tensor
    forecast: Output
    clearance: Tensor
    separation: Tensor
    loss: Tensor
    feasible: Tensor
    log_prob: Tensor
    actions: Tensor
    imitation: Tensor
    outcome: Tensor
    auxiliary: Tensor


def rollout(model, batch: SyntheticBatch, method="evaluation", actions=None, generator=None):
    cfg = model.config
    n, count = len(batch.position), cfg.response_horizon
    position, velocity = batch.position, batch.velocity
    desired = F.normalize(batch.target-position, dim=1) * batch.target_speed
    heading = torch.atan2(desired[:, 1], desired[:, 0])
    yaw = torch.zeros_like(heading)
    transient, acc = None, torch.zeros_like(velocity)
    clearance, separation = distances(batch, position, 0.)
    feasible = torch.ones(n, dtype=torch.bool, device=position.device)
    total, imitation, auxiliary = (position.new_zeros(n) for _ in range(3))
    history, sampled, logs = [], [], []
    for k in range(count):
        horizon = torch.full_like(yaw, (count-k)*cfg.dt)
        cmd = command(batch.target-position, desired, heading, horizon, batch.mode)
        target = _row_clip(desired + 0.8 * (cmd[:, :3]-desired*horizon[:, None]), cfg.max_speed)
        state = torch.cat((velocity, target, torch.zeros_like(velocity[:, :2]), yaw[:, None],
                           torch.full_like(yaw[:, None], cfg.safety_distance)), 1)
        depth = render_depth(model, batch, position, yaw, k*cfg.dt)
        out = model(depth, state, cmd, transient)
        transient = out.state
        if k == 0:
            forecast = out
        control = out.control[:, :, 0]
        auxiliary = auxiliary + (out.control[:, :, 1] - velocity.detach()).square().mean(1)
        if method in ("eef_full", "legacy_student", "agile_dagger_style"):
            if k == 0 or method == "agile_dagger_style":
                index, valid, target_v = expert(model, batch, state, position, heading, desired,
                                                k, count-k, method == "legacy_student")
                feasible = feasible & valid
            target_a = _row_clip(cfg.velocity_kp * (target_v-velocity.detach()), cfg.max_accel)
            il = -transient.scores.gather(1, index[:, None]).squeeze(1).clamp_min(1e-8).log()
            il = il + (control-target_a).square().mean(1)
            imitation = imitation + torch.where(feasible, il, 0.)
            control = torch.where(feasible[:, None], control, -cfg.velocity_kp*velocity)
        if method == "ppo_response":
            dist = torch.distributions.Normal(control, 0.35)
            action = (control.detach() + 0.35 * torch.randn(control.shape, device=control.device,
                      generator=generator)) if actions is None else actions[k]
            sampled.append(action)
            logs.append(dist.log_prob(action).sum(1))
            control = action
        history.append(_row_clip(control, cfg.max_accel))
        delayed = torch.zeros_like(acc)
        for delay in range(min(k, cfg.execution_delay_max_steps)+1):
            delayed = torch.where(batch.delay_steps[:, None] == delay, history[k-delay], delayed)
        previous = acc
        acc = (1-cfg.actuator_alpha)*acc + cfg.actuator_alpha*delayed
        # Net translational acceleration, with gravity already compensated.
        dv = batch.response_scale*acc + batch.wind - cfg.drag_coefficient*batch.drag_scale*velocity
        velocity = _row_clip(velocity + cfg.dt*dv, cfg.max_speed)
        position = position + cfg.dt*velocity
        yaw = yaw + cfg.dt * (3*wrap(heading-yaw)).clamp(-cfg.max_yaw_rate, cfg.max_yaw_rate)
        d, sep = distances(batch, position, (k+1)*cfg.dt)
        clearance, separation = torch.minimum(clearance, d), torch.minimum(separation, sep)
        total = total + costs(cfg, position, velocity, yaw, batch.target, desired, heading, d, sep, acc, previous)
    final = torch.cat((position-batch.position, velocity, yaw[:, None]), 1)
    error = state_error(final.detach(), forecast.mean)
    outcome = (0.5*(error/forecast.std).square() + forecast.std.log()).mean(1)
    return DepthRollout(final, forecast, clearance, separation, total/count, feasible,
                        torch.stack(logs).sum(0) if logs else position.new_zeros(n),
                        torch.stack(sampled) if sampled else position.new_empty(0),
                        imitation/count, outcome, auxiliary/count)
