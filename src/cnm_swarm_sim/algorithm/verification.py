"""One prospective check for S3, online execution and the S8 yield metric."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


STD_FLOOR = (0.10,) * 3 + (0.15,) * 3 + (math.radians(5),)
TOLERANCE = (0.25,) * 3 + (0.35,) * 3 + (math.radians(12),)


def residual(state, reference):
    delta = np.asarray(state, dtype=float) - np.asarray(reference, dtype=float)
    if delta.shape[-1] != 7:
        raise ValueError("expected position, velocity and heading")
    delta[..., 6] = (delta[..., 6] + math.pi) % (2 * math.pi) - math.pi
    return delta


def covariance_floor():
    return np.diag(np.square(STD_FLOOR))


@dataclass(frozen=True)
class Verification:
    verified: bool
    reason: str
    normalized_error: float | None = None
    mahalanobis: float | None = None


def verify_execution(*, success, command_admissible, clearance, measured, forecast, covariance,
                     threshold=14.1, minimum_clearance=0.25, tolerances=TOLERANCE):
    """Keep completion y separate from V. Never fit the reference to this execution."""
    if forecast is None or covariance is None:
        return Verification(False, "missing_forecast")
    matrix = np.asarray(covariance, dtype=float)
    if (matrix.shape != (7, 7) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, atol=1e-10, rtol=1e-8)
            or np.linalg.eigvalsh(matrix).min() < -1e-10):
        return Verification(False, "invalid_covariance")
    if np.shape(measured) != (7,) or np.shape(forecast) != (7,):
        return Verification(False, "invalid_state")
    error = residual(measured, forecast)
    if not np.isfinite(error).all():
        return Verification(False, "invalid_state")
    scaled = error / np.asarray(tolerances)
    d2 = float(error @ np.linalg.solve(matrix + covariance_floor(), error))
    reason = "verified"
    if not success:
        reason = "incomplete"
    elif not command_admissible:
        reason = "command_gate"
    elif not np.isfinite(clearance) or clearance < minimum_clearance:
        reason = "clearance_gate"
    elif np.max(np.abs(scaled)) > 1.0 + 1e-12:
        reason = "component_gate"
    elif d2 > threshold:
        reason = "covariance_gate"
    return Verification(reason == "verified", reason, float(np.linalg.norm(scaled)), d2)


def validated_indices(entries, exits, reset_ids, minimum, radius):
    """A pair needs independent resets nearby on both sides, in the same mode."""
    accepted = []
    for i, (entry, end) in enumerate(zip(entries, exits)):
        nearby = (np.all(np.abs(residual(entries, entry)) <= radius, axis=1)
                  & np.all(np.abs(residual(exits, end)) <= radius, axis=1))
        if len({reset_ids[j] for j in np.flatnonzero(nearby) if reset_ids[j]}) >= minimum:
            accepted.append(i)
    return accepted
