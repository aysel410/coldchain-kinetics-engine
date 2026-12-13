from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable


@dataclass(frozen=True)
class KineticsParams:
    mu_max_ref: float
    t_ref_c: float = 4.0
    t_min_c: float = -2.0
    ea_j_mol: float = 75_000.0
    q_adjustment: float = 0.25
    m_curvature: float = 2.0
    n_max_log10: float = 8.0

_GAS_CONSTANT = 8.314462618


def ratkowsky_rate(temp_c: float, params: KineticsParams) -> float:
    if temp_c <= params.t_min_c:
        return 0.0
    scale = (temp_c - params.t_min_c) / max(params.t_ref_c - params.t_min_c, 1e-6)
    return max(0.0, params.mu_max_ref * (scale ** params.m_curvature))


def arrhenius_factor(temp_c: float, params: KineticsParams) -> float:
    t_k = temp_c + 273.15
    t_ref_k = params.t_ref_c + 273.15
    exponent = -(params.ea_j_mol / _GAS_CONSTANT) * (1.0 / t_k - 1.0 / t_ref_k)
    return math.exp(max(-50.0, min(50.0, exponent)))


def baranyi_roberts_rhs(
    state: tuple[float, float],
    temp_c: float,
    params: KineticsParams,
) -> tuple[float, float]:
    log_n, q_val = state
    mu = ratkowsky_rate(temp_c, params) * arrhenius_factor(temp_c, params)
    alpha = q_val / (1.0 + q_val) if q_val > 0.0 else 0.0
    capacity_factor = max(0.0, 1.0 - math.exp((log_n - params.n_max_log10) * math.log(10.0)))
    d_log_n = (mu * alpha * capacity_factor) / math.log(10.0)
    d_q = mu * q_val
    return d_log_n, d_q


def rk4_step(
    rhs: Callable[[tuple[float, float], float], tuple[float, float]],
    state: tuple[float, float],
    temp_c: float,
    dt_hours: float,
) -> tuple[float, float]:
    k1_a, k1_b = rhs(state, temp_c)
    s2 = (state[0] + 0.5 * dt_hours * k1_a, state[1] + 0.5 * dt_hours * k1_b)
    k2_a, k2_b = rhs(s2, temp_c)
    s3 = (state[0] + 0.5 * dt_hours * k2_a, state[1] + 0.5 * dt_hours * k2_b)
    k3_a, k3_b = rhs(s3, temp_c)
    s4 = (state[0] + dt_hours * k3_a, state[1] + dt_hours * k3_b)
    k4_a, k4_b = rhs(s4, temp_c)

    next_a = state[0] + (dt_hours / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
    next_b = max(0.0, state[1] + (dt_hours / 6.0) * (k1_b + 2.0 * k2_b + 2.0 * k3_b + k4_b))
    return next_a, next_b
