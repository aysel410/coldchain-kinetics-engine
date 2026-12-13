from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .models import KineticsParams, baranyi_roberts_rhs, rk4_step


@dataclass(frozen=True)
class ExcursionConfig:
    t_mean_c: float = 4.0
    theta: float = 0.35
    sigma_c: float = 0.6
    shock_rate_per_hr: float = 0.04
    shock_mean_c: float = 6.5
    shock_std_c: float = 2.0


@dataclass(frozen=True)
class SimulationSummary:
    spoilage_probability: float
    var_95_hours: float
    median_shelf_life_hours: float
    mean_final_log_cfu: float


def simulate_trajectory(
    duration_hours: float,
    dt_hours: float,
    params: KineticsParams,
    excursion: ExcursionConfig,
    rng: np.random.Generator,
    initial_log_cfu: float = 2.5,
    spoilage_threshold: float = 7.0,
) -> tuple[float, float | None]:
    steps = max(1, int(round(duration_hours / dt_hours)))
    temp_c = excursion.t_mean_c
    state = (initial_log_cfu, params.q_adjustment)
    spoilage_time: float | None = None

    for step in range(steps):
        drift = excursion.theta * (excursion.t_mean_c - temp_c) * dt_hours
        diffusion = excursion.sigma_c * math.sqrt(dt_hours) * float(rng.standard_normal())
        shocks = int(rng.poisson(excursion.shock_rate_per_hr * dt_hours))
        jump = float(np.sum(np.maximum(0.0, rng.normal(excursion.shock_mean_c, excursion.shock_std_c, size=shocks)))) if shocks > 0 else 0.0
        temp_c = temp_c + drift + diffusion + jump

        state = rk4_step(
            lambda s, t: baranyi_roberts_rhs(s, t, params),
            state,
            temp_c,
            dt_hours,
        )
        if spoilage_time is None and state[0] >= spoilage_threshold:
            spoilage_time = (step + 1) * dt_hours

    return state[0], spoilage_time


def run_monte_carlo(
    n_runs: int,
    duration_hours: float,
    dt_hours: float,
    params: KineticsParams,
    excursion: ExcursionConfig,
    seed: int = 42,
    initial_log_cfu: float = 2.5,
    spoilage_threshold: float = 7.0,
) -> SimulationSummary:
    rng = np.random.default_rng(seed)
    final_counts = np.empty(n_runs, dtype=float)
    failure_times: list[float] = []

    for i in range(n_runs):
        final_log, t_fail = simulate_trajectory(
            duration_hours=duration_hours,
            dt_hours=dt_hours,
            params=params,
            excursion=excursion,
            rng=rng,
            initial_log_cfu=initial_log_cfu,
            spoilage_threshold=spoilage_threshold,
        )
        final_counts[i] = final_log
        failure_times.append(t_fail if t_fail is not None else duration_hours)

    times_arr = np.sort(np.asarray(failure_times, dtype=float))
    spoiled_count = sum(1 for c in final_counts if c >= spoilage_threshold)

    return SimulationSummary(
        spoilage_probability=float(spoiled_count / max(1, n_runs)),
        var_95_hours=float(np.percentile(times_arr, 5)),
        median_shelf_life_hours=float(np.median(times_arr)),
        mean_final_log_cfu=float(np.mean(final_counts)),
    )
