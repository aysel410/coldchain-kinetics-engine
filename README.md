m                                                                            # ColdChain Kinetics Engine

Stochastic predictive shelf-life and cold-chain thermal excursion simulation engine.

## Overview
`coldchain-kinetics-engine` numerically integrates coupled nonlinear ordinary differential equations (ODEs)—combining the **Baranyi–Roberts** primary microbial growth model, **Ratkowsky** extended square-root thermal model, and **Arrhenius** biochemical decay—using a 4th-order Runge–Kutta (RK4) solver.

On top of the deterministic solver, it runs an **Ornstein–Uhlenbeck** stochastic Monte Carlo simulation with compound Poisson thermal shocks to quantify spoilage probability and Value-at-Risk (VaR) shelf-life quantiles, paired with an EWMA telemetry anomaly detector and SQLite audit pipeline.

## Architecture
- `src/kinetics/models.py`: Coupled Baranyi–Roberts, Ratkowsky, and Arrhenius ODE definitions and RK4 integrator.
- `src/kinetics/simulator.py`: Ornstein–Uhlenbeck stochastic temperature trajectory generator and Monte Carlo risk engine.
- `src/kinetics/telemetry.py`: EWMA thermal excursion detector and SQLite batch audit logger.
- `src/kinetics/cli.py`: Command-line interface for batch simulation and telemetry evaluation.
- `tests/test_kinetics.py`: Numerical invariant and integration test suite.
-                                                                                                                                                                                                    t                  ****
