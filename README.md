# Beyond Bits: Analog Computing for Real-Time Control

This repository contains the analog model predictive control (analog MPC)
implementation and end-to-end simulation pipeline accompanying the
Communications of the ACM article:

**[Beyond Bits: Analog Computing for Real-Time Control](https://doi.org/10.1145/3820506)** (2026).

The implementation extends [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc)
with an analog MPC planner that uses Microsoft's Analog Optical Computer (AOC)
digital twin ([AOCoptimizer.jl](https://github.com/microsoft/AOCoptimizer.jl))
for quadratic optimization.

## Installation

For general build requirements and installation instructions, refer to the original
[MuJoCo MPC project](https://github.com/google-deepmind/mujoco_mpc#installation).

The implementation additionally requires [Julia](https://julialang.org/downloads/)
and the following Julia packages: [AOCoptimizer.jl](https://github.com/microsoft/AOCoptimizer.jl),
JuMP, Gurobi, and SCS.

Set the `JULIA_DIR` environment variable to the Julia installation directory
and ensure that Julia's runtime libraries are accessible through `PATH`.
The current build configuration for Julia is intended for Windows and may
require adaptation for other platforms.

## Getting Started

Launch the MuJoCo MPC application and select one of the following tasks:

- **Particle** — tracking a target.
- **Particle_track_avoid** — tracking a target while avoiding a hazard.

Select **AOC** from the planner selection menu and enable planning.
The AOC digital twin is used as the default optimizer. Alternative digital optimization methods
are also included.

Depending on the solver runtime, it may be necessary to reduce the simulation
speed to allow sufficient time for optimization.

## Implementation

The analog MPC planner is implemented in `mjpc/planners/AOC`, with the corresponding
optimization formulations and solvers in `jl_code`.

## Citation

If you use this repository in your research, please cite the accompanying article:

[Beyond Bits: Analog Computing for Real-Time Control](https://doi.org/10.1145/3820506), Communications of the ACM, 2026.

Citation information is available in [CITATION.bib](CITATION.bib).

## Acknowledgments and License

This project builds upon [MuJoCo MPC](https://github.com/google-deepmind/mujoco_mpc),
developed by Google DeepMind and described in
[Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo](https://arxiv.org/abs/2212.00541)
(Howell et al., 2022).
The Track-and-Avoid task extends the original Particle task in MuJoCo MPC.

Original implementation Copyright 2022 DeepMind Technologies Limited.
Modifications Copyright (c) Microsoft Corporation.

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
Third-party dependencies are subject to their respective licenses.
