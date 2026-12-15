# Copyright (c) Microsoft Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

using SCS
using JuMP
using LinearAlgebra
using AOCoptimizer.Solver: solve_mixed_ising, find_best, make_problem, make_setup, make_annealing_delta, make_workspace, IsingInverseSizeSampler, initialize_workspace!, sample_mixed_ising!, calculate_energies!
using Dates
using Random

qumo_objective(Q, b, x) = dot(x, Q * x) + dot(b, x)

# SCS solver for continuous convex problems
function run_digital_solver(Q, b)
    m = Model(SCS.Optimizer)
    set_optimizer_attribute(m, "verbose", 0)

    @variable(m, -1 <= u[1:length(b)] <= 1)
    @objective(m, Min, u'*Q*u + b'*u)
    optimize!(m)
    if primal_status(m) != JuMP.MOI.FEASIBLE_POINT
        return Inf, Float64[]
    end
    x = value.(u)
    return qumo_objective(Q, b, x), x
end

# Projected gradient descent for continuous problems with positive-definite Q
function run_simple_gradient_descent(Q, b, n_iters)
    eigenvalues = eigvals(Q)
    dt = 1.0 / (abs(minimum(eigenvalues)) + abs(maximum(eigenvalues)))
    x = rand(Float64, length(b))
    x_prev = copy(x)
    for i in 1:n_iters
        grad = 2 * Q * x .+ b
        @. x = x - dt*grad
        x = max.(x, -1.0)
        x = min.(x, 1.0)
        if norm(x - x_prev) <= 1e-6
            break
        end
        @. x_prev = x
    end
    return qumo_objective(Q, b, x), x
end

# AOC Solver
function run_aoc_solver(Q, b, n_binary_vars, time_limit)
    solution = solve_mixed_ising(Float64, -2*Q, -b, n_binary_vars, Second(time_limit))
    summary = find_best(solution)
    x = summary.Vars
    return qumo_objective(Q, b, x), x
end

# AOC Sampler
function run_aoc_sampler(Q, b, n_binary_vars, n_samples, n_iters)
    eigenvalues = eigvals(Q)
    λ_min = -2*maximum(eigenvalues)
    λ_max = -2*minimum(eigenvalues)
    dt = λ_max > 1.0 ? 0.5 : 2.0 / max((abs(λ_min) + abs(λ_max)), 0.1)
    problem = make_problem(Float64, -2*Q, -b, n_binary_vars)
    setup = make_setup(Float64.([0.5]), Float64.([1.0]), Float64.([0.95]), Float64(dt), n_samples)
    ann_delta = make_annealing_delta(setup, n_iters)
    workspace = make_workspace(problem, setup, n_samples)
    initialize_workspace!(Random.Xoshiro(0), workspace, setup.Annealing, IsingInverseSizeSampler(length(b)))

    sample_mixed_ising!(problem, setup, workspace, n_iters, ann_delta)

    energies = zeros(Float64, n_samples)
    calculate_energies!(energies, workspace.spins, problem.InteractionsWide, problem.FieldWide)
    _, min_energy_idx = findmin(energies)
    x = workspace.spins[:,min_energy_idx]
    return qumo_objective(Q, b, x), x
end
