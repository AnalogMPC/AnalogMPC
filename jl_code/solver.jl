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

struct JlSolverInfo
    p_weights::Ptr{Float64}
    p_controls_range::Ptr{Float64}
    p_f_vals::Ptr{Float64}
    p_f_eval_pts::Ptr{Float64}
    p_A::Ptr{Float64}
    p_B::Ptr{Float64}
    p_C::Ptr{Float64}
    p_D::Ptr{Float64}
    p_x0::Ptr{Float64}
    p_target_pos::Ptr{Float64}
    p_sensor_offsets::Ptr{Int32}
    p_sensor_sizes::Ptr{Int32}
    p_additional_args::Ptr{Float64}
    p_res_plan::Ptr{Float64}
    num_weights::Int32
    horizon::Int32
    dim_state_derivatives::Int32
    dim_state::Int32
    dim_sensors::Int32
    dim_target_pos::Int32
    n_sensors_offsets::Int32
    nq::Int32
    nv::Int32
    nu::Int32
    n_additional_args::Int32
    solver_id::Int32
    task_id::Int32
end

include("solvers_qumo.jl")
include("particle.jl")
include("particle_track_avoid.jl")

# Task IDs match TaskId in mjpc/planners/AOC/task_info.h.
const TASK_PARTICLE = 0
const TASK_PARTICLE_TRACK_AVOID = 1

# Solver IDs match SolverId in mjpc/planners/AOC/task_info.h.
const SOLVER_DIGITAL = 0
const SOLVER_AOC = 1

# Entry point when called from C
function run_solver_c(jl_solver_info::JlSolverInfo)::Float64
    if jl_solver_info.horizon <= 1 return Inf end
    if jl_solver_info.task_id != TASK_PARTICLE && jl_solver_info.task_id != TASK_PARTICLE_TRACK_AVOID return Inf end
    
    weights = unsafe_wrap(Array, jl_solver_info.p_weights, jl_solver_info.num_weights)
    urange = unsafe_wrap(Array, jl_solver_info.p_controls_range, 2*jl_solver_info.nu)
    f_vals_w = unsafe_wrap(Array, jl_solver_info.p_f_vals, ((jl_solver_info.dim_state + jl_solver_info.dim_sensors), Int32(jl_solver_info.horizon-1)))
    if jl_solver_info.solver_id == SOLVER_AOC
        f_vals = permutedims(f_vals_w, (2,1))
    else
        f_vals = PermutedDimsArray(f_vals_w, reverse(1:ndims(f_vals_w)))
    end
    f_eval_pts_w = unsafe_wrap(Array,jl_solver_info.p_f_eval_pts, ((jl_solver_info.dim_state + jl_solver_info.nu), Int32(jl_solver_info.horizon-1)))
    if jl_solver_info.solver_id == SOLVER_AOC
        f_eval_pts = permutedims(f_eval_pts_w, (2,1))
    else
        f_eval_pts = PermutedDimsArray(f_eval_pts_w, reverse(1:ndims(f_eval_pts_w)))
    end
    A_w = unsafe_wrap(Array, jl_solver_info.p_A, (jl_solver_info.dim_state_derivatives, jl_solver_info.dim_state_derivatives, jl_solver_info.horizon))
    if jl_solver_info.solver_id == SOLVER_AOC
        A = permutedims(A_w, (2,1,3))
    else
        A = PermutedDimsArray(A_w, reverse(1:ndims(A_w)))
    end
    B_w = unsafe_wrap(Array, jl_solver_info.p_B, (jl_solver_info.nu, jl_solver_info.dim_state_derivatives, jl_solver_info.horizon))
    if jl_solver_info.solver_id == SOLVER_AOC
        B = permutedims(B_w, (2,1,3))
    else
        B = PermutedDimsArray(B_w, reverse(1:ndims(B_w)))
    end
    C_w = unsafe_wrap(Array, jl_solver_info.p_C, (jl_solver_info.dim_state_derivatives, jl_solver_info.dim_sensors, jl_solver_info.horizon))
    if jl_solver_info.solver_id == SOLVER_AOC
        C = permutedims(C_w, (2,1,3))
    else
        C = PermutedDimsArray(C_w, reverse(1:ndims(C_w)))
    end
    D_w = unsafe_wrap(Array, jl_solver_info.p_D, (jl_solver_info.nu, jl_solver_info.dim_sensors, jl_solver_info.horizon))
    if jl_solver_info.solver_id == SOLVER_AOC
        D = permutedims(D_w, (2,1,3))
    else
        D = PermutedDimsArray(D_w, reverse(1:ndims(D_w)))
    end
    x0 = unsafe_wrap(Array, jl_solver_info.p_x0, (jl_solver_info.dim_state+jl_solver_info.dim_sensors))
    target_pos_w = unsafe_wrap(Array, jl_solver_info.p_target_pos, (jl_solver_info.dim_target_pos, jl_solver_info.horizon))
    if jl_solver_info.solver_id == SOLVER_AOC
        target_pos = permutedims(target_pos_w, (2,1))
    else
        target_pos = PermutedDimsArray(target_pos_w, reverse(1:ndims(target_pos_w)))
    end
    sensor_offsets = unsafe_wrap(Array, jl_solver_info.p_sensor_offsets, jl_solver_info.n_sensors_offsets)
    sensor_sizes = unsafe_wrap(Array, jl_solver_info.p_sensor_sizes, jl_solver_info.n_sensors_offsets)
    additional_args = unsafe_wrap(Array, jl_solver_info.p_additional_args, jl_solver_info.n_additional_args)
    optimal_actions = unsafe_wrap(Array, jl_solver_info.p_res_plan, (jl_solver_info.nu, Int32(jl_solver_info.horizon-1)))
    optimal_actions = PermutedDimsArray(optimal_actions, reverse(1:ndims(optimal_actions)))
    #save_jlsolver(jl_solver_info)
    if jl_solver_info.solver_id == SOLVER_AOC
        optimize_aoc = jl_solver_info.task_id == TASK_PARTICLE ? optimize_particle_aoc : optimize_particle_track_avoid_aoc
        obj_val = optimize_aoc(weights, urange, jl_solver_info.horizon, jl_solver_info.dim_state, jl_solver_info.dim_sensors, f_vals, f_eval_pts, A, B, C, D, x0, target_pos, sensor_offsets, sensor_sizes, jl_solver_info.nq, jl_solver_info.nv, jl_solver_info.nu, additional_args, optimal_actions)
    else
        Jf = [[A;;;B] ;; [C;;;D]]
        optimize_solver = jl_solver_info.task_id == TASK_PARTICLE ? optimize_particle_solver : optimize_particle_track_avoid_solver
        obj_val = optimize_solver(weights, urange, jl_solver_info.horizon, jl_solver_info.dim_state, jl_solver_info.dim_sensors, f_vals, f_eval_pts, Jf, x0, target_pos, sensor_offsets, sensor_sizes, jl_solver_info.nq, jl_solver_info.nv, jl_solver_info.nu, additional_args, optimal_actions)
    end

    return obj_val
end

# Compute states and sensors as functions of x0 and the actions
function compute_state_coeffs(
    horizon::Integer, n_states::Integer, n_sensors::Integer, 
    f::Matrix{Float64}, f_eval_pts::Matrix{Float64}, 
    A::Array{Float64, 3}, B::Array{Float64, 3}, 
    C, D, x0, nu::Integer, sensor_rows=1:n_sensors
)
    n_cols = 1 + (horizon-1)*nu
    x_coeffs = zeros(Float64, horizon*n_states, n_cols)
    all(row -> 1 <= row <= n_sensors, sensor_rows) || throw(ArgumentError("Invalid sensor row"))
    n_selected = length(sensor_rows)
    r_coeffs = zeros(Float64, horizon*n_selected, n_cols)

    @inbounds begin
        # Initial state
        for j in 1:n_states
            x_coeffs[j, 1] = x0[j]
        end

        for i in 1:horizon
            idx_x = (i-1)*n_states
            idx_r = (i-1)*n_selected
            idx_next = i*n_states

            has_transition = i < horizon
            action_idx = min(i, horizon-1)

            # Nominal values
            if has_transition
                for j in 1:n_states
                    x_coeffs[idx_next + j, 1] = f[i, j]
                end
            end

            for (j, sensor) in enumerate(sensor_rows)
                r_coeffs[idx_r + j, 1] =
                    i == 1 ? x0[n_states + sensor] : f[i-1, n_states + sensor]
            end

            # State and sensor propagation
            for col in 1:(1 + (i-1)*nu)
                for k in 1:n_states
                    val = x_coeffs[idx_x + k, col]

                    if col == 1
                        val -= has_transition ?
                            f_eval_pts[i, k] : f[i-1, k]
                    end

                    if has_transition
                        for j in 1:n_states
                            x_coeffs[idx_next + j, col] += A[j, k, i] * val
                        end
                    end

                    for (j, sensor) in enumerate(sensor_rows)
                        r_coeffs[idx_r + j, col] += C[sensor, k, i] * val
                    end
                end
            end

            # Control contribution
            col_offset = (action_idx-1)*nu + 1

            for k in 1:nu
                u_eval = f_eval_pts[action_idx, n_states + k]

                if has_transition
                    for j in 1:n_states
                        b = B[j, k, i]
                        x_coeffs[idx_next + j, 1] -= b * u_eval
                        x_coeffs[idx_next + j, col_offset + k] = b
                    end
                end

                for (j, sensor) in enumerate(sensor_rows)
                    d = D[sensor, k, i]
                    r_coeffs[idx_r + j, 1] -= d * u_eval
                    r_coeffs[idx_r + j, col_offset + k] += d
                end
            end
        end
    end

    return x_coeffs, r_coeffs
end
