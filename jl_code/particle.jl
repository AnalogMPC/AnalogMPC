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

using Gurobi

# Convert to QUMO
function particle_gen_qumo(
    x_coeffs::Matrix{Float64}, 
    r_coeffs, 
    n_sensors::Integer, 
    sensor_offsets, 
    sensor_sizes::Vector{Int32}, 
    weights::Vector{Float64}, 
    target_pos::Matrix{Float64}, 
    horizon::Integer
)
    n_cols = size(r_coeffs, 2)
    n_sel = horizon * sum(sensor_sizes)
    wr_mat = Matrix{Float64}(undef, n_sel, n_cols)

    # Select sensors, subtract target and apply weights
    row_offset = 0
    @inbounds for s in eachindex(sensor_sizes)
        sz = sensor_sizes[s]
        w = sqrt(weights[s])

        for col in 1:n_cols, i in 1:horizon
            src = (i-1)*n_sensors + sensor_offsets[s]
            dst = row_offset + (i-1)*sz

            for j in 1:sz
                val = r_coeffs[src + j, col]
                if s == 1 && col == 1
                    val -= target_pos[i, j]
                end
                wr_mat[dst + j, col] = w * val
            end
        end

        row_offset += horizon * sz
    end

    # Compute quadratic objective
    obj_coeffs = wr_mat' * wr_mat

    Q = obj_coeffs[2:end, 2:end]
    Q[diagind(Q)] .+= weights[end]
    b = 2 .* obj_coeffs[2:end, 1]

    return Symmetric(Q), b, obj_coeffs[1, 1]
end

# Optimize the QUMO problem using AOC
function optimize_particle_aoc(w, urange, horizon, n_states, n_sensors, f, f_eval_pts, A, B, C, D, x0, target_pos, sensor_offsets, sensor_sizes, nq, nv, nu, additional_args, optimal_actions)
    sensor_rows = [sensor_offsets[s] + j for s in eachindex(sensor_sizes) for j in 1:sensor_sizes[s]]
    offsets = cumsum([0; sensor_sizes[1:end-1]])
    x_coeffs, r_coeffs = compute_state_coeffs(horizon, n_states, n_sensors, f, f_eval_pts, A, B, C, D, x0, nu, sensor_rows)
    Q, b, val = particle_gen_qumo(x_coeffs, r_coeffs, length(sensor_rows), offsets, sensor_sizes, w, target_pos, horizon)

    binary_actions = Bool(additional_args[1])
    n_binary_vars = 0
    if binary_actions
        val += tr(Q)
        Q[diagind(Q)] .= 0
        n_binary_vars = length(b)
    end

    # Digital solver (SCS) and gradient descent require continuous controls.
    # opt_val, opt_vars = run_digital_solver(Q, b)
    # opt_val, opt_vars = run_simple_gradient_descent(Q, b, 1000)
    # opt_val, opt_vars = run_aoc_solver(Q, b, n_binary_vars, 3)
    opt_val, opt_vars = run_aoc_sampler(Q, b, n_binary_vars, 5, 3000)

    opt_val += val
    if !isfinite(opt_val) || !all(isfinite, opt_vars)
        return Inf
    end
    optimal_actions .= reshape(opt_vars, (nu,horizon-1))'
    return opt_val
end

# Optimize the constrained MPC problem using Gurobi
function optimize_particle_solver(w, urange, horizon, n_states, n_sensors, f, f_eval_pts, Jf, x0, target_pos, sensor_offsets, sensor_sizes, nq, nv, nu, additional_args, optimal_actions)
    m = Model(Gurobi.Optimizer)
    set_silent(m)
    binary_actions = Bool(additional_args[1])
    sensor_rows = [n_states + sensor_offsets[s] + j for s in eachindex(sensor_sizes) for j in 1:sensor_sizes[s]]
    @variable(m, x[1:horizon, 1:n_states]) #state variables
    if binary_actions
        @variable(m, u_aux[1:horizon-1, i=1:nu], Bin) #control variables
        @expression(m, u[j=1:horizon-1, i=1:nu], 2 * u_aux[j, i] - 1)
    else
        @variable(m, urange[2*i-1] <= u[1:horizon-1, i=1:nu] <= urange[2*i]) #control variables
    end

    #constraints
    @constraint(m, x[1, 1:n_states] .== x0[1:n_states]) #initial state
    @constraint(m, [i in 1:horizon-1], x[i+1, 1:n_states] .== f[i,1:n_states] + Jf[i,1:n_states,:]*([x[i,1:n_states]; u[i,:]] - f_eval_pts[i,:])) #state transition

    #sensor expressions
    r_ref = [x0[sensor_rows]'; f[:,sensor_rows]]
    xu_ref = [f_eval_pts; [f[end,1:n_states]; f_eval_pts[end,n_states+1:end]]']
    @expression(m, r[i=1:horizon, j=1:length(sensor_rows)], r_ref[i,j] + dot(Jf[i,sensor_rows[j],:], [x[i,:]; u[min(i,horizon-1),:]] - xu_ref[i,:]))

    #objective function
    @objective(m, Min,
        sum(w[1]*(r[i,j]-target_pos[i,j])^2 for i in 1:horizon, j in 1:nq) +
        sum(w[2]*r[i,nq+j]^2 for i in 1:horizon, j in 1:nv) +
        sum(w[3]*u[i,j]^2 for i in 1:horizon-1, j in 1:nu))

    optimize!(m)
    if primal_status(m) != JuMP.MOI.FEASIBLE_POINT
        return Inf
    end
    optimal_actions[:] = value.(u)

    return objective_value(m)
end
