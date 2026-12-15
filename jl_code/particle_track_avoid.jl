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

# Position bounds match the particle's inherited joint limits.
const TRACK_AVOID_WALL_POS = 0.29
const TRACK_AVOID_WALL_PENALTY = 0.1

# Convert to QUMO
# AOC variables are ordered [avoidance signs; controls; wall slack].
# Signs are binary (-1/+1); controls and wall slack are in [-1,1].
function particle_track_avoid_gen_qumo(r_coeffs, sensor_sizes, weights, target_pos, horizon, avoidance_distance, wall_pos, wall_penalty)
    nq, nv = sensor_sizes
    n_selected = nq + nv
    position_rows = [(i-1)*n_selected + j for i in 1:horizon for j in 1:nq]
    velocity_rows = [(i-1)*n_selected + nq + j for i in 1:horizon for j in 1:nv]
    p0 = r_coeffs[position_rows, 1]
    P = r_coeffs[position_rows, 2:end]
    v0 = r_coeffs[velocity_rows, 1]
    V = r_coeffs[velocity_rows, 2:end]
    green = vec(permutedims(target_pos[:, 1:nq], (2,1)))
    red = vec(permutedims(target_pos[:, nq+1:2*nq], (2,1)))
    e = p0 - green
    d = p0 - red

    n_signs = length(p0)
    n_controls = size(P, 2)
    signs = 1:n_signs
    controls = n_signs+1:n_signs+n_controls
    walls = n_signs+n_controls+1:2*n_signs+n_controls
    Q = zeros(Float64, 2*n_signs+n_controls, 2*n_signs+n_controls)
    b = zeros(Float64, size(Q, 1))

    # Tracking, avoidance, velocity and control costs.
    Q[controls, controls] = (weights[1] + weights[2]) * (P' * P) + weights[3] * (V' * V)
    for j in controls
        Q[j,j] += weights[4]
    end
    Q[signs, controls] = -weights[2] * avoidance_distance * P
    Q[controls, signs] = Q[signs, controls]'
    b[signs] = -2 * weights[2] * avoidance_distance * d
    b[controls] = 2 * (weights[1] * (P' * e) + weights[2] * (P' * d) + weights[3] * (V' * v0))
    val = weights[1] * dot(e,e) + weights[2] * (n_signs * avoidance_distance^2 + dot(d,d)) + weights[3] * dot(v0,v0)

    # Wall penalty
    Q[controls, controls] += wall_penalty * (P' * P)
    Q[controls, walls] = -wall_penalty * wall_pos * P'
    Q[walls, controls] = Q[controls, walls]'
    for j in walls
        Q[j,j] = wall_penalty * wall_pos^2
    end
    b[controls] += 2 * wall_penalty * (P' * p0)
    b[walls] = -2 * wall_penalty * wall_pos * p0
    val += wall_penalty * dot(p0,p0)

    return Symmetric(Q), b, val, n_signs
end

# Optimize the QUMO problem using AOC
function optimize_particle_track_avoid_aoc(w, urange, horizon, n_states, n_sensors, f, f_eval_pts, A, B, C, D, x0, target_pos, sensor_offsets, sensor_sizes, nq, nv, nu, additional_args, optimal_actions)
    sensor_rows = [sensor_offsets[s] + j for s in eachindex(sensor_sizes) for j in 1:sensor_sizes[s]]
    _, r_coeffs = compute_state_coeffs(horizon, n_states, n_sensors, f, f_eval_pts, A, B, C, D, x0, nu, sensor_rows)
    avoidance_distance = additional_args[2]
    Q, b, val, n_signs = particle_track_avoid_gen_qumo(r_coeffs, sensor_sizes, w, target_pos, horizon, avoidance_distance, TRACK_AVOID_WALL_POS, TRACK_AVOID_WALL_PENALTY)

    n_controls = nu * (horizon-1)
    controls = n_signs+1:n_signs+n_controls
    n_binary_vars = n_signs
    if Bool(additional_args[1])
        # Binary controls are also -1/+1 and follow the avoidance signs.
        for j in controls
            val += Q[j,j]
            Q[j,j] = 0
        end
        n_binary_vars += n_controls
    end

    # opt_val, opt_vars = run_aoc_solver(Q, b, n_binary_vars, 10)
    opt_val, opt_vars = run_aoc_sampler(Q, b, n_binary_vars, 5, 3000)

    opt_val += val
    if !isfinite(opt_val) || !all(isfinite, opt_vars)
        return Inf
    end
    optimal_actions .= reshape(opt_vars[controls], (nu,horizon-1))'
    return opt_val
end

# Optimize the constrained MPC problem using Gurobi. Exact absolute-value and wall constraints at every sensor node.
function optimize_particle_track_avoid_solver(w, urange, horizon, n_states, n_sensors, f, f_eval_pts, Jf, x0, target_pos, sensor_offsets, sensor_sizes, nq, nv, nu, additional_args, optimal_actions)
    m = Model(Gurobi.Optimizer)
    set_silent(m)
    binary_actions = Bool(additional_args[1])
    avoidance_distance = additional_args[2]
    wall_pos = TRACK_AVOID_WALL_POS
    sensor_rows = [n_states + sensor_offsets[s] + j for s in eachindex(sensor_sizes) for j in 1:sensor_sizes[s]]
    @variable(m, x[1:horizon, 1:n_states])
    if binary_actions
        @variable(m, u_aux[1:horizon-1, i=1:nu], Bin)
        @expression(m, u[j=1:horizon-1, i=1:nu], 2 * u_aux[j, i] - 1)
    else
        @variable(m, urange[2*i-1] <= u[1:horizon-1, i=1:nu] <= urange[2*i])
    end

    #constraints
    @constraint(m, x[1, 1:n_states] .== x0[1:n_states])
    @constraint(m, [i in 1:horizon-1], x[i+1, 1:n_states] .== f[i,1:n_states] + Jf[i,1:n_states,:]*([x[i,1:n_states]; u[i,:]] - f_eval_pts[i,:]))
    
    #sensor expressions
    r_ref = [x0[sensor_rows]'; f[:,sensor_rows]]
    xu_ref = [f_eval_pts; [f[end,1:n_states]; f_eval_pts[end,n_states+1:end]]']
    @expression(m, r[i=1:horizon, j=1:length(sensor_rows)], r_ref[i,j] + dot(Jf[i,sensor_rows[j],:], [x[i,:]; u[min(i,horizon-1),:]] - xu_ref[i,:]))

    @constraint(m, [i in 1:horizon, j in 1:nq], -wall_pos <= r[i,j] <= wall_pos)
    @expression(m, d[i=1:horizon, j=1:nq], r[i,j] - target_pos[i,nq+j])
    @variable(m, distance[1:horizon, 1:nq] >= 0)
    @variable(m, sign[1:horizon, 1:nq], Bin)
    
    big_M = 2 .* (wall_pos .+ abs.(target_pos[:, nq+1:2*nq]))
    @constraint(m, [i in 1:horizon, j in 1:nq], distance[i,j] >= d[i,j])
    @constraint(m, [i in 1:horizon, j in 1:nq], distance[i,j] >= -d[i,j])
    @constraint(m, [i in 1:horizon, j in 1:nq], distance[i,j] <= d[i,j] + big_M[i,j]*(1-sign[i,j]))
    @constraint(m, [i in 1:horizon, j in 1:nq], distance[i,j] <= -d[i,j] + big_M[i,j]*sign[i,j])

    @objective(m, Min,
        sum(w[1]*(r[i,j]-target_pos[i,j])^2 + w[2]*(avoidance_distance-distance[i,j])^2 for i in 1:horizon, j in 1:nq) +
        sum(w[3]*r[i,nq+j]^2 for i in 1:horizon, j in 1:nv) +
        sum(w[4]*u[i,j]^2 for i in 1:horizon-1, j in 1:nu))

    optimize!(m)
    if primal_status(m) != JuMP.MOI.FEASIBLE_POINT
        return Inf
    end
    optimal_actions .= value.(u)
    return objective_value(m)
end
