// Copyright (c) Microsoft Corporation.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.


#include "mjpc/planners/AOC/task_info.h"
#include "mjpc/trajectory.h"
#include "mjpc/utilities.h"

namespace mjpc {

    void JlTaskInfo::Initialize(const mjModel* model, const Task& task) {
        this->model = model;
        this->task = &task;
        task_id = GetTaskId();
        dim_state = model->nq + model->nv + model->na;
        dim_state_derivative = 2 * model->nv + model->na;
    }

    void JlTaskInfo::Allocate() {
        f_vals.resize(kMaxTrajectoryHorizon * (dim_state_derivative + model->nsensordata));
        f_eval_pts.resize(kMaxTrajectoryHorizon * (dim_state_derivative + model->nu));
        x0.resize(dim_state + model->nsensordata);
        target_pos.resize(kMaxTrajectoryHorizon * GetTargetPosDim());
        res_plan.resize(model->nu * kMaxTrajectoryHorizon);
    }

	void JlTaskInfo::GetTaskInfo(int horizon, const ModelDerivatives& model_derivative, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info) {

        for (int i = 0; i < horizon-1; i++) {
            mju_copy(f_vals.data() + i * (dim_state + model->nsensordata), trajectory.states.data() + (i + 1) * dim_state, dim_state);
            mju_copy(f_vals.data() + i * (dim_state + model->nsensordata) + dim_state, trajectory.sensors.data() + (i + 1) * model->nsensordata, model->nsensordata);
            mju_copy(f_eval_pts.data() + i * (dim_state + model->nu), trajectory.states.data() + i * dim_state, dim_state);
            mju_copy(f_eval_pts.data() + i * (dim_state + model->nu) + dim_state, trajectory.actions.data() + i * model->nu, model->nu);
        }

        // Initial state and sensor values from the nominal trajectory.
        mju_copy(x0.data(), trajectory.states.data(), dim_state);
        mju_copy(x0.data() + dim_state, trajectory.sensors.data(), model->nsensordata);

        jl_solver_info.weights = task->weight.data();
        jl_solver_info.controls_range = model->actuator_ctrlrange;
        jl_solver_info.f_vals = f_vals.data();
        jl_solver_info.f_eval_pts = f_eval_pts.data();
        jl_solver_info.A = model_derivative.A.data();
        jl_solver_info.B = model_derivative.B.data();
        jl_solver_info.C = model_derivative.C.data();
        jl_solver_info.D = model_derivative.D.data();
        jl_solver_info.x0 = x0.data();
        jl_solver_info.target_pos = target_pos.data();
        jl_solver_info.sensor_offsets = sensor_offsets;
        jl_solver_info.sensor_sizes = sensor_sizes;
        jl_solver_info.additional_args = additional_args;
        jl_solver_info.res_plan = res_plan.data();

        jl_solver_info.num_weights = task->num_term;
        jl_solver_info.horizon = horizon;
        jl_solver_info.dim_state_derivative = dim_state_derivative;
        jl_solver_info.dim_state = dim_state;
        jl_solver_info.dim_sensor = model->nsensordata;
        jl_solver_info.dim_target_pos = GetTargetPosDim();
        jl_solver_info.n_sensor_offsets = -1;
        jl_solver_info.nq = model->nq;
        jl_solver_info.nv = model->nv;
        jl_solver_info.nu = model->nu;
        jl_solver_info.n_additional_args = 0;
        jl_solver_info.solver_id = Solver_AOC;
        jl_solver_info.task_id = task_id;
        
        if (task_id == Particle) {
            GetParticleTaskInfo(horizon, trajectory, jl_solver_info);
        }
        else if (task_id == Particle_track_avoid) {
            GetParticleTrackAvoidTaskInfo(horizon, trajectory, jl_solver_info);
        }
	}

    void JlTaskInfo::GetParticleTaskInfo(int horizon, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info) {
        sensor_offsets[0] = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "position")];
        sensor_sizes[0] = model->nq;
        sensor_offsets[1] = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "velocity")];
        sensor_sizes[1] = model->nv;
        jl_solver_info.n_sensor_offsets = 2;
        for (int i = 0; i < horizon; i++) {
            target_pos[0 + i * 2] = 0.25 * mju_sin(trajectory.times[i]);
            target_pos[1 + i * 2] = 0.25 * mju_cos(trajectory.times[i] / mjPI);
        }
        additional_args[0] = 0; //0: Continuous actions, 1: Binary actions
        jl_solver_info.n_additional_args = 1;
    }

    void JlTaskInfo::GetParticleTrackAvoidTaskInfo(int horizon, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info) {
        sensor_offsets[0] = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "position")];
        sensor_sizes[0] = model->nq;
        sensor_offsets[1] = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "velocity")];
        sensor_sizes[1] = model->nv;
        jl_solver_info.n_sensor_offsets = 2;
        const int goal_offset = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "goal")];
        const int avoid_offset = model->sensor_adr[mj_name2id(model, mjOBJ_SENSOR, "avoid")];
        for (int i = 0; i < horizon; i++) {
            const double* sensors = trajectory.sensors.data() + i * model->nsensordata;
            mju_copy(target_pos.data() + i * 2 * model->nq, sensors + goal_offset, model->nq);
            mju_copy(target_pos.data() + i * 2 * model->nq + model->nq, sensors + avoid_offset, model->nq);
        }
        additional_args[0] = 0; // Continuous actions
        additional_args[1] = GetNumber<double>(model, "avoidance_distance").value();
        jl_solver_info.n_additional_args = 2;
    }

    int JlTaskInfo::GetTaskId() {
        int task_id = TaskId_num;
        if (task->Name() == "Particle") task_id = Particle;
        else if (task->Name() == "Particle_track_avoid") task_id = Particle_track_avoid;
        
        return task_id;
    }

    int JlTaskInfo::GetTargetPosDim() {
        if (task_id == Particle)
            return model->nq;
        else if (task_id == Particle_track_avoid)
            return 2 * model->nq;
        else
            return 0;
    }

}  // namespace mjpc
