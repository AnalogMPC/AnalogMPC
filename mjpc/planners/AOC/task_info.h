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

#ifndef MJPC_PLANNERS_AOC_TASK_INFO_H_
#define MJPC_PLANNERS_AOC_TASK_INFO_H_

#include "mjpc/task.h"
#include "mjpc/planners/model_derivatives.h"
#include "mjpc/trajectory.h"

namespace mjpc {

    typedef struct {
        const double* weights;
        const double* controls_range;
        const double* f_vals;
        const double* f_eval_pts;
        const double* A;
        const double* B;
        const double* C;
        const double* D;
        const double* x0;
        const double* target_pos;
        const int32_t* sensor_offsets;
        const int32_t* sensor_sizes;
        const double* additional_args;
        double* res_plan;
        int32_t num_weights;
        int32_t horizon;
        int32_t dim_state_derivative;
        int32_t dim_state;
        int32_t dim_sensor;
        int32_t dim_target_pos;
        int32_t n_sensor_offsets;
        int32_t nq;
        int32_t nv;
        int32_t nu;
        int32_t n_additional_args;
        int32_t solver_id;
        int32_t task_id;
    } JlSolverInfo_t;

    enum TaskId {
        Particle,
        Particle_track_avoid,
        TaskId_num
    };

    enum SolverId {
        Solver_Digital,
        Solver_AOC,
        SolverId_num
    };

    class JlTaskInfo {
    public:
        static const int kMaxSensorsInObjective = 16;
        static const int kMaxAdditionlArgs = 8;

        // constructor
        JlTaskInfo() = default;

        // destructor
        ~JlTaskInfo() = default;

        void Initialize(const mjModel* model, const Task& task);

        void Allocate();

        bool SupportsTask() const { return task_id == Particle || task_id == Particle_track_avoid; }

        // ----- methods ----- //
        void GetTaskInfo(int horizon, const ModelDerivatives& model_derivative, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info);

    private:
        int GetTaskId();
        void GetParticleTaskInfo(int horizon, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info);
        void GetParticleTrackAvoidTaskInfo(int horizon, const Trajectory& trajectory, JlSolverInfo_t& jl_solver_info);
        int GetTargetPosDim();

        const mjModel* model;
        const Task* task;
        int task_id;
        int dim_state;
        int dim_state_derivative;
        int32_t sensor_offsets[kMaxSensorsInObjective];
        int32_t sensor_sizes[kMaxSensorsInObjective];
        double additional_args[kMaxAdditionlArgs];
        std::vector<double> f_vals;
        std::vector<double> f_eval_pts;
        std::vector<double> x0;
        std::vector<double> target_pos;
        std::vector<double> res_plan;
    };

}  // namespace mjpc

#endif  // MJPC_PLANNERS_AOC_TASK_INFO_H_
