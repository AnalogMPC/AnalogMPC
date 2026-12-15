// Copyright 2022 DeepMind Technologies Limited
// Modifications Copyright (c) Microsoft Corporation.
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

// Modified to support the AOC planner.

#ifndef MJPC_PLANNERS_AOC_PLANNER_H_
#define MJPC_PLANNERS_AOC_PLANNER_H_

#include <mujoco/mujoco.h>

#include <atomic>
#include <cstdint>
#include <shared_mutex>
#include <vector>

#include "mjpc/planners/planner.h"
#include "mjpc/planners/model_derivatives.h"
#include "mjpc/planners/AOC/policy.h"
#include "mjpc/planners/AOC/task_info.h"
#include "mjpc/states/state.h"
#include "mjpc/task.h"
#include "mjpc/trajectory.h"


namespace mjpc {

    class AOCPlanner : public Planner {
    
        typedef double (*Func_jl_solver)(JlSolverInfo_t);

    public:
        // constructor
        AOCPlanner() = default;

        // ----- methods ----- //

        // initialize data and settings
        void Initialize(mjModel* model, const Task& task) override;

        // allocate memory
        void Allocate() override;

        // reset memory to zeros
        void Reset(int horizon,
            const double* initial_repeated_action = nullptr) override;

        // set state
        void SetState(const State& state) override;

        // optimize nominal policy by calling an optimizer
        void OptimizePolicy(int horizon, ThreadPool& pool) override;

        // compute trajectory using nominal policy
        void NominalTrajectory(int horizon, ThreadPool& pool) override;

        // set action from policy
        void ActionFromPolicy(double* action, const double* state,
            double time, bool use_previous = false) override;

        // return trajectory with best total return, or nullptr if no planning
        // iteration has completed
        const Trajectory* BestTrajectory() override;  

        // visualize planner-specific traces
        void Traces(mjvScene* scn) override;

        // planner-specific GUI elements
        void GUI(mjUI& ui) override;

        // planner-specific plots
        void Plots(mjvFigure* fig_planner, mjvFigure* fig_timer,
            int planner_shift, int timer_shift, int planning,
            int* shift) override;

        // return number of parameters optimized by planner
        int NumParameters() override { return 0; }

        // ----- members ----- //
        mjModel* model;
        const Task* task;

        // state
        std::vector<double> state;
        double time;
        std::vector<double> mocap;
        std::vector<double> userdata;

        // policy
        AOCPolicy policy;  // (Guarded by mtx_)
        AOCPolicy previous_policy;
        Trajectory trajectory;

        int dim_state;             // state
        int dim_state_derivative;  // state derivative
        int dim_action;            // action
        int dim_sensor;            // output (i.e., all sensors)

        // model derivatives
        ModelDerivatives model_derivative;

        JlTaskInfo jl_task_info;

        mutable std::shared_mutex mtx_;
    
private:
        void InitJuliaSolver();
        bool jl_initialized = false;
        Func_jl_solver jl_solver_func = NULL;
    };

}  // namespace mjpc


#endif //MJPC_PLANNERS_AOC_PLANNER_H_
