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

#include "mjpc/planners/AOC/planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <filesystem>

#include <absl/random/random.h>
#include <mujoco/mujoco.h>
#include "mjpc/array_safety.h"
#include "mjpc/planners/planner.h"
#include "mjpc/planners/AOC/policy.h"
#include "mjpc/spline/spline.h"
#include "mjpc/states/state.h"
#include "mjpc/task.h"
#include "mjpc/threadpool.h"
#include "mjpc/trajectory.h"
#include "mjpc/utilities.h"
#include "mjpc/planners/model_derivatives.h"

#include <julia.h>
#include <stdlib.h>

JULIA_DEFINE_FAST_TLS

namespace mjpc {

    namespace mju = ::mujoco::util_mjpc;

    // initialize data and settings
    void AOCPlanner::Initialize(mjModel* model, const Task& task) {
        // delete mjData instances since model might have changed.
        data_.clear();
        // allocate one mjData for nominal.
        ResizeMjData(model, 1);

        // model
        this->model = model;

        // task
        this->task = &task;

        dim_state = model->nq + model->nv + model->na;  // state dimension
        dim_state_derivative = 2 * model->nv + model->na;    // state derivative dimension
        dim_action = model->nu;           // action dimension
        dim_sensor = model->nsensordata;  // number of sensor values

        jl_task_info.Initialize(model, task);
    }

    // allocate memory
    void AOCPlanner::Allocate() {
        // initial state
        int num_state = model->nq + model->nv + model->na;

        // state
        state.resize(num_state);
        mocap.resize(7 * model->nmocap); //changes at each time step, motion capture device, treated as constants
        userdata.resize(model->nuserdata); //user state variables that change over time

        // policy
        policy.Allocate(model, *task, kMaxTrajectoryHorizon);
        previous_policy.Allocate(model, *task, kMaxTrajectoryHorizon);

        // trajectory and parameters
        trajectory.Initialize(num_state, model->nu, task->num_residual, task->num_trace, kMaxTrajectoryHorizon);
        trajectory.dim_sensor = dim_sensor;
        trajectory.Allocate(kMaxTrajectoryHorizon);

        // model derivatives
        model_derivative.Allocate(dim_state_derivative, dim_action, dim_sensor, kMaxTrajectoryHorizon);

        jl_task_info.Allocate();
    }

    // reset memory to zeros
    void AOCPlanner::Reset(int horizon,
        const double* initial_repeated_action) {
        // state
        std::fill(state.begin(), state.end(), 0.0);
        std::fill(mocap.begin(), mocap.end(), 0.0);
        std::fill(userdata.begin(), userdata.end(), 0.0);

        // model derivatives
        model_derivative.Reset(dim_state_derivative, dim_action, dim_sensor, horizon);

        // policy parameters
        {
            const std::unique_lock<std::shared_mutex> lock(mtx_);
            policy.Reset(horizon, initial_repeated_action);
            previous_policy.Reset(horizon, initial_repeated_action);
        }

        trajectory.Reset(kMaxTrajectoryHorizon);
    }

    // set state
    void AOCPlanner::SetState(const State& state) {
        state.CopyTo(this->state.data(), this->mocap.data(), this->userdata.data(),
            &this->time);
    }


    // optimize nominal policy by calling an optimizer
    void AOCPlanner::OptimizePolicy(int horizon, ThreadPool& pool) {
        {
            if (horizon <= 1) return;
            if (!jl_task_info.SupportsTask()) return;

            if (!jl_initialized) {
                InitJuliaSolver();
            }
            if (!jl_solver_func) return;

            ResizeMjData(model, pool.NumThreads());

            {
                const std::unique_lock<std::shared_mutex> lock(mtx_);
                previous_policy = policy;
            }

            // rollout nominal trajectory
            this->NominalTrajectory(horizon, pool);
            if (trajectory.failure) return;

            // compute model and sensor Jacobians
            mjd_transitionFD(model, data_[0].get(), 1.0e-5, 0, nullptr, nullptr, nullptr,
                model_derivative.D.data() + (horizon - 1) * dim_sensor * dim_action);
            model_derivative.Compute(
                model, data_, trajectory.states.data(), trajectory.actions.data(),
                trajectory.times.data(), dim_state, dim_state_derivative, dim_action,
                dim_sensor, horizon, /*settings.fd_tolerance*/1.0e-5, /*settings.fd_mode*/0, pool,
                /*skip*/0);

            JlSolverInfo_t jl_solver_info{};
            jl_task_info.GetTaskInfo(horizon, model_derivative, trajectory, jl_solver_info);

            // call the Julia solver
            double res_jl = jl_solver_func(jl_solver_info);
            if (!std::isfinite(res_jl)) return;
            // Roll out the candidate before accepting it, so BestTrajectory matches the policy.
            trajectory.RolloutDiscrete([&](double* action, const double*, int t) {
                mju_copy(action, jl_solver_info.res_plan + t * dim_action, dim_action);
            }, task, model, data_[0].get(), state.data(), time, mocap.data(), userdata.data(), horizon);
            if (trajectory.failure) {
                NominalTrajectory(horizon, pool);
                return;
            }

            {
                const std::unique_lock<std::shared_mutex> lock(mtx_);
                mju_copy(policy.plan.data(), jl_solver_info.res_plan, (horizon-1) * model->nu);
                mju_copy(policy.times.data(), trajectory.times.data(), horizon-1);
                policy.horizon = horizon;
            }
        }
    }

    // compute trajectory using nominal policy
    void AOCPlanner::NominalTrajectory(int horizon, ThreadPool& pool) {
        // set policy
        auto nominal_policy = [&cp = policy](
            double* action, const double* state, double time) {
                cp.Action(action, state, time);
            };

        // rollout nominal policy
        trajectory.Rollout(nominal_policy, task, model, data_[0].get(),
            state.data(), time, mocap.data(), userdata.data(),
            horizon);
    }

    // set action from policy
    void AOCPlanner::ActionFromPolicy(double* action, const double* state,
        double time, bool use_previous) {
        const std::shared_lock<std::shared_mutex> lock(mtx_);
        if (use_previous) {
            previous_policy.Action(action, state, time);
        }
        else {
            policy.Action(action, state, time);
        }
    }

    // return trajectory with best total return
    const Trajectory* AOCPlanner::BestTrajectory() { //called from Simulate::RenderLoop
        return &trajectory;
    }

    // visualize planner-specific traces
    void AOCPlanner::Traces(mjvScene* scn) {

    }

    // planner-specific GUI elements
    void AOCPlanner::GUI(mjUI& ui) {

    }

    // planner-specific plots
    void AOCPlanner::Plots(mjvFigure* fig_planner, mjvFigure* fig_timer,
        int planner_shift, int timer_shift, int planning,
        int* shift) {

    }

    // Julia initialization
    void AOCPlanner::InitJuliaSolver() {
        jl_initialized = true;
        if (!jl_is_initialized()) jl_init();
        if (!jl_eval_string("using AOCoptimizer;AOCoptimizer.init()") || jl_exception_occurred()) {
            mju_warning("AOC: Julia package initialization failed.");
            return;
        }
        std::string str = std::string("include(\"") + std::filesystem::absolute(std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path() / "jl_code/solver.jl").string() + std::string("\")");
        std::replace(str.begin(), str.end(), '\\', '/');
        if (!jl_eval_string(str.c_str()) || jl_exception_occurred()) {
            mju_warning("AOC: loading solver.jl failed.");
            return;
        }
        jl_value_t* solver = jl_eval_string("@cfunction(run_solver_c, Float64, (JlSolverInfo,))");
        if (!solver || jl_exception_occurred()) {
            mju_warning("AOC: Julia solver entry point failed.");
            return;
        }
        jl_solver_func = (Func_jl_solver)jl_unbox_voidpointer(solver);
    }

}  // namespace mjpc
