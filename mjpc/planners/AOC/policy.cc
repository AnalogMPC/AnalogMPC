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

#include "mjpc/planners/AOC/policy.h"

#include <absl/log/check.h>
#include <absl/types/span.h>
#include <mujoco/mujoco.h>
#include "mjpc/spline/spline.h"
#include "mjpc/task.h"
#include "mjpc/trajectory.h"
#include "mjpc/utilities.h"


namespace mjpc {

    // allocate memory
    void AOCPolicy::Allocate(const mjModel* model, const Task& task,
        int horizon) {
        // model
        this->model = model;

        plan.resize(model->nu * kMaxTrajectoryHorizon);
        times.resize(kMaxTrajectoryHorizon);
        this->horizon = horizon;
    }

    // reset memory to zeros
    void AOCPolicy::Reset(int horizon, const double* initial_repeated_action) {
        this->horizon = horizon;

        if (initial_repeated_action != nullptr) {
            for (int i = 0; i < horizon; i++) {
                mju_copy(plan.data() + i * model->nu, initial_repeated_action, model->nu);
            }
        }
        else {
            std::fill(plan.begin(), plan.begin() + horizon * model->nu, 0.0);
        }

        std::fill(times.begin(), times.begin() + horizon, 0.0);
    }

    // set action from policy
    void AOCPolicy::Action(double* action, const double* state,
        double time) const {
        ZeroInterpolation(action, time, times, plan.data(),
            model->nu, horizon - 1);
    }

}  // namespace mjpc
