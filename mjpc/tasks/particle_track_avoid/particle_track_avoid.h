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

// Modified for Particle Track-and-Avoid.

#ifndef MJPC_TASKS_PARTICLE_TRACK_AVOID_PARTICLE_H_
#define MJPC_TASKS_PARTICLE_TRACK_AVOID_PARTICLE_H_

#include <memory>
#include <string>
#include <mujoco/mujoco.h>
#include "mjpc/task.h"

namespace mjpc {
class Particle_track_avoid : public Task {
 public:
  std::string Name() const override;
  std::string XmlPath() const override;
  class ResidualFn : public mjpc::BaseResidualFn {
   public:
    explicit ResidualFn(const Particle_track_avoid* task) : mjpc::BaseResidualFn(task) {}
    // -------- Residuals for particle_track_avoid task -------
    //   Number of residuals: 4
    //     Residual (0): position - goal_position
    //     Residual (1): avoidance_distance - abs(position - avoid_position)
    //     Residual (2): velocity
    //     Residual (3): control
    // --------------------------------------------
    void Residual(const mjModel* model, const mjData* data,
                  double* residual) const override;
  };
  Particle_track_avoid() : residual_(this) {}
  void TransitionLocked(mjModel* model, mjData* data) override;

 protected:
  std::unique_ptr<mjpc::ResidualFn> ResidualLocked() const override {
    return std::make_unique<ResidualFn>(this);
  }
  ResidualFn* InternalResidual() override { return &residual_; }

 private:
  ResidualFn residual_;
};

// The same static task.
class Particle_track_avoidFixed : public Task {
 public:
  std::string Name() const override;
  std::string XmlPath() const override;
  class ResidualFn : public mjpc::BaseResidualFn {
   public:
    explicit ResidualFn(const Particle_track_avoidFixed* task)
        : mjpc::BaseResidualFn(task) {}
    // -------- Residuals for particle_track_avoid task -------
    //   Number of residuals: 4
    //     Residual (0): position - goal_position
    //     Residual (1): avoidance_distance - abs(position - avoid_position)
    //     Residual (2): velocity
    //     Residual (3): control
    // --------------------------------------------
    void Residual(const mjModel* model, const mjData* data,
                  double* residual) const override;
  };
  Particle_track_avoidFixed() : residual_(this) {}

 protected:
  std::unique_ptr<mjpc::ResidualFn> ResidualLocked() const override {
    return std::make_unique<ResidualFn>(this);
  }
  ResidualFn* InternalResidual() override { return &residual_; }

 private:
  ResidualFn residual_;
};
}  // namespace mjpc

#endif  // MJPC_TASKS_PARTICLE_TRACK_AVOID_PARTICLE_H_
