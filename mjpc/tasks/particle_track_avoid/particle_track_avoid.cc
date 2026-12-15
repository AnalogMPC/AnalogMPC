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

#include "mjpc/tasks/particle_track_avoid/particle_track_avoid.h"

#include <string>

#include <mujoco/mujoco.h>
#include "mjpc/utilities.h"

namespace mjpc {

std::string Particle_track_avoid::XmlPath() const {
  return GetModelPath("particle_track_avoid/task_timevarying.xml");
}
std::string Particle_track_avoid::Name() const { return "Particle_track_avoid"; }

// -------- Residuals for particle_track_avoid task -------
//   Number of residuals: 4
//     Residual (0): position - goal_position
//     Residual (1): avoidance_distance - abs(position - avoid_position)
//     Residual (2): velocity
//     Residual (3): control
// --------------------------------------------
namespace {
void ResidualImpl(const mjModel* model, const mjData* data,
                  const double goal[2], double* residual) {
  // ----- residual (0) ----- //
  double* position = SensorByName(model, data, "position");
  mju_sub(residual, position, goal, model->nq);

  // ----- residual (1) ----- //
  double* avoid = SensorByName(model, data, "avoid");
  mju_sub(residual + 2, position, avoid, model->nq);
  const double avoidance_distance = GetNumber<double>(model, "avoidance_distance").value();
  for (int i = 0; i < model->nq; i++) {
    residual[2 + i] = avoidance_distance - mju_abs(residual[2 + i]);
  }

  // ----- residual (2) ----- //
  double* velocity = SensorByName(model, data, "velocity");
  mju_copy(residual + 4, velocity, model->nv);

  // ----- residual (3) ----- //
  mju_copy(residual + 6, data->ctrl, model->nu);
}
}  // namespace

void Particle_track_avoid::ResidualFn::Residual(const mjModel* model, const mjData* data,
                                    double* residual) const {
  const double* goal = SensorByName(model, data, "goal");
  ResidualImpl(model, data, goal, residual);
}

void Particle_track_avoid::TransitionLocked(mjModel* model, mjData* data) {
  // Both targets are static.
}

std::string Particle_track_avoidFixed::XmlPath() const {
  return GetModelPath("particle_track_avoid/task_timevarying.xml");
}
std::string Particle_track_avoidFixed::Name() const { return "Particle_track_avoidFixed"; }

void Particle_track_avoidFixed::ResidualFn::Residual(const mjModel* model,
                                         const mjData* data,
                                         double* residual) const {
  const double* goal = SensorByName(model, data, "goal");
  ResidualImpl(model, data, goal, residual);
}

}  // namespace mjpc
