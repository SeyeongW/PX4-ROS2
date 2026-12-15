// Copyright 2026 xogus. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstdint>

namespace jol_sim {
struct SwaySample {
  double offset;
  double velocity;
};

// Stateless seeded waypoints keep the motion independent of update frequency.
inline double SwayWaypoint(std::uint32_t seed, std::uint32_t index) {
  if (index == 0) return 0.;
  std::uint32_t value = seed + index * 0x9e3779b9u;
  value = (value ^ (value >> 16)) * 0x7feb352du;
  value = (value ^ (value >> 15)) * 0x846ca68bu;
  value ^= value >> 16;
  return 2. * static_cast<double>(value) / 4294967295. - 1.;
}

// Validated amplitude >= 0, period > 0, finite simulation time >= 0.
// Quintic interpolation stays inside the endpoint bounds with continuous
// position, velocity and acceleration, including at waypoint changes.
inline SwaySample BalloonSway(double seconds, double amplitude, double period,
                              std::uint32_t seed) {
  if (amplitude == 0. || seconds <= 0.) return {0., 0.};
  const double interval = std::floor(seconds / period);
  const auto index = static_cast<std::uint32_t>(std::fmod(interval, 4294967296.));
  const double u = seconds / period - interval;
  const double a = SwayWaypoint(seed, index);
  const double b = SwayWaypoint(seed, index + 1u);
  const double blend = u * u * u * (10. + u * (-15. + 6. * u));
  const double derivative = 30. * u * u * (1. - u) * (1. - u) / period;
  return {amplitude * (a + (b - a) * blend), amplitude * (b - a) * derivative};
}
}  // namespace jol_sim
