"""Compile the actual C++ motion helper and check geometry without Gazebo."""
from pathlib import Path
import subprocess


def test_cpp_sway_is_bounded_repeatable_smooth_and_has_correct_velocity(tmp_path):
    source = tmp_path / 'sway_test.cpp'
    source.write_text(r'''
#include "balloon_sway.hpp"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <initializer_list>
int main() {
  using jol_sim::BalloonSway;
  for (unsigned seed : {0u, 42u, 123u, 4294967295u}) {
    for (int i = 0; i <= 6000; ++i) {
      const double t = i * .01;
      const auto sample = BalloonSway(t, .5, 3., seed);
      assert(std::abs(sample.offset) <= .5 + 1e-12);
      assert(std::abs(sample.velocity) <= .625 + 1e-12);
      const auto again = BalloonSway(t, .5, 3., seed);
      assert(sample.offset == again.offset && sample.velocity == again.velocity);
      if (t > 0.) {
        const auto left = BalloonSway(t - 1e-5, .5, 3., seed);
        const auto right = BalloonSway(t + 1e-5, .5, 3., seed);
        assert(std::abs((right.offset-left.offset)/2e-5-sample.velocity) < 1e-7);
      }
      assert(BalloonSway(t, 0., 3., seed).offset == 0.);
    }
    for (int knot = 0; knot <= 20; ++knot) {
      const double t = knot * 3.;
      assert(std::abs(BalloonSway(t, .5, 3., seed).velocity) < 1e-12);
      const auto left = BalloonSway(std::max(0., t-1e-4), .5, 3., seed);
      const auto right = BalloonSway(t+1e-4, .5, 3., seed);
      assert(std::abs(left.offset-right.offset) < 1e-10);
      assert(std::abs(left.velocity-right.velocity) < 1e-7);
    }
  }
  assert(BalloonSway(0., .5, 3., 42).offset == 0.);
  assert(BalloonSway(1., .5, 3., 42).offset != BalloonSway(1., .5, 3., 43).offset);
}
''')
    include = Path(__file__).resolve().parents[2] / 'support/jol_sim/src'
    binary = tmp_path / 'sway_test'
    subprocess.run(['c++', '-std=c++17', '-O2', '-I', str(include), str(source), '-o', str(binary)],
                   check=True, capture_output=True, text=True, timeout=20)
    subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=10)
