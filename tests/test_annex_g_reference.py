# Copyright 2026 T. C. Raymond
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

"""The bottom oil model against the printed output of the IEEE C57.91-1995 Annex G program (LOADT 1.1).

This model departs from the BASIC in two places (an implicit duct oil solve and a per-stage winding
heat capacity), so agreement is within a tolerance rather than exact. Driven by the example's input
file, the hourly temperatures agree with the printout within 0.06 C and the equivalent aging within 0.02%.
"""

from dataclasses import dataclass

import numpy as np
import pytest

from pythonaar.bottom_oil_model import BottomOilModel
from pythonaar.thermal_model import SimulationResult, Temps

from conftest import annex_g_tfmr

# The load cycle from the example's input file: hours, ambient, PU load (lines 10 to 21)
INPUT_BREAKPOINTS = [
    (0, 30.0, 0.73),
    (1, 29.5, 0.64),
    (6, 28.2, 0.56),
    (7, 29.8, 0.62),
    (10, 35.9, 0.88),
    (13, 39.6, 1.03),
    (14, 40.0, 1.07),
    (15, 40.0, 1.10),
    (16, 39.6, 1.10),
    (18, 36.8, 1.04),
    (21, 32.5, 0.88),
    (24, 30.0, 0.73),
]
TIME_H = [row[0] for row in INPUT_BREAKPOINTS]
AMBIENT_C = [row[1] for row in INPUT_BREAKPOINTS]
LOAD_PU = [row[2] for row in INPUT_BREAKPOINTS]

# Hours, PU load, ambient, hot spot, top oil, top of duct oil, bottom oil, as printed.
# Load and ambient between the breakpoints are LOADT's interpolations, rounded for printing.
ANNEXG_TABLE = [
    (0, 0.730, 30.0, 89.9, 74.1, 69.6, 48.0),
    (1, 0.640, 29.5, 82.7, 69.5, 64.0, 45.0),
    (2, 0.624, 29.2, 77.9, 65.4, 60.5, 42.4),
    (3, 0.608, 29.0, 74.5, 62.5, 58.1, 40.6),
    (4, 0.592, 28.7, 71.9, 60.3, 56.2, 39.3),
    (5, 0.576, 28.5, 69.7, 58.6, 54.6, 38.2),
    (6, 0.560, 28.2, 67.8, 57.2, 53.2, 37.3),
    (7, 0.620, 29.8, 68.7, 56.6, 54.9, 37.7),
    (8, 0.707, 31.8, 73.7, 58.5, 59.3, 39.7),
    (9, 0.793, 33.9, 82.4, 62.7, 65.2, 42.9),
    (10, 0.880, 35.9, 92.3, 68.5, 72.2, 47.1),
    (11, 0.930, 37.1, 100.4, 74.9, 78.4, 51.3),
    (12, 0.980, 38.4, 108.0, 80.9, 84.3, 55.4),
    (13, 1.030, 39.6, 115.7, 86.6, 90.1, 59.5),
    (14, 1.070, 40.0, 122.3, 92.0, 95.3, 63.1),
    (15, 1.100, 40.0, 127.7, 96.6, 99.5, 66.1),
    (16, 1.100, 39.6, 130.0, 99.8, 101.7, 68.0),
    (17, 1.070, 38.2, 128.4, 100.8, 101.1, 68.2),
    (18, 1.040, 36.8, 125.7, 99.6, 98.9, 66.9),
    (19, 0.987, 35.4, 121.0, 96.7, 94.8, 64.6),
    (20, 0.933, 33.9, 115.1, 92.6, 89.8, 61.3),
    (21, 0.880, 32.5, 108.6, 87.9, 84.4, 57.7),
    (22, 0.830, 31.7, 102.1, 83.0, 79.2, 54.3),
    (23, 0.780, 30.8, 95.9, 78.4, 74.3, 51.1),
    (24, 0.730, 30.0, 89.9, 74.1, 69.6, 48.0),
]
# The printed values carry one decimal; this allows for that rounding and the model differences
HOURLY_TOL_C = 0.15


@dataclass
class Cycle:
    model: BottomOilModel
    result: SimulationResult  # The 24 h load cycle, starting from its own end state
    hourly: list[Temps]  # State at each hour, 0 to 24


@pytest.fixture(scope="module")
def cycle() -> Cycle:
    model = BottomOilModel(annex_g_tfmr())
    model.init_model()

    # LOADT (LCAS=1) prints the second of two passes from rated temperatures; for this cycle that pass is
    # already periodic, so repeating until the cycle ends where it began reproduces it
    result = model.run_to_quasi_steady_state(TIME_H, LOAD_PU, AMBIENT_C, 60, tol_C=1e-4)

    # The breakpoints fall on whole hours, so hour-long runs follow the same piecewise-linear cycle
    hours = np.arange(25.0)
    load = np.interp(hours, TIME_H, LOAD_PU)
    ambient = np.interp(hours, TIME_H, AMBIENT_C)
    hourly = [result.final]  # Also the state at 0 h, within tol_C
    for h in range(24):
        hour = model.run_temperaturecalc(hours[h:h + 2], load[h:h + 2], ambient[h:h + 2], 60, hourly[-1])
        hourly.append(hour.final)
    return Cycle(model, result, hourly)


def test_losses_at_rated_load_and_winding_temperature(cycle: Cycle) -> None:
    # Losses at 52,267 kVA corrected to 95 C, as printed (in W)
    assert cycle.model.P_w_kW[0] == pytest.approx(191752.2 / 1000, rel=1e-4)
    assert cycle.model.P_e_kW[0] == 0.0
    assert cycle.model.P_s_kW[0] == pytest.approx(68988.03 / 1000, rel=1e-4)
    assert cycle.model.P_c_kW[0] == pytest.approx(36986.0 / 1000)
    assert cycle.model.P_t_kW[0] == pytest.approx(297726.3 / 1000, rel=1e-4)


def test_printed_load_and_ambient_follow_the_input_breakpoints() -> None:
    hours = [row[0] for row in ANNEXG_TABLE]
    assert np.interp(hours, TIME_H, LOAD_PU) == pytest.approx([row[1] for row in ANNEXG_TABLE], abs=5e-4)
    assert np.interp(hours, TIME_H, AMBIENT_C) == pytest.approx([row[2] for row in ANNEXG_TABLE], abs=0.05)


@pytest.mark.parametrize("row", ANNEXG_TABLE, ids=[f"{row[0]}h" for row in ANNEXG_TABLE])
def test_hourly_temperatures(cycle: Cycle, row: tuple[float, ...]) -> None:
    hour, _, _, T_hs, T_to, T_tdo, T_bo = row
    state = cycle.hourly[int(hour)]
    assert state.T_hs == pytest.approx(T_hs, abs=HOURLY_TOL_C)
    assert state.T_to == pytest.approx(T_to, abs=HOURLY_TOL_C)
    assert state.T_tdo == pytest.approx(T_tdo, abs=HOURLY_TOL_C)
    assert state.T_bo == pytest.approx(T_bo, abs=HOURLY_TOL_C)


def test_maximum_temperatures_and_times(cycle: Cycle) -> None:
    result = cycle.result
    assert result.T_hs_max == pytest.approx(130.0855, abs=0.05)
    assert result.time_T_hs_max == pytest.approx(16.08333, abs=0.02)
    assert result.T_to_max == pytest.approx(100.7999, abs=0.05)
    assert result.time_T_to_max == pytest.approx(16.85, abs=0.02)


def test_final_temperatures(cycle: Cycle) -> None:
    final = cycle.result.final
    assert final.T_hs == pytest.approx(89.9446, abs=0.05)
    assert final.T_w == pytest.approx(73.36386, abs=0.05)
    assert final.T_to == pytest.approx(74.08505, abs=0.05)
    assert final.T_tdo == pytest.approx(69.60123, abs=0.05)
    assert final.T_bo == pytest.approx(48.01001, abs=0.05)


def test_equivalent_aging(cycle: Cycle) -> None:
    assert cycle.result.ASUM == pytest.approx(36.22312, rel=1e-3)
    assert cycle.result.A_eq == pytest.approx(1.509297, rel=1e-3)
