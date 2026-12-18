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

"""Tests for ambient adjusted rating searches."""

import pytest

from pythonaar.aar import (
    DailyCycle, FtoC, _highest_load, calc_cycle_rating, calc_emergency_AAR_at, calc_normal_AAR_at, default_aar_limits,
)
from pythonaar.bottom_oil_model import BottomOilModel
from pythonaar.seasonal import calc_seasonal_table
from pythonaar.thermal_model import RatingResult, ThermalModel
from pythonaar.top_oil_model import TopOilModel
from pythonaar.transformer import SwitchesOn, Transformer

LIMITS = default_aar_limits()


def ready(model: ThermalModel) -> ThermalModel:
    model.init_model()
    return model


def normal(model: ThermalModel, air_temp_C: float, max_load_PU: float = LIMITS["norm_max_load_PU"]) -> RatingResult:
    return calc_normal_AAR_at(
        model, air_temp_C, LIMITS["norm_max_HS_C"], LIMITS["norm_max_TO_C"], LIMITS["norm_max_LOL_pct"], max_load_PU
    )


def lte(model: ThermalModel, air_temp_C: float, preload: RatingResult) -> RatingResult:
    return calc_emergency_AAR_at(
        model, air_temp_C, preload, LIMITS["LTE_duration_hrs"],
        LIMITS["LTE_max_HS_C"], LIMITS["LTE_max_TO_C"], LIMITS["LTE_max_LOL_pct"], LIMITS["LTE_max_load_PU"],
    )


@pytest.fixture(params=["top", "bottom"])
def model(request: pytest.FixtureRequest, top_oil_tfmr: Transformer, bottom_oil_tfmr: Transformer) -> ThermalModel:
    model = TopOilModel(top_oil_tfmr) if request.param == "top" else BottomOilModel(bottom_oil_tfmr)
    model.init_model()
    return model


def test_ratings_fall_as_air_temp_increases(model: ThermalModel) -> None:
    ratings = [normal(model, t) for t in (0.0, 30.0, 40.0)]
    assert ratings[0].L_MVA > ratings[1].L_MVA > ratings[2].L_MVA
    emergencies = [lte(model, t, r) for t, r in zip((0.0, 30.0, 40.0), ratings)]
    assert emergencies[0].L_MVA > emergencies[1].L_MVA > emergencies[2].L_MVA


def test_emergency_rating_stays_within_limits(model: ThermalModel) -> None:
    preload = normal(model, 30.0)
    rating = lte(model, 30.0, preload)
    assert rating.T_hs <= LIMITS["LTE_max_HS_C"] + 0.01
    assert rating.T_to <= LIMITS["LTE_max_TO_C"] + 0.01
    assert rating.LOL_pct <= LIMITS["LTE_max_LOL_pct"] + 1e-6


def test_load_cap_limits_rating(model: ThermalModel) -> None:
    rating = normal(model, 0.0, max_load_PU=0.5)
    assert rating.limited_by == "PU"
    assert rating.L_MVA == pytest.approx(0.5 * model.tfmr.PU_base)


def test_rating_leaves_fan_switching_as_it_was(model: ThermalModel) -> None:
    normal(model, 30.0)
    assert model.hold_stage is False


def test_negative_load_cap_is_rejected(model: ThermalModel) -> None:
    with pytest.raises(ValueError, match="max_load_PU"):
        normal(model, 30.0, max_load_PU=-1.0)


def test_manual_cooling_rates_in_the_manual_stage(two_stage: Transformer) -> None:
    full_cooling = normal(ready(TopOilModel(two_stage)), 30.0)
    two_stage.switches_on = SwitchesOn.Manual
    two_stage.manual_stage = 1
    fans_off = normal(ready(TopOilModel(two_stage)), 30.0)
    assert fans_off.temps.stage == 0
    assert fans_off.L_MVA < full_cooling.L_MVA


def test_scan_stops_below_a_failing_band_that_bisection_would_skip() -> None:
    def passes(load_MVA: float) -> bool:  # Fails only between 40 and 42 MVA, as when cooling cycles
        return not 40.0 <= load_MVA <= 42.0
    assert _highest_load(passes, 100.0, scan_step_MVA=1.0) == pytest.approx(40.0, abs=1e-3)
    assert _highest_load(passes, 100.0, scan_step_MVA=None) == 100.0


def test_daily_cycle_needs_24_hourly_values() -> None:
    with pytest.raises(ValueError, match="24 finite hourly values"):
        DailyCycle([30.0] * 23, [1.0] * 23)


def test_flat_cycle_rating_after_its_own_steady_state_is_the_normal_rating(model: ThermalModel) -> None:
    rating = normal(model, 30.0)
    preload = DailyCycle.flat(30.0, rating.L_MVA, load_in_MVA=True)
    cycle = calc_cycle_rating(model, preload, DailyCycle.flat(30.0, 1.0), LIMITS["norm_max_HS_C"],
                              LIMITS["norm_max_TO_C"], LIMITS["norm_max_LOL_pct"], LIMITS["norm_max_load_PU"])
    assert cycle.L_MVA == pytest.approx(rating.L_MVA, rel=1e-3)
    assert cycle.limited_by == rating.limited_by


def test_cycle_rating_scales_the_rating_cycle_to_its_peak(top_oil_tfmr: Transformer) -> None:
    model = ready(TopOilModel(top_oil_tfmr))
    preload = DailyCycle.flat(30.0, 0.5)
    peaky = DailyCycle([30.0] * 24, [0.5] * 16 + [1.0] * 4 + [0.5] * 4)
    flat = calc_cycle_rating(model, preload, DailyCycle.flat(30.0, 1.0), 120.0, 105.0, 0.1, 2.0)
    peak = calc_cycle_rating(model, preload, peaky, 120.0, 105.0, 0.1, 2.0)
    assert peak.L_MVA > flat.L_MVA  # A 4 h peak can go higher than a load held all day
    assert peak.scale == pytest.approx(peak.L_MVA / top_oil_tfmr.PU_base)
    assert max(row.L for row in peak.simulation.rows) * top_oil_tfmr.MVA_base[0] == pytest.approx(peak.L_MVA, rel=1e-6)


def test_seasonal_table_has_each_seasons_rating_in_order(top_oil_tfmr: Transformer) -> None:
    model = TopOilModel(top_oil_tfmr)
    grid_C, ratings_MVA, limited_by = calc_seasonal_table(model, [("Summer", 95.0), ("Winter", 32.0)], LIMITS)
    assert grid_C == pytest.approx([FtoC(95.0), FtoC(32.0)])
    assert ratings_MVA.shape == (2, 3) and len(limited_by) == 2
    assert ratings_MVA[0, 0] == pytest.approx(normal(model, FtoC(95.0)).L_MVA)
    assert ratings_MVA[1, 0] > ratings_MVA[0, 0]


def test_seasonal_table_needs_a_season(top_oil_tfmr: Transformer) -> None:
    with pytest.raises(ValueError, match="season"):
        calc_seasonal_table(TopOilModel(top_oil_tfmr), [], LIMITS)
