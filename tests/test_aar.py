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

from pythonaar.aar import FtoC, calc_emergency_AAR_at, calc_normal_AAR_at, default_aar_limits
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
