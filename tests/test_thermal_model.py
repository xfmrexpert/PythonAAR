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

"""Behaviour shared by the thermal models: runs, steady states, cooling stages and optional inputs."""

import copy
import warnings

import pytest

from pythonaar.bottom_oil_model import BottomOilModel
from pythonaar.models import make_model
from pythonaar.thermal_model import CoolingCycleError, Temps, ThermalModel
from pythonaar.top_oil_model import TopOilModel
from pythonaar.transformer import ModelType, SwitchesOn, TopOilMethod, Transformer

# 24 h at 0.8 PU with 1.3 PU from 12 to 16 h, the README quick start
QUICK_START = ([0, 12, 12, 16, 16, 24], [0.8, 0.8, 1.3, 1.3, 0.8, 0.8], [30.0] * 6)


def ready(model: ThermalModel) -> ThermalModel:
    model.init_model()
    return model


@pytest.fixture(params=["top", "bottom"])
def model(request: pytest.FixtureRequest, top_oil_tfmr: Transformer, bottom_oil_tfmr: Transformer) -> ThermalModel:
    if request.param == "top":
        return ready(TopOilModel(top_oil_tfmr))
    return ready(BottomOilModel(bottom_oil_tfmr))


def test_make_model_follows_model_type(top_oil_tfmr: Transformer, bottom_oil_tfmr: Transformer) -> None:
    assert type(make_model(top_oil_tfmr)) is TopOilModel
    assert type(make_model(bottom_oil_tfmr)) is BottomOilModel


def test_top_oil_quick_start(top_oil_tfmr: Transformer) -> None:
    # Regression values from this implementation, not from a published reference
    top_oil_tfmr.top_oil_method = TopOilMethod.Guide1995
    result = ready(TopOilModel(top_oil_tfmr)).run_temperaturecalc(*QUICK_START, 15)
    assert result.T_hs_max == pytest.approx(145.84, abs=0.01)
    assert result.time_T_hs_max == pytest.approx(16.0)
    assert result.T_to_max == pytest.approx(107.80, abs=0.01)
    assert result.LOL_pct == pytest.approx(0.03119, abs=1e-5)
    assert result.rows[-1].time == pytest.approx(24.0)
    assert result.rows[-1].ASUM == pytest.approx(result.ASUM)


def test_top_oil_settles_at_rated_temperatures(top_oil_tfmr: Transformer) -> None:
    state = ready(TopOilModel(top_oil_tfmr)).run_to_steady_state(30.0, 1.0)
    assert state.T_to == pytest.approx(85.0, abs=0.02)
    assert state.T_hs == pytest.approx(110.0, abs=0.02)


def test_negative_load_runs_as_positive(model: ThermalModel) -> None:
    times, loads, ambient = QUICK_START
    forward = model.run_temperaturecalc(times, loads, ambient, 60)
    reverse = model.run_temperaturecalc(times, [-L for L in loads], ambient, 60)
    assert reverse.T_hs_max == forward.T_hs_max
    assert reverse.ASUM == forward.ASUM


def test_time_axis_can_start_anywhere(model: ThermalModel) -> None:
    times, loads, ambient = QUICK_START
    base = model.run_temperaturecalc(times, loads, ambient, 60)
    shifted = model.run_temperaturecalc([t + 100 for t in times], loads, ambient, 60)
    assert shifted.T_hs_max == pytest.approx(base.T_hs_max)
    assert shifted.time_T_hs_max == pytest.approx(base.time_T_hs_max + 100)
    assert shifted.ASUM == pytest.approx(base.ASUM)
    assert [row.time for row in shifted.rows] == pytest.approx([row.time + 100 for row in base.rows])


def test_run_ends_on_last_time_when_print_interval_does_not_divide_it(model: ThermalModel) -> None:
    result = model.run_temperaturecalc([0, 1.1], [1.0, 1.0], [30.0, 30.0], 7)
    assert result.final.time == pytest.approx(1.1)
    assert all(b.time > a.time for a, b in zip(result.rows, result.rows[1:]))


@pytest.mark.parametrize(
    "times, loads, ambient, dt_print, message",
    [
        ([0], [1.0], [30.0], 60, "at least 2 points"),
        ([0, 1], [1.0], [30.0, 30.0], 60, "same length"),
        ([0, 2, 1], [1.0] * 3, [30.0] * 3, 60, "non-decreasing"),
        ([1, 1], [1.0] * 2, [30.0] * 2, 60, "positive duration"),
        ([0, 1], [1.0] * 2, [30.0] * 2, 0, "DT_Print"),
    ],
)
def test_run_rejects_bad_inputs(model: ThermalModel, times, loads, ambient, dt_print, message) -> None:
    with pytest.raises(ValueError, match=message):
        model.run_temperaturecalc(times, loads, ambient, dt_print)


def test_run_rejects_initial_state_in_missing_stage(model: ThermalModel) -> None:
    with pytest.raises(ValueError, match="Cooling stage 1"):
        model.run_temperaturecalc([0, 1], [1.0, 1.0], [30.0, 30.0], 60, Temps(stage=1))


def test_quasi_steady_state_cycle_ends_where_it_starts(model: ThermalModel) -> None:
    result = model.run_to_quasi_steady_state(*QUICK_START, 60, tol_C=1e-3)
    again = model.run_temperaturecalc(*QUICK_START, 60, result.final)
    assert again.final.T_hs == pytest.approx(result.final.T_hs, abs=1e-3)
    assert again.T_hs_max == pytest.approx(result.T_hs_max, abs=1e-3)


def test_quasi_steady_state_reports_an_unsettled_cycle(model: ThermalModel) -> None:
    with pytest.raises(RuntimeError, match="Did not reach quasi-steady-state"):
        model.run_to_quasi_steady_state(*QUICK_START, 60, max_cycles=1)


def test_quasi_steady_state_settles_when_cooling_cycles_out_of_step_with_the_day(two_stage: Transformer) -> None:
    # Fans on top oil at a load where they cycle every 15 h, so no day ends where it started
    two_stage.switches_on = SwitchesOn.TopOil
    two_stage.switch_up[0], two_stage.switch_down[1] = 65.0, 55.0
    model = ready(TopOilModel(two_stage))
    day = ([0, 24], [1.3, 1.3], [-10.0, -10.0])
    result = model.run_to_quasi_steady_state(*day, 60, model.rated_start(-10.0, 0))
    again = model.run_temperaturecalc(*day, 60, result.final)
    assert again.T_hs_max == pytest.approx(result.T_hs_max, abs=0.1)
    assert again.T_to_max == pytest.approx(result.T_to_max, abs=0.1)


def test_entered_tau_to_overrides_the_calculated_one(top_oil_tfmr: Transformer) -> None:
    calculated = ready(TopOilModel(top_oil_tfmr))
    assert calculated.Tau_to[0] > 0

    top_oil_tfmr.Tau_to[0] = calculated.Tau_to[0]
    same = ready(TopOilModel(top_oil_tfmr))
    assert same.run_temperaturecalc(*QUICK_START, 60).T_hs_max == pytest.approx(
        calculated.run_temperaturecalc(*QUICK_START, 60).T_hs_max
    )

    top_oil_tfmr.Tau_to[0] = 2 * calculated.Tau_to[0]
    slower = ready(TopOilModel(top_oil_tfmr))
    assert slower.Tau_to[0] == 2 * calculated.Tau_to[0]
    assert slower.run_temperaturecalc(*QUICK_START, 60).T_to_max < calculated.run_temperaturecalc(*QUICK_START, 60).T_to_max


@pytest.mark.parametrize("blank", [None, 0.0])
def test_blank_exponents_take_cooling_type_defaults(top_oil_tfmr: Transformer, blank) -> None:
    top_oil_tfmr.n[0] = blank
    top_oil_tfmr.m[0] = blank
    model = ready(TopOilModel(top_oil_tfmr))
    assert (model.n[0], model.m[0]) == (0.9, 0.8)  # ONAF

    top_oil_tfmr.n[0] = 1.0
    top_oil_tfmr.m[0] = 1.0
    entered = ready(TopOilModel(top_oil_tfmr))
    assert (entered.n[0], entered.m[0]) == (1.0, 1.0)
    # Exponents only matter away from rated load
    assert entered.run_to_steady_state(30.0, 1.2).T_hs != pytest.approx(model.run_to_steady_state(30.0, 1.2).T_hs)


def test_fans_switch_on_and_off_with_hot_spot(two_stage: Transformer) -> None:
    model = ready(TopOilModel(two_stage))
    assert model.run_to_steady_state(30.0, 0.85).stage == 0  # Settles under the 100 C switch point
    assert model.run_to_steady_state(30.0, 1.4).stage == 1


def test_cooling_cycle_is_reported(two_stage: Transformer) -> None:
    model = ready(TopOilModel(two_stage))
    with pytest.raises(CoolingCycleError) as error:
        model.run_to_steady_state(30.0, 1.1)
    cycle = error.value
    assert cycle.stages == [0, 1]
    assert cycle.period_h > 0
    assert cycle.T_hs_min < 90.5 and cycle.T_hs_max > 100.0

    peak = model.run_to_steady_state(30.0, 1.1, return_cycle_peak=True)
    assert peak.T_hs == pytest.approx(cycle.T_hs_max)


def test_guide2025_hot_spot_trails_rising_top_oil(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.top_oil_method = TopOilMethod.Guide2025
    model = ready(TopOilModel(top_oil_tfmr))
    result = model.run_temperaturecalc([0, 3], [1.3, 1.3], [30.0, 30.0], 1, model.rated_start(30.0))
    last, before = result.rows[-1], result.rows[-2]
    top_oil_rate = (last.T_to - before.T_to) / ((last.time - before.time) * 60)  # C per minute
    ultimate_gradient = (80.0 - 55.0) * 1.3 ** (2 * 0.8)  # ONAF, m = 0.8
    # Once the winding has caught up, it trails the rising oil by its time constant
    assert top_oil_rate > 0.05
    assert last.T_hs - last.T_to == pytest.approx(ultimate_gradient - top_oil_rate * 5.0, abs=0.02)


def test_guide2025_top_oil_lags_ambient_step(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.top_oil_method = TopOilMethod.Guide1995
    clause7 = ready(TopOilModel(top_oil_tfmr))
    guide_tfmr = copy.deepcopy(top_oil_tfmr)
    guide_tfmr.top_oil_method = TopOilMethod.Guide2025
    guide = ready(TopOilModel(guide_tfmr))
    start = clause7.run_to_steady_state(30.0, 1.0)
    step = ([0, 0, 0.1], [1.0] * 3, [30.0, 40.0, 40.0])
    assert clause7.run_temperaturecalc(*step, 6, start).final.T_to == pytest.approx(start.T_to + 10.0, abs=0.01)
    assert guide.run_temperaturecalc(*step, 6, start).final.T_to < start.T_to + 1.0
    # Both methods reach the same steady state
    assert guide.run_to_steady_state(40.0, 1.0, start).T_hs == pytest.approx(
        clause7.run_to_steady_state(40.0, 1.0, start).T_hs, abs=0.05)


def test_guide2025_top_oil_matches_clause7_when_n_is_1(top_oil_tfmr: Transformer) -> None:
    # With n = 1 Clause 7's corrected time constant is the rated one, and Equation (48) is its exact solution
    top_oil_tfmr.n[0] = 1.0
    top_oil_tfmr.top_oil_method = TopOilMethod.Guide1995
    clause7 = ready(TopOilModel(top_oil_tfmr))
    guide_tfmr = copy.deepcopy(top_oil_tfmr)
    guide_tfmr.top_oil_method = TopOilMethod.Guide2025
    guide = ready(TopOilModel(guide_tfmr))
    expected = [row.T_to for row in clause7.run_temperaturecalc(*QUICK_START, 60).rows]
    assert [row.T_to for row in guide.run_temperaturecalc(*QUICK_START, 60).rows] == pytest.approx(expected, abs=1e-5)


def test_held_stage_settles_instead_of_cycling(two_stage: Transformer) -> None:
    model = ready(TopOilModel(two_stage))
    model.hold_stage = True
    state = model.run_to_steady_state(30.0, 1.1, initial=model.rated_start(30.0, 1))
    assert state.stage == 1


def test_blank_switch_points_fall_back_to_the_defaults(two_stage: Transformer) -> None:
    two_stage.switch_up[0] = None
    two_stage.switch_down[1] = None
    with pytest.warns(UserWarning, match="no cooling switch points given"):
        model = TopOilModel(two_stage)
        model.init_model()
    assert two_stage.switch_up[0] is None  # The transformer data is left as entered
    stage_0, stage_1 = Temps(stage=0, T_hs=80.5), Temps(stage=1, T_hs=72.5)
    assert model.cool_switch(stage_0) == 1  # Fans on above 80 C
    assert model.cool_switch(stage_1) == 0  # and off below 73 C


@pytest.mark.parametrize("single_stage", [False, True])
def test_no_default_switch_points_when_given_or_single_stage(two_stage: Transformer, single_stage: bool) -> None:
    if single_stage:
        two_stage.num_stages = 1
        two_stage.switch_up[0] = None
        two_stage.switch_down[1] = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ready(TopOilModel(two_stage))
    assert model.switch_up[: two_stage.num_stages - 1] == two_stage.switch_up[: two_stage.num_stages - 1]


@pytest.mark.parametrize("switches_on, expected", [(SwitchesOn.HotSpot, 0), (SwitchesOn.TopOil, 1)])
def test_switch_points_compare_with_the_chosen_temperature(
    two_stage: Transformer, switches_on: SwitchesOn, expected: int
) -> None:
    two_stage.switches_on = switches_on
    model = ready(TopOilModel(two_stage))
    assert model.cool_switch(Temps(stage=0, T_to=101.0, T_hs=95.0)) == expected  # switch_up[0] is 100 C


@pytest.mark.parametrize("manual_stage, expected", [(None, 1), (1, 0)])
def test_manual_cooling_holds_the_manual_stage(two_stage: Transformer, manual_stage: int | None, expected: int) -> None:
    two_stage.switches_on = SwitchesOn.Manual
    two_stage.manual_stage = manual_stage
    model = ready(TopOilModel(two_stage))
    assert model.start_stage() == model.rating_stage() == expected
    result = model.run_temperaturecalc([0, 24], [1.3, 1.3], [40.0, 40.0], 60)  # Hot enough to switch automatically
    assert result.final.stage == expected


def test_bottom_oil_model_requires_bottom_oil_rise(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.model_type = ModelType.BottomOil
    with pytest.raises(ValueError, match=r"Theta_bor\[0\] is required"):
        BottomOilModel(top_oil_tfmr).init_model()


@pytest.mark.parametrize("name", ["W_cc", "W_tank", "V_fluid"])
def test_bottom_oil_model_requires_weights_and_volume(bottom_oil_tfmr: Transformer, name: str) -> None:
    setattr(bottom_oil_tfmr, name, 0.0)
    with pytest.raises(ValueError, match=f"{name} must be positive for the bottom oil model"):
        BottomOilModel(bottom_oil_tfmr).init_model()


@pytest.mark.parametrize("name", ["W_cc", "W_tank", "V_fluid"])
def test_top_oil_model_requires_weights_and_volume_only_to_calculate_tau_to(
    top_oil_tfmr: Transformer, name: str
) -> None:
    setattr(top_oil_tfmr, name, 0.0)
    with pytest.raises(ValueError, match=rf"{name} must be positive to calculate the top oil time constant"):
        TopOilModel(top_oil_tfmr).init_model()
    top_oil_tfmr.Tau_to[0] = 150.0
    TopOilModel(top_oil_tfmr).init_model()


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("Theta_wr", 30.0, "winding to duct oil gradient must be positive"),  # Winding cooler than its duct oil
        ("Tau_w", 500.0, "more than the core and coil weight"),  # Implies more winding than core and coils
    ],
)
def test_bottom_oil_model_reports_inconsistent_derived_data(
    bottom_oil_tfmr: Transformer, field: str, value: float, message: str
) -> None:
    getattr(bottom_oil_tfmr, field)[0] = value
    with pytest.raises(ValueError, match="inconsistent transformer data") as error:
        BottomOilModel(bottom_oil_tfmr).init_model()
    assert message in str(error.value)
