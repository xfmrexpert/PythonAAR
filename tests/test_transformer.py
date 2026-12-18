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

"""Transformer data checks and JSON files."""

import json
from pathlib import Path

import pytest

from pythonaar.top_oil_model import TopOilModel
from pythonaar.transformer import CoolingType, ModelType, SwitchesOn, TopOilMethod, Transformer, load_transformers


def test_example_data_is_valid(top_oil_tfmr: Transformer, bottom_oil_tfmr: Transformer) -> None:
    assert top_oil_tfmr.validation_errors() == []
    assert bottom_oil_tfmr.validation_errors() == []


def test_every_problem_is_reported_together(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.MVA_loss = 0.0
    top_oil_tfmr.Theta_hsr[0] = 50.0
    top_oil_tfmr.H_hs[0] = 1.5
    with pytest.raises(ValueError) as error:
        top_oil_tfmr.validate()
    message = str(error.value)
    assert message.startswith("IEEE C57.91 example: invalid transformer data")
    assert "MVA_loss must be positive" in message
    assert "Theta_hsr[0] (50.0) must exceed Theta_tor[0] (55.0)" in message
    assert "H_hs[0] must be from 0 to 1" in message


@pytest.mark.parametrize("value", [None, "55", float("nan"), float("inf"), True])
def test_non_numbers_are_rejected(top_oil_tfmr: Transformer, value: object) -> None:
    top_oil_tfmr.Theta_tor[0] = value  # type: ignore[call-overload]
    assert any(e.startswith("Theta_tor[0] must be a finite number") for e in top_oil_tfmr.validation_errors())


@pytest.mark.parametrize("num_stages", [0, 5, 1.0, True])
def test_bad_stage_count_stops_the_other_checks(top_oil_tfmr: Transformer, num_stages: object) -> None:
    top_oil_tfmr.num_stages = num_stages  # type: ignore[assignment]
    top_oil_tfmr.MVA_loss = 0.0
    errors = top_oil_tfmr.validation_errors()
    assert len(errors) == 1 and errors[0].startswith("num_stages must be an integer")


def test_top_oil_method_must_be_a_TopOilMethod(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.top_oil_method = "Guide2025"  # type: ignore[assignment]
    assert "top_oil_method must be a TopOilMethod, got 'Guide2025'" in top_oil_tfmr.validation_errors()


def test_short_stage_lists_are_reported(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.num_stages = 2
    top_oil_tfmr.Tau_w = [5.0]
    assert top_oil_tfmr.structure_errors() == ["Tau_w must be a list with at least num_stages (2) entries"]


def test_bottom_oil_rise_is_checked_when_filled_in(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.Theta_bor[0] = 60.0  # Above top oil
    assert any("Theta_bor[0] must be positive and below Theta_tor[0]" in e for e in top_oil_tfmr.validation_errors())


def test_fans_must_switch_off_below_where_they_switch_on(two_stage: Transformer) -> None:
    two_stage.switch_down[1] = 100.0
    assert "switch_down[1] (100.0) must be below switch_up[0] (100.0)" in two_stage.validation_errors()


@pytest.mark.parametrize("manual_stage", [0, 3, 1.0, True])
def test_manual_stage_must_be_a_stage_number(two_stage: Transformer, manual_stage: object) -> None:
    two_stage.manual_stage = manual_stage  # type: ignore[assignment]
    assert any(e.startswith("manual_stage must be blank or an integer from 1 to num_stages (2)")
               for e in two_stage.validation_errors())


def test_model_reports_data_and_model_problems_together(top_oil_tfmr: Transformer) -> None:
    top_oil_tfmr.MVA_loss = -1.0
    with pytest.raises(ValueError, match="invalid transformer data for the TopOil model") as error:
        TopOilModel(top_oil_tfmr).init_model()
    assert "MVA_loss must be positive" in str(error.value)


def test_json_round_trip(tmp_path: Path, two_stage: Transformer) -> None:
    two_stage.model_type = ModelType.BottomOil
    two_stage.Theta_bor[:2] = [25.0, 25.0]
    two_stage.Tau_to[1] = 150.0
    two_stage.top_oil_method = TopOilMethod.Guide2025
    two_stage.switches_on = SwitchesOn.TopOil
    two_stage.manual_stage = 1
    path = tmp_path / "tfmr.json"
    two_stage.to_json(path)
    data = json.loads(path.read_text())
    assert data["cool_type"][:2] == ["ONAN", "ONAF"]
    assert Transformer.from_json(path) == two_stage


def write(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "tfmr.json"
    path.write_text(json.dumps(data))
    return path


def test_json_bad_enum_names_the_field_and_choices(tmp_path: Path) -> None:
    path = write(tmp_path, {"model_type": "TopOil", "cool_type": ["ONAN", "FA"]})
    with pytest.raises(ValueError, match=r"cool_type\[1\] must be one of ONAN, ONAF, OFAF, ODAF, got 'FA'"):
        Transformer.from_json(path)


def test_json_must_be_an_object(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="expected a JSON object"):
        Transformer.from_json(write(tmp_path, [1, 2]))


def test_json_unknown_keys_warn(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="ignoring unknown keys"):
        xfmr = Transformer.from_json(write(tmp_path, {"model_type": "TopOil", "P_tt": 1.0}))
    assert xfmr.model_type == ModelType.TopOil


@pytest.mark.parametrize("bor, expected", [([25.0], ModelType.BottomOil), ([None], ModelType.TopOil)])
def test_json_without_model_type_infers_it(tmp_path: Path, bor: list, expected: ModelType) -> None:
    with pytest.warns(UserWarning, match="no model_type"):
        xfmr = Transformer.from_json(write(tmp_path, {"Theta_bor": bor}))
    assert xfmr.model_type == expected
    assert xfmr.cool_type[0] == CoolingType.ONAN


def test_load_transformers_from_a_directory_or_a_file(tmp_path: Path, top_oil_tfmr: Transformer) -> None:
    for name in ("b", "a"):
        top_oil_tfmr.name = name
        top_oil_tfmr.to_json(tmp_path / f"{name}.json")
    (tmp_path / "notes.txt").write_text("not a transformer")
    assert [x.name for x in load_transformers(tmp_path)] == ["a", "b"]
    assert [x.name for x in load_transformers(str(tmp_path / "b.json"))] == ["b"]
    with pytest.raises(FileNotFoundError):
        load_transformers(tmp_path / "missing")
