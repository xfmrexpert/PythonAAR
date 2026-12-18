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

from dataclasses import dataclass, field
import dataclasses
from enum import Enum
import json
import math
import os
from pathlib import Path
from typing import Any, TypeVar
import warnings

# Winding conductor material
class WdgMaterial(Enum):
    Aluminum = 1
    Copper = 2

# Cooling fluid type
class FluidType(Enum):
    Oil = 1
    Silicone = 2
    HTHC = 3

# Cooling mode type
class CoolingType(Enum):
    ONAN = 1
    ONAF = 2
    OFAF = 3
    ODAF = 4

# Thermal model used to rate the transformer; the value is the display label
class ModelType(Enum):
    TopOil = "Top Oil"  # C57.91-1995 Clause 7 (now the fallback in C57.91-2025 Clause 7)
    BottomOil = "Bottom Oil"  # C57.91 Annex G (now C57.91-2025 Clause 7, as if it was confusing before)

# How the top oil model solves for top oil and hot spot; the value is the display label
class TopOilMethod(Enum):
    Guide1995 = "C57.91-1995 Clause 7"  # Exponentials, with the top oil time constant corrected for the step
    Guide2025 = "C57.91-2025 7.3.8"  # Equation (48) and the matching hot spot equation, solved as ODEs

# What the cooling switch points are compared with, or Manual to hold manual_stage; the value is the display label
class SwitchesOn(Enum):
    HotSpot = "hot spot temperature"
    TopOil = "top oil temperature"
    Manual = "manual"

MAX_STAGES = 3

def _stage_array() -> list[float]:
    return [0.0] * MAX_STAGES

def _stage_int_array() -> list[int]:
    return [0] * MAX_STAGES

def _stage_coolingtype_array() -> list[CoolingType]:
    return [CoolingType.ONAN] * MAX_STAGES


def _threshold_array() -> list[float | None]:
    """None means no switch is defined in that direction for the stage."""
    return [None] * MAX_STAGES


def _default_switch_up() -> list[float | None]:
    """Hot spot (C) to step up from each stage; also used when every switch point is blank."""
    return [80.0, 85.0, None]


def _default_switch_down() -> list[float | None]:
    """Hot spot (C) to drop back from each stage; also used when every switch point is blank."""
    return [None, 73.0, 78.0]


def _optional_stage_array() -> list[float | None]:
    """None means the value is not given for the stage."""
    return [None] * MAX_STAGES


# Python 3.11 support (security fixes until October 2027) rules out the 3.12 form,
# def _parse_enum[E: Enum](...); switch to it once 3.11 is dropped.
_E = TypeVar("_E", bound=Enum)


def _parse_enum(enum_cls: type[_E], value: object, where: str) -> _E:
    if isinstance(value, str) and value in enum_cls.__members__:
        return enum_cls[value]
    names = ", ".join(enum_cls.__members__)
    raise ValueError(f"{where} must be one of {names}, got {value!r}")


def as_number(value: object) -> float | None:
    """The value as a float, or None if it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def raise_if_errors(errors: list[str], heading: str) -> None:
    """One ValueError listing every problem under a heading, if there are any."""
    if errors:
        raise ValueError(f"{heading}:\n  " + "\n  ".join(errors))


# Per-stage fields are recognized by their default factory, so new ones are validated automatically
_STAGE_FACTORIES = (_stage_array, _stage_int_array, _stage_coolingtype_array, _threshold_array, _optional_stage_array,
                    _default_switch_up, _default_switch_down)

@dataclass
class Transformer:
    name: str = ""  # Identifier for reporting
    serial_num: str = ""  # Manufacturer serial number
    comments: str = "" # Optional comments
    # Used to determine other parameters prior to temperature calculations
    num_stages: int = MAX_STAGES  # Number of cooling stages in use (1..MAX_STAGES), indexed 0..num_stages-1
    model_type: ModelType = ModelType.TopOil  # Thermal model used to rate the transformer
    wdg_mat: WdgMaterial = WdgMaterial.Copper  # Winding conductor material: 1=Aluminum, 2=Copper
    cool_fluid: FluidType = FluidType.Oil  # Cooling fluid type: 1=Oil, 2=Silicone, 3=HTHC
    # Basic info
    HV_kV: float = 138.0 # HV rated voltage (kV line-line)
    LV_kV: float = 34.5 # LV rated voltage (kV line-line)
    # Losses
    PU_base_MVA: float = 0.0 # Base MVA defining 1PU load (if 0, use highest cooling stage MVA)
    MVA_loss: float = 0.0  # MVA level at which losses were measured
    T_loss: float = 85.0  # Temperature that reported losses were corrected to
    P_wt_kW: float = 0.0  # Tested winding I2R loss
    P_et_kW: float = 0.0  # Tested winding eddy loss
    P_st_kW: float = 0.0  # Tested stray loss
    P_ct_kW: float = 0.0  # Tested core loss
    # Heat Run
    cool_type: list[CoolingType] = field(default_factory=_stage_coolingtype_array)  # 1=ONAN, 2=ONAF, 3=OFAF, 4=ODAF
    MVA_base: list[float] = field(default_factory=_stage_array)  # Rated MVA for the cooling stage
    Tau_w: list[float] = field(default_factory=_stage_array)  # Winding thermal time constant
    Tau_to: list[float | None] = field(default_factory=_optional_stage_array)  # Top oil time constant, minutes; None or 0 = calculate
    T_ar: list[float] = field(default_factory=_stage_array)  # Rated ambient temperature
    Theta_wr: list[float] = field(default_factory=_stage_array)  # Winding temperature rise
    Theta_hsr: list[float] = field(default_factory=_stage_array)  # Hot spot temperature rise
    Theta_tor: list[float] = field(default_factory=_stage_array)  # Top oil temperature rise
    Theta_bor: list[float | None] = field(default_factory=_optional_stage_array)  # Bottom oil temperature rise (bottom oil model)
    PU_elhs: list[float] = field(default_factory=_stage_array)  # PU eddy loss at hot spot
    H_hs: list[float] = field(default_factory=_stage_array)  # Hot spot location PU winding length
    # Physical Parameters
    W_cc: float = 0.0  # Weight of core and coils
    W_tank: float = 0.0  # Weight of tank and fittings
    V_fluid: float = 0.0  # Volume of oil
    
    Theta_wg: list[float] = field(default_factory=_stage_array)  # Guaranteed winding rise

    # Optional exponents; None or 0 uses the cooling type's default from C57.91
    n: list[float | None] = field(default_factory=_optional_stage_array)  # Top oil rise exponent (top oil model)
    m: list[float | None] = field(default_factory=_optional_stage_array)  # Hot spot gradient exponent (top oil model)
    x: list[float | None] = field(default_factory=_optional_stage_array)  # Duct oil rise exponent (bottom oil model)
    y: list[float | None] = field(default_factory=_optional_stage_array)  # Average oil rise exponent (bottom oil model)
    z: list[float | None] = field(default_factory=_optional_stage_array)  # Top-to-bottom oil gradient exponent (bottom oil model)

    # This option toggles how the transient temperature differential equations are solved
    # In the old Clause 7, the solution was a closed-form approximation that solve for the derivative of the temperature
    # rises rather than the derivative of temperature as physics would suggest. This is selected by specifying 
    # top_oil_method = TopOilMethod.Guide1995. The other alternative is a more exact solution of the differential equations
    # using a single RK4 step by specifying top_oil_method = TopOilMethod.Guide2025.
    top_oil_method: TopOilMethod = TopOilMethod.Guide2025  # Top oil model only

    # Temperatures to move to the next/previous cooling stage, compared with the temperature switches_on names
    switch_up: list[float | None] = field(default_factory=_default_switch_up)
    switch_down: list[float | None] = field(default_factory=_default_switch_down)
    switches_on: SwitchesOn = SwitchesOn.HotSpot
    manual_stage: int | None = None  # Stage held when switches_on is Manual, 1..num_stages; None = the highest

    # Insulation aging
    insul_life_hrs:float = 180000.0  # Normal insulation life
    #LOL_window_hrs = 24.0  # Loss of life is evaluated over a full day

    aging_A:float = 15000 / 383
    aging_B:float = 15000.0

    @property
    def PU_base(self) -> float:
        """MVA defining 1 PU load: PU_base_MVA if set, otherwise the top cooling stage's rating."""
        return self.PU_base_MVA if self.PU_base_MVA > 0.0 else self.MVA_base[self.num_stages - 1]

    def manual_stage_index(self) -> int:
        """The 0-based stage held when switches_on is Manual."""
        return (self.num_stages if self.manual_stage is None else self.manual_stage) - 1

    def switches_automatically(self) -> bool:
        """True if the cooling stage can change during a run: more than one stage, and not held manually."""
        return self.num_stages > 1 and self.switches_on != SwitchesOn.Manual

    def uses_default_switch_points(self) -> bool:
        """True if the stage switches automatically between more than one stage and every switch point in use is blank."""
        n = self.num_stages
        return (n > 1
                and self.switches_on != SwitchesOn.Manual
                and all(v is None for v in self.switch_up[: n - 1])
                and all(v is None for v in self.switch_down[1:n]))

    def switch_points(self) -> tuple[list[float | None], list[float | None]]:
        """The switch_up and switch_down temperatures in effect, falling back to the defaults if all are blank."""
        if self.uses_default_switch_points():
            return _default_switch_up(), _default_switch_down()
        return list(self.switch_up), list(self.switch_down)

    def structure_errors(self) -> list[str]:
        """Problems with num_stages or the per-stage list lengths, which every other check relies on."""
        n = self.num_stages
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_STAGES:
            return [f"num_stages must be an integer from 1 to {MAX_STAGES}, got {n!r}"]
        return [
            f"{f.name} must be a list with at least num_stages ({n}) entries"
            for f in dataclasses.fields(self)
            if f.default_factory in _STAGE_FACTORIES
            and (not isinstance(getattr(self, f.name), list) or len(getattr(self, f.name)) < n)
        ]

    def validation_errors(self) -> list[str]:
        """Every problem with the form of the data (types and ranges), as a list; empty if none.

        Each field that is filled in is checked, whichever model uses it. Which inputs a model requires,
        and checks on quantities derived from the data, are left to the model (ThermalModel.check_inputs).

        These checks are only the most basic of sanity checks. Passing these checks in no way ensures
        an accurate and coherent thermal model or calculation.
        """
        errors = self.structure_errors()
        if errors:
            return errors  # The checks below index the per-stage lists

        def number(name: str, value: object) -> float | None:
            x = as_number(value)
            if x is None:
                errors.append(f"{name} must be a finite number, got {value!r}")
            return x

        def positive(name: str, value: object) -> None:
            x = number(name, value)
            if x is not None and x <= 0:
                errors.append(f"{name} must be positive, got {x}")

        def non_negative(name: str, value: object) -> None:
            x = number(name, value)
            if x is not None and x < 0:
                errors.append(f"{name} must not be negative, got {x}")

        n = self.num_stages

        if not isinstance(self.model_type, ModelType):
            errors.append(f"model_type must be a ModelType, got {self.model_type!r}")
        if not isinstance(self.wdg_mat, WdgMaterial):
            errors.append(f"wdg_mat must be a WdgMaterial, got {self.wdg_mat!r}")
        if not isinstance(self.cool_fluid, FluidType):
            errors.append(f"cool_fluid must be a FluidType, got {self.cool_fluid!r}")
        if not isinstance(self.top_oil_method, TopOilMethod):
            errors.append(f"top_oil_method must be a TopOilMethod, got {self.top_oil_method!r}")
        if not isinstance(self.switches_on, SwitchesOn):
            errors.append(f"switches_on must be a SwitchesOn, got {self.switches_on!r}")
        ms = self.manual_stage
        if ms is not None and (isinstance(ms, bool) or not isinstance(ms, int) or not 1 <= ms <= n):
            errors.append(f"manual_stage must be blank or an integer from 1 to num_stages ({n}), got {ms!r}")
        non_negative("PU_base_MVA", self.PU_base_MVA)
        positive("MVA_loss", self.MVA_loss)
        number("T_loss", self.T_loss)
        positive("P_wt_kW", self.P_wt_kW)
        non_negative("P_et_kW", self.P_et_kW)
        non_negative("P_st_kW", self.P_st_kW)
        positive("P_ct_kW", self.P_ct_kW)
        # Required only by a model that uses them (ThermalModel.check_inputs)
        non_negative("W_cc", self.W_cc)
        non_negative("W_tank", self.W_tank)
        non_negative("V_fluid", self.V_fluid)
        positive("insul_life_hrs", self.insul_life_hrs)
        number("aging_A", self.aging_A)
        positive("aging_B", self.aging_B)

        for i in range(n):
            if not isinstance(self.cool_type[i], CoolingType):
                errors.append(f"cool_type[{i}] must be a CoolingType, got {self.cool_type[i]!r}")
            positive(f"MVA_base[{i}]", self.MVA_base[i])
            positive(f"Tau_w[{i}]", self.Tau_w[i])
            number(f"T_ar[{i}]", self.T_ar[i])
            positive(f"Theta_wr[{i}]", self.Theta_wr[i])
            number(f"Theta_wg[{i}]", self.Theta_wg[i])
            tor = number(f"Theta_tor[{i}]", self.Theta_tor[i])
            if tor is not None and tor <= 0:
                errors.append(f"Theta_tor[{i}] must be positive, got {tor}")
            hsr = number(f"Theta_hsr[{i}]", self.Theta_hsr[i])
            if tor is not None and hsr is not None and hsr <= tor:
                errors.append(f"Theta_hsr[{i}] ({hsr}) must exceed Theta_tor[{i}] ({tor})")
            if self.Theta_bor[i] is not None:  # Optional; the bottom oil model requires it
                bor = number(f"Theta_bor[{i}]", self.Theta_bor[i])
                if bor is not None and tor is not None and not 0.0 < bor < tor:
                    errors.append(f"Theta_bor[{i}] must be positive and below Theta_tor[{i}] ({tor}), got {bor}")
            non_negative(f"PU_elhs[{i}]", self.PU_elhs[i])
            h_hs = number(f"H_hs[{i}]", self.H_hs[i])
            if h_hs is not None and not 0.0 <= h_hs <= 1.0:
                errors.append(f"H_hs[{i}] must be from 0 to 1, got {h_hs}")
            for name in ("switch_up", "switch_down"):
                value = getattr(self, name)[i]
                if value is not None:
                    number(f"{name}[{i}]", value)
            # Optional inputs: None or 0 means the model works out its own value
            for name, upper in (("Tau_to", math.inf), ("n", 2.0), ("m", 2.0), ("x", 2.0), ("y", 2.0), ("z", 2.0)):
                value = getattr(self, name)[i]
                if value is None:
                    continue
                v = number(f"{name}[{i}]", value)
                if v is not None and not 0.0 <= v <= upper:
                    limit = "positive" if upper == math.inf else f"from 0 to {upper:g}"
                    errors.append(f"{name}[{i}] must be blank, 0, or {limit}, got {v}")

        # Dropping back must need a cooler hot spot than stepping up, or the stage can flip every step
        for i in range(n - 1):
            up = as_number(self.switch_up[i])
            down = as_number(self.switch_down[i + 1])
            if up is not None and down is not None and down >= up:
                errors.append(f"switch_down[{i + 1}] ({down}) must be below switch_up[{i}] ({up})")

        return errors

    def validate(self) -> None:
        """Raise one ValueError listing every problem validation_errors finds.

        These checks are only the most basic of sanity checks. Passing these checks in no way ensures
        an accurate and coherent thermal model or calculation.
        """
        raise_if_errors(self.validation_errors(), f"{self.name}: invalid transformer data")

    def to_json(self, file_name: str | os.PathLike[str]) -> None:
        """Save a transformer to json."""
        def enc(o: object) -> str:
            if isinstance(o, Enum):
                return o.name
            raise TypeError(f"Not JSON serializable: {type(o)}")
        json_str = json.dumps(dataclasses.asdict(self), default=enc, indent=2)
        Path(file_name).write_text(json_str, encoding="utf-8")

    @classmethod
    def from_json(cls, file_name: str | os.PathLike[str]) -> "Transformer":
        """Load a transformer saved by to_json. Missing keys take their defaults; unknown keys are ignored with a warning."""
        path = Path(file_name)
        data: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object at the top level")

        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(k for k in data if k not in names)
        if unknown:
            warnings.warn(f"{path.name}: ignoring unknown keys {unknown}", stacklevel=2)
        d: dict[str, Any] = {k: v for k, v in data.items() if k in names}

        if "wdg_mat" in d:
            d["wdg_mat"] = _parse_enum(WdgMaterial, d["wdg_mat"], f"{path.name}: wdg_mat")
        if "cool_fluid" in d:
            d["cool_fluid"] = _parse_enum(FluidType, d["cool_fluid"], f"{path.name}: cool_fluid")
        if "cool_type" in d:
            if not isinstance(d["cool_type"], list):
                raise ValueError(f"{path.name}: cool_type must be a list, got {d['cool_type']!r}")
            d["cool_type"] = [
                _parse_enum(CoolingType, c, f"{path.name}: cool_type[{i}]") for i, c in enumerate(d["cool_type"])
            ]
        if "top_oil_method" in d:
            d["top_oil_method"] = _parse_enum(TopOilMethod, d["top_oil_method"], f"{path.name}: top_oil_method")
        if "switches_on" in d:
            d["switches_on"] = _parse_enum(SwitchesOn, d["switches_on"], f"{path.name}: switches_on")
        if "model_type" in d:
            d["model_type"] = _parse_enum(ModelType, d["model_type"], f"{path.name}: model_type")
        else:
            # Older files: a bottom oil rise was the only sign of the bottom oil model
            bor = d.get("Theta_bor")
            has_bor = isinstance(bor, list) and bool(bor) and (as_number(bor[0]) or 0.0) > 0.0
            d["model_type"] = ModelType.BottomOil if has_bor else ModelType.TopOil
            warnings.warn(f"{path.name}: no model_type, assuming {d['model_type'].name}", stacklevel=2)
        return cls(**d)


def load_transformers(path: str | os.PathLike[str]) -> list[Transformer]:
    """Load every *.json in a directory, or a single transformer from a .json file."""
    path = Path(path)
    if path.is_dir():
        return [Transformer.from_json(f) for f in sorted(path.glob("*.json"))]
    if path.is_file():
        return [Transformer.from_json(path)]
    raise FileNotFoundError(f"No such file or directory: {path}")
