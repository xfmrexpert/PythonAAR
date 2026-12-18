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

"""Transformer thermal model and rating calculations.
"""

import copy
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import exp
from typing import ClassVar

# The enums and Transformer are re-exported for scripts that import them from here
from .transformer import Transformer, SwitchesOn, _stage_array, _threshold_array, as_number, raise_if_errors, WdgMaterial, FluidType, CoolingType  # noqa: F401

@dataclass
class Temps:
    time: float = 0.0
    T_bo: float = 0.0  # Bottom oil temperature
    T_tdo: float = 0.0  # Top-of-duct oil temperature
    T_dao: float = 0.0  # Duct average oil temperature
    T_wo: float = 0.0  # Duct oil temperature at hot spot
    T_w: float = 0.0  # Winding temperature
    T_hs: float = 0.0  # Hot spot temperature
    T_ao: float = 0.0  # Average oil temperature
    T_to: float = 0.0  # Top oil temperature
    L: float = 0.0  # Load (PU)
    T_a: float = 0.0  # Ambient temperature
    stage: int = 0  # Current cooling stage (0..num_stages-1)

@dataclass
class OutputRow:
    time: float = 0.0  # Hours
    L: float = 0.0  # Load (PU)
    T_a: float = 0.0  # Ambient temperature
    T_hs: float = 0.0  # Hot spot temperature
    T_to: float = 0.0  # Top oil temperature
    A: float = 0.0  # Instantaneous aging acceleration factor
    ASUM: float = 0.0  # Cumulative equivalent aging, in hours
    LOL_pct: float = 0.0  # Cumulative loss of life, in percent of normal insulation life

@dataclass
class SimulationResult:
    rows: list[OutputRow] = field(default_factory=list)
    T_hs_max: float = 0.0
    time_T_hs_max: float = 0.0
    T_to_max: float = 0.0
    time_T_to_max: float = 0.0
    ASUM: float = 0.0  # Total equivalent aging, in hours
    A_eq: float = 0.0  # Equivalent aging acceleration factor over the run
    LOL_pct: float = 0.0  # Loss of life over the run, in percent of normal insulation life
    final: Temps = field(default_factory=Temps)  # State at the end of the run, to chain runs


class CoolingCycleError(RuntimeError):
    """The cooling stage cycles at constant load and ambient, so there is no steady state."""

    def __init__(self, stages: list[int], period_h: float, T_hs_min: float, T_hs_max: float,
                 load_pu: float, air_temp_C: float) -> None:
        self.stages = stages  # Cooling stages in the cycle, 0-based
        self.period_h = period_h
        self.T_hs_min = T_hs_min
        self.T_hs_max = T_hs_max
        super().__init__(
            f"No steady state at {load_pu:.3f} PU and {air_temp_C:.1f} C: cooling cycles between stages "
            f"{', '.join(str(s + 1) for s in stages)} every {period_h:.1f} h, "
            f"hot spot {T_hs_min:.1f} to {T_hs_max:.1f} C"
        )


@dataclass
class _Switch:
    """A cooling stage change, and the hottest and coolest hot spot until the next one."""
    step: int
    from_stage: int
    to_stage: int
    hottest: Temps  # Starts as the state just after the switch
    T_hs_min: float
    T_hs: float = field(init=False)  # Hot spot and top oil at the switch itself
    T_to: float = field(init=False)

    def __post_init__(self) -> None:
        self.T_hs = self.hottest.T_hs
        self.T_to = self.hottest.T_to

    def track(self, temps: Temps) -> None:
        if temps.T_hs > self.hottest.T_hs:
            self.hottest = copy.copy(temps)
        self.T_hs_min = min(self.T_hs_min, temps.T_hs)

    def repeats(self, other: "_Switch", tol_C: float) -> bool:
        """Same direction of switch, at the same temperatures."""
        return ((self.from_stage, self.to_stage) == (other.from_stage, other.to_stage)
                and abs(self.T_hs - other.T_hs) < tol_C and abs(self.T_to - other.T_to) < tol_C)

@dataclass
class ThermalModel(ABC):
    tfmr: Transformer
    model_type: ClassVar[str] = "Undefined"  # Model type for thermal calculations

    P_w_kW: list[float] = field(default_factory=_stage_array)  # Winding I2R losses
    P_e_kW: list[float] = field(default_factory=_stage_array)  # Winding eddy losses
    P_s_kW: list[float] = field(default_factory=_stage_array)  # Stray losses
    P_c_kW: list[float] = field(default_factory=_stage_array)  # Core losses
    P_t_kW: list[float] = field(default_factory=_stage_array)  # Total losses (calculated)
    P_whs_kW: list[float] = field(default_factory=_stage_array)  # Winding I2R loss at hot spot
    P_ehs_kW: list[float] = field(default_factory=_stage_array)  # Eddy loss at hot spot
    T_wr: list[float] = field(default_factory=_stage_array)  # Rated average winding temperature
    T_wg: list[float] = field(default_factory=_stage_array)  # Guaranteed average winding temperature
    T_daor: list[float] = field(default_factory=_stage_array)  # Rated average duct oil temperature
    T_tdor: list[float] = field(default_factory=_stage_array)  # Rated top of duct oil temperature
    T_bor: list[float] = field(default_factory=_stage_array)  # Rated bottom oil temperature
    T_tor: list[float] = field(default_factory=_stage_array)  # Rated top oil temperature
    T_wor: list[float] = field(default_factory=_stage_array)  # Rated winding oil temperature
    T_aor: list[float] = field(default_factory=_stage_array)  # Rated average oil temperature
    
    T_hsr: list[float] = field(default_factory=_stage_array)  # Rated hot spot temperature
    x: list[float] = field(default_factory=_stage_array)  # Duct oil rise exponent
    y: list[float] = field(default_factory=_stage_array)  # Average oil rise exponent
    z: list[float] = field(default_factory=_stage_array)  # Top-to-bottom oil gradient exponent
    
    T_k: float = 0.0  # Winding resistance temperature correction factor
    D: float = 0.0  # Constant in viscosity equation
    G: float = 0.0  # Exponent in viscosity equation
    Mu_wr: list[float] = field(default_factory=_stage_array)  # Viscosity at rated winding temp
    Mu_hsr: list[float] = field(default_factory=_stage_array)  # Viscosity at rated hot spot temp
    MwCpw: list[float] = field(default_factory=_stage_array)  # Winding mass times specific heat, per stage (sets that stage's Tau_w)
    SUM_MCp: list[float] = field(default_factory=_stage_array)  # Sum of masses times specific heats, per stage

    hold_stage: bool = False  # Keep the starting cooling stage instead of switching on hot spot
    switch_up: list[float | None] = field(default_factory=_threshold_array)  # Hot spot to step up from each stage, in use
    switch_down: list[float | None] = field(default_factory=_threshold_array)  # Hot spot to drop back from each stage, in use

    def aging_factor(self, T_hs: float) -> float:
        return exp(self.tfmr.aging_A - (self.tfmr.aging_B / (T_hs + 273)))

    def loss_of_life(self, F_aa: float, hours: float) -> float:
        """Percent of normal insulation life consumed by a constant aging factor."""
        return F_aa * hours / self.tfmr.insul_life_hrs * 100

    def label_limit(self, code: str) -> str:
        """Label for the limit ('TO', 'HS', 'LOL' or 'PU') a rating stopped at, after the last run.

        A model built from several parts can name the part that reached it.
        """
        return code

    @staticmethod
    def visc(D: float, G: float, T_mu: float) -> float:
        return D * exp(G / (T_mu + 273))

    def integration_DT(self) -> float:
        """Integration step in minutes, short enough to resolve the fastest winding."""
        DT = 0.5
        Tau_w_min = min(self.tfmr.Tau_w[: self.tfmr.num_stages])
        if Tau_w_min <= 0:
            raise ValueError("Tau_w must be positive for every active cooling stage")
        while (Tau_w_min / DT) <= 9:
            DT = DT / 2
        return DT

    def check_stage(self, stage: int) -> None:
        if not 0 <= stage < self.tfmr.num_stages:
            raise ValueError(f"Cooling stage {stage} is outside 0..{self.tfmr.num_stages - 1}")

    def check_inputs(self) -> list[str]:
        """Problems with inputs this model requires beyond Transformer.validation_errors, as a list; empty if none.

        Override to require inputs the Transformer leaves optional. Runs only once the data's structure
        (num_stages and the per-stage lists) is sound.

        These checks are only the most basic of sanity checks. Passing these checks in no way ensures
        an accurate and coherent thermal model or calculation.
        """
        return []

    def mass_errors(self, reason: str) -> list[str]:
        """W_cc, W_tank and V_fluid must not be 0 when the model uses them; Transformer already rejects negatives."""
        return [
            f"{name} must be positive {reason}"
            for name in ("W_cc", "W_tank", "V_fluid")
            if as_number(getattr(self.tfmr, name)) == 0.0
        ]

    def init_model(self) -> None:
        """Check the transformer data, then derive the rated quantities the model needs.

        Raises one ValueError listing every problem from Transformer.validation_errors and check_inputs
        before anything is derived; derive_parameters may then report problems with derived quantities.
        """
        errors = self.tfmr.validation_errors()
        if not self.tfmr.structure_errors():
            errors += self.check_inputs()
        raise_if_errors(errors, f"{self.tfmr.name}: invalid transformer data for the {self.model_type} model")
        self.switch_up, self.switch_down = self.tfmr.switch_points()
        if self.tfmr.uses_default_switch_points():
            n = self.tfmr.num_stages
            warnings.warn(
                f"{self.tfmr.name}: no cooling switch points given; using the defaults, switch_up "
                f"{self.switch_up[: n - 1]} and switch_down {self.switch_down[1:n]} C {self.tfmr.switches_on.value}",
                stacklevel=2,
            )
        self.derive_parameters()

    def start_stage(self) -> int:
        """Stage a run starts in without an initial state: the manual stage, or else the first."""
        return self.tfmr.manual_stage_index() if self.tfmr.switches_on == SwitchesOn.Manual else 0

    def rating_stage(self) -> int:
        """Stage held for ratings when the cooling does not switch: the manual stage, or else the last."""
        return self.tfmr.manual_stage_index() if self.tfmr.switches_on == SwitchesOn.Manual else self.tfmr.num_stages - 1

    @abstractmethod
    def derive_parameters(self) -> None:
        """Derive the rated quantities the model needs from transformer data that has passed init_model's checks."""

    @abstractmethod
    def temp_calc(self, in_temps: Temps, out_temps: Temps, DT: float) -> None:
        """Advance one DT-minute step from in_temps, writing the new state into out_temps.

        out_temps.L and out_temps.T_a must already hold the load and ambient for the step.
        """

    @abstractmethod
    def rated_start(self, air_temp_C: float, stage: int = 0) -> Temps:
        """Temperatures at a stage's rated rises, referred to air_temp_C instead of rated ambient."""

    def run_to_steady_state(self,
        air_temp_C: float,
        load_pu: float,
        initial: Temps | None = None,
        tol_C: float = 1e-4,
        settle_min: float = 30.0,
        max_hours: float = 240.0,
        return_cycle_peak: bool = False,
    ) -> Temps:
        """Hold load and ambient constant until the temperatures stop moving.

        load_pu is in PU of the first cooling stage's base, as in run_temperaturecalc.
        Settled means top oil and hot spot both move less than tol_C over a settle_min window.

        If the load sits between switch points, the cooling stage cycles and never settles.
        Once a switch repeats with the same temperatures (within tol_C), this raises
        CoolingCycleError, or with return_cycle_peak returns the hottest state in the cycle.
        """

        DT = self.integration_DT()

        if initial is not None:
            self.check_stage(initial.stage)
        in_temps = self.rated_start(air_temp_C, self.start_stage()) if initial is None else copy.copy(initial)
        in_temps.T_a = air_temp_C
        out_temps = copy.copy(in_temps)
        out_temps.L = abs(load_pu)
        out_temps.T_a = air_temp_C

        settle_steps = max(1, round(settle_min / DT))
        ref_to, ref_hs = in_temps.T_to, in_temps.T_hs
        switches: list[_Switch] = []
        for n in range(1, int(max_hours * 60 / DT) + 1):
            self.temp_calc(in_temps, out_temps, DT)
            if out_temps.stage != in_temps.stage:
                switch = _Switch(n, in_temps.stage, out_temps.stage, copy.copy(out_temps), out_temps.T_hs)
                start = next((k for k in reversed(range(len(switches))) if switches[k].repeats(switch, tol_C)), None)
                if start is not None:
                    cycle = switches[start:]
                    peak = max((s.hottest for s in cycle), key=lambda t: t.T_hs)
                    if return_cycle_peak:
                        return copy.copy(peak)
                    raise CoolingCycleError(
                        stages=sorted({s.from_stage for s in cycle} | {s.to_stage for s in cycle}),
                        period_h=(n - switches[start].step) * DT / 60,
                        T_hs_min=min(s.T_hs_min for s in cycle),
                        T_hs_max=peak.T_hs,
                        load_pu=load_pu,
                        air_temp_C=air_temp_C,
                    )
                switches.append(switch)
            elif switches:
                switches[-1].track(out_temps)
            in_temps = copy.copy(out_temps)
            if n % settle_steps == 0:
                if abs(out_temps.T_to - ref_to) < tol_C and abs(out_temps.T_hs - ref_hs) < tol_C:
                    return out_temps
                ref_to, ref_hs = out_temps.T_to, out_temps.T_hs
        raise RuntimeError(
            f"No steady state within {max_hours} h at {load_pu:.3f} PU and {air_temp_C:.1f} C"
        )

    def cool_switch(self, in_temps: Temps) -> int:
        """Next cooling stage: the manual stage, or from the switch points and the temperature switches_on names."""
        if self.tfmr.switches_on == SwitchesOn.Manual:
            return self.tfmr.manual_stage_index()
        stage = in_temps.stage
        if self.hold_stage:
            return stage
        T = in_temps.T_to if self.tfmr.switches_on == SwitchesOn.TopOil else in_temps.T_hs
        if stage < self.tfmr.num_stages - 1:
            threshold = self.switch_up[stage]
            if threshold is not None and T > threshold:
                return stage + 1
        if stage > 0:
            threshold = self.switch_down[stage]
            if threshold is not None and T < threshold:
                return stage - 1
        return stage

    def run_temperaturecalc(
        self,
        time_h: Sequence[float],
        load_pu: Sequence[float],
        ambient_C: Sequence[float],
        DT_Print: float,
        initial: Temps | None = None,
    ) -> SimulationResult:
        """Run the load cycle through the Clause 7 or Annex G model. DT_Print is in minutes.

        time_h must be non-decreasing; a repeated time marks a step change in load or ambient.
        The run covers time_h[0] to time_h[-1], and reported times are on the same clock.
        """

        TIM = [t * 60 for t in time_h]
        PUL = [abs(L) for L in load_pu]
        AMB = list(ambient_C)
        if len(TIM) < 2 or len(PUL) != len(TIM) or len(AMB) != len(TIM):
            raise ValueError(
                "time_h, load_pu and ambient must have the same length, with at least 2 points "
                f"(got {len(TIM)}, {len(PUL)}, {len(AMB)})"
            )
        if any(b < a for a, b in zip(TIM, TIM[1:])):
            raise ValueError("time_h must be non-decreasing")
        if TIM[-1] <= TIM[0]:
            raise ValueError("time_h must span a positive duration")
        if DT_Print <= 0:
            raise ValueError(f"DT_Print must be positive, got {DT_Print}")
        if initial is not None:
            self.check_stage(initial.stage)

        DT = self.integration_DT()
        time_start, time_end = TIM[0], TIM[-1]

        KK = int(((time_end - time_start) / DT_Print) + 0.01)
        TIMP = [time_start + (K + 1) * DT_Print for K in range(KK + 1)]

        in_temps = self.rated_start(AMB[0], self.start_stage()) if initial is None else copy.copy(initial)
        in_temps.time = time_start / 60

        out_temps = Temps()

        result = SimulationResult()
        result.T_hs_max = in_temps.T_hs
        result.T_to_max = in_temps.T_to
        result.time_T_hs_max = result.time_T_to_max = time_start / 60
        J = 0
        K = 0
        TIMS = time_start
        TIMSH = time_start / 60
        aging_min = 0.0  # Cumulative equivalent aging, in minutes
        A = self.aging_factor(in_temps.T_hs)

        result.rows.append(
            OutputRow(
                time=TIMSH,
                L=PUL[0],
                T_a=AMB[0],
                T_hs=in_temps.T_hs,
                T_to=in_temps.T_to,
                A=A,
                ASUM=0.0,
            )
        )

        # The last step is shortened if needed so the run ends exactly at T_end
        while time_end - TIMS > 1e-9:
            step = min(DT, time_end - TIMS)
            TIMS = TIMS + step
            TIMSH = TIMS / 60
            # A single step can span several breakpoints, and segments may be degenerate
            while J + 2 < len(TIM) and (TIMS > TIM[J + 1] or TIM[J + 1] - TIM[J] < 0.01):
                J = J + 1
            if TIM[J + 1] - TIM[J] < 0.01:
                # Only a step change at the very end can leave J on a zero-length segment
                PL = PUL[J + 1]
                TA = AMB[J + 1]
            else:
                SL = (PUL[J + 1] - PUL[J]) / (TIM[J + 1] - TIM[J])
                PL = PUL[J] + (SL * (TIMS - TIM[J]))
                SLAMB = (AMB[J + 1] - AMB[J]) / (TIM[J + 1] - TIM[J])
                TA = AMB[J] + (SLAMB * (TIMS - TIM[J]))
            out_temps.time = TIMSH
            out_temps.L = PL
            out_temps.T_a = TA

            self.temp_calc(in_temps, out_temps, step)

            A = self.aging_factor(out_temps.T_hs)
            aging_min = aging_min + (A * step)
            if out_temps.T_hs > result.T_hs_max:
                result.T_hs_max = out_temps.T_hs
                result.time_T_hs_max = TIMSH
            if out_temps.T_to > result.T_to_max:
                result.T_to_max = out_temps.T_to
                result.time_T_to_max = TIMSH
            if K < len(TIMP) and TIMS >= TIMP[K]:
                result.rows.append(
                    OutputRow(
                        time=TIMSH,
                        L=PL,
                        T_a=TA,
                        T_hs=out_temps.T_hs,
                        T_to=out_temps.T_to,
                        A=A,
                        ASUM=aging_min / 60,
                        LOL_pct=aging_min / 60 / self.tfmr.insul_life_hrs * 100,
                    )
                )
                # Output is no finer than the integration step, so skip any print times already passed
                while K < len(TIMP) and TIMS >= TIMP[K]:
                    K = K + 1
            in_temps = copy.copy(out_temps)

        result.ASUM = aging_min / 60
        duration_h = (TIMS - time_start) / 60
        result.A_eq = result.ASUM / duration_h if duration_h > 0 else 0.0
        result.LOL_pct = result.ASUM / self.tfmr.insul_life_hrs * 100
        result.final = copy.copy(in_temps)
        return result

    def run_to_quasi_steady_state(
        self,
        time_h: Sequence[float],
        load_pu: Sequence[float],
        ambient_C: Sequence[float],
        DT_Print: float,
        initial: Temps | None = None,
        tol_C: float = 0.1,
        max_cycles: int = 30,
    ) -> SimulationResult:
        """Repeat a 24hr cycle until operating temperatures are equal at end and start of cycle, and return that last cycle.

        Arguments are as for run_temperaturecalc; each repeat starts from the previous one's final state.
        The cycle has settled when it ends in the cooling stage it started in, with hot spot and top oil
        within tol_C of their starting values. The returned result's final state is then also its
        starting state, within tol_C.

        Automatic cooling can cycle on a period that never lines up with the day, so the end state never
        returns to the start. With automatic switching the cycle is then also taken as settled once two
        cycles in a row reach the same peak hot spot and top oil, within tol_C. The day's aging then depends
        on where in the cooling cycle the day starts, and can differ from day to day.
        """
        if max_cycles < 1:
            raise ValueError(f"max_cycles must be at least 1, got {max_cycles}")
        start = initial
        previous: SimulationResult | None = None
        for _ in range(max_cycles):
            result = self.run_temperaturecalc(time_h, load_pu, ambient_C, DT_Print, start)
            end = result.final
            if (start is not None and end.stage == start.stage
                    and abs(end.T_hs - start.T_hs) < tol_C and abs(end.T_to - start.T_to) < tol_C):
                return result
            if (previous is not None and self.tfmr.switches_automatically()
                    and abs(result.T_hs_max - previous.T_hs_max) < tol_C
                    and abs(result.T_to_max - previous.T_to_max) < tol_C):
                return result
            previous = result
            start = end
        raise RuntimeError(f"Did not reach quasi-steady-state within {tol_C} C after {max_cycles} cycles")


@dataclass
class RatingResult:
    L_MVA: float = 0.0  # Steady state rating
    L: float = 0.0  # Rating in PU of the cooling stage base
    T_to: float = 0.0  # Steady state top oil temperature at the rating
    T_hs: float = 0.0  # Steady state hot spot temperature at the rating
    F_aa: float = 0.0  # Aging acceleration factor at the rating
    LOL_pct: float = 0.0  # Loss of life over a day, in percent of normal insulation life
    limited_by: str = ""  # "TO", "HS", "LOL" or "PU"
    temps: Temps = field(default_factory=Temps)  # Full steady state, used to start an emergency run
