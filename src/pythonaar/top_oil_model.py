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
from math import copysign, exp
from typing import ClassVar

from .transformer import CoolingType, TopOilMethod, _stage_array, as_number
from .thermal_model import ThermalModel, Temps

@dataclass
class TopOilModel(ThermalModel):
    model_type: ClassVar[str] = "TopOil"

    Tau_to: list[float] = field(default_factory=_stage_array)  # Rated top oil time constant in use, minutes
    n: list[float] = field(default_factory=_stage_array)  # Top oil rise exponent in use
    m: list[float] = field(default_factory=_stage_array)  # Hot spot gradient exponent in use

    def check_inputs(self) -> list[str]:
        """The weights and fluid volume, if any stage's top oil time constant is left blank to be calculated.

        These checks are only the most basic of sanity checks. Passing these checks in no way ensures
        an accurate and coherent thermal model or calculation.
        """
        blank = [i for i in range(self.tfmr.num_stages) if not as_number(self.tfmr.Tau_to[i])]
        if not blank:
            return []
        stages = ", ".join(f"Tau_to[{i}]" for i in blank)
        return self.mass_errors(f"to calculate the top oil time constant ({stages} blank)")
    def derive_parameters(self) -> None:
        for i in range(self.tfmr.num_stages):
            # Clause 7 default exponents by cooling type, unless entered
            if self.tfmr.cool_type[i] == CoolingType.ONAN:
                n, m = 0.8, 0.8
            elif self.tfmr.cool_type[i] == CoolingType.ONAF:
                n, m = 0.9, 0.8
            elif self.tfmr.cool_type[i] == CoolingType.OFAF:
                            n, m = 0.9, 0.8
            elif self.tfmr.cool_type[i] == CoolingType.ODAF:
                n, m = 1.0, 1.0
            else:
                raise ValueError(f"{self.tfmr.name}: unknown cooling type {self.tfmr.cool_type[i]!r} for stage {i + 1}")
            self.n[i] = as_number(self.tfmr.n[i]) or n
            self.m[i] = as_number(self.tfmr.m[i]) or m

            # Clause 7 takes the losses as given, with no temperature correction: it assumes the change in
            # losses with temperature is offset by the change in oil viscosity
            X_k2 = (self.tfmr.MVA_base[i] / self.tfmr.MVA_loss) ** 2
            self.P_w_kW[i] = X_k2 * self.tfmr.P_wt_kW
            self.P_e_kW[i] = X_k2 * self.tfmr.P_et_kW
            self.P_s_kW[i] = X_k2 * self.tfmr.P_st_kW
            self.P_c_kW[i] = self.tfmr.P_ct_kW
            self.P_t_kW[i] = self.P_w_kW[i] + self.P_e_kW[i] + self.P_s_kW[i] + self.P_c_kW[i]
            entered = as_number(self.tfmr.Tau_to[i])
            if entered:  # Use the entered time constant; blank or 0 means calculate it
                self.Tau_to[i] = entered
                continue
            # Thermal capacity from Clause 7, in W-h/C with weights in lb and oil in gallons
            if self.tfmr.cool_type[i] in (CoolingType.ONAN, CoolingType.ONAF):
                C = 0.06 * self.tfmr.W_cc + 0.04 * self.tfmr.W_tank + 1.33 * self.tfmr.V_fluid
            else:  # OFAF or ODAF
                C = 0.06 * self.tfmr.W_cc + 0.06 * self.tfmr.W_tank + 1.93 * self.tfmr.V_fluid
            self.Tau_to[i] = C * self.tfmr.Theta_tor[i] / (self.P_t_kW[i] * 1000.0) * 60

    def rated_start(self, air_temp_C: float, stage: int = 0) -> Temps:
        """Temperatures at a stage's rated rises, referred to air_temp_C instead of rated ambient."""
        self.check_stage(stage)
        start = Temps()
        start.stage = stage
        start.T_a = air_temp_C
        start.T_to = air_temp_C + self.tfmr.Theta_tor[stage]
        start.T_w = air_temp_C + self.tfmr.Theta_wr[stage]
        start.T_hs = air_temp_C + self.tfmr.Theta_hsr[stage]
        return start

    def clause7_tau(self, tau_R: float, start: float, ultimate: float, n: float) -> float:
        """Clause 7's top-oil time constant for a step from the rise ratio `start`
        to `ultimate`, both per unit of the rated rise."""

        def root(r: float) -> float:  # r^(1/n), keeping its sign through a cold start
            return copysign(abs(r) ** (1 / n), r)

        if n == 1.0 or ultimate == start:  # no step, or nothing to adjust
            return tau_R
        if abs(ultimate - start) < 1e-9 and start != 0.0:  # the limit as the step vanishes
            return tau_R * n * abs(start) ** (1 - 1 / n)
        return tau_R * (ultimate - start) / (root(ultimate) - root(start))

    @staticmethod
    def dT_dt(t: float, T: list[float], T_a0: float, T_a1: float, DT: float,
              Theta_tou: float, Tau_to: float, Theta_hsu: float, Tau_w: float) -> list[float]:
        """C57.91-2025 Equation (48) for top oil, and the hot spot equation in the same form, in C per minute.

        The guide gives no hot spot equation for this method; this is the winding's heat balance on its
        temperature, so the hot spot lags changes in top oil. Ambient varies linearly from T_a0 to T_a1 over the step.
        """
        T_to, T_hs = T
        T_a = T_a0 + (T_a1 - T_a0) * t / DT
        return [(Theta_tou - (T_to - T_a)) / Tau_to, (Theta_hsu - (T_hs - T_to)) / Tau_w]

    def temp_calc(self, in_temps: Temps, out_temps: Temps, DT: float) -> None:
        i = self.cool_switch(in_temps)
        out_temps.stage = i
        L = abs(out_temps.L) * self.tfmr.MVA_base[0] / self.tfmr.MVA_base[i]
        n = self.n[i]
        m = self.m[i]

        R = (self.P_w_kW[i] + self.P_e_kW[i] + self.P_s_kW[i]) / self.P_c_kW[i]
        Theta_tou = self.tfmr.Theta_tor[i] * ((L**2 * R + 1) / (R + 1)) ** n  # Ultimate top oil rise over ambient
        Theta_hsu = (self.tfmr.Theta_hsr[i] - self.tfmr.Theta_tor[i]) * L ** (2 * m)  # Ultimate hot spot rise over top oil
        Tau_w = self.tfmr.Tau_w[i]
        if self.tfmr.top_oil_method == TopOilMethod.Guide2025:
            # One RK4 step; integration_DT keeps DT under a tenth of Tau_w, so the error is negligible
            args = (in_temps.T_a, out_temps.T_a, DT, Theta_tou, self.Tau_to[i], Theta_hsu, Tau_w)
            T = [in_temps.T_to, in_temps.T_hs]
            k1 = self.dT_dt(0.0, T, *args)
            k2 = self.dT_dt(DT / 2, [T[0] + DT / 2 * k1[0], T[1] + DT / 2 * k1[1]], *args)
            k3 = self.dT_dt(DT / 2, [T[0] + DT / 2 * k2[0], T[1] + DT / 2 * k2[1]], *args)
            k4 = self.dT_dt(DT, [T[0] + DT * k3[0], T[1] + DT * k3[1]], *args)
            out_temps.T_to = T[0] + DT / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            out_temps.T_hs = T[1] + DT / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        else:  # Clause 7: top oil rise over ambient with the corrected time constant, and hot spot rise over top oil
            Theta_to = in_temps.T_to - in_temps.T_a
            tau = self.clause7_tau(self.Tau_to[i], Theta_to / self.tfmr.Theta_tor[i], Theta_tou / self.tfmr.Theta_tor[i], n)
            Theta_to = Theta_to + (Theta_tou - Theta_to) * (1 - exp(-DT / tau))
            out_temps.T_to = out_temps.T_a + Theta_to
            Theta_hs = in_temps.T_hs - in_temps.T_to
            Theta_hs = Theta_hs + (Theta_hsu - Theta_hs) * (1 - exp(-DT / Tau_w))
            out_temps.T_hs = out_temps.T_to + Theta_hs
