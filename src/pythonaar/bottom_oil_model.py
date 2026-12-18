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
from math import copysign
from typing import ClassVar
from .transformer import WdgMaterial, FluidType, CoolingType, as_number, raise_if_errors, _stage_array
from .thermal_model import ThermalModel, Temps

@dataclass
class BottomOilModel(ThermalModel):
    model_type: ClassVar[str] = "BottomOil"

    PU_elhs: list[float] = field(default_factory=_stage_array)  # PU eddy loss at hot spot, at least the average eddy loss

    def check_inputs(self) -> list[str]:
        """Inputs the bottom oil model requires that the Transformer leaves optional.

        Transformer.validation_errors has already checked the range of any that are filled in.

        These checks are only the most basic of sanity checks. Passing these checks in no way ensures
        an accurate and coherent thermal model or calculation.
        """
        errors = [
            f"Theta_bor[{i}] is required by the bottom oil model"
            for i in range(self.tfmr.num_stages)
            if self.tfmr.Theta_bor[i] is None
        ]
        return errors + self.mass_errors("for the bottom oil model's thermal capacities")

    def derive_parameters(self) -> None:
        # check_inputs guarantees a bottom oil rise for every stage
        Theta_bor = [bor for bor in self.tfmr.Theta_bor[: self.tfmr.num_stages] if bor is not None]

        # Parameters based on winding conductor material
        if self.tfmr.wdg_mat == WdgMaterial.Aluminum:
            self.T_k = 225.0
            C_pw = 6.798 / 1000.0
        elif self.tfmr.wdg_mat == WdgMaterial.Copper:
            self.T_k = 234.5
            C_pw = 2.91 / 1000.0
        else:
            raise ValueError(f"{self.tfmr.name}: unknown conductor material {self.tfmr.wdg_mat!r}")

        # Parameters based on cooling fluid type
        if self.tfmr.cool_fluid == FluidType.Oil:
            C_pf = 13.92 / 1000.0
            Rho_f = 0.031621
            self.G = 2797.3
            self.D = 0.0013473
        elif self.tfmr.cool_fluid == FluidType.Silicone:
            C_pf = 11.49 / 1000.0
            Rho_f = 0.0347
            self.G = 1782.3
            self.D = 0.12127
        elif self.tfmr.cool_fluid == FluidType.HTHC:
            C_pf = 14.55 / 1000.0
            Rho_f = 0.03178
            self.G = 4434.7
            self.D = 0.00007343
        else:
            raise ValueError(f"{self.tfmr.name}: unknown cooling fluid {self.tfmr.cool_fluid!r}")

        # Parameters based on cooling mode type; entered exponents override the Annex G defaults
        for i in range(self.tfmr.num_stages):
            if self.tfmr.cool_type[i] == CoolingType.ONAN:
                x, y, z = 0.5, 0.8, 0.5
                Theta_dor = self.tfmr.Theta_tor[i]
            elif self.tfmr.cool_type[i] == CoolingType.ONAF:
                x, y, z = 0.5, 0.9, 0.5
                Theta_dor = self.tfmr.Theta_tor[i]
            elif self.tfmr.cool_type[i] == CoolingType.OFAF:
                x, y, z = 0.5, 0.9, 1.0
                Theta_dor = self.tfmr.Theta_wr[i]
            elif self.tfmr.cool_type[i] == CoolingType.ODAF:
                x, y, z = 1.0, 1.0, 1.0
                Theta_dor = self.tfmr.Theta_tor[i]
            else:
                raise ValueError(f"{self.tfmr.name}: unknown cooling type {self.tfmr.cool_type[i]!r} for stage {i + 1}")
            self.x[i] = as_number(self.tfmr.x[i]) or x
            self.y[i] = as_number(self.tfmr.y[i]) or y
            self.z[i] = as_number(self.tfmr.z[i]) or z

            self.T_wg[i] = self.tfmr.T_ar[i] + self.tfmr.Theta_wg[i]
            self.T_wr[i] = self.tfmr.T_ar[i] + self.tfmr.Theta_wr[i]
            self.T_hsr[i] = self.tfmr.T_ar[i] + self.tfmr.Theta_hsr[i]
            self.T_tor[i] = self.tfmr.T_ar[i] + self.tfmr.Theta_tor[i]
            self.T_bor[i] = self.tfmr.T_ar[i] + Theta_bor[i]
            self.T_tdor[i] = self.tfmr.T_ar[i] + Theta_dor
            self.T_wor[i] = (self.tfmr.H_hs[i] * (self.T_tdor[i] - self.T_bor[i])) + self.T_bor[i]
            self.T_daor[i] = (self.T_tdor[i] + self.T_bor[i]) / 2
            self.T_aor[i] = (self.T_tor[i] + self.T_bor[i]) / 2
            X_k2 = (self.tfmr.MVA_base[i] / self.tfmr.MVA_loss) ** 2
            T_k2 = (self.T_k + self.T_wg[i]) / (self.T_k + self.tfmr.T_loss)
            self.P_w_kW[i] = X_k2 * self.tfmr.P_wt_kW * T_k2
            self.P_e_kW[i] = X_k2 * self.tfmr.P_et_kW / T_k2
            self.P_s_kW[i] = X_k2 * self.tfmr.P_st_kW / T_k2
            self.P_c_kW[i] = self.tfmr.P_ct_kW
            self.P_t_kW[i] = self.P_w_kW[i] + self.P_e_kW[i] + self.P_s_kW[i] + self.P_c_kW[i]
            self.PU_elhs[i] = max(self.tfmr.PU_elhs[i], self.P_e_kW[i] / self.P_w_kW[i])
            T_khs = (self.T_hsr[i] + self.T_k) / (self.T_wg[i] + self.T_k)
            self.P_whs_kW[i] = T_khs * self.P_w_kW[i]
            self.P_ehs_kW[i] = self.PU_elhs[i] * self.P_whs_kW[i]
            T = (self.T_wr[i] + self.T_daor[i]) / 2
            self.Mu_wr[i] = self.visc(self.D, self.G, T)
            T = (self.T_hsr[i] + self.T_wor[i]) / 2
            self.Mu_hsr[i] = self.visc(self.D, self.G, T)

        # The heat-loss terms in temp_calc divide by these rated gradients and raise them to fractional powers
        problems = [
            f"stage {i + 1}: {name} must be positive, got {value:.2f} C"
            for i in range(self.tfmr.num_stages)
            for name, value in (
                ("rated winding to duct oil gradient", self.T_wr[i] - self.T_daor[i]),
                ("rated hot spot to hot spot oil gradient", self.T_hsr[i] - self.T_wor[i]),
            )
            if value <= 0.0
        ]

        # Thermal capacities, per cooling stage. MwCpw is backed out of each stage's winding time constant,
        # so the winding responds with that stage's Tau_w; the core and tank get whatever weight is left.
        C_pst = 3.51 / 1000.0
        W_fl = self.tfmr.V_fluid * 231.0 * Rho_f
        for i in range(self.tfmr.num_stages):
            gradient = self.T_wr[i] - self.T_daor[i]
            if gradient <= 0.0:
                continue  # Already reported above
            self.MwCpw[i] = (self.P_e_kW[i] + self.P_w_kW[i]) * self.tfmr.Tau_w[i] / gradient
            W_wdg = self.MwCpw[i] / C_pw
            if W_wdg > self.tfmr.W_cc:
                problems.append(
                    f"stage {i + 1}: winding time constant Tau_w ({self.tfmr.Tau_w[i]:g} min) implies {W_wdg:,.0f} lb "
                    f"of winding, more than the core and coil weight W_cc ({self.tfmr.W_cc:,.0f} lb)"
                )
            self.SUM_MCp[i] = C_pst * (self.tfmr.W_tank + self.tfmr.W_cc - W_wdg) + C_pf * W_fl  # tank, core without the windings, oil

        raise_if_errors(problems, f"{self.tfmr.name}: inconsistent transformer data for the {self.model_type} model")

    def rated_start(self, air_temp_C: float, stage: int = 0) -> Temps:
        """Temperatures at a stage's rated rises, referred to air_temp_C instead of rated ambient."""
        self.check_stage(stage)
        start = Temps()
        start.stage = stage
        start.T_a = air_temp_C
        start.T_bo = air_temp_C + self.T_bor[stage] - self.tfmr.T_ar[stage]
        start.T_ao = air_temp_C + self.T_aor[stage] - self.tfmr.T_ar[stage]
        start.T_to = air_temp_C + self.tfmr.Theta_tor[stage]
        start.T_dao = air_temp_C + self.T_daor[stage] - self.tfmr.T_ar[stage]
        start.T_tdo = air_temp_C + self.T_tdor[stage] - self.tfmr.T_ar[stage]
        start.T_wo = air_temp_C + self.T_wor[stage] - self.tfmr.T_ar[stage]
        start.T_w = air_temp_C + self.tfmr.Theta_wr[stage]
        start.T_hs = air_temp_C + self.tfmr.Theta_hsr[stage]
        return start

    def _Qw_lost(self, stage: int, T_w: float, T_dao: float) -> float:
        """Heat the average winding loses to duct oil at average temperature T_dao."""
        if T_w >= T_dao:
            if self.tfmr.cool_type[stage] == CoolingType.ODAF:
                return (T_w - T_dao) / (self.T_wr[stage] - self.T_daor[stage]) * (self.P_w_kW[stage] + self.P_e_kW[stage])
            else:
                Mu_w = self.visc(self.D, self.G, (T_w + T_dao) / 2)
                return (((T_w - T_dao) / (self.T_wr[stage] - self.T_daor[stage])) ** 1.25) * \
                    ((self.Mu_wr[stage] / Mu_w)) ** 0.25 * (self.P_w_kW[stage] + self.P_e_kW[stage])

        return 0.0

    def _dT_do(self, stage: int, T_w: float, T_bo: float, guess: float) -> float:
        """Top-of-duct rise over bottom oil consistent with the heat the winding loses to the duct.

        The rise d satisfies d = (T_tdor - T_bor) * (Q_wlost / P_we)^x, with Q_wlost taken at the duct
        average T_bo + d/2. The answer lies between 0 and the rise that brings the duct average up to the
        winding, 2 * (T_w - T_bo). Newton's method from the previous step's rise usually needs only a few
        iterations; a step that would leave that range halves it instead.
        """
        def g(d: float) -> float:  # Zero at the answer, negative below it and positive above
            Q_wlost = self._Qw_lost(stage, T_w, T_bo + d / 2)
            P_we = self.P_w_kW[stage] + self.P_e_kW[stage]
            return d - (self.T_tdor[stage] - self.T_bor[stage]) * (Q_wlost / P_we) ** self.x[stage]

        lo, hi = 0.0, 2.0 * (T_w - T_bo)
        if hi <= 0.0:
            return 0.0
        d = min(max(guess, lo), hi)
        for _ in range(60):
            g_d = g(d)
            if abs(g_d) < 1e-9:
                break
            if g_d > 0.0:
                hi = d
            else:
                lo = d
            # The slope is at least 1, since the heat loss falls as the duct oil warms. The step is relative to d
            # so that it still registers if a run is diverging to enormous temperatures.
            h = 1e-6 * max(1.0, d)
            slope = (g(d + h) - g_d) / h
            newton = d - g_d / slope if slope > 0.0 else hi
            d = newton if lo < newton < hi else (lo + hi) / 2
        return d

    def temp_calc(self, in_temps: Temps, out_temps: Temps, DT: float) -> None:
        i = self.cool_switch(in_temps)
        out_temps.stage = i
        L = abs(out_temps.L) * self.tfmr.MVA_base[0] / self.tfmr.MVA_base[i]

        # Working copies of the starting winding and hot spot temperatures, so the clamps below leave in_temps alone
        T_w = in_temps.T_w
        T_hs = in_temps.T_hs
        T_bo = in_temps.T_bo
        # Temperature correction factor (average winding)
        K_w = (T_w + self.T_k) / (self.T_wg[i] + self.T_k)
        T_w = max(T_w, T_bo)
        # Heat generated by winding (average)
        Q_wgen = L * L * ((K_w * self.P_w_kW[i]) + (self.P_e_kW[i] / K_w))
        # The duct oil has no thermal mass, so its rise and the winding's heat loss to it are solved
        # together. Using the previous step's duct oil, as the BASIC does, can lock into a two-step oscillation.
        dT_do = self._dT_do(i, T_w, T_bo, guess=in_temps.T_tdo - in_temps.T_bo)
        Q_wlost = self._Qw_lost(i, T_w, T_bo + dT_do / 2)
        # Heat balance to calculate average winding temperature
        out_temps.T_w = T_w + (Q_wgen - Q_wlost) * DT / self.MwCpw[i]
        # Temperature at the top of winding duct, and the duct average
        out_temps.T_tdo = T_bo + dT_do
        out_temps.T_dao = T_bo + dT_do / 2
        # Winding duct oil temperature adjacent to hot spot
        # This deviates slightly from the old Annex G BASIC code (line 1810)
        # The old code would get weird in H_hs < 1.0
        out_temps.T_wo = in_temps.T_bo + self.tfmr.H_hs[i] * (max(out_temps.T_tdo, in_temps.T_to) - in_temps.T_bo)
        # Temperature correction factor (hot spot)
        K_hs = (T_hs + self.T_k) / (self.T_hsr[i] + self.T_k)
        T_hs = max(T_hs, out_temps.T_w)
        T_hs = max(T_hs, out_temps.T_wo)
        # Heat generated at hot spot
        # Note that P_ehs includes an increased eddy loss at hot spot
        Q_hsgen = L * L * ((K_hs * self.P_whs_kW[i]) + (self.P_ehs_kW[i] / K_hs))
        # Heat loss by winding at hot spot to local oil (T_wo)
        if self.tfmr.cool_type[i] == CoolingType.ODAF:
            Q_hslost = (((T_hs - out_temps.T_wo) / (self.T_hsr[i] - self.T_wor[i])) ** 1) * (self.P_whs_kW[i] + self.P_ehs_kW[i])
        else:  # ONAN, ONAF or OFAF
            T = (T_hs + out_temps.T_wo) / 2
            Mu_hs = self.visc(self.D, self.G, T)
            Q_hslost = (((T_hs - out_temps.T_wo) / (self.T_hsr[i] - self.T_wor[i])) ** 1.25) * ((self.Mu_hsr[i] / Mu_hs) ** 0.25) * (self.P_whs_kW[i] + self.P_ehs_kW[i])
        # Heat balance to calculate winding hot spot temperature
        out_temps.T_hs = T_hs + (Q_hsgen - Q_hslost) * DT / self.MwCpw[i]
        # Heat generated by losses
        Q_gen = Q_wlost + (L * L * self.P_s_kW[i] / K_w) + self.P_c_kW[i]
        # Heat lost by oil to air (based on average oil temperature)
        # Sign-preserving power: oil colder than air gains heat instead of going complex
        oil_ratio = (in_temps.T_ao - out_temps.T_a) / (self.T_aor[i] - self.tfmr.T_ar[i])
        Q_olost = copysign(abs(oil_ratio) ** (1 / self.y[i]), oil_ratio) * self.P_t_kW[i]
        # Heat balance to calculate oil temperatures. The average oil is carried as its own
        # state, as the BASIC's TFAVE is, so holding the bottom oil at the air adds no heat.
        out_temps.T_ao = in_temps.T_ao + (Q_gen - Q_olost) * DT / self.SUM_MCp[i]
        delta_T_to_bo = ((max(Q_olost, 0.0) / self.P_t_kW[i]) ** self.z[i]) * (self.T_tor[i] - self.T_bor[i])
        out_temps.T_bo = out_temps.T_ao - delta_T_to_bo / 2.0
        out_temps.T_to = out_temps.T_ao + delta_T_to_bo / 2.0
        out_temps.T_bo = max(out_temps.T_bo, out_temps.T_a)
        out_temps.T_tdo = max(out_temps.T_tdo, out_temps.T_bo)