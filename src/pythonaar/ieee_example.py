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

from .thermal_model import Transformer, CoolingType, WdgMaterial, FluidType

def IEEE_example_tfmr() -> Transformer:
    xfmr = Transformer(name="IEEE C57.91 example")

    xfmr.num_stages = 1
    
    xfmr.cool_type[0] = CoolingType.ONAF
    xfmr.MVA_base[0] = 52.267
    xfmr.T_ar[0] = 30.0  # rated ambient
    xfmr.Theta_tor[0] = 55.0
    xfmr.Theta_wg[0] = 65.0  # 65 Deg Rise
    xfmr.Theta_wr[0] = 63.0
    xfmr.Theta_hsr[0] = 80.0
    xfmr.Tau_w[0] = 5.0
    xfmr.H_hs[0] = 1.0
    xfmr.PU_elhs[0] = 0.0

    # Losses
    xfmr.MVA_loss = 28.0
    xfmr.T_loss = 75.0
    xfmr.P_ct_kW = 36.986  # Core loss
    xfmr.P_wt_kW = 51.690  # Assume all load loss is I2R
    xfmr.P_et_kW = 0.0
    xfmr.P_st_kW = 21.078

    xfmr.W_cc = 75600.0
    xfmr.W_tank = 31400.0
    xfmr.V_fluid = 4910.0

    xfmr.wdg_mat = WdgMaterial.Copper
    xfmr.cool_fluid = FluidType.Oil

    return xfmr

