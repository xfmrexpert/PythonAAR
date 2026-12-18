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

"""Shared transformers for the tests, all built from the IEEE C57.91 example."""

import pytest

from pythonaar.ieee_example import IEEE_example_tfmr
from pythonaar.transformer import CoolingType, ModelType, Transformer


def annex_g_tfmr() -> Transformer:
    """The C57.91-1995 Annex G (LOADT) example: the IEEE example with its 25 C bottom oil rise."""
    xfmr = IEEE_example_tfmr()
    xfmr.model_type = ModelType.BottomOil
    xfmr.Theta_bor[0] = 25.0
    return xfmr


def two_stage_tfmr() -> Transformer:
    """The IEEE example as ONAN/ONAF, with fans on at 100 C hot spot and off at 90 C."""
    xfmr = IEEE_example_tfmr()
    xfmr.num_stages = 2
    xfmr.cool_type[0] = CoolingType.ONAN
    xfmr.MVA_base[0] = 31.4
    xfmr.cool_type[1] = CoolingType.ONAF
    xfmr.MVA_base[1] = 52.267
    for name in ("Tau_w", "T_ar", "Theta_tor", "Theta_wg", "Theta_wr", "Theta_hsr", "H_hs", "PU_elhs"):
        getattr(xfmr, name)[1] = getattr(xfmr, name)[0]
    xfmr.switch_up[0] = 100.0
    xfmr.switch_down[1] = 90.0
    return xfmr


@pytest.fixture
def top_oil_tfmr() -> Transformer:
    return IEEE_example_tfmr()


@pytest.fixture
def bottom_oil_tfmr() -> Transformer:
    return annex_g_tfmr()


@pytest.fixture
def two_stage() -> Transformer:
    return two_stage_tfmr()
