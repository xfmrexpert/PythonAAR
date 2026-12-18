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

import copy
import functools
import math
from collections.abc import Callable
from pathlib import Path

from openpyxl import Workbook

import numpy as np
import matplotlib.pyplot as plt

from .thermal_model import (
    RatingResult,
    SimulationResult,
    ThermalModel,
)

# Air temperature grid (C), (N, 3) normal / LTE / STE ratings (MVA), and what limits each
AARTable = tuple[np.ndarray, np.ndarray, list[list[str]]]


def FtoC(temp_F: float) -> float:
    return (temp_F - 32.0) * 5.0 / 9.0

def _all_cooling_in_service(calc: Callable[..., RatingResult]) -> Callable[..., RatingResult]:
    """Rate in the rating stage (the top, or the manual stage) with no fan switching.

    With hot spot fan control the steady state depends on the search path
    (hysteresis) and can cycle without settling, which the search reads as a
    limit violation.
    """
    @functools.wraps(calc)
    def wrapper(model: ThermalModel, *args, **kwargs) -> RatingResult:
        held = model.hold_stage
        model.hold_stage = True
        try:
            return calc(model, *args, **kwargs)
        finally:
            model.hold_stage = held
    return wrapper

@_all_cooling_in_service
def calc_normal_AAR_at(model: ThermalModel, 
                       air_temp_C: float, 
                       max_HS_C: float, 
                       max_TO_C: float,
                       max_LOL_pct: float, 
                       max_load_PU: float, 
                       LOL_window_hrs: float = 24.0) -> RatingResult:
    """Search in MVA, with the PU cap based on the highest nameplate MVA. The model must be initialized."""
    if not np.isfinite(max_load_PU) or max_load_PU < 0:
        raise ValueError("max_load_PU must be finite and nonnegative")
    xfmr = model.tfmr
    max_load_MVA = max_load_PU * xfmr.PU_base
    stage = model.rating_stage()

    settled = model.rated_start(air_temp_C, stage)

    def steady_state(load_MVA: float) -> tuple[float, float, float]:
        nonlocal settled
        try:
            # Warm start from the last evaluation; the search visits nearby loads
            settled = model.run_to_steady_state(air_temp_C, load_MVA / xfmr.MVA_base[0], settled)
        except (OverflowError, RuntimeError):
            # A load the model cannot settle at is well past every limit
            return math.inf, math.inf, math.inf
        return settled.T_to, settled.T_hs, model.aging_factor(settled.T_hs)

    def margins(load_MVA: float) -> tuple[float, float, float]:
        T_to, T_hs, F_aa = steady_state(load_MVA)
        return (max_TO_C - T_to, max_HS_C - T_hs, max_LOL_pct - model.loss_of_life(F_aa, hours=LOL_window_hrs))

    # Find L_MVA that meets but does not exceed TO, HS, and FAA limits.
    # All three responses rise monotonically with load, so the smallest of the
    # three margins is negative if and only if some limit is exceeded.
    result = RatingResult()
    if min(margins(0.0)) < 0:
        result.temps = copy.copy(settled)
        return result  # Ambient alone exceeds a limit

    lo_MVA = 0.0
    hi_MVA = max_load_MVA
    if min(margins(hi_MVA)) >= 0:
        lo_MVA = hi_MVA
    else:
        for _ in range(60):
            mid_MVA = (lo_MVA + hi_MVA) / 2
            if min(margins(mid_MVA)) < 0:
                hi_MVA = mid_MVA
            else:
                lo_MVA = mid_MVA

    result.L = lo_MVA / xfmr.MVA_base[stage]
    result.L_MVA = lo_MVA
    result.T_to, result.T_hs, result.F_aa = steady_state(lo_MVA)
    result.LOL_pct = model.loss_of_life(result.F_aa, hours=LOL_window_hrs)
    binding = margins(lo_MVA)
    code = "PU" if lo_MVA == max_load_MVA else ("TO", "HS", "LOL")[binding.index(min(binding))]
    result.limited_by = model.label_limit(code)
    result.temps = copy.copy(settled)
    return result

@_all_cooling_in_service
def calc_emergency_AAR_at(model: ThermalModel, 
                          air_temp_C: float, 
                          preload: RatingResult, 
                          duration_hrs: float, 
                          emerg_max_HS_C: float, 
                          emerg_max_TO_C: float, 
                          emerg_max_LOL_pct: float, 
                          max_load_PU: float, 
                          LOL_window_hrs: float = 24.0) -> RatingResult:
    """Search emergency MVA, with the PU cap based on the highest nameplate MVA.

    Search tolerance is 1e-4 MVA. Return to the normal preload for the rest
    of the day after duration_hrs.
    """
    if not np.isfinite(max_load_PU) or max_load_PU < 0:
        raise ValueError("max_load_PU must be finite and nonnegative")

    xfmr = model.tfmr

    max_load_MVA = max_load_PU * xfmr.PU_base
    # Start from the steady state the normal rating settled at
    stage = model.rating_stage()
    start = copy.copy(preload.temps)
    start.T_a = air_temp_C

    # Aging has to be integrated over the whole day, so the run continues at the
    # normal rating once the contingency period ends.
    preload_stage0_PU = preload.L_MVA / xfmr.MVA_base[0]

    def simulate(load_MVA: float) -> SimulationResult:
        load_stage0_PU = load_MVA / xfmr.MVA_base[0]
        if duration_hrs < LOL_window_hrs:
            time_h = [0.0, duration_hrs, duration_hrs+.01, LOL_window_hrs]
            load_pu = [load_stage0_PU, load_stage0_PU, preload_stage0_PU, preload_stage0_PU]
        else:
            time_h = [0.0, duration_hrs]
            load_pu = [load_stage0_PU, load_stage0_PU]
        try:
            return model.run_temperaturecalc(time_h, load_pu, [air_temp_C] * len(time_h), 5, start)
        except OverflowError:
            # A load the model cannot integrate is well past every limit
            overrun = SimulationResult()
            overrun.T_to_max = math.inf
            overrun.T_hs_max = math.inf
            overrun.LOL_pct = math.inf
            return overrun

    def margins(sim: SimulationResult) -> tuple[float, float, float]:
        return (
            emerg_max_TO_C - sim.T_to_max,
            emerg_max_HS_C - sim.T_hs_max,
            emerg_max_LOL_pct - sim.LOL_pct,
        )

    result = RatingResult()
    if min(margins(simulate(0.0))) < 0:
        return result  # The preload alone already exceeds an emergency limit

    lo_MVA = 0.0
    hi_MVA = max_load_MVA
    if min(margins(simulate(hi_MVA))) >= 0:
        lo_MVA = hi_MVA
    else:
        while hi_MVA - lo_MVA > 1e-4:
            mid_MVA = (lo_MVA + hi_MVA) / 2
            if min(margins(simulate(mid_MVA))) < 0:
                hi_MVA = mid_MVA
            else:
                lo_MVA = mid_MVA

    sim = simulate(lo_MVA)
    result.L = lo_MVA / xfmr.MVA_base[stage]
    result.L_MVA = lo_MVA
    result.T_to = sim.T_to_max
    result.T_hs = sim.T_hs_max
    result.F_aa = sim.A_eq
    result.LOL_pct = sim.LOL_pct
    binding = margins(sim)
    code = "PU" if lo_MVA == max_load_MVA else ("TO", "HS", "LOL")[binding.index(min(binding))]
    result.limited_by = model.label_limit(code)
    return result

def calc_aar_table(
    model: ThermalModel,
    LTE_duration_hrs: float,
    STE_duration_hrs: float,
    norm_max_HS_C: float,
    norm_max_TO_C: float,
    norm_max_LOL_pct: float,
    norm_max_load_PU: float,
    LTE_max_HS_C: float,
    LTE_max_TO_C: float,
    LTE_max_LOL_pct: float,
    LTE_max_load_PU: float,
    STE_max_HS_C: float,
    STE_max_TO_C: float,
    STE_max_LOL_pct: float,
    STE_max_load_PU: float,
    Ta_lo: float = -30.0,
    Ta_hi: float = 45.0,
    step: float = 2.5
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Normal, LTE, and STE ratings at each air temperature.

    Return the temperature grid, an (N, 3) MVA array, and matching limiting
    factors. Columns are ordered normal, LTE, STE. Both emergency ratings
    start from the same normal preload at a constant ambient temperature.
    """
    if not np.isfinite([Ta_lo, Ta_hi, step]).all() or step <= 0 or Ta_hi < Ta_lo:
        raise ValueError("Temperature bounds must be finite and ordered, with a positive step")

    xfmr = model.tfmr

    grid = np.arange(Ta_lo, Ta_hi + step / 2, step)
    ratings_MVA = np.empty((len(grid), 3))
    limited_by: list[list[str]] = []
    
    model.init_model()
    
    for index, temperature in enumerate(grid):
        air_temp_C = float(temperature)
        preload = calc_normal_AAR_at(model, air_temp_C, norm_max_HS_C, norm_max_TO_C, norm_max_LOL_pct, norm_max_load_PU)
        LTE = calc_emergency_AAR_at(
            model, air_temp_C, preload, LTE_duration_hrs, LTE_max_HS_C, LTE_max_TO_C, LTE_max_LOL_pct, LTE_max_load_PU
        )
        STE = calc_emergency_AAR_at(
            model, air_temp_C, preload, STE_duration_hrs, STE_max_HS_C, STE_max_TO_C, STE_max_LOL_pct, STE_max_load_PU
        )
        results = (preload, LTE, STE)
        ratings_MVA[index] = [result.L_MVA for result in results]
        limited_by.append([result.limited_by for result in results])

    return grid, ratings_MVA, limited_by

def print_aar_table(
    grid: np.ndarray,
    ratings_MVA: np.ndarray,
    limited_by: list[list[str]],
    air_temp_units: str = "F",
) -> None:
    """Print an AAR table in F or C; the input grid is always in Celsius."""
    air_temp_units = air_temp_units.upper()
    if air_temp_units not in ("F", "C"):
        raise ValueError("air_temp_units must be 'F' or 'C'")
    display_grid = grid * 9.0 / 5.0 + 32.0 if air_temp_units == "F" else grid

    header = (
        f"{f'Air ({air_temp_units})':>8}  {'Normal (MVA)':>12} {'Limit':>5}"
        f"  {'LTE (MVA)':>12} {'Limit':>5}  {'STE (MVA)':>12} {'Limit':>5}"
    )
    print(header)
    print("-" * len(header))
    for air_temp, ratings, limits in zip(display_grid, ratings_MVA, limited_by):
        print(
            f"{air_temp:8.2f}  {ratings[0]:12.1f} {limits[0]:>5}"
            f"  {ratings[1]:12.1f} {limits[1]:>5}  {ratings[2]:12.1f} {limits[2]:>5}"
        )

def rating_labels(LTE_duration_hrs: float, STE_duration_hrs: float) -> tuple[str, str, str]:
    """Display names for the normal, LTE, and STE ratings, e.g. 'LTE (4 hr)', 'STE (15 min)'."""
    def duration(hrs: float) -> str:
        return f"{hrs:g} hr" if hrs >= 1.0 else f"{hrs * 60:g} min"
    return "Normal (continuous)", f"LTE ({duration(LTE_duration_hrs)})", f"STE ({duration(STE_duration_hrs)})"

def limit_styles() -> dict[str, tuple[str, str]]:
    """Limiting factor code -> (description, color)."""
    return {
        "LOL": ("Aging limited", "tab:blue"),
        "TO": ("Top oil limited", "tab:orange"),
        "HS": ("Hot spot limited", "tab:red"),
        "PU": ("Load cap limited", "tab:green"),
        "": ("No capacity", "black"),
    }

def plot_aar(
    name: str,
    aar_table: tuple[np.ndarray, np.ndarray, list[list[str]]],
    output_path: Path,
    rating_names: tuple[str, str, str],
    nameplate_MVA: float | None = None,
) -> None:
    """Each rating as a line, with a dot at each air temperature colored by what limits it."""
    line_colors = ("tab:blue", "tab:purple", "tab:brown")
    grid_C, ratings_MVA, limited_by = aar_table
    air_F = grid_C * 9.0 / 5.0 + 32.0

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for column, (label, color) in enumerate(zip(rating_names, line_colors)):
        ax.plot(air_F, ratings_MVA[:, column], color=color, linewidth=1.0, label=label, zorder=1)

    # A model built from several parts can prefix the part that set the limit (see ThermalModel.label_limit)
    codes = [[(limit.split() or [""])[-1] for limit in row] for row in limited_by]
    for code, (description, color) in limit_styles().items():
        points = [
            (air_F[i], ratings_MVA[i, column])
            for i, row in enumerate(codes)
            for column, row_code in enumerate(row)
            if row_code == code
        ]
        if points:
            x, y = zip(*points)
            ax.scatter(x, y, color=color, s=30, label=description, zorder=2)

    if nameplate_MVA:
        ax.axhline(nameplate_MVA, color="0.3", linestyle="--", linewidth=1.0, zorder=0)
        ax.text(air_F[0], nameplate_MVA, f" Nameplate {nameplate_MVA:g} MVA", va="bottom", color="0.3")

    ax.set_title(f"{name} - rating vs. air temperature")
    ax.set_xlabel("Air temperature (deg F)")
    ax.set_ylabel("Rating (MVA)")
    ax.set_xticks(np.arange(np.ceil(air_F[0] / 10) * 10, air_F[-1] + 0.5, 10))
    ax.grid(True, alpha=0.3)
    # Below the axes, so it never covers a rating curve
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def default_aar_limits() -> dict[str, float]:
    """Durations and limits for the normal, LTE, and STE ratings."""
    return dict(
        LTE_duration_hrs=4.0,
        STE_duration_hrs=0.25,
        norm_max_HS_C=120.0,
        norm_max_TO_C=105.0,
        norm_max_LOL_pct=0.0133,
        norm_max_load_PU=2.0,
        LTE_max_HS_C=140.0,
        LTE_max_TO_C=110.0,
        LTE_max_LOL_pct=0.25,
        LTE_max_load_PU=2.0,
        STE_max_HS_C=140.0,
        STE_max_TO_C=110.0,
        STE_max_LOL_pct=0.25,
        STE_max_load_PU=2.0,
    )

def _sheet_title(name: str, used: set[str]) -> str:
    """Make an Excel-legal sheet name (31 chars, no []:*?/\\) that is unique in the workbook."""
    base = "".join("_" if c in '[]:*?/\\' else c for c in name)[:31] or "Sheet"
    title = base
    suffix = 2
    while title.lower() in used:
        tag = f" ({suffix})"
        title = base[: 31 - len(tag)] + tag
        suffix += 1
    used.add(title.lower())
    return title


def write_aar_workbook(
    tables: list[tuple[str, tuple[np.ndarray, np.ndarray, list[list[str]]]]], output_path: Path
) -> None:
    """Write one sheet per transformer with the air temperature, ratings, and limiting factors."""
    wb = Workbook()
    wb.remove(wb.active)
    used: set[str] = set()
    for name, (grid_C, ratings_MVA, limited_by) in tables:
        ws = wb.create_sheet(_sheet_title(name, used))
        ws.append([
            "Air (F)", "Air (C)",
            "Normal (MVA)", "Normal Limit",
            "LTE (MVA)", "LTE Limit",
            "STE (MVA)", "STE Limit",
        ])
        for air_C, ratings, limits in zip(grid_C, ratings_MVA, limited_by):
            ws.append([
                round(float(air_C) * 9.0 / 5.0 + 32.0, 2), round(float(air_C), 2),
                float(ratings[0]), limits[0],
                float(ratings[1]), limits[1],
                float(ratings[2]), limits[2],
            ])
        ws.freeze_panes = "A2"
    wb.save(output_path)

def CalcAllAARs(
    models: list[ThermalModel],
    output_dir: Path = Path("AAR"),
    workbook_name: str = "AAR_Tables.xlsx",
    air_temp_min_F: float = -30.0,
    air_temp_max_F: float = 120.0,
    air_temp_step_F: float = 5.0,
    aar_limits: dict[str, float] = default_aar_limits()
) -> list[tuple[str, tuple[np.ndarray, np.ndarray, list[list[str]]]]]:
    """Calculate the AARs of every model's transformer or unit, saving one plot each and one workbook of tables.

    Return (name, AAR table) for each, in order.
    """
    output_dir.mkdir(exist_ok=True)

    aar_kwargs: dict[str, float] = dict(
        **aar_limits,
        Ta_lo=FtoC(air_temp_min_F),
        Ta_hi=FtoC(air_temp_max_F),
        step=air_temp_step_F * 5.0 / 9.0,
    )

    tables: list[tuple[str, tuple[np.ndarray, np.ndarray, list[list[str]]]]] = []
    names = rating_labels(aar_limits["LTE_duration_hrs"], aar_limits["STE_duration_hrs"])
    for model in models:
        xfmr = model.tfmr
        model_type = xfmr.model_type.value

        print(f"\n{xfmr.name} ({model_type})")
        AAR_table = calc_aar_table(model, **aar_kwargs)
        print_aar_table(*AAR_table)
        nameplate_MVA = xfmr.MVA_base[xfmr.num_stages - 1]
        plot_aar(f"{xfmr.name} ({model_type})", AAR_table, output_dir / f"{xfmr.name}_AAR.png", names, nameplate_MVA)
        tables.append((xfmr.name, AAR_table))

    write_aar_workbook(tables, output_dir / workbook_name)
    return tables