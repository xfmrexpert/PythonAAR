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
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from openpyxl import Workbook

import numpy as np
import matplotlib.pyplot as plt

from .thermal_model import (
    RatingResult,
    SimulationResult,
    Temps,
    ThermalModel,
)
from .transformer import Transformer

# Air temperature grid (C), (N, 3) normal / LTE / STE ratings (MVA), and what limits each
AARTable = tuple[np.ndarray, np.ndarray, list[list[str]]]


def FtoC(temp_F: float) -> float:
    return (temp_F - 32.0) * 5.0 / 9.0

# Load cycles: 24 hourly values, each holding for its hour
HOURS_PER_CYCLE = 24


@dataclass
class DailyCycle:
    """24 hourly air temperatures and loads, each value holding for its hour.

    Loads are in MVA, or with load_in_MVA False, per unit of the transformer's PU_base.
    """
    air_temp_C: Sequence[float]
    load: Sequence[float]
    load_in_MVA: bool = False

    def __post_init__(self) -> None:
        for name in ("air_temp_C", "load"):
            values = getattr(self, name)
            if len(values) != HOURS_PER_CYCLE or not np.isfinite(values).all():
                raise ValueError(f"{name} must be {HOURS_PER_CYCLE} finite hourly values")
        if min(self.load) < 0:
            raise ValueError("load must not be negative")

    @classmethod
    def flat(cls, air_temp_C: float, load: float, load_in_MVA: bool = False) -> "DailyCycle":
        return cls([air_temp_C] * HOURS_PER_CYCLE, [load] * HOURS_PER_CYCLE, load_in_MVA)

    def loads_MVA(self, xfmr: Transformer) -> list[float]:
        return [float(v) if self.load_in_MVA else float(v) * xfmr.PU_base for v in self.load]

    def times_h(self) -> list[float]:
        """Hour boundaries with each interior one repeated, so each hour's value is a step."""
        return [float(t) for h in range(HOURS_PER_CYCLE) for t in (h, h + 1)]

    def air_profile(self) -> list[float]:
        return [float(v) for v in self.air_temp_C for _ in range(2)]


@dataclass
class CycleRatingResult:
    L_MVA: float = 0.0  # Rating: the peak load of the scaled rating cycle
    scale: float = 0.0  # Factor applied to the rating cycle's loads
    T_to: float = 0.0  # Peak top oil temperature over the rating cycle
    T_hs: float = 0.0  # Peak hot spot temperature over the rating cycle
    LOL_pct: float = 0.0  # Loss of life over the rating cycle, in percent of normal insulation life
    limited_by: str = ""  # "TO", "HS", "LOL" or "PU"
    simulation: SimulationResult = field(default_factory=SimulationResult)  # The rating cycle at the rating
    preload: SimulationResult = field(default_factory=SimulationResult)  # The settled preload cycle


def _scan_step_MVA(model: ThermalModel, scan_step_pct: float) -> float | None:
    """Scan step for the rating search when the cooling switches automatically, else None to bisect.

    With automatic switching, temperatures need not rise steadily with load: between the switch points
    the cooling can cycle, and with top oil control the hot spot can overshoot before the fans start.
    """
    if not model.tfmr.switches_automatically():
        return None
    if not np.isfinite(scan_step_pct) or scan_step_pct <= 0:
        raise ValueError("scan_step_pct must be positive")
    return scan_step_pct / 100 * model.tfmr.PU_base


def _highest_load(passes: Callable[[float], bool], max_MVA: float, scan_step_MVA: float | None,
                  tol_MVA: float = 1e-4) -> float:
    """Highest load from 0 to max_MVA at which it and every lower load pass; passes(0.0) must be True.

    Without a scan step, temperatures are taken to rise with load and the range is bisected. With one,
    loads are tried upward in steps to the first failure, then bisected within that step, so a band of
    failing loads narrower than the step can be missed.
    """
    lo_MVA, hi_MVA = 0.0, max_MVA
    if scan_step_MVA is None:
        if passes(hi_MVA):
            return hi_MVA
    else:
        while lo_MVA < max_MVA:
            next_MVA = min(lo_MVA + scan_step_MVA, max_MVA)
            if not passes(next_MVA):
                hi_MVA = next_MVA
                break
            lo_MVA = next_MVA
        else:
            return max_MVA
    while hi_MVA - lo_MVA > tol_MVA:
        mid_MVA = (lo_MVA + hi_MVA) / 2
        if passes(mid_MVA):
            lo_MVA = mid_MVA
        else:
            hi_MVA = mid_MVA
    return lo_MVA


def _limit_code(margins: tuple[float, float, float], load_MVA: float, max_load_MVA: float) -> str:
    """What limits a rating: the load cap if it was reached, otherwise the limit with the least margin."""
    if load_MVA == max_load_MVA and min(margins) >= 0:
        return "PU"
    return ("TO", "HS", "LOL")[margins.index(min(margins))]


def _overrun() -> SimulationResult:
    """A run the model could not integrate, which is well past every limit."""
    overrun = SimulationResult()
    overrun.T_to_max = overrun.T_hs_max = overrun.LOL_pct = math.inf
    return overrun


def calc_normal_AAR_at(model: ThermalModel,
                       air_temp_C: float,
                       max_HS_C: float,
                       max_TO_C: float,
                       max_LOL_pct: float,
                       max_load_PU: float,
                       LOL_window_hrs: float = 24.0,
                       scan_step_pct: float = 5.0) -> RatingResult:
    """Highest steady load, in MVA, within the limits and the PU cap. The model must be initialized.

    With the cooling held (Manual, or a single stage), the steady states are run in the rating stage.
    With automatic switching, every steady state starts from the same state, the start stage at its
    rated rises, as the result can depend on the path; a load at which the cooling cycles is judged
    by the hottest point of the cycle, aging included.
    """
    if not np.isfinite(max_load_PU) or max_load_PU < 0:
        raise ValueError("max_load_PU must be finite and nonnegative")
    xfmr = model.tfmr
    max_load_MVA = max_load_PU * xfmr.PU_base
    scan_step_MVA = _scan_step_MVA(model, scan_step_pct)
    switching = scan_step_MVA is not None
    start = model.rated_start(air_temp_C, model.start_stage() if switching else model.rating_stage())
    states: dict[float, Temps | None] = {}

    def steady_state(load_MVA: float) -> Temps | None:
        nonlocal start
        if load_MVA not in states:
            try:
                state = model.run_to_steady_state(
                    air_temp_C, load_MVA / xfmr.MVA_base[0], start, return_cycle_peak=True
                )
            except (OverflowError, RuntimeError):
                state = None  # A load the model cannot settle at is well past every limit
            if state is not None and not switching:
                start = state  # Warm start; the search visits nearby loads
            states[load_MVA] = state
        return states[load_MVA]

    def margins(load_MVA: float) -> tuple[float, float, float]:
        state = steady_state(load_MVA)
        if state is None:
            return -math.inf, -math.inf, -math.inf
        F_aa = model.aging_factor(state.T_hs)
        return (max_TO_C - state.T_to, max_HS_C - state.T_hs,
                max_LOL_pct - model.loss_of_life(F_aa, hours=LOL_window_hrs))

    result = RatingResult()
    load_MVA = 0.0
    if min(margins(0.0)) >= 0:
        load_MVA = _highest_load(lambda L: min(margins(L)) >= 0, max_load_MVA, scan_step_MVA)
    # Otherwise ambient alone exceeds a limit, and the rating is 0
    state = steady_state(load_MVA)
    result.limited_by = model.label_limit(_limit_code(margins(load_MVA), load_MVA, max_load_MVA))
    if state is None:
        return result
    result.L_MVA = load_MVA
    result.L = load_MVA / xfmr.MVA_base[state.stage]
    result.T_to, result.T_hs, result.F_aa = state.T_to, state.T_hs, model.aging_factor(state.T_hs)
    result.LOL_pct = model.loss_of_life(result.F_aa, hours=LOL_window_hrs)
    result.temps = copy.copy(state)
    return result


def calc_emergency_AAR_at(model: ThermalModel,
                          air_temp_C: float,
                          preload: RatingResult,
                          duration_hrs: float,
                          emerg_max_HS_C: float,
                          emerg_max_TO_C: float,
                          emerg_max_LOL_pct: float,
                          max_load_PU: float,
                          LOL_window_hrs: float = 24.0,
                          scan_step_pct: float = 5.0) -> RatingResult:
    """Highest emergency load, in MVA, within the limits and the PU cap, starting from the normal rating's steady state.

    The load returns to the normal preload for the rest of the day after duration_hrs. The cooling
    switches as set. Search tolerance is 1e-4 MVA.
    """
    if not np.isfinite(max_load_PU) or max_load_PU < 0:
        raise ValueError("max_load_PU must be finite and nonnegative")

    xfmr = model.tfmr
    max_load_MVA = max_load_PU * xfmr.PU_base
    scan_step_MVA = _scan_step_MVA(model, scan_step_pct)
    start = copy.copy(preload.temps)
    start.T_a = air_temp_C

    # Aging has to be integrated over the whole day, so the run continues at the
    # normal rating once the contingency period ends.
    preload_stage0_PU = preload.L_MVA / xfmr.MVA_base[0]
    runs: dict[float, SimulationResult] = {}

    def simulate(load_MVA: float) -> SimulationResult:
        if load_MVA not in runs:
            load_stage0_PU = load_MVA / xfmr.MVA_base[0]
            if duration_hrs < LOL_window_hrs:
                time_h = [0.0, duration_hrs, duration_hrs+.01, LOL_window_hrs]
                load_pu = [load_stage0_PU, load_stage0_PU, preload_stage0_PU, preload_stage0_PU]
            else:
                time_h = [0.0, duration_hrs]
                load_pu = [load_stage0_PU, load_stage0_PU]
            try:
                runs[load_MVA] = model.run_temperaturecalc(time_h, load_pu, [air_temp_C] * len(time_h), 5, start)
            except OverflowError:
                runs[load_MVA] = _overrun()
        return runs[load_MVA]

    def margins(load_MVA: float) -> tuple[float, float, float]:
        sim = simulate(load_MVA)
        return (
            emerg_max_TO_C - sim.T_to_max,
            emerg_max_HS_C - sim.T_hs_max,
            emerg_max_LOL_pct - sim.LOL_pct,
        )

    result = RatingResult()
    load_MVA = 0.0
    if min(margins(0.0)) >= 0:
        load_MVA = _highest_load(lambda L: min(margins(L)) >= 0, max_load_MVA, scan_step_MVA)
    # Otherwise even a light emergency load followed by the preload exceeds a limit, and the rating is 0
    sim = simulate(load_MVA)
    result.limited_by = model.label_limit(_limit_code(margins(load_MVA), load_MVA, max_load_MVA))
    result.L = load_MVA / xfmr.MVA_base[sim.final.stage]
    result.L_MVA = load_MVA
    result.T_to = sim.T_to_max
    result.T_hs = sim.T_hs_max
    result.F_aa = sim.A_eq
    result.LOL_pct = sim.LOL_pct
    return result


def calc_cycle_rating(model: ThermalModel,
                      preload: DailyCycle,
                      rating: DailyCycle,
                      max_HS_C: float,
                      max_TO_C: float,
                      max_LOL_pct: float,
                      max_load_PU: float,
                      scan_step_pct: float = 5.0) -> CycleRatingResult:
    """Rating for a daily rating cycle, after the preload cycle has settled. The model must be initialized.

    The preload cycle is repeated, from the start stage at its rated rises, until it ends where it began
    (run_to_quasi_steady_state). The rating cycle then runs from that state, with its loads scaled so its
    peak is the trial load; the rating is the highest peak at which the cycle's peak top oil and hot
    spot and its loss of life stay within the limits, and the peak is within the PU cap. The preload
    is not scaled; to rate a repeating cycle, pass the same cycle as both. The cooling switches as set.
    """
    if not np.isfinite(max_load_PU) or max_load_PU < 0:
        raise ValueError("max_load_PU must be finite and nonnegative")
    xfmr = model.tfmr
    shape_MVA = rating.loads_MVA(xfmr)
    peak_MVA = max(shape_MVA)
    if peak_MVA <= 0:
        raise ValueError("The rating cycle needs a positive load in at least one hour")
    max_load_MVA = max_load_PU * xfmr.PU_base
    scan_step_MVA = _scan_step_MVA(model, scan_step_pct)

    def stage0_pu(loads_MVA: Sequence[float]) -> list[float]:
        return [v / xfmr.MVA_base[0] for v in loads_MVA for _ in range(2)]

    settled = model.run_to_quasi_steady_state(
        preload.times_h(), stage0_pu(preload.loads_MVA(xfmr)), preload.air_profile(), 60,
        model.rated_start(float(preload.air_temp_C[0]), model.start_stage()),
    )
    runs: dict[float, SimulationResult] = {}

    def simulate(load_MVA: float) -> SimulationResult:
        if load_MVA not in runs:
            loads = stage0_pu([v * load_MVA / peak_MVA for v in shape_MVA])
            try:
                runs[load_MVA] = model.run_temperaturecalc(
                    rating.times_h(), loads, rating.air_profile(), 60, copy.copy(settled.final)
                )
            except OverflowError:
                runs[load_MVA] = _overrun()
        return runs[load_MVA]

    def margins(load_MVA: float) -> tuple[float, float, float]:
        sim = simulate(load_MVA)
        return max_TO_C - sim.T_to_max, max_HS_C - sim.T_hs_max, max_LOL_pct - sim.LOL_pct

    load_MVA = 0.0
    if min(margins(0.0)) >= 0:
        load_MVA = _highest_load(lambda L: min(margins(L)) >= 0, max_load_MVA, scan_step_MVA)
    sim = simulate(load_MVA)
    return CycleRatingResult(
        L_MVA=load_MVA,
        scale=load_MVA / peak_MVA,
        T_to=sim.T_to_max,
        T_hs=sim.T_hs_max,
        LOL_pct=sim.LOL_pct,
        limited_by=model.label_limit(_limit_code(margins(load_MVA), load_MVA, max_load_MVA)),
        simulation=sim,
        preload=settled,
    )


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
    step: float = 2.5,
    scan_step_pct: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, list[list[str]]]:
    """Normal, LTE, and STE ratings at each air temperature.

    Return the temperature grid, an (N, 3) MVA array, and matching limiting
    factors. Columns are ordered normal, LTE, STE. Both emergency ratings
    start from the same normal preload at a constant ambient temperature.
    scan_step_pct is the rating search's load step with automatic cooling switching (see _highest_load).
    """
    if not np.isfinite([Ta_lo, Ta_hi, step]).all() or step <= 0 or Ta_hi < Ta_lo:
        raise ValueError("Temperature bounds must be finite and ordered, with a positive step")

    grid = np.arange(Ta_lo, Ta_hi + step / 2, step)
    ratings_MVA = np.empty((len(grid), 3))
    limited_by: list[list[str]] = []
    
    model.init_model()
    
    for index, temperature in enumerate(grid):
        air_temp_C = float(temperature)
        preload = calc_normal_AAR_at(
            model, air_temp_C, norm_max_HS_C, norm_max_TO_C, norm_max_LOL_pct, norm_max_load_PU,
            scan_step_pct=scan_step_pct,
        )
        LTE = calc_emergency_AAR_at(
            model, air_temp_C, preload, LTE_duration_hrs, LTE_max_HS_C, LTE_max_TO_C, LTE_max_LOL_pct, LTE_max_load_PU,
            scan_step_pct=scan_step_pct,
        )
        STE = calc_emergency_AAR_at(
            model, air_temp_C, preload, STE_duration_hrs, STE_max_HS_C, STE_max_TO_C, STE_max_LOL_pct, STE_max_load_PU,
            scan_step_pct=scan_step_pct,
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