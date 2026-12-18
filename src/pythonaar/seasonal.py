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

"""Seasonal ratings: normal, LTE, and STE ratings at one rating air temperature per season."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from .aar import AARTable, FtoC, _sheet_title, calc_aar_table, default_aar_limits
from .thermal_model import ThermalModel

# (season name, rating air temperature in F), e.g. ("Summer", 90.0)
Season = tuple[str, float]


def calc_seasonal_table(model: ThermalModel, seasons: Sequence[Season], aar_limits: dict[str, float]) -> AARTable:
    """The model's ratings with one row per season, in the order given."""
    if not seasons:
        raise ValueError("At least one season is needed")
    per_season = [
        calc_aar_table(model, **aar_limits, Ta_lo=FtoC(air_F), Ta_hi=FtoC(air_F), step=1.0)
        for _, air_F in seasons
    ]
    return (
        np.concatenate([grid for grid, _, _ in per_season]),
        np.vstack([ratings for _, ratings, _ in per_season]),
        [limits for _, _, season_limits in per_season for limits in season_limits],
    )


def print_seasonal_ratings(seasons: Sequence[Season], tables: list[tuple[str, AARTable]]) -> None:
    header = f"{'Transformer':32}" + "".join(f"{f'{s} {a:g}F':>22}" for s, a in seasons)
    print(header + "\n" + f"{'':32}" + "".join(f"{'Norm/LTE/STE (MVA)':>22}" for _ in seasons))
    for name, (_, ratings_MVA, _) in tables:
        print(f"{name:32}" + "".join(f"{f'{r[0]:.0f}/{r[1]:.0f}/{r[2]:.0f}':>22}" for r in ratings_MVA))


def write_seasonal_workbook(
    seasons: Sequence[Season], tables: list[tuple[str, AARTable]], output_path: Path
) -> None:
    """A summary sheet of every unit's seasonal ratings, then one sheet per unit."""
    wb = Workbook()
    summary = wb.active
    assert summary is not None  # A new workbook always has one sheet
    summary.title = "Summary"
    header: list[str] = ["Transformer"]
    for season, air_F in seasons:
        header += [f"{season} ({air_F:g} F) {rating} (MVA)" for rating in ("Normal", "LTE", "STE")]
    summary.append(header)
    for name, (_, ratings_MVA, _) in tables:
        summary.append([name] + [round(float(v), 1) for row in ratings_MVA for v in row])
    summary.freeze_panes = "B2"

    used: set[str] = {"summary"}
    for name, (grid_C, ratings_MVA, limited_by) in tables:
        ws = wb.create_sheet(_sheet_title(name, used))
        ws.append([
            "Season", "Air (F)", "Air (C)",
            "Normal (MVA)", "Normal Limit",
            "LTE (MVA)", "LTE Limit",
            "STE (MVA)", "STE Limit",
        ])
        for (season, air_F), air_C, ratings, limits in zip(seasons, grid_C, ratings_MVA, limited_by):
            ws.append([
                season, air_F, round(float(air_C), 2),
                float(ratings[0]), limits[0],
                float(ratings[1]), limits[1],
                float(ratings[2]), limits[2],
            ])
        ws.freeze_panes = "A2"
    wb.save(output_path)


def CalcSeasonalRatings(
    models: Sequence[ThermalModel],
    seasons: Sequence[Season],
    output_dir: Path = Path("AAR"),
    workbook_name: str = "Seasonal_Ratings.xlsx",
    aar_limits: dict[str, float] | None = None,
) -> list[tuple[str, AARTable]]:
    """Seasonal ratings of every model's transformer or unit, printed and saved to one workbook.

    Return (name, table with one row per season) for each, in order.
    """
    limits = default_aar_limits() if aar_limits is None else aar_limits
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = [(model.tfmr.name, calc_seasonal_table(model, seasons, limits)) for model in models]
    print_seasonal_ratings(seasons, tables)
    write_seasonal_workbook(seasons, tables, output_dir / workbook_name)
    return tables
