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

"""Word summary of transformers' design data and ambient adjusted ratings.

Needs python-docx: pip install pythonaar[report]
"""

import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex

try:
    from docx import Document
    from docx.document import Document as DocxDocument
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
    from docx.table import Table, _Cell, _Row
    from docx.text.paragraph import Paragraph
except ImportError as error:
    raise ImportError("pythonaar.report needs python-docx: pip install pythonaar[report]") from error

from .aar import AARTable, CalcAllAARs, default_aar_limits, limit_styles, rating_labels
from .models import make_model
from .seasonal import Season, calc_seasonal_table
from .thermal_model import ThermalModel
from .transformer import ModelType, SwitchesOn, Transformer



@dataclass
class ReportUnit:
    """One section of the report: the transformers described, and the model that rates them as a unit."""
    name: str
    model: ThermalModel
    transformers: list[Transformer]  # Each gets its own sub-heading when there is more than one

    @classmethod
    def from_transformer(cls, xfmr: Transformer) -> "ReportUnit":
        return cls(xfmr.name, make_model(xfmr), [xfmr])


def _num(value: float) -> str:
    return f"{value:g}"


def _mva(value: float) -> str:
    return f"{value:.1f}".removesuffix(".0")


def _shade(cell: _Cell, fill: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr = cell._tc.get_or_add_tcPr()
    for old in tc_pr.findall(qn("w:shd")):
        tc_pr.remove(old)
    # Word requires shd ahead of these in tcPr
    later = [qn(f"w:{tag}") for tag in ("noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark")]
    successor = next((child for child in tc_pr if child.tag in later), None)
    if successor is None:
        tc_pr.append(shd)
    else:
        successor.addprevious(shd)


def _write(
    cell: _Cell,
    text: str,
    *,
    bold: bool = False,
    color: str | None = None,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    size_pt: float | None = None,
) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = align
    paragraph.paragraph_format.space_before = Pt(1)
    paragraph.paragraph_format.space_after = Pt(1)
    run = paragraph.add_run(text)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if size_pt:
        run.font.size = Pt(size_pt)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def _header(cell: _Cell, text: str, size_pt: float | None = None) -> None:
    _shade(cell, "1F3864")
    _write(cell, text, bold=True, color="FFFFFF", align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=size_pt)


def _label(cell: _Cell, text: str, size_pt: float | None = None) -> None:
    _shade(cell, "D9E2F3")
    _write(cell, text, bold=True, size_pt=size_pt)


def _new_table(doc: DocxDocument, rows: int, widths_in: list[float]) -> Table:
    table = doc.add_table(rows=rows, cols=len(widths_in))
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for column, width in zip(table.columns, widths_in):
        for cell in column.cells:
            cell.width = Inches(width)
    return table


def _repeat_as_header(row: _Row) -> None:
    flag = OxmlElement("w:tblHeader")
    flag.set(qn("w:val"), "true")
    row._tr.get_or_add_trPr().append(flag)


def _add_page_number_footer(doc: DocxDocument, title: str) -> None:
    paragraph = doc.sections[0].footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run(f"{title}  |  Page ")
    run = paragraph.add_run()
    for tag, text in (("w:fldChar", "begin"), ("w:instrText", "PAGE"), ("w:fldChar", "end")):
        el = OxmlElement(tag)
        if tag == "w:fldChar":
            el.set(qn("w:fldCharType"), text)
        else:
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    for run in paragraph.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string("595959")


def _note(doc: DocxDocument, text: str) -> Paragraph:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(text)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor.from_string("595959")
    return paragraph


def _add_key_value_table(doc: DocxDocument, rows: list[tuple[str, str]]) -> None:
    table = _new_table(doc, len(rows), [2.6, 2.6])
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    for row, (label, value) in zip(table.rows, rows):
        _label(row.cells[0], label, 9.5)
        _write(row.cells[1], value, size_pt=9.5)


def _add_design_table(doc: DocxDocument, xfmr: Transformer, heading_level: int) -> None:
    """Per-unit base, physical data, and losses, grouped as in the original summary."""
    _add_key_value_table(doc, [
        ("Thermal Model", xfmr.model_type.value),
        ("Per Unit Base", f"{_mva(xfmr.PU_base)}MVA"),
        ("Insulation System", f"{_num(xfmr.Theta_wg[0])}C Rise"),
    ])
    doc.add_heading("Physical Parameters", heading_level)
    _add_key_value_table(doc, [
        ("Weight of Core & Coil", f"{xfmr.W_cc:,.0f} lbs."),
        ("Weight of Tank & Fittings", f"{xfmr.W_tank:,.0f} lbs."),
        ("Volume of Oil", f"{xfmr.V_fluid:,.0f} gal."),
    ])


def _add_losses_table(doc: DocxDocument, xfmr: Transformer) -> None:
    _add_key_value_table(doc, [
        ("Core Loss", f"{xfmr.P_ct_kW * 1000.0:,.0f}W"),
        ("Winding I2R Loss", f"{xfmr.P_wt_kW * 1000.0:,.0f}W @ {_mva(xfmr.MVA_loss)}MVA"),
        ("Winding Eddy Loss", f"{xfmr.P_et_kW * 1000.0:,.0f}W"),
        ("Winding Stray Loss", f"{xfmr.P_st_kW * 1000.0:,.0f}W"),
        ("Ref. Temp", f"{_num(xfmr.T_loss)}C"),
    ])


def _add_cooling_table(doc: DocxDocument, xfmr: Transformer) -> None:
    n = xfmr.num_stages
    stages = range(n)
    rows: list[tuple[str, list[str]]] = [
        ("Cooling type", [xfmr.cool_type[i].name for i in stages]),
        ("Rated MVA", [_mva(xfmr.MVA_base[i]) for i in stages]),
    ]
    if xfmr.model_type == ModelType.BottomOil:
        rows.append(("Rated bottom oil rise (°C)", [f"{xfmr.Theta_bor[i] or 0.0:.1f}" for i in stages]))
    rows += [
        ("Rated top oil rise (°C)", [f"{xfmr.Theta_tor[i]:.1f}" for i in stages]),
        ("Rated avg. winding rise (°C)", [f"{xfmr.Theta_wr[i]:.1f}" for i in stages]),
        ("Rated hot spot rise (°C)", [f"{xfmr.Theta_hsr[i]:.1f}" for i in stages]),
        ("Winding time constant (min)", [f"{xfmr.Tau_w[i]:.1f}" for i in stages]),
    ]

    table = _new_table(doc, len(rows) + 1, [2.4] + [1.1] * n)
    _header(table.rows[0].cells[0], "", 9.5)
    for i in stages:
        _header(table.rows[0].cells[i + 1], f"Stage {i + 1}", 9.5)
    for row, (label, values) in zip(table.rows[1:], rows):
        _label(row.cells[0], label, 9.5)
        for cell, text in zip(row.cells[1:], values):
            _write(cell, text, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=9.5)

    if xfmr.switches_on == SwitchesOn.Manual:
        if n > 1:
            _note(doc, f"Cooling held manually in stage {xfmr.manual_stage_index() + 1}.")
        return
    switch_up, switch_down = xfmr.switch_points()
    ups = [f"{i + 1}→{i + 2} at {_num(switch_up[i])} °C" for i in range(n - 1) if switch_up[i] is not None]
    downs = [f"{i + 1}→{i} at {_num(switch_down[i])} °C" for i in range(n - 1, 0, -1) if switch_down[i] is not None]
    if ups or downs:
        default = " (defaults; none given)" if xfmr.uses_default_switch_points() else ""
        _note(doc, f"Cooling switches on {xfmr.switches_on.value}{default}: {', '.join(ups + downs)}.")


def _add_summary(doc: DocxDocument, xfmr: Transformer, heading_level: int) -> None:
    """Identification, per-unit base, physical data, losses, and cooling for one transformer."""
    if xfmr.serial_num:
        serial = doc.add_paragraph()
        serial.add_run(f"S/N {xfmr.serial_num}").bold = True
        serial.paragraph_format.space_after = Pt(0)
    for line in re.split(r"[\t\r\n]+", xfmr.comments):
        if line.strip():
            doc.add_paragraph(line.strip()).paragraph_format.space_after = Pt(0)
    doc.add_paragraph()
    _add_design_table(doc, xfmr, heading_level)
    doc.add_heading("Losses", heading_level)
    _add_losses_table(doc, xfmr)
    doc.add_heading("Cooling", heading_level)
    _add_cooling_table(doc, xfmr)


def _limit_text(limited_by: str) -> tuple[str, str]:
    """('Series hot spot', '#d62728') for 'Series HS'."""
    description, color = limit_styles()[(limited_by.split() or [""])[-1]]
    description = description.removesuffix(" limited")
    words = limited_by.split()
    if len(words) > 1:
        description = f"{words[0]} {description[0].lower()}{description[1:]}"
    return description, to_hex(color).lstrip("#").upper()


def _add_aar_table(doc: DocxDocument, aar_table: AARTable, rating_names: tuple[str, str, str]) -> None:
    grid_C, ratings_MVA, limited_by = aar_table
    size_pt = 8.5
    table = _new_table(doc, len(grid_C) + 2, [0.6, 0.6, 0.85, 1.05, 0.85, 1.05, 0.85, 1.05])

    top, sub = table.rows[0], table.rows[1]
    for start, text in zip((0, 2, 4, 6), ("Air temperature", *rating_names)):
        merged = top.cells[start].merge(top.cells[start + 1])
        _header(merged, text, size_pt)
    for cell, text in zip(sub.cells, ("°F", "°C", "MVA", "Limit", "MVA", "Limit", "MVA", "Limit")):
        _header(cell, text, size_pt)
    _repeat_as_header(top)
    _repeat_as_header(sub)

    for index, (row, air_C, ratings, limits) in enumerate(zip(table.rows[2:], grid_C, ratings_MVA, limited_by)):
        cells = row.cells
        _write(cells[0], f"{air_C * 9.0 / 5.0 + 32.0:.0f}", align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=size_pt)
        _write(cells[1], f"{air_C:.1f}", align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=size_pt)
        for column in range(3):
            text, color = _limit_text(limits[column])
            _write(cells[2 + 2 * column], f"{ratings[column]:.1f}", align=WD_ALIGN_PARAGRAPH.RIGHT, size_pt=size_pt)
            _write(cells[3 + 2 * column], text, color=color, size_pt=size_pt)
        if index % 2:
            for cell in cells:
                _shade(cell, "F2F2F2")


def _add_aar_results(
    doc: DocxDocument, aar_table: AARTable, plot_path: Path, rating_names: tuple[str, str, str], heading_level: int
) -> None:
    doc.add_heading("Ambient Adjusted Ratings", heading_level)
    doc.add_picture(str(plot_path), width=Inches(6.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    doc.add_heading("Ambient Adjusted Ratings Table", heading_level)
    _add_aar_table(doc, aar_table, rating_names)


def _add_criteria_table(doc: DocxDocument, aar_limits: dict[str, float]) -> None:
    names = rating_labels(aar_limits["LTE_duration_hrs"], aar_limits["STE_duration_hrs"])
    criteria = [("norm", names[0]), ("LTE", names[1]), ("STE", names[2])]
    header = ["Rating", "Max hot spot (°C)", "Max top oil (°C)", "Max loss of life (%)", "Max load (PU)"]
    table = _new_table(doc, len(criteria) + 1, [1.9, 1.25, 1.25, 1.35, 1.25])
    for cell, text in zip(table.rows[0].cells, header):
        _header(cell, text, 9.5)
    for row, (prefix, name) in zip(table.rows[1:], criteria):
        _label(row.cells[0], name, 9.5)
        values = (
            f"{aar_limits[f'{prefix}_max_HS_C']:g}",
            f"{aar_limits[f'{prefix}_max_TO_C']:g}",
            f"{aar_limits[f'{prefix}_max_LOL_pct']:g}",
            f"{aar_limits[f'{prefix}_max_load_PU']:g}",
        )
        for cell, text in zip(row.cells[1:], values):
            _write(cell, text, align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=9.5)


def _add_title_page(
    doc: DocxDocument,
    title: str,
    section_names: list[str],
    aar_limits: dict[str, float],
    grid_C: np.ndarray,
    notes: Sequence[str],
) -> None:
    doc.add_heading(title, 0)
    _note(doc, datetime.date.today().strftime("%B %d, %Y").replace(" 0", " "))

    doc.add_heading("Rating Criteria", 1)
    _add_criteria_table(doc, aar_limits)

    air_F = grid_C * 9.0 / 5.0 + 32.0
    step_F = air_F[1] - air_F[0] if len(air_F) > 1 else 0.0
    doc.add_paragraph(
        " ".join([
            f"Ratings are calculated at constant air temperatures from {air_F[0]:.0f} °F to {air_F[-1]:.0f} °F "
            f"in {step_F:g} °F steps, in the top cooling stage, or the manual stage where one is set. "
            "Each emergency rating starts from the steady state at the normal rating, at the same air temperature.",
            *notes,
        ])
    )

    doc.add_heading("Transformers", 1)
    for name in section_names:
        doc.add_paragraph(name, style="List Bullet")


def write_report(
    units: Sequence[ReportUnit],
    aar_dir: Path,
    output_path: Path,
    aar_limits: dict[str, float] | None = None,
    title: str = "Transformer Ambient Adjusted Ratings",
    notes: Sequence[str] = (),
) -> None:
    """Rate every unit and write one section each, in the order given.

    The AAR plots and workbook go in aar_dir. notes are added to the title page's description of the ratings.
    """
    if aar_limits is None:
        aar_limits = default_aar_limits()
    tables = CalcAllAARs([unit.model for unit in units], output_dir=aar_dir, aar_limits=aar_limits)
    rating_names = rating_labels(aar_limits["LTE_duration_hrs"], aar_limits["STE_duration_hrs"])

    doc = Document()
    section = doc.sections[0]
    section.left_margin = section.right_margin = Inches(0.75)
    section.top_margin = section.bottom_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    _add_page_number_footer(doc, title)

    _add_title_page(doc, title, [unit.name for unit in units], aar_limits, tables[0][1][0], notes)

    for unit, (rated_name, aar_table) in zip(units, tables):
        doc.add_page_break()
        doc.add_heading(unit.name, 1)
        if len(unit.transformers) > 1:
            for xfmr in unit.transformers:
                doc.add_heading(xfmr.name, 2)
                _add_summary(doc, xfmr, 3)
            doc.add_page_break()
        else:
            _add_summary(doc, unit.transformers[0], 2)
        _add_aar_results(doc, aar_table, aar_dir / f"{rated_name}_AAR.png", rating_names, 2)

    doc.save(str(output_path))


SeasonalRow = tuple[str, float, AARTable]  # Name, nameplate MVA, ratings with one row per season


def calc_seasonal_rows(
    models: Sequence[ThermalModel], seasons: Sequence[Season], aar_limits: dict[str, float]
) -> list[SeasonalRow]:
    """Each model's seasonal ratings and top stage nameplate, in the order given."""
    rows: list[SeasonalRow] = []
    for model in models:
        xfmr = model.tfmr
        table = calc_seasonal_table(model, seasons, aar_limits)
        print(f"{xfmr.name}: " + ", ".join(f"{r[0]:.0f}/{r[1]:.0f}/{r[2]:.0f}" for r in table[1]))
        rows.append((xfmr.name, xfmr.MVA_base[xfmr.num_stages - 1], table))
    return rows


def _add_seasonal_table(doc: DocxDocument, seasons: Sequence[Season], rows: Sequence[SeasonalRow]) -> None:
    size_pt = 8.5
    colors = {code: to_hex(color).lstrip("#").upper() for code, (_, color) in limit_styles().items()}
    table = _new_table(doc, len(rows) + 2, [1.9, 0.8] + [0.6] * (3 * len(seasons)))

    top, sub = table.rows[0], table.rows[1]
    _header(top.cells[0].merge(sub.cells[0]), "Transformer", size_pt)
    _header(top.cells[1].merge(sub.cells[1]), "Nameplate (MVA)", size_pt)
    for index, (season, air_F) in enumerate(seasons):
        start = 2 + 3 * index
        _header(top.cells[start].merge(top.cells[start + 2]), f"{season} ({air_F:g} °F)", size_pt)
        for offset, text in enumerate(("Normal", "LTE", "STE")):
            _header(sub.cells[start + offset], text, size_pt)
    _repeat_as_header(top)
    _repeat_as_header(sub)

    for index, (row, (name, nameplate_MVA, (_, ratings_MVA, limited_by))) in enumerate(zip(table.rows[2:], rows)):
        cells = row.cells
        _label(cells[0], name, size_pt)
        _write(cells[1], _mva(nameplate_MVA), align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=size_pt)
        for season_index, (ratings, limits) in enumerate(zip(ratings_MVA, limited_by)):
            for offset in range(3):
                _write(
                    cells[2 + 3 * season_index + offset], f"{ratings[offset]:.0f}",
                    color=colors[(limits[offset].split() or [""])[-1]], align=WD_ALIGN_PARAGRAPH.CENTER, size_pt=size_pt,
                )
        if index % 2:
            for cell in cells[1:]:
                _shade(cell, "F2F2F2")


def write_seasonal_report(
    models: Sequence[ThermalModel],
    seasons: Sequence[Season],
    output_path: Path,
    aar_limits: dict[str, float] | None = None,
    title: str = "Transformer Seasonal Ratings",
    notes: Sequence[str] = (),
) -> list[SeasonalRow]:
    """A landscape Word table of every model's seasonal ratings, in the order given, and the rating criteria.

    notes are added after the description of the ratings. Return the rows that were written.
    """
    if aar_limits is None:
        aar_limits = default_aar_limits()
    rows = calc_seasonal_rows(models, seasons, aar_limits)

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = section.right_margin = Inches(0.5)
    section.top_margin = section.bottom_margin = Inches(0.6)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    _add_page_number_footer(doc, title)

    doc.add_heading(title, 0)
    _note(doc, datetime.date.today().strftime("%B %d, %Y").replace(" 0", " "))

    doc.add_heading("Seasonal Ratings (MVA)", 1)
    _add_seasonal_table(doc, seasons, rows)
    legend = doc.add_paragraph()
    legend.add_run("Limiting factor:").font.size = Pt(9)
    for code, (description, color) in limit_styles().items():
        if code:
            run = legend.add_run(f"   {description.removesuffix(' limited')}")
            run.bold = True
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor.from_string(to_hex(color).lstrip("#").upper())
    _note(
        doc,
        " ".join([
            "Ratings are at each season's rating air temperature, in the top cooling stage, or the manual stage "
            "where one is set. Each emergency rating starts from the steady state at the normal rating.",
            *notes,
        ]),
    )

    doc.add_heading("Rating Criteria", 1)
    _add_criteria_table(doc, aar_limits)

    doc.save(str(output_path))
    return rows
