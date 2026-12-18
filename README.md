# PythonAAR

A Python library for estimating top-oil and hot-spot temperatures of liquid-immersed power transformers from load and
ambient temperature, and for calculating ambient adjusted ratings (normal, long-time emergency and short-time emergency)
using the IEEE C57.91 thermal models.

> **Important — read before use.** This software is a computational tool, not an engineering work product. It does not
> replace the judgment of a qualified engineer. See [Engineering Use Notice](#engineering-use-notice) below.

---

## Status

**Experimental** — Version 0.1.0

APIs, algorithms, and default parameters may change between releases without notice. Pin a specific version if you
depend on reproducible results.

## Features

- **Two thermal models:**
  - the IEEE C57.91 Clause 7 **top-oil** model, solved either as in C57.91-1995 Clause 7 or by the C57.91-2025 7.3.8
    differential equations;
  - the Annex G **bottom-oil** (duct-oil) model, with winding, duct oil and bulk oil heat balances and
    temperature-dependent oil viscosity.
- **Up to three cooling stages** (ONAN, ONAF, OFAF, ODAF), switched automatically on hot-spot or top-oil temperature
  with hysteresis, or held in one stage manually.
- **Time-domain simulation** of any piecewise-linear load and ambient profile, reporting top oil, hot spot, aging
  acceleration factor and cumulative loss of life.
- **Steady-state solutions** at constant load and ambient. A cooling stage that cycles on and off without settling is
  detected and reported.
- **Quasi-steady-state load cycles:** a daily (or any) load cycle repeated until it ends where it began.
- **Ambient adjusted ratings** over a range of air temperatures, limited by top oil, hot spot, loss of life, or a
  per-unit load cap:
  - a continuous normal rating;
  - long- and short-time emergency ratings, each starting from the normal rating's steady state.
- **Load cycle ratings:** a 24-hour preload cycle of hourly air temperatures and loads, repeated to a quasi-steady
  state, followed by a 24-hour rating cycle scaled to the highest peak load within the limits.
- **Reporting:** rating tables printed to the console, written to an Excel workbook, and plotted with the limiting
  factor marked at each point.
- **Transformer data** in a validated JSON format, with clear errors for missing or inconsistent inputs. Optional inputs
  (top-oil time constant, model exponents) fall back to standard values when left blank.

## Installation

PythonAAR is not yet on PyPI. Install it from a copy of the source folder:

```
pip install path/to/PythonAAR
```

For development, an editable install (`pip install -e path/to/PythonAAR`) uses the source in place.

Requires Python 3.11 or later. numpy, matplotlib and openpyxl are installed with it; the thermal models themselves use
only the standard library, and the three packages are needed for the rating tables, plots and workbooks in
`pythonaar.aar`. The Word report in `pythonaar.report` also needs python-docx: `pip install "pythonaar[report]"`.

### Running the tests

From the source folder:

```
pip install -e ".[test]"
pytest
```

The tests include a check of the bottom-oil model against the printed example output of the IEEE C57.91-1995 Annex G
program (LOADT 1.1).

## Quick Start

```python
from pathlib import Path

from pythonaar.aar import FtoC, calc_aar_table, default_aar_limits, plot_aar, print_aar_table, rating_labels
from pythonaar.models import make_model
from pythonaar.transformer import Transformer

xfmr = Transformer.from_json("my_transformer.json")
model = make_model(xfmr)  # Top oil (Clause 7) or bottom oil (Annex G), from xfmr.model_type
model.init_model()

# 24 h at 0.8 PU, stepping to 1.3 PU from hour 12 to hour 16, at 30 C ambient.
# A repeated time marks a step change. Loads are per unit of the first cooling stage's MVA.
result = model.run_temperaturecalc(
    time_h=[0, 12, 12, 16, 16, 24],
    load_pu=[0.8, 0.8, 1.3, 1.3, 0.8, 0.8],
    ambient_C=[30.0] * 6,
    DT_Print=15,  # Report every 15 minutes
)
print(f"Peak hot spot {result.T_hs_max:.1f} C at {result.time_T_hs_max:.2f} h")
print(f"Peak top oil {result.T_to_max:.1f} C, loss of life {result.LOL_pct:.4f} %")

# Normal, 4 h and 15 min ratings from 0 to 100 F in 10 F steps
limits = default_aar_limits()
table = calc_aar_table(make_model(xfmr), **limits, Ta_lo=FtoC(0), Ta_hi=FtoC(100), step=10 * 5 / 9)
print_aar_table(*table)
plot_aar(xfmr.name, table, Path("AAR.png"),
         rating_labels(limits["LTE_duration_hrs"], limits["STE_duration_hrs"]),
         nameplate_MVA=xfmr.MVA_base[xfmr.num_stages - 1])
```

`pythonaar.ieee_example` builds the example transformer from IEEE C57.91; `IEEE_example_tfmr().to_json(...)` writes it
out as a starting point for your own data.

### Load cycle ratings

A `DailyCycle` holds 24 hourly air temperatures and loads, each value holding for its hour. Loads are per unit of the
transformer's `PU_base` (`PU_base_MVA`, or the last stage's `MVA_base` if that is 0), or in MVA with
`load_in_MVA=True`. `calc_cycle_rating` repeats the preload cycle until it ends where it began, then runs the rating
cycle from there with its loads scaled. The rating is the highest peak load at which the rating cycle's peak top oil
and hot spot and its loss of life stay within the limits. The preload is not scaled; to rate a repeating cycle, pass
the same cycle as both.

```python
from pythonaar.aar import DailyCycle, calc_cycle_rating

model = make_model(xfmr)
model.init_model()
air = [24, 23, 22, 22, 21, 21, 22, 24, 27, 30, 32, 34, 35, 36, 36, 35, 34, 32, 30, 28, 27, 26, 25, 24]
shape = [0.6] * 8 + [0.8] * 6 + [1.0] * 6 + [0.8] * 4  # Load shape; only its proportions matter
preload = DailyCycle(air, [0.7 * v for v in shape])
rating = calc_cycle_rating(model, preload, DailyCycle(air, shape),
                           max_HS_C=120, max_TO_C=105, max_LOL_pct=0.0133, max_load_PU=2.0)
print(f"Peak {rating.L_MVA:.1f} MVA, limited by {rating.limited_by}")
```

For the flat profiles of an ambient adjusted rating table, this reduces to a steady state at the normal rating, with
each emergency rating starting from that steady state, which is what `calc_aar_table` does.

## Documentation

The modules carry docstrings describing their methods, inputs and units:

| Module                       | Contents                                                                  |
| ---------------------------- | ------------------------------------------------------------------------- |
| `pythonaar.transformer`      | `Transformer` record, validation, JSON files, `load_transformers`         |
| `pythonaar.thermal_model`    | Base model: time-domain simulation, steady state, aging and loss of life  |
| `pythonaar.top_oil_model`    | IEEE C57.91 Clause 7 top-oil model                                        |
| `pythonaar.bottom_oil_model` | IEEE C57.91 Annex G bottom-oil model                                      |
| `pythonaar.models`           | `make_model`, which picks the model named by a transformer's `model_type` |
| `pythonaar.aar`              | Ambient adjusted rating search, tables, plots and Excel workbooks         |
| `pythonaar.report`           | Word report of design data and ratings (needs the `report` extra)         |
| `pythonaar.ieee_example`     | The IEEE C57.91 example transformer                                       |

### Transformer data

Each transformer is stored as one JSON file holding a single object. The keys match the fields of
`pythonaar.transformer.Transformer`.

```python
from pythonaar.transformer import Transformer, load_transformers

xfmr = Transformer.from_json("T1.json")     # One file
fleet = load_transformers("transformers/")  # Every *.json in a folder, sorted by file name
xfmr.to_json("T1_copy.json")                # Write every field, in the format below
```

#### General rules

- **Encoding.** Files are read and written as UTF-8. The top level must be a JSON object.
- **Missing keys** take the default in the tables below. Many defaults are placeholders (0) that fail validation, so in
  practice every field marked _required_ must be given.
- **Unknown keys** are ignored, with a warning. Check for misspelled keys whenever you see one.
- **Enumerations** are written as the member name in a string, e.g. `"ONAF"` or `"BottomOil"`. The name must match
  exactly, including case. Anything else is an error when the file is read.
- **Per-stage keys** are lists with one entry per cooling stage, in stage order: index 0 is the first stage (least
  cooling) and index `num_stages - 1` is the last (full cooling). Each list needs at least `num_stages` entries. Extra
  entries are ignored, so `to_json` always writes `MAX_STAGES` (3) entries.
- **`null`** is allowed only where a table says it is. For the optional model inputs (`Tau_to`, `n`, `m`, `x`, `y`,
  `z`), `null` and `0` both mean "use the calculated or standard value".
- **Numbers** must be finite. `true`/`false` are not numbers.

Files are checked when a model is set up (`init_model`) or when `Transformer.validate()` is called. Every problem found
is listed in one `ValueError`. Errors in the file itself, such as a bad enumeration name or a top level that isn't an
object, are raised by `from_json`. The checks catch missing and out-of-range values. They do not show that the data is
consistent or describes a real transformer.

#### Identification

| Key          | Type   | Default | Description                                                                |
| ------------ | ------ | ------- | -------------------------------------------------------------------------- |
| `name`       | string | `""`    | Name used in messages, tables, plots and reports.                          |
| `serial_num` | string | `""`    | Manufacturer serial number, shown in the Word report if given.             |
| `comments`   | string | `""`    | Free text for the Word report. Tabs and line breaks start new paragraphs.  |
| `HV_kV`      | number | `138.0` | HV rated voltage, kV line to line. For information only; no model uses it. |
| `LV_kV`      | number | `34.5`  | LV rated voltage, kV line to line. For information only; no model uses it. |

#### Model selection

| Key              | Type   | Values                    | Default     | Description                                                                                            |
| ---------------- | ------ | ------------------------- | ----------- | ------------------------------------------------------------------------------------------------------ |
| `num_stages`     | int    | 1 to 3                    | `3`         | Number of cooling stages. Sets how many per-stage entries are used.                                    |
| `model_type`     | string | `TopOil`, `BottomOil`     | see below   | Thermal model used by `make_model`.                                                                    |
| `top_oil_method` | string | `Guide1995`, `Guide2025`  | `Guide2025` | How the top-oil model solves for temperatures. The bottom-oil model ignores it.                        |
| `wdg_mat`        | string | `Copper`, `Aluminum`      | `Copper`    | Winding conductor material, used for the bottom-oil model's loss correction and winding heat capacity. |
| `cool_fluid`     | string | `Oil`, `Silicone`, `HTHC` | `Oil`       | Insulating fluid, used for the bottom-oil model's fluid properties and viscosity.                      |

If `model_type` is missing, `from_json` warns and assumes `BottomOil` when the first entry of `Theta_bor` is a positive
number, otherwise `TopOil`. This is for older files; new files should always give `model_type`.

`top_oil_method` picks how the top-oil model solves for top oil and hot spot:

- `Guide1995`: C57.91-1995 Clause 7, with exponentials and the top-oil time constant corrected for each step.
- `Guide2025` (default): C57.91-2025 7.3.8. Top oil follows Equation (48), with the rated time constant, so it also lags
  changes in ambient. The guide gives no hot-spot equation for this method, so the hot spot uses the same form,
  τ_w·dθ_hs/dt = Δθ_hs,r·K^(2m) − (θ_hs − θ_to), and lags changes in top oil. Both are solved together with a
  fourth-order Runge-Kutta step.

The steady states are the same; the two differ only in transients.

#### Losses

The losses are from the factory test at one load, `MVA_loss`, corrected to one temperature, `T_loss`. Each model scales
them to each stage's `MVA_base` by the square of the MVA ratio. The bottom-oil model also corrects the losses from
`T_loss` to the rated winding temperature (`T_ar + Theta_wg`) using the conductor material `wdg_mat`. The top-oil model
uses the losses as entered, as Clause 7 does.

| Key           | Type   | Units | Default | Rule          | Description                                                                             |
| ------------- | ------ | ----- | ------- | ------------- | --------------------------------------------------------------------------------------- |
| `MVA_loss`    | number | MVA   | `0.0`   | > 0, required | Load at which the load losses were measured.                                            |
| `T_loss`      | number | °C    | `85.0`  | finite        | Reference temperature the load losses were corrected to.                                |
| `P_wt_kW`     | number | kW    | `0.0`   | > 0, required | Winding I²R loss at `MVA_loss` and `T_loss`.                                            |
| `P_et_kW`     | number | kW    | `0.0`   | ≥ 0           | Winding eddy loss at `MVA_loss` and `T_loss`.                                           |
| `P_st_kW`     | number | kW    | `0.0`   | ≥ 0           | Stray loss at `MVA_loss` and `T_loss`.                                                  |
| `P_ct_kW`     | number | kW    | `0.0`   | > 0, required | No-load (core) loss.                                                                    |
| `PU_base_MVA` | number | MVA   | `0.0`   | ≥ 0           | MVA defining 1 PU for the rating search's load cap. 0 uses the last stage's `MVA_base`. |

If only the total load loss is known, put the I²R part in `P_wt_kW` and the rest in `P_st_kW` (or, if the split is not
known at all, put the whole load loss in `P_wt_kW`, as the IEEE example does).

Load profiles passed to `run_temperaturecalc` and `run_to_steady_state` are per unit of the **first** stage's
`MVA_base`, not of `PU_base_MVA`.

#### Heat-run data (per stage)

Each key is a list with one entry per cooling stage. Temperature rises are over the rated ambient `T_ar` of the same
stage.

| Key         | Entry type       | Units   | Rule                           | Used by    | Description                                                                                                                               |
| ----------- | ---------------- | ------- | ------------------------------ | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `cool_type` | string           | —       | `ONAN`, `ONAF`, `OFAF`, `ODAF` | both       | Cooling mode. Sets the default exponents (and, for the bottom-oil model, the duct-oil rise).                                              |
| `MVA_base`  | number           | MVA     | > 0                            | both       | Rated load of the stage.                                                                                                                  |
| `T_ar`      | number           | °C      | finite                         | both       | Ambient temperature at which the rises were measured, normally 30 C.                                                                      |
| `Theta_tor` | number           | °C rise | > 0                            | both       | Top-oil rise at `MVA_base`.                                                                                                               |
| `Theta_wr`  | number           | °C rise | > 0                            | both       | Average winding rise at `MVA_base`.                                                                                                       |
| `Theta_hsr` | number           | °C rise | > `Theta_tor`                  | both       | Hot-spot rise over ambient (not over top oil) at `MVA_base`.                                                                              |
| `Theta_wg`  | number           | °C rise | finite                         | bottom oil | Guaranteed average winding rise (e.g. 55 or 65). Sets the bottom-oil model's loss-correction temperature.                                 |
| `Tau_w`     | number           | minutes | > 0                            | both       | Winding time constant, generally 5-15min. 5 min. is a conservative default.                                                               |
| `Tau_to`    | number or `null` | minutes | `null`, 0 or > 0               | top oil    | Rated top-oil time constant. `null` or 0: calculated from `W_cc`, `W_tank`, `V_fluid` and the losses, as in Clause 7 (see Physical data). |
| `Theta_bor` | number or `null` | °C rise | 0 < value < `Theta_tor`        | bottom oil | Bottom-oil rise at `MVA_base`. Required by the bottom-oil model.                                                                          |
| `PU_elhs`   | number           | PU      | ≥ 0                            | bottom oil | Eddy loss at the hot spot, per unit of the I²R loss there. If unknown, enter 0 (conservative).                                            |
| `H_hs`      | number           | PU      | 0 to 1                         | bottom oil | Hot-spot height as a fraction of winding height (1 = top of the winding).                                                                 |

Every key without `null` in its type must have a number for every stage, whichever model is used (e.g. a top-oil file
still needs `PU_elhs` and `H_hs`; 0 and 1 are fine there).

#### Physical data

| Key       | Type   | Units   | Default | Rule                       | Description                  |
| --------- | ------ | ------- | ------- | -------------------------- | ---------------------------- |
| `W_cc`    | number | lb      | `0.0`   | ≥ 0; > 0 when used (below) | Weight of core and coils.    |
| `W_tank`  | number | lb      | `0.0`   | ≥ 0; > 0 when used (below) | Weight of tank and fittings. |
| `V_fluid` | number | gallons | `0.0`   | ≥ 0; > 0 when used (below) | Volume of insulating fluid.  |

All three must be positive for the bottom-oil model, which always uses them for the thermal capacities. The top-oil
model uses them only to calculate `Tau_to`, so they must be positive if any stage's `Tau_to` is blank (`null` or 0); if
every stage has a `Tau_to`, they may be left at 0. The bottom-oil model also reports an error if the winding weight it
backs out of `Tau_w` exceeds `W_cc`.

#### Optional exponents (per stage)

Each entry may be `null`, `0` (both meaning "use the default for the cooling type") or a number up to 2.

| Key | Used by    | Description                         | ONAN | ONAF | OFAF | ODAF |
| --- | ---------- | ----------------------------------- | ---- | ---- | ---- | ---- |
| `n` | top oil    | Top-oil rise exponent               | 0.8  | 0.9  | 0.9  | 1.0  |
| `m` | top oil    | Hot-spot gradient exponent          | 0.8  | 0.8  | 0.8  | 1.0  |
| `x` | bottom oil | Duct-oil rise exponent              | 0.5  | 0.5  | 0.5  | 1.0  |
| `y` | bottom oil | Average-oil rise exponent           | 0.8  | 0.9  | 0.9  | 1.0  |
| `z` | bottom oil | Top-to-bottom oil gradient exponent | 0.5  | 0.5  | 1.0  | 1.0  |

#### Cooling stage switching

| Key            | Type                        | Default   | Description                                                                                                |
| -------------- | --------------------------- | --------- | ---------------------------------------------------------------------------------------------------------- |
| `switches_on`  | string                      | `HotSpot` | `HotSpot` or `TopOil`: the temperature the switch points are compared with. `Manual`: hold `manual_stage`. |
| `manual_stage` | int or `null`               | `null`    | Stage held when `switches_on` is `Manual`, from 1 to `num_stages`. `null` means the highest stage.         |
| `switch_up`    | per stage, number or `null` | see below | Stage _i_ steps up to stage _i_ + 1 when the temperature rises above this value, in °C.                    |
| `switch_down`  | per stage, number or `null` | see below | Stage _i_ drops back to stage _i_ − 1 when the temperature falls below this value, in °C.                  |

With `HotSpot` or `TopOil`, `null` means no switch in that direction. `switch_up` of the last stage and
`switch_down[0]` are never used. `switch_down[i + 1]` must be below `switch_up[i]`, or the stage could flip every step.
A simulation starts in stage 0 unless it is given another starting state. Ratings switch as set, too; see the notes on
ratings with automatic switching under [Known limitations](#known-limitations).

With `Manual`, the switch points are ignored. Simulations start and stay in `manual_stage`, and ratings are calculated in
it, e.g. to rate a transformer with its fans out of service. With a single cooling stage, `Manual` makes no difference.

The default switch points, in °C, are used when `switch_up` or `switch_down` is missing from the file. If a transformer
switches automatically, has more than one cooling stage, and every switch point in use is `null`, the model warns and
uses them too. They are hot-spot values; with `TopOil`, give switch points suited to top oil.

| Key           | Stage 1 | Stage 2 | Stage 3 |
| ------------- | ------- | ------- | ------- |
| `switch_up`   | 80      | 85      | —       |
| `switch_down` | —       | 73      | 78      |

The transformer data itself is left blank, and the Word report marks the switch points as defaults. If only some switch
points are given, there are no defaults: a blank one means no switch in that direction, so a stage with a blank
`switch_up` is never left upward.

#### Insulation aging

| Key              | Type   | Units | Default            | Rule   | Description                                                      |
| ---------------- | ------ | ----- | ------------------ | ------ | ---------------------------------------------------------------- |
| `insul_life_hrs` | number | hours | `180000.0`         | > 0    | Normal insulation life, the basis for percent loss of life.      |
| `aging_A`        | number | —     | `39.1644908616188` | finite | Constant A in the aging factor F_AA = exp(A − B / (θ_hs + 273)). |
| `aging_B`        | number | —     | `15000.0`          | > 0    | Constant B in the same equation.                                 |

The defaults are the C57.91 values for thermally upgraded paper, A = 15000/383, which give F_AA = 1 at a 110 C hot spot.

#### Example

A two-stage ONAN/ONAF transformer for the bottom-oil model. The fans come on at a 90 C hot spot and go off below 80 C.
The blank time constants and exponents are calculated or take their defaults.

```json
{
  "name": "T1 Example Substation",
  "serial_num": "A123456",
  "comments": "Data from 2019 heat run report",
  "num_stages": 2,
  "model_type": "BottomOil",
  "wdg_mat": "Copper",
  "cool_fluid": "Oil",
  "top_oil_method": "Guide2025",
  "HV_kV": 138.0,
  "LV_kV": 13.8,
  "PU_base_MVA": 0.0,
  "MVA_loss": 28.0,
  "T_loss": 75.0,
  "P_wt_kW": 51.69,
  "P_et_kW": 0.0,
  "P_st_kW": 21.078,
  "P_ct_kW": 36.986,
  "cool_type": ["ONAN", "ONAF"],
  "MVA_base": [28.0, 37.333],
  "Tau_w": [5.0, 5.0],
  "Tau_to": [null, null],
  "T_ar": [30.0, 30.0],
  "Theta_wr": [63.0, 63.0],
  "Theta_hsr": [80.0, 80.0],
  "Theta_tor": [55.0, 55.0],
  "Theta_bor": [25.0, 25.0],
  "Theta_wg": [65.0, 65.0],
  "PU_elhs": [0.0, 0.0],
  "H_hs": [1.0, 1.0],
  "W_cc": 75600.0,
  "W_tank": 31400.0,
  "V_fluid": 4910.0,
  "n": [null, null],
  "m": [null, null],
  "x": [null, null],
  "y": [null, null],
  "z": [null, null],
  "switch_up": [90.0, null],
  "switch_down": [null, 80.0],
  "switches_on": "HotSpot",
  "manual_stage": null,
  "insul_life_hrs": 180000.0,
  "aging_A": 39.1644908616188,
  "aging_B": 15000.0
}
```

`pythonaar.ieee_example.IEEE_example_tfmr().to_json("example.json")` writes the one-stage IEEE C57.91 example in the
same format.

### Known limitations

- **Methods, not certification.** The models follow IEEE C57.91 Clause 7 and Annex G, with the departures below. Results
  can differ from other implementations of the same methods.
- **Rating assumptions.** Ratings are calculated with the cooling switching as set, or held in its manual stage, at a
  constant air temperature (or over the given cycles, for a load cycle rating). Each emergency rating starts from the
  normal rating's steady state, holds the emergency load for its duration, and returns to the normal rating for the
  rest of a 24-hour aging window.
- **Ratings with automatic switching** are slower, and approximate:
  - Each steady state starts from the start stage at its rated rises, as the result can depend on the path taken.
  - A load at which the cooling cycles without settling is judged by the hottest point of the cycle, aging included,
    which overstates the aging.
  - Temperatures need not rise steadily with load. With top-oil control, the hot spot can overshoot while top oil
    climbs to the switch-on point, so a load at which the cooling cycles can fail a limit that a higher load, with the
    fans held on, meets. The search therefore steps up from no load (in steps of `scan_step_pct`, 5% of `PU_base` by
    default) to the first load that fails, and the rating is the highest load below which every load passes. A band
    of failing loads narrower than the step can be missed.
  - When the cooling cycles on a period that doesn't line up with the day, a preload cycle never ends exactly where
    it began. It is taken as settled once two days in a row reach the same peaks, and the rating cycle starts wherever
    in the cooling cycle that day ended.
- **Bottom-oil model departures from the Annex G listing:**
  - The top-of-duct oil and the winding's heat loss to it are solved together each step. The listing's one-step lag can
    lock into a step-to-step oscillation.
  - The winding and oil thermal capacities are recalculated for each cooling stage from that stage's winding time
    constant.
  - The oil next to the hot spot is floored at top oil before being scaled by the hot-spot height `H_hs`.
- **Top-oil model:** Clause 7 as written, with no correction of losses or gradients for oil or winding temperature.
  `Guide2025` follows C57.91-2025 7.3.8, with the hot-spot equation PythonAAR supplies (see Transformer data).
- **Explicit time stepping.** Short time constants or extreme inputs can cause numerical error. The integration step is
  chosen from the winding time constant.

---

## Engineering Use Notice

**This software is provided for research, educational, and general computational purposes. By using it, you acknowledge
and agree to the following:**

1. **Not an engineering work product.** This software, its documentation, and its outputs are not engineering plans,
   specifications, reports, or other work products. They have not been prepared, reviewed, signed, or sealed by a
   licensed Professional Engineer for any specific project, site, equipment, or application.

2. **No professional relationship.** Publishing, downloading, or using this software does not create an engineer–client
   relationship or any other professional relationship between the authors or contributors and any user.

3. **Independent verification required.** Any output used for design, rating, loading, operation, maintenance,
   procurement, safety, regulatory, or compliance decisions must be independently checked and verified by a qualified
   engineer who takes professional responsibility for those decisions.

4. **No validation for any particular application.** The models, algorithms, and default parameters have not been
   validated for any specific equipment, operating condition, or use. Results depend on the quality and suitability of
   your input data and on assumptions that may not hold for your situation. Known limitations are listed under
   [Known limitations](#known-limitations); that list is not exhaustive.

5. **No claim of standards compliance.** References to industry standards (e.g., IEEE, IEC) describe the methods the
   software is based on. They are not a representation that the software, or any result it produces, complies with those
   standards, or that it has been reviewed or endorsed by any standards body.

6. **Not for safety-critical use.** Do not use this software as the sole basis for any decision where an error could
   result in injury, loss of life, equipment damage, service interruption, or environmental harm.

7. **Use at your own risk.** You are solely responsible for determining whether this software is appropriate for your
   purpose and for any consequences of using it.

This notice supplements, and does not replace, the warranty disclaimer and limitation of liability in the license below.

---

## License

Copyright © 2026 T. C. Raymond

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this software except in compliance with
the License. You may obtain a copy of the License in the [LICENSE](LICENSE) file or at:

<https://www.apache.org/licenses/LICENSE-2.0>

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
**"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND**, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

## Contributing

Contributions are welcome. By submitting a contribution, you agree that it is licensed under the Apache License 2.0, as
provided in Section 5 of the License.

All commits must be signed off under the [Developer Certificate of Origin](https://developercertificate.org/)
(`git commit -s`), certifying that you have the right to submit the contribution under this license.

## Reporting Issues

If you find an error in a calculation or model, please open an issue with your inputs, the expected result, and its
source. Bug reports do not create any obligation to fix, support, or warrant the software.

## Citation

If you use this software in published work, please cite:

```
Raymond, T. C. (2026). PythonAAR (Version 0.1.0) [Computer software]. [URL]
```
