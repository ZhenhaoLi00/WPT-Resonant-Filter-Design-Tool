# WPT Resonant Filter Design Tool (MVP)

Python project for frequency-domain exploration and auto-design of inductive WPT compensation networks using FHA.

## Current Capabilities

- Coupled-coil AC model with copper losses (`Lp`, `Rp`, `Ls`, `Rs`, `k`)
- Bridge model:
  - full bridge
  - half bridge
- Rectifier model:
  - diode bridge DC-to-AC equivalent load mapping (FHA approximation)
- Supported topology candidates:
  - `SS`
  - `SP`
  - `PS`
  - `PP`
  - `LCC-S`
  - `LCC-P`
- Manual mode:
  - user enters component values
- Auto Design mode:
  - coarse log-grid search + local refinement
  - ranks candidates by efficiency with target-error and constraint penalties
- Constraints:
  - coil RMS current limit
  - capacitor RMS voltage limit
- Sweeps and plots:
  - gain vs frequency
  - efficiency vs frequency
  - input impedance phase vs frequency
  - coil currents vs frequency
  - capacitor voltage stress vs frequency
  - efficiency vs load at fixed `f0` (Pin-windowed)
  - efficiency vs Pin at fixed `f0`
- In-app calculation guide page (toggle via `Show Guide` / `Hide Guide`)

## Project Layout

- `app.py`: Streamlit UI
- `run.bat`: one-command app launcher
- `src/wpt/bridge.py`: bridge FHA source model
- `src/wpt/coil.py`: coupled-coil helper functions
- `src/wpt/rectifier.py`: rectifier/load mappings
- `src/wpt/topologies.py`: topology definitions and variable bounds
- `src/wpt/solver.py`: per-point network solve
- `src/wpt/sweep.py`: frequency sweep helper
- `src/wpt/metrics.py`: efficiency and constraint helpers
- `src/wpt/optimize.py`: auto-design search/ranking
- `tests/`: unit tests

## Quick Start

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
```

Run app:

```bash
streamlit run app.py
```

or on Windows:

```bash
.\run.bat
```

## Main Equations Used

Coupling and coil equations:

- `M = k * sqrt(Lp * Ls)`
- `Vp = (Rp + j*w*Lp)Ip + j*w*M*Is`
- `Vs = j*w*M*Ip + (Rs + j*w*Ls)Is`

Bridge fundamental RMS:

- Full bridge: `V1_rms = (2*sqrt(2)/pi) * Vdc`
- Half bridge: `V1_rms = (sqrt(2)/pi) * Vdc`

Diode bridge load mapping approximation:

- `Rac ~= (8/pi^2) * Rload_dc`

Coil Q to series R mapping (if Q input mode is selected):

- `Rp = w0*Lp/Qp`
- `Rs = w0*Ls/Qs`
- `w0 = 2*pi*f0`

Efficiency reported:

- `eta = Pout / Pin` (bounded to 0..1)
- includes copper losses represented by `Rp`, `Rs`
- excludes switching and detailed rectifier device losses

## Auto Design Objective

At `f0`, candidates are scored by:

- `score = efficiency - w1*relative_target_error - w2*constraint_penalty`

Default target handling:

- target can be `Vout_dc` or `Pout`
- load can be entered directly or derived from target values

## Notes

- This tool is an analytical MVP for design-space exploration.
- Approximations (FHA, rectifier mapping) are explicitly used for speed.

## Run Tests

```bash
python -m pytest -q
```
