# Inductive WPT Resonant Filter Design Tool (MVP)

Python 3.11 project for fast frequency-domain exploration of an inductive WPT link using FHA.

## Features

- Coupled-coil impedance matrix model with losses (`Lp`, `Rp`, `Ls`, `Rs`, `k`)
- Two compensation topologies:
  - `SS` (Series-Series)
  - `SP` (Series-Parallel with secondary capacitor parallel to load)
- FHA source model for ideal full bridge
- Diode bridge DC-load to AC-load mapping approximation
- Frequency sweep with gain and efficiency plots
- Streamlit GUI

## Project Layout

- `src/wpt/models.py`: dataclasses/enums
- `src/wpt/fha.py`: FHA utility models
- `src/wpt/solver.py`: point solve and sweep
- `app.py`: Streamlit GUI
- `tests/`: basic solver and model tests

## Quick Start

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
streamlit run app.py
```

## Mathematical Model

Primary/secondary mesh equations in phasor RMS form:

```text
[Zp   jωM] [Ip] = [Vs1]
[jωM Zs ] [Is]   [ 0 ]
```

- `M = k*sqrt(Lp*Ls)`
- `Zp = Rp + jωLp + 1/(jωCp)`
- For `SS`: `Zs = Rs + jωLs + 1/(jωCs) + Rac`
- For `SP`: `Zs = Rs + jωLs + (Zcs || Rac)`

Copper losses included:

- `P_Rp = |Ip|^2 Rp`
- `P_Rs = |Is|^2 Rs`

Efficiency reported as:

- `eta = Pout / Pin`

## FHA Approximations Documented

- Full bridge fundamental RMS source:
  - `Vs1_rms = (2*sqrt(2)/pi) * Vdc`
- Diode bridge equivalent AC load (large output capacitor, FHA):
  - `Rac ~= (8/pi^2) * Rdc`

These approximations neglect diode drops, ripple, and non-sinusoidal conduction effects.

## Run Tests

```bash
pytest -q
```
