from __future__ import annotations

import numpy as np

from .models import SolveInputs
from .solver import solve_topology_point


def sweep_frequency(inputs: SolveInputs, f_start_hz: float, f_stop_hz: float, n_points: int = 400) -> dict[str, np.ndarray]:
    if f_start_hz <= 0 or f_stop_hz <= 0:
        raise ValueError("Sweep bounds must be > 0")
    if f_stop_hz <= f_start_hz:
        raise ValueError("f_stop_hz must be greater than f_start_hz")
    if n_points < 3:
        raise ValueError("n_points must be >= 3")

    freq = np.linspace(f_start_hz, f_stop_hz, n_points)
    gain = np.zeros_like(freq)
    eff = np.zeros_like(freq)
    zin_phase = np.zeros_like(freq)
    ip = np.zeros_like(freq)
    isec = np.zeros_like(freq)
    vcp = np.zeros_like(freq)
    vcs = np.zeros_like(freq)

    for i, f in enumerate(freq):
        r = solve_topology_point(inputs, float(f))
        gain[i] = r.gain_v
        eff[i] = r.efficiency
        zin_phase[i] = r.zin_phase_deg
        ip[i] = abs(r.ip_a_rms)
        isec[i] = abs(r.is_a_rms)
        vcp[i] = r.vcap_primary_rms_v
        vcs[i] = r.vcap_secondary_rms_v

    return {
        "freq_hz": freq,
        "gain_v": gain,
        "efficiency": eff,
        "zin_phase_deg": zin_phase,
        "ip_rms_a": ip,
        "is_rms_a": isec,
        "vcap_primary_rms_v": vcp,
        "vcap_secondary_rms_v": vcs,
    }
