from __future__ import annotations

import numpy as np


def mutual_inductance_h(lp_h: float, ls_h: float, k: float) -> float:
    if lp_h <= 0 or ls_h <= 0:
        raise ValueError("lp_h and ls_h must be > 0")
    if not (0.0 < k < 1.0):
        raise ValueError("k must be in (0, 1)")
    return float(k * np.sqrt(lp_h * ls_h))


def coil_impedances(omega: float, lp_h: float, rp_ohm: float, ls_h: float, rs_ohm: float, m_h: float) -> tuple[complex, complex, complex]:
    if omega <= 0:
        raise ValueError("omega must be > 0")
    zp = rp_ohm + 1j * omega * lp_h
    zs = rs_ohm + 1j * omega * ls_h
    zm = 1j * omega * m_h
    return zp, zs, zm


def secondary_current_from_primary(ip_a_rms: complex, zm: complex, z_secondary_total: complex) -> complex:
    return -(zm / z_secondary_total) * ip_a_rms
