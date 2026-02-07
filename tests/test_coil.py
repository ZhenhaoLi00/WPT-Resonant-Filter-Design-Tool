from __future__ import annotations

import numpy as np

from src.wpt.coil import coil_impedances, mutual_inductance_h


def test_mutual_inductance_and_impedance_sanity() -> None:
    lp = 1e-6
    ls = 2e-6
    k = 0.2
    m = mutual_inductance_h(lp, ls, k)
    assert np.isclose(m, k * np.sqrt(lp * ls))

    zp, zs, zm = coil_impedances(2.0 * np.pi * 1e6, lp, 0.2, ls, 0.3, m)
    assert np.real(zp) > 0
    assert np.real(zs) > 0
    assert np.imag(zm) > 0
