from __future__ import annotations

import numpy as np

from src.wpt.bridge import BridgeType
from src.wpt.models import CoilParams, ComponentSet, Constraints, DesignSpec, SolveInputs, Topology
from src.wpt.rectifier import RectifierType
from src.wpt.solver import solve_topology_point
from src.wpt.sweep import sweep_frequency


def _inputs(topology: Topology) -> SolveInputs:
    spec = DesignSpec(
        f0_hz=6.78e6,
        vin_dc=5.0,
        r_load_dc_ohm=30.0,
        coil=CoilParams(lp_h=1e-6, rp_ohm=0.2, ls_h=1e-6, rs_ohm=0.2, k=0.15),
        bridge_type=BridgeType.FULL,
        rectifier_type=RectifierType.DIODE_BRIDGE,
        target_vout_dc=3.3,
        vout_tolerance=0.1,
    )
    c = 1.0 / ((2.0 * np.pi * spec.f0_hz) ** 2 * spec.coil.lp_h)
    is_lcc = topology in (Topology.LCC_S, Topology.LCC_P)
    comps = ComponentSet(cp_f=c, cs_f=c, cf_f=c * 0.5 if is_lcc else None, lf_h=0.5e-6 if is_lcc else None)
    return SolveInputs(spec=spec, topology=topology, components=comps, constraints=Constraints())


def test_solver_point_efficiency_bounded() -> None:
    for topology in (Topology.SS, Topology.SP, Topology.PS, Topology.PP, Topology.LCC_S, Topology.LCC_P):
        result = solve_topology_point(_inputs(topology), 6.78e6)
        assert np.isfinite(result.gain_v)
        assert np.isfinite(result.p_out_w)
        assert 0.0 <= result.efficiency <= 1.0


def test_sweep_has_resonance_shape() -> None:
    inputs = _inputs(Topology.SS)
    data = sweep_frequency(inputs, 4e6, 10e6, n_points=301)
    i_peak = int(np.argmax(data["gain_v"]))
    f_peak = float(data["freq_hz"][i_peak])
    assert 5.0e6 <= f_peak <= 8.5e6
