from __future__ import annotations

from src.wpt.bridge import BridgeType
from src.wpt.models import CoilParams, ComponentSet, Constraints, DesignSpec, SolveInputs, Topology
from src.wpt.optimize import auto_design
from src.wpt.rectifier import RectifierType


def test_optimizer_returns_candidate() -> None:
    spec = DesignSpec(
        f0_hz=6.78e6,
        vin_dc=5.0,
        r_load_dc_ohm=30.0,
        coil=CoilParams(lp_h=1e-6, rp_ohm=0.2, ls_h=1e-6, rs_ohm=0.2, k=0.15),
        bridge_type=BridgeType.FULL,
        rectifier_type=RectifierType.DIODE_BRIDGE,
        target_vout_dc=3.3,
        vout_tolerance=0.5,
    )
    seed = SolveInputs(
        spec=spec,
        topology=Topology.SS,
        components=ComponentSet(cp_f=1e-9, cs_f=1e-9),
        constraints=Constraints(i_coil_rms_max=5.0, v_cap_rms_max=200.0),
    )

    result = auto_design(seed)
    assert len(result.ranked) >= 1
    assert result.best.topology in {Topology.SS, Topology.SP, Topology.PS, Topology.PP, Topology.LCC_S, Topology.LCC_P}
    assert 0.0 <= result.best.point.efficiency <= 1.0
