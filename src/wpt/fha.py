from __future__ import annotations

from .bridge import BridgeType, bridge_fundamental_rms
from .rectifier import RectifierType, dc_to_ac_load_equivalent


def full_bridge_fundamental_rms(v_dc_bus: float) -> float:
    return bridge_fundamental_rms(v_dc_bus, BridgeType.FULL)


def diode_bridge_equivalent_ac_load(r_load_dc_ohm: float) -> float:
    return dc_to_ac_load_equivalent(r_load_dc_ohm, RectifierType.DIODE_BRIDGE)
