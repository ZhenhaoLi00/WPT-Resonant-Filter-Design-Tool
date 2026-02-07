from __future__ import annotations

import math
from enum import Enum


class BridgeType(str, Enum):
    FULL = "full_bridge"
    HALF = "half_bridge"


def bridge_fundamental_rms(v_dc_bus: float, bridge_type: BridgeType) -> float:
    """FHA source model using RMS fundamental of square-wave inverter output.

    Full bridge (bipolar +/-Vdc): V1_rms = (2*sqrt(2)/pi) * Vdc
    Half bridge (bipolar +/-Vdc/2): V1_rms = (sqrt(2)/pi) * Vdc
    """
    if v_dc_bus <= 0:
        raise ValueError("v_dc_bus must be > 0")

    if bridge_type == BridgeType.FULL:
        return (2.0 * math.sqrt(2.0) / math.pi) * v_dc_bus
    if bridge_type == BridgeType.HALF:
        return (math.sqrt(2.0) / math.pi) * v_dc_bus
    raise ValueError(f"Unsupported bridge type: {bridge_type}")
