from __future__ import annotations

import math
from enum import Enum


class RectifierType(str, Enum):
    DIODE_BRIDGE = "diode_bridge"


def dc_to_ac_load_equivalent(r_load_dc_ohm: float, rectifier_type: RectifierType) -> float:
    """Approximate FHA DC->AC load mapping at rectifier input.

    Diode bridge + large output capacitor approximation:
    Rac ~= (8/pi^2) * Rdc
    """
    if r_load_dc_ohm <= 0:
        raise ValueError("r_load_dc_ohm must be > 0")

    if rectifier_type == RectifierType.DIODE_BRIDGE:
        return (8.0 / (math.pi**2)) * r_load_dc_ohm
    raise ValueError(f"Unsupported rectifier type: {rectifier_type}")


def ac_fundamental_to_dc_voltage(v_ac_rms: float, rectifier_type: RectifierType) -> float:
    """Approximate FHA AC fundamental RMS to DC output mapping.

    For the same diode-bridge approximation, Vdc ~= (pi/(2*sqrt(2))) * Vac_rms.
    """
    if rectifier_type == RectifierType.DIODE_BRIDGE:
        return (math.pi / (2.0 * math.sqrt(2.0))) * v_ac_rms
    raise ValueError(f"Unsupported rectifier type: {rectifier_type}")
