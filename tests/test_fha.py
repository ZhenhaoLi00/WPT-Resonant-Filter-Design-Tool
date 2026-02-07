from __future__ import annotations

import math

from src.wpt.bridge import BridgeType, bridge_fundamental_rms
from src.wpt.rectifier import RectifierType, dc_to_ac_load_equivalent


def test_full_bridge_fundamental_rms() -> None:
    vdc = 100.0
    expected = (2.0 * math.sqrt(2.0) / math.pi) * vdc
    assert bridge_fundamental_rms(vdc, BridgeType.FULL) == expected


def test_diode_bridge_equivalent_ac_load() -> None:
    rdc = 20.0
    expected = (8.0 / (math.pi**2)) * rdc
    assert dc_to_ac_load_equivalent(rdc, RectifierType.DIODE_BRIDGE) == expected
