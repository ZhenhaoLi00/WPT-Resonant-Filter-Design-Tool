from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .bridge import BridgeType
from .rectifier import RectifierType


class Topology(str, Enum):
    SS = "SS"
    SP = "SP"
    PS = "PS"
    PP = "PP"
    LCC_S = "LCC-S"
    LCC_P = "LCC-P"


@dataclass(slots=True)
class CoilParams:
    lp_h: float
    rp_ohm: float
    ls_h: float
    rs_ohm: float
    k: float


@dataclass(slots=True)
class DesignSpec:
    f0_hz: float
    vin_dc: float
    r_load_dc_ohm: float
    coil: CoilParams
    bridge_type: BridgeType = BridgeType.FULL
    rectifier_type: RectifierType = RectifierType.DIODE_BRIDGE
    target_vout_dc: float | None = None
    target_pout_w: float | None = None
    vout_tolerance: float = 0.05


@dataclass(slots=True)
class Constraints:
    i_coil_rms_max: float = 5.0
    v_cap_rms_max: float = 200.0


@dataclass(slots=True)
class ComponentSet:
    cp_f: float
    cs_f: float
    cf_f: float | None = None
    lf_h: float | None = None


@dataclass(slots=True)
class SolveInputs:
    spec: DesignSpec
    topology: Topology
    components: ComponentSet
    constraints: Constraints = field(default_factory=Constraints)
    bridge_series_r_ohm: float = 0.1
