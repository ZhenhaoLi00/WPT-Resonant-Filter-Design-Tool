from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class ConstraintReport:
    i_primary_ok: bool
    i_secondary_ok: bool
    v_cap_primary_ok: bool
    v_cap_secondary_ok: bool

    @property
    def feasible(self) -> bool:
        return self.i_primary_ok and self.i_secondary_ok and self.v_cap_primary_ok and self.v_cap_secondary_ok


def efficiency_bounded(p_out_w: float, p_in_w: float) -> float:
    if p_in_w <= 0:
        return 0.0
    ratio = p_out_w / p_in_w
    if ratio < 0:
        return 0.0
    if ratio > 1.0:
        return 1.0
    return float(ratio)


def relative_error(actual: float, target: float) -> float:
    if target == 0:
        return abs(actual)
    return abs(actual - target) / abs(target)


def constraint_penalty(
    ip_rms: float,
    is_rms: float,
    vcp_rms: float,
    vcs_rms: float,
    i_limit: float,
    vcap_limit: float,
) -> tuple[ConstraintReport, float]:
    def viol(x: float, lim: float) -> float:
        if lim <= 0:
            return 0.0
        return max(0.0, x / lim - 1.0)

    p = (
        viol(ip_rms, i_limit)
        + viol(is_rms, i_limit)
        + viol(vcp_rms, vcap_limit)
        + viol(vcs_rms, vcap_limit)
    )

    report = ConstraintReport(
        i_primary_ok=ip_rms <= i_limit,
        i_secondary_ok=is_rms <= i_limit,
        v_cap_primary_ok=vcp_rms <= vcap_limit,
        v_cap_secondary_ok=vcs_rms <= vcap_limit,
    )
    return report, p
