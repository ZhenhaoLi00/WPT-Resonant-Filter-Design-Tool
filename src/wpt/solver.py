from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bridge import bridge_fundamental_rms
from .coil import coil_impedances, mutual_inductance_h, secondary_current_from_primary
from .metrics import efficiency_bounded
from .models import SolveInputs
from .rectifier import ac_fundamental_to_dc_voltage, dc_to_ac_load_equivalent
from .topologies import config_for


@dataclass(slots=True)
class SolveResult:
    freq_hz: float
    vin_fund_rms_v: float
    zin_ohm: complex
    zin_phase_deg: float
    ip_a_rms: complex
    is_a_rms: complex
    i_in_a_rms: complex
    v_load_ac_rms: complex
    vout_dc_est_v: float
    p_in_w: float
    p_out_w: float
    p_rp_w: float
    p_rs_w: float
    efficiency: float
    gain_v: float
    vcap_primary_rms_v: float
    vcap_secondary_rms_v: float


def _z_series_cap(omega: float, c_f: float) -> complex:
    if c_f <= 0:
        raise ValueError("Capacitance must be > 0")
    return 1.0 / (1j * omega * c_f)


def _z_parallel(z1: complex, z2: complex) -> complex:
    denom = (1.0 / z1) + (1.0 / z2)
    if abs(denom) < 1e-24:
        return complex(1e24, 0.0)
    return 1.0 / denom


def _solve_lcc_primary(
    vin_fund: float,
    omega: float,
    z_primary_coupled: complex,
    cp_f: float,
    cf_f: float,
    lf_h: float,
    bridge_series_r_ohm: float,
) -> tuple[complex, complex, complex, float]:
    """Solve LCC primary network with nodes A/B/X/Y.

    Structure:
    - Lf between A and X
    - Cf between X and B
    - Cp between X and Y
    - Coupled primary branch (Lp + reflected) between Y and B
    """
    z_lf = 1j * omega * lf_h
    z_cf = _z_series_cap(omega, cf_f)
    z_cp = _z_series_cap(omega, cp_f)
    z_ax = complex(bridge_series_r_ohm, 0.0) + z_lf

    va = complex(vin_fund, 0.0)
    y_ax = 1.0 / z_ax
    y_cf = 1.0 / z_cf
    y_cp = 1.0 / z_cp
    y_py = 1.0 / z_primary_coupled

    # Nodal equations in X, Y:
    # (Vx-Va)/Zax + Vx/Zcf + (Vx-Vy)/Zcp = 0
    # (Vy-Vx)/Zcp + Vy/Zp = 0
    a11 = y_ax + y_cf + y_cp
    a12 = -y_cp
    b1 = y_ax * va
    a21 = -y_cp
    a22 = y_cp + y_py
    b2 = 0.0 + 0.0j

    mat = np.array([[a11, a12], [a21, a22]], dtype=complex)
    rhs = np.array([b1, b2], dtype=complex)
    vx, vy = np.linalg.solve(mat, rhs)

    i_in = (va - vx) / z_ax
    ip = vy / z_primary_coupled
    vcap_primary = float(max(abs(vx), abs(vx - vy)))
    return i_in, ip, vy, vcap_primary


def solve_topology_point(inputs: SolveInputs, freq_hz: float) -> SolveResult:
    if freq_hz <= 0:
        raise ValueError("freq_hz must be > 0")

    cfg = config_for(inputs.topology)
    comp = inputs.components
    spec = inputs.spec
    coil = spec.coil

    omega = 2.0 * np.pi * freq_hz
    m_h = mutual_inductance_h(coil.lp_h, coil.ls_h, coil.k)
    zp, zs, zm = coil_impedances(omega, coil.lp_h, coil.rp_ohm, coil.ls_h, coil.rs_ohm, m_h)

    vin_fund = bridge_fundamental_rms(spec.vin_dc, spec.bridge_type)
    r_ac = dc_to_ac_load_equivalent(spec.r_load_dc_ohm, spec.rectifier_type)

    z_cs = _z_series_cap(omega, comp.cs_f)
    if cfg.secondary_parallel_cap:
        z_sec_load = _z_parallel(z_cs, complex(r_ac, 0.0))
    else:
        z_sec_load = z_cs + complex(r_ac, 0.0)
    z_secondary_total = zs + z_sec_load

    z_primary_coupled = zp + ((omega * m_h) ** 2) / z_secondary_total

    z_series_path = complex(inputs.bridge_series_r_ohm, 0.0)
    z_cp_series = complex(0.0, 0.0)
    z_cp_shunt = None
    z_cf = None

    if cfg.lcc_series_branch:
        if comp.cf_f is None or comp.lf_h is None:
            raise ValueError("LCC topology requires cf_f and lf_h")
        i_in, ip, _, v_cap_primary = _solve_lcc_primary(
            vin_fund=vin_fund,
            omega=omega,
            z_primary_coupled=z_primary_coupled,
            cp_f=comp.cp_f,
            cf_f=comp.cf_f,
            lf_h=comp.lf_h,
            bridge_series_r_ohm=inputs.bridge_series_r_ohm,
        )
        zin = vin_fund / i_in if abs(i_in) > 0 else complex(1e24, 0.0)
    else:
        if cfg.primary_has_series_cap:
            z_cp_series = _z_series_cap(omega, comp.cp_f)
            z_series_path += z_cp_series

        if cfg.primary_has_parallel_cap:
            z_cp_shunt = _z_series_cap(omega, comp.cp_f)
            z_parallel_eq = _z_parallel(z_primary_coupled, z_cp_shunt)
            zin = z_series_path + z_parallel_eq
            i_in = vin_fund / zin
            v_primary_node = i_in * z_parallel_eq
            ip = v_primary_node / z_primary_coupled
            v_cap_primary = abs(v_primary_node)
        else:
            zin = z_series_path + z_primary_coupled
            i_in = vin_fund / zin
            ip = i_in
            v_cap_primary = abs(i_in * z_cp_series) if cfg.primary_has_series_cap else 0.0

    isec = secondary_current_from_primary(ip, zm, z_secondary_total)

    if cfg.secondary_parallel_cap:
        v_load = isec * z_sec_load
        p_out = (abs(v_load) ** 2) / r_ac
        v_cap_secondary = abs(v_load)
    else:
        i_load = isec
        v_load = i_load * r_ac
        p_out = (abs(i_load) ** 2) * r_ac
        v_cap_secondary = abs(isec * z_cs)

    p_rp = (abs(ip) ** 2) * coil.rp_ohm
    p_rs = (abs(isec) ** 2) * coil.rs_ohm
    p_in = float(np.real(vin_fund * np.conj(i_in)))
    eff = efficiency_bounded(float(p_out), p_in)

    gain_v = abs(v_load) / abs(vin_fund) if abs(vin_fund) > 0 else 0.0
    zin_phase_deg = float(np.angle(zin, deg=True))
    vout_dc_est = ac_fundamental_to_dc_voltage(abs(v_load), spec.rectifier_type)

    return SolveResult(
        freq_hz=float(freq_hz),
        vin_fund_rms_v=float(vin_fund),
        zin_ohm=zin,
        zin_phase_deg=zin_phase_deg,
        ip_a_rms=ip,
        is_a_rms=isec,
        i_in_a_rms=i_in,
        v_load_ac_rms=v_load,
        vout_dc_est_v=float(vout_dc_est),
        p_in_w=float(p_in),
        p_out_w=float(p_out),
        p_rp_w=float(p_rp),
        p_rs_w=float(p_rs),
        efficiency=float(eff),
        gain_v=float(gain_v),
        vcap_primary_rms_v=float(v_cap_primary),
        vcap_secondary_rms_v=float(v_cap_secondary),
    )
