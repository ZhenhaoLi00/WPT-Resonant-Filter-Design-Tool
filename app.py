from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.wpt.bridge import BridgeType
from src.wpt.metrics import constraint_penalty
from src.wpt.models import CoilParams, ComponentSet, Constraints, DesignSpec, SolveInputs, Topology
from src.wpt.optimize import auto_design, default_manual_components
from src.wpt.rectifier import RectifierType
from src.wpt.solver import solve_topology_point
from src.wpt.sweep import sweep_frequency

st.set_page_config(page_title="WPT Resonant Filter Design Tool", layout="wide")
st.title("WPT Resonant Filter Design Tool")

if "run_latched" not in st.session_state:
    st.session_state.run_latched = False

with st.sidebar:
    st.header("Mode")
    mode = st.radio("Design mode", ["Manual", "Auto Design"], horizontal=True)

    st.header("Electrical Specs")
    f0_mhz = st.number_input("f0 [MHz]", min_value=0.01, value=6.78)
    vin_dc = st.number_input("Vin_dc [V]", min_value=0.1, value=5.0)

    lp_uH = st.number_input("Lp [uH]", min_value=0.01, value=1.0)
    ls_uH = st.number_input("Ls [uH]", min_value=0.01, value=1.0)
    coil_loss_mode = st.radio("Coil loss input", ["Use R (Rp/Rs)", "Use Q (Qp/Qs)"], horizontal=True)
    rp = 0.2
    rs = 0.2
    qp = 50.0
    qs = 50.0
    if coil_loss_mode == "Use R (Rp/Rs)":
        rp = st.number_input("Rp [ohm]", min_value=0.0, value=0.2)
        rs = st.number_input("Rs [ohm]", min_value=0.0, value=0.2)
    else:
        qp = st.number_input("Qp @ f0", min_value=0.1, value=50.0)
        qs = st.number_input("Qs @ f0", min_value=0.1, value=50.0)
    k = st.slider("Coupling k", min_value=0.01, max_value=0.99, value=0.15)

    bridge = st.selectbox("Bridge type", [BridgeType.FULL.value, BridgeType.HALF.value])
    rectifier = st.selectbox("Rectifier type", [RectifierType.DIODE_BRIDGE.value])

    st.header("Target")
    target_mode = st.radio("Target", ["Vout_dc", "Pout"], horizontal=True)
    target_vout = st.number_input("Target Vout_dc [V]", min_value=0.01, value=3.3)
    target_pout = st.number_input("Target Pout [W]", min_value=0.01, value=0.5)
    tol_pct = st.number_input("Tolerance [%]", min_value=0.1, value=5.0)
    load_mode = st.radio(
        "Load specification",
        ["Given Rload_dc", "Compute from Vout_dc & Pout"],
        horizontal=False,
    )
    r_load_dc_user = st.number_input("Rload_dc [ohm]", min_value=0.1, value=30.0)

    st.header("Constraints")
    i_max = st.number_input("Icoil_rms_max [A]", min_value=0.1, value=5.0)
    vcap_max = st.number_input("Vcap_rms_max [V]", min_value=1.0, value=200.0)
    bridge_r = st.number_input("Bridge series R [ohm]", min_value=0.0, value=0.1)

    st.header("Sweep")
    f_start_mhz = st.number_input("f start [MHz]", min_value=0.01, value=4.0)
    f_stop_mhz = st.number_input("f stop [MHz]", min_value=0.02, value=10.0)
    n_points = st.number_input("points", min_value=100, max_value=3000, value=500)
    st.caption("Pout/Load sweep is evaluated at f0.")
    pout_sweep_min_w = st.number_input("Pout sweep min [W]", min_value=0.0, value=0.0)
    pout_sweep_max_w = st.number_input("Pout sweep max [W]", min_value=0.01, value=2.0)
    load_sweep_points = st.number_input("load sweep points", min_value=30, max_value=800, value=240)

    manual_topology = st.selectbox("Manual topology", [t.value for t in Topology])

    run = st.button("Run", type="primary")

if run:
    st.session_state.run_latched = True

if not st.session_state.run_latched:
    st.info("Set parameters and click Run.")
    st.stop()

r_load_from_targets = (target_vout**2) / target_pout if target_pout > 0 else None
if load_mode == "Compute from Vout_dc & Pout":
    if r_load_from_targets is None or r_load_from_targets <= 0:
        st.error("Cannot derive Rload_dc: Target Vout_dc and Target Pout must both be > 0.")
        st.stop()
    r_load_dc = float(r_load_from_targets)
else:
    r_load_dc = float(r_load_dc_user)
    if r_load_from_targets is not None and r_load_from_targets > 0:
        mismatch = abs(r_load_dc - r_load_from_targets) / max(r_load_from_targets, 1e-12)
        if mismatch > 0.05:
            st.warning(
                "Given Rload_dc is inconsistent with Vout_dc^2/Pout by more than 5%. "
                f"Given: {r_load_dc:.4f} ohm, Derived: {r_load_from_targets:.4f} ohm."
            )

coil = CoilParams(
    lp_h=lp_uH * 1e-6,
    ls_h=ls_uH * 1e-6,
    rp_ohm=rp,
    rs_ohm=rs,
    k=k,
)

if coil_loss_mode == "Use Q (Qp/Qs)":
    omega0 = 2.0 * math.pi * (f0_mhz * 1e6)
    coil.rp_ohm = (omega0 * coil.lp_h) / qp
    coil.rs_ohm = (omega0 * coil.ls_h) / qs

spec = DesignSpec(
    f0_hz=f0_mhz * 1e6,
    vin_dc=vin_dc,
    r_load_dc_ohm=r_load_dc,
    coil=coil,
    bridge_type=BridgeType(bridge),
    rectifier_type=RectifierType(rectifier),
    target_vout_dc=target_vout if target_mode == "Vout_dc" else None,
    target_pout_w=target_pout if target_mode == "Pout" else None,
    vout_tolerance=tol_pct / 100.0,
)
constraints = Constraints(i_coil_rms_max=i_max, v_cap_rms_max=vcap_max)

if mode == "Manual":
    topo = Topology(manual_topology)
    defaults = default_manual_components(topo, spec.f0_hz, coil.lp_h, coil.ls_h)

    cp_nF = st.sidebar.number_input("Cp [nF]", min_value=0.001, value=float(defaults.cp_f * 1e9))
    cs_nF = st.sidebar.number_input("Cs [nF]", min_value=0.001, value=float(defaults.cs_f * 1e9))

    cf_nF = None
    lf_uH = None
    if topo in (Topology.LCC_S, Topology.LCC_P):
        cf_nF = st.sidebar.number_input("Cf [nF]", min_value=0.001, value=float((defaults.cf_f or 1e-9) * 1e9))
        lf_uH = st.sidebar.number_input("Lf [uH]", min_value=0.001, value=float((defaults.lf_h or 1e-6) * 1e6))

    comps = ComponentSet(
        cp_f=cp_nF * 1e-9,
        cs_f=cs_nF * 1e-9,
        cf_f=(cf_nF * 1e-9) if cf_nF is not None else None,
        lf_h=(lf_uH * 1e-6) if lf_uH is not None else None,
    )
    selected_topology = topo
    ranking = None
else:
    seed = ComponentSet(cp_f=1e-9, cs_f=1e-9)
    auto_seed = SolveInputs(
        spec=spec,
        topology=Topology.SS,
        components=seed,
        constraints=constraints,
        bridge_series_r_ohm=bridge_r,
    )
    design = auto_design(auto_seed)
    best = design.best
    selected_topology = best.topology
    comps = best.components
    ranking = design.ranked

inputs = SolveInputs(
    spec=spec,
    topology=selected_topology,
    components=comps,
    constraints=constraints,
    bridge_series_r_ohm=bridge_r,
)
point = solve_topology_point(inputs, spec.f0_hz)
sweep = sweep_frequency(inputs, f_start_hz=f_start_mhz * 1e6, f_stop_hz=f_stop_mhz * 1e6, n_points=int(n_points))

report, penalty = constraint_penalty(
    ip_rms=abs(point.ip_a_rms),
    is_rms=abs(point.is_a_rms),
    vcp_rms=point.vcap_primary_rms_v,
    vcs_rms=point.vcap_secondary_rms_v,
    i_limit=constraints.i_coil_rms_max,
    vcap_limit=constraints.v_cap_rms_max,
)

st.subheader("Selected Architecture")
st.write(f"Topology: **{selected_topology.value}**")
st.caption(f"Effective Rload_dc used by solver: {r_load_dc:.4f} ohm")
if coil_loss_mode == "Use Q (Qp/Qs)":
    st.caption(
        "Coil loss mode: Q @ f0 mapped to equivalent series resistance "
        f"(Rp={coil.rp_ohm:.4f} ohm, Rs={coil.rs_ohm:.4f} ohm)."
    )
else:
    st.caption(f"Coil loss mode: direct resistance input (Rp={coil.rp_ohm:.4f} ohm, Rs={coil.rs_ohm:.4f} ohm).")

comp_rows = [
    {"Component": "Cp", "Value": f"{comps.cp_f:.3e} F"},
    {"Component": "Cs", "Value": f"{comps.cs_f:.3e} F"},
]
if comps.cf_f is not None:
    comp_rows.append({"Component": "Cf", "Value": f"{comps.cf_f:.3e} F"})
if comps.lf_h is not None:
    comp_rows.append({"Component": "Lf", "Value": f"{comps.lf_h:.3e} H"})
st.table(comp_rows)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Gain @ f0", f"{point.gain_v:.3f}")
c2.metric("Efficiency @ f0", f"{100.0 * point.efficiency:.2f}%")
c3.metric("Vout_dc est @ f0", f"{point.vout_dc_est_v:.3f} V")
c4.metric("Zin phase @ f0", f"{point.zin_phase_deg:.2f} deg")

c5, c6, c7, c8 = st.columns(4)
c5.metric("|Ip|_rms @ f0", f"{abs(point.ip_a_rms):.3f} A")
c6.metric("|Is|_rms @ f0", f"{abs(point.is_a_rms):.3f} A")
c7.metric("Vcap_primary_rms", f"{point.vcap_primary_rms_v:.2f} V")
c8.metric("Vcap_secondary_rms", f"{point.vcap_secondary_rms_v:.2f} V")

if ranking is not None:
    st.subheader("Top-3 Auto Design Ranking")
    rank_rows = []
    for r in ranking[:3]:
        rank_rows.append(
            {
                "Topology": r.topology.value,
                "Feasible": r.feasible,
                "Score": round(r.score, 4),
                "Eta": round(100.0 * r.point.efficiency, 2),
                "Vout_dc": round(r.point.vout_dc_est_v, 4),
                "Target Err": round(100.0 * r.target_error, 3),
            }
        )
    st.table(rank_rows)

st.subheader("Frequency Sweep")
f_mhz = sweep["freq_hz"] / 1e6

fig, ax = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
ax[0, 0].plot(f_mhz, sweep["gain_v"], lw=2)
ax[0, 0].set_ylabel("Gain |Vout_fund/Vin_fund|")
ax[0, 0].grid(True, alpha=0.3)

ax[0, 1].plot(f_mhz, 100.0 * sweep["efficiency"], lw=2, color="tab:green")
ax[0, 1].set_ylabel("Efficiency [%]")
ax[0, 1].grid(True, alpha=0.3)

ax[1, 0].plot(f_mhz, sweep["zin_phase_deg"], lw=2, color="tab:orange")
ax[1, 0].set_ylabel("Phase(Zin) [deg]")
ax[1, 0].grid(True, alpha=0.3)

ax[1, 1].plot(f_mhz, sweep["ip_rms_a"], lw=2, label="Ip")
ax[1, 1].plot(f_mhz, sweep["is_rms_a"], lw=2, label="Is")
ax[1, 1].set_ylabel("Coil Currents [A rms]")
ax[1, 1].legend()
ax[1, 1].grid(True, alpha=0.3)

ax[2, 0].plot(f_mhz, sweep["vcap_primary_rms_v"], lw=2, label="Vcap,p")
ax[2, 0].plot(f_mhz, sweep["vcap_secondary_rms_v"], lw=2, label="Vcap,s")
ax[2, 0].set_ylabel("Cap Voltages [V rms]")
ax[2, 0].set_xlabel("Frequency [MHz]")
ax[2, 0].legend()
ax[2, 0].grid(True, alpha=0.3)

ax[2, 1].axis("off")
summary = [
    f"f0 = {spec.f0_hz/1e6:.3f} MHz",
    f"Bridge = {spec.bridge_type.value}, Rectifier = {spec.rectifier_type.value}",
    f"Constraint feasible = {report.feasible} (penalty={penalty:.3f})",
    "Approximation: FHA + diode-bridge Rac mapping, copper loss only.",
]
ax[2, 1].text(0.0, 0.95, "\n".join(summary), va="top")

for r in ax.flat:
    if r is not ax[2, 1]:
        r.set_xlim(float(f_mhz[0]), float(f_mhz[-1]))

fig.tight_layout()
st.pyplot(fig)

f0p = 1.0 / (2.0 * math.pi * math.sqrt(coil.lp_h * comps.cp_f))
f0s = 1.0 / (2.0 * math.pi * math.sqrt(coil.ls_h * comps.cs_f))

st.subheader("Short Explanation")
st.write(
    "The tool evaluates candidate resonant compensation networks with an FHA coupled-coil AC model, "
    "maps the diode bridge/load to an equivalent AC resistance, and ranks designs by efficiency while "
    "penalizing target error and constraint violations."
)
st.text(
    "\n".join(
        [
            f"Estimated primary LC resonance: {f0p/1e6:.3f} MHz",
            f"Estimated secondary LC resonance: {f0s/1e6:.3f} MHz",
            f"Pin = {point.p_in_w:.4f} W, Pout = {point.p_out_w:.4f} W",
            f"Copper losses: Rp {point.p_rp_w:.4f} W, Rs {point.p_rs_w:.4f} W",
        ]
    )
)

st.subheader("Efficiency vs Load @ f0 (Pout-windowed)")
if pout_sweep_max_w <= pout_sweep_min_w:
    st.warning("Pout sweep max must be greater than min.")
else:
    r_min = max(0.05, r_load_dc / 20.0)
    r_max = max(r_min * 1.1, r_load_dc * 20.0)
    r_grid = np.logspace(np.log10(r_min), np.log10(r_max), int(load_sweep_points))

    load_vals = []
    pout_vals = []
    eff_vals = []

    for rdc in r_grid:
        spec_i = DesignSpec(
            f0_hz=spec.f0_hz,
            vin_dc=spec.vin_dc,
            r_load_dc_ohm=float(rdc),
            coil=coil,
            bridge_type=spec.bridge_type,
            rectifier_type=spec.rectifier_type,
            target_vout_dc=spec.target_vout_dc,
            target_pout_w=spec.target_pout_w,
            vout_tolerance=spec.vout_tolerance,
        )
        inputs_i = SolveInputs(
            spec=spec_i,
            topology=selected_topology,
            components=comps,
            constraints=constraints,
            bridge_series_r_ohm=bridge_r,
        )
        pt_i = solve_topology_point(inputs_i, spec.f0_hz)
        if pout_sweep_min_w <= pt_i.p_out_w <= pout_sweep_max_w:
            load_vals.append(float(rdc))
            pout_vals.append(float(pt_i.p_out_w))
            eff_vals.append(float(100.0 * pt_i.efficiency))

    if len(load_vals) < 2:
        st.warning(
            "No sufficient points found in the selected Pout window. "
            "Widen the Pout sweep range."
        )
    else:
        order = np.argsort(np.array(load_vals))
        load_arr = np.array(load_vals)[order]
        pout_arr = np.array(pout_vals)[order]
        eff_arr = np.array(eff_vals)[order]

        fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4.5))
        ax2[0].plot(load_arr, eff_arr, lw=2, color="tab:blue")
        ax2[0].set_xscale("log")
        ax2[0].set_xlabel("Rload_dc [ohm]")
        ax2[0].set_ylabel("Efficiency [%]")
        ax2[0].grid(True, alpha=0.3)

        order_p = np.argsort(pout_arr)
        ax2[1].plot(pout_arr[order_p], eff_arr[order_p], lw=2, color="tab:red")
        ax2[1].set_xlabel("Pout [W]")
        ax2[1].set_ylabel("Efficiency [%]")
        ax2[1].grid(True, alpha=0.3)

        fig2.tight_layout()
        st.pyplot(fig2)
        st.caption(
            f"Windowed points: {len(load_arr)} | "
            f"Pout range shown: {pout_arr.min():.4f}..{pout_arr.max():.4f} W"
        )
