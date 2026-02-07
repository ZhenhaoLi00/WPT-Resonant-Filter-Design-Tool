from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .metrics import ConstraintReport, constraint_penalty, relative_error
from .models import ComponentSet, Constraints, SolveInputs, Topology
from .solver import SolveResult, solve_topology_point
from .topologies import CANDIDATES, TopologyConfig, log_grid


@dataclass(slots=True)
class DesignCandidate:
    topology: Topology
    components: ComponentSet
    point: SolveResult
    score: float
    feasible: bool
    target_error: float
    penalty: float
    constraints: ConstraintReport


@dataclass(slots=True)
class DesignSearchResult:
    best: DesignCandidate
    ranked: list[DesignCandidate]


def _values_for(cfg: TopologyConfig, coarse: bool) -> dict[str, list[float]]:
    n = 9 if coarse and len(cfg.variable_bounds) <= 2 else 6
    out: dict[str, list[float]] = {}
    for b in cfg.variable_bounds:
        out[b.name] = list(log_grid(b.lower, b.upper, n))
    return out


def _components_from_vars(cfg: TopologyConfig, vals: dict[str, float]) -> ComponentSet:
    return ComponentSet(
        cp_f=float(vals["cp_f"]),
        cs_f=float(vals["cs_f"]),
        cf_f=float(vals["cf_f"]) if "cf_f" in vals else None,
        lf_h=float(vals["lf_h"]) if "lf_h" in vals else None,
    )


def _target_error(point: SolveResult, inputs: SolveInputs) -> float:
    spec = inputs.spec
    if spec.target_vout_dc is not None:
        return relative_error(point.vout_dc_est_v, spec.target_vout_dc)
    if spec.target_pout_w is not None:
        return relative_error(point.p_out_w, spec.target_pout_w)
    return 0.0


def _evaluate(inputs: SolveInputs, comps: ComponentSet, w1: float, w2: float) -> DesignCandidate:
    trial = SolveInputs(
        spec=inputs.spec,
        topology=inputs.topology,
        components=comps,
        constraints=inputs.constraints,
        bridge_series_r_ohm=inputs.bridge_series_r_ohm,
    )
    point = solve_topology_point(trial, inputs.spec.f0_hz)

    report, penalty = constraint_penalty(
        ip_rms=abs(point.ip_a_rms),
        is_rms=abs(point.is_a_rms),
        vcp_rms=point.vcap_primary_rms_v,
        vcs_rms=point.vcap_secondary_rms_v,
        i_limit=inputs.constraints.i_coil_rms_max,
        vcap_limit=inputs.constraints.v_cap_rms_max,
    )

    err = _target_error(point, inputs)
    feasible = report.feasible and (err <= inputs.spec.vout_tolerance)
    score = point.efficiency - (w1 * err) - (w2 * penalty)

    return DesignCandidate(
        topology=inputs.topology,
        components=comps,
        point=point,
        score=float(score),
        feasible=bool(feasible),
        target_error=float(err),
        penalty=float(penalty),
        constraints=report,
    )


def _refine_vals(base: float, lower: float, upper: float) -> list[float]:
    out: list[float] = []
    for m in (0.6, 0.8, 1.0, 1.25, 1.6):
        v = min(max(base * m, lower), upper)
        out.append(v)
    return sorted(set(out))


def auto_design(
    base_inputs: SolveInputs,
    candidates: tuple[TopologyConfig, ...] = CANDIDATES,
    top_n: int = 3,
    w1: float = 1.0,
    w2: float = 0.25,
) -> DesignSearchResult:
    all_results: list[DesignCandidate] = []

    for cfg in candidates:
        coarse_values = _values_for(cfg, coarse=True)
        keys = list(coarse_values.keys())

        coarse_ranked: list[DesignCandidate] = []
        for tup in product(*[coarse_values[k] for k in keys]):
            vals = {k: float(v) for k, v in zip(keys, tup)}
            comps = _components_from_vars(cfg, vals)
            trial = SolveInputs(
                spec=base_inputs.spec,
                topology=cfg.topology,
                components=comps,
                constraints=base_inputs.constraints,
                bridge_series_r_ohm=base_inputs.bridge_series_r_ohm,
            )
            coarse_ranked.append(_evaluate(trial, comps, w1, w2))

        coarse_ranked.sort(key=lambda x: (x.feasible, x.score), reverse=True)
        seeds = coarse_ranked[: min(5, len(coarse_ranked))]

        refined: list[DesignCandidate] = []
        for s in seeds:
            refine_space: dict[str, list[float]] = {}
            for b in cfg.variable_bounds:
                base_v = getattr(s.components, b.name)
                if base_v is None:
                    continue
                refine_space[b.name] = _refine_vals(base_v, b.lower, b.upper)

            rkeys = list(refine_space.keys())
            for tup in product(*[refine_space[k] for k in rkeys]):
                vals = {k: float(v) for k, v in zip(rkeys, tup)}
                comps = _components_from_vars(cfg, vals)
                trial = SolveInputs(
                    spec=base_inputs.spec,
                    topology=cfg.topology,
                    components=comps,
                    constraints=base_inputs.constraints,
                    bridge_series_r_ohm=base_inputs.bridge_series_r_ohm,
                )
                refined.append(_evaluate(trial, comps, w1, w2))

        if refined:
            refined.sort(key=lambda x: (x.feasible, x.score), reverse=True)
            all_results.extend(refined[:10])
        else:
            all_results.extend(coarse_ranked[:10])

    if not all_results:
        raise RuntimeError("No design candidates evaluated")

    all_results.sort(key=lambda x: (x.feasible, x.score), reverse=True)
    best = all_results[0]
    return DesignSearchResult(best=best, ranked=all_results[: max(top_n, 3)])


def default_manual_components(topology: Topology, f0_hz: float, lp_h: float, ls_h: float) -> ComponentSet:
    base_cp = 1.0 / ((2.0 * 3.141592653589793 * f0_hz) ** 2 * lp_h)
    base_cs = 1.0 / ((2.0 * 3.141592653589793 * f0_hz) ** 2 * ls_h)

    if topology in (Topology.LCC_S, Topology.LCC_P):
        return ComponentSet(cp_f=base_cp, cs_f=base_cs, cf_f=base_cp * 0.5, lf_h=lp_h * 0.5)
    return ComponentSet(cp_f=base_cp, cs_f=base_cs)
