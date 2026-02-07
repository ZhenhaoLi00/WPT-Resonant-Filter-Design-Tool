from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .models import Topology


@dataclass(frozen=True, slots=True)
class VariableBound:
    name: str
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class TopologyConfig:
    topology: Topology
    label: str
    primary_has_series_cap: bool
    primary_has_parallel_cap: bool
    secondary_parallel_cap: bool
    lcc_series_branch: bool
    variable_bounds: tuple[VariableBound, ...]


def _cap_bounds() -> tuple[float, float]:
    return 1e-12, 1e-6


def _ind_bounds() -> tuple[float, float]:
    return 1e-8, 1e-4


CANDIDATES: tuple[TopologyConfig, ...] = (
    TopologyConfig(
        topology=Topology.SS,
        label="SS (Series-Series)",
        primary_has_series_cap=True,
        primary_has_parallel_cap=False,
        secondary_parallel_cap=False,
        lcc_series_branch=False,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
        ),
    ),
    TopologyConfig(
        topology=Topology.SP,
        label="SP (Series-Parallel)",
        primary_has_series_cap=True,
        primary_has_parallel_cap=False,
        secondary_parallel_cap=True,
        lcc_series_branch=False,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
        ),
    ),
    TopologyConfig(
        topology=Topology.PS,
        label="PS (Parallel-Series)",
        primary_has_series_cap=False,
        primary_has_parallel_cap=True,
        secondary_parallel_cap=False,
        lcc_series_branch=False,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
        ),
    ),
    TopologyConfig(
        topology=Topology.PP,
        label="PP (Parallel-Parallel)",
        primary_has_series_cap=False,
        primary_has_parallel_cap=True,
        secondary_parallel_cap=True,
        lcc_series_branch=False,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
        ),
    ),
    TopologyConfig(
        topology=Topology.LCC_S,
        label="LCC-S",
        primary_has_series_cap=False,
        primary_has_parallel_cap=True,
        secondary_parallel_cap=False,
        lcc_series_branch=True,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
            VariableBound("cf_f", *_cap_bounds()),
            VariableBound("lf_h", *_ind_bounds()),
        ),
    ),
    TopologyConfig(
        topology=Topology.LCC_P,
        label="LCC-P",
        primary_has_series_cap=False,
        primary_has_parallel_cap=True,
        secondary_parallel_cap=True,
        lcc_series_branch=True,
        variable_bounds=(
            VariableBound("cp_f", *_cap_bounds()),
            VariableBound("cs_f", *_cap_bounds()),
            VariableBound("cf_f", *_cap_bounds()),
            VariableBound("lf_h", *_ind_bounds()),
        ),
    ),
)


def config_for(topology: Topology) -> TopologyConfig:
    for cfg in CANDIDATES:
        if cfg.topology == topology:
            return cfg
    raise ValueError(f"Topology not found: {topology}")


def log_grid(lower: float, upper: float, n: int) -> np.ndarray:
    return np.logspace(np.log10(lower), np.log10(upper), n)
