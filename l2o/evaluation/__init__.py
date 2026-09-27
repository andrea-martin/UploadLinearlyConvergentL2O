"""Reusable evaluation routines."""

from .mpc_closed_loop import ClosedLoopMPCResult, simulate_mpc_closed_loop
from .mpc_online_runtime import (
    TimedMPCEpisode,
    run_timed_mpc_episode,
    solve_box_qp_online,
)
from .mpc_distribution_shift import (
    CoverageReference,
    PHASES,
    evaluate_coverage,
    fit_coverage_reference,
    flatten_episode_time,
    phase_flat_mask,
    phase_masks,
)
from .statistical_association import (
    episode_bootstrap_interval,
    spearman_correlation,
    time_stratified_spearman,
)

__all__ = [
    "ClosedLoopMPCResult",
    "TimedMPCEpisode",
    "CoverageReference",
    "PHASES",
    "evaluate_coverage",
    "episode_bootstrap_interval",
    "fit_coverage_reference",
    "flatten_episode_time",
    "phase_flat_mask",
    "phase_masks",
    "simulate_mpc_closed_loop",
    "run_timed_mpc_episode",
    "solve_box_qp_online",
    "spearman_correlation",
    "time_stratified_spearman",
]
