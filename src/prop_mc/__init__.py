"""Monte Carlo survival, drawdown-ruin, and net-EV simulator for prop-firm accounts."""

from prop_mc.rules import DllMode, PropRules, TrailingMode, preset_50k_eod
from prop_mc.simulate import (
    SimulationResult,
    optimize_scale,
    sample_paths,
    simulate_eval,
    stress_cost_sensitivity,
)

__all__ = [
    "DllMode",
    "PropRules",
    "SimulationResult",
    "TrailingMode",
    "__version__",
    "optimize_scale",
    "preset_50k_eod",
    "sample_paths",
    "simulate_eval",
    "stress_cost_sensitivity",
]

__version__ = "1.0.0"
