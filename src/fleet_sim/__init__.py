"""Monte Carlo deployment simulation for autonomous site inspection.

v2 models fleet operations over a shift; v3 models a 90-day deployment
with demand ramp, map drift, software releases, a finite operator queue,
maintenance, learning, and Day 30/60/90 expansion gates.  v4 models
unknown-environment exploration with dynamic humans.
"""
from .deployment import (STRATEGIES, DeploymentConfig, generate_latent,
                         simulate_deployment)
from .engine import ADAPTIVE, BASELINE, SimConfig, generate_scenario, simulate_shift
from .exploration import (POLICIES, POLICY_ORDER, ExplorationConfig,
                          generate_latent, simulate_mission)
from .layouts import all_layouts, get_layout

__all__ = [
    "ADAPTIVE",
    "BASELINE",
    "STRATEGIES",
    "DeploymentConfig",
    "SimConfig",
    "all_layouts",
    "generate_latent",
    "generate_scenario",
    "get_layout",
    "simulate_deployment",
    "simulate_shift",
    "POLICIES",
    "POLICY_ORDER",
    "ExplorationConfig",
    "generate_latent",
    "simulate_mission",
]
