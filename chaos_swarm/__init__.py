"""chaos_swarm: chaos maps (logistic, Hénon) driving a 2D swarm-vortex model."""
from .swarm_vortex import SwarmConfig, SwarmResult, run_swarm

__all__ = ["SwarmConfig", "SwarmResult", "run_swarm"]
__version__ = "2.0.0"
