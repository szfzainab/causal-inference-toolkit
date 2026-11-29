"""causalkit — transparent, from-scratch causal inference estimators for economists."""
from .did import did_2x2, twfe_did, event_study
from .iv import tsls
from .rd import rd_sharp, bandwidth_sensitivity, rule_of_thumb_bandwidth
from .synth import synth
from . import simulate

__all__ = ["did_2x2", "twfe_did", "event_study", "tsls", "rd_sharp",
           "bandwidth_sensitivity", "rule_of_thumb_bandwidth", "synth", "simulate"]
__version__ = "0.1.0"
