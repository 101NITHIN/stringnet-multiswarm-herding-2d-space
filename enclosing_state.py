"""
enclosing_state.py  — Blackboard State for Multi-Swarm Enclosing Phase
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

@dataclass
class EnclosingState:
    initialized      : bool = False
    enc_frames       : int  = 0
    
    cluster_centers  : dict = field(default_factory=dict)
    cluster_radii    : dict = field(default_factory=dict)
    cluster_stage    : dict = field(default_factory=dict)
    cluster_complete : dict = field(default_factory=dict)
    cluster_goals    : dict = field(default_factory=dict)
    
    # ── HERDING PHASE ADDITIONS ──
    cluster_frozen_radii: Optional[dict] = field(default_factory=dict)
    assigned_sa: Optional[dict] = field(default_factory=dict)