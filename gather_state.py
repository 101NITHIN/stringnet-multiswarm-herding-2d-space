"""
gather_state.py — Annotated Version
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PURPOSE
  Defines a single dataclass GatheringState that acts as a shared "blackboard"
  passed between main.py, gathering.py, and visualization.py.
  All mutable simulation state for the IDLE and GATHERING phases lives here.
  This avoids global variables and makes the phase machine testable.

PAPER MAPPING
  Chipade & Panagou, arXiv:2007.04407v1, §III-A (Gathering Phase).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
# Allows forward-references in type hints (e.g. "GatheringState" inside the
# class body) so the file is valid on Python 3.8.

from dataclasses import dataclass, field
# dataclass: auto-generates __init__, __repr__, __eq__ from field annotations.
# field: used for mutable defaults (lists/dicts) to avoid shared-state bugs.

from typing import Optional
# Optional[X] means the field can be None (not yet computed) or type X.

import numpy as np
# NumPy imported so type hints can reference np.ndarray.


@dataclass
class GatheringState:
    """
    Complete mutable state for IDLE → GATHERING → DONE phases.

    Passed by reference to every function that needs to read or write
    simulation state, so all modules stay in sync without global variables.
    """

    # ── Phase label ────────────────────────────────────────────────────────────
    phase: str = "idle"
    # Finite-state-machine label.  Legal values:
    #   "idle"            — attackers approaching, defenders waiting.
    #   "gathering"       — defenders converging to formation Fd^g.
    #   "done"            — gathering converged (or timed out); controls zeroed.
    #   "speed_violation" — GatheringInfeasible raised; simulation frozen.
    # Checked in main.py → animate() to select the right control branch.

    # ── Gathering geometry (set by init_gathering, None before trigger) ────────
    r_df_g: Optional[np.ndarray] = None
    # r_dfg = gathering centre position, shape (2,).
    # Paper §III-A:
    #   r_dfg = ρ^g_df · ô(θdfg)
    #   where ô(θ) = [cos θ, sin θ]^T  and  ρ^g_df > ρp.
    # It is the point on the ACoM→PA ray where the formation is centred.
    # Computed by gathering.py → compute_gather_center() via bisection (Alg 1).
    # Visualised as the purple diamond in visualization.py (arts['xig_sc']).

    o_hat_dfg: Optional[np.ndarray] = None
    # ô(θdfg) = unit orientation vector of the formation, shape (2,).
    # Paper §III-A:
    #   θdfg = θ*acm + π      (points FROM PA TOWARD ACoM)
    #   ô(θdfg) = [cos θdfg, sin θdfg]^T
    # This vector defines the "facing direction" of the open-line formation:
    # the formation normal points toward the oncoming attacker swarm.
    # Used in compute_xi_g() to orient the perpendicular direction of the line.

    goals: Optional[np.ndarray] = None
    # ξ^g_l for l = 0, …, Nd−1 — all slot positions on Fd^g, shape (Nd, 2).
    # Paper Eq. (2):
    #   ξ^g_l = r_dfg + R̂_l · ô(θdfg + π/2)
    # These are the TARGET positions that defenders must reach.
    # Computed by gathering.py → compute_xi_g().
    # Drawn as cyan × markers in visualization.py (arts['goal_sc']).

    beta0: Optional[np.ndarray] = None
    # β0 = defender-slot bijection, shape (Nd,), dtype int64.
    # beta0[j] = index of the slot assigned to defender j.
    # Paper Definition 3 (TRO version):
    #   β0 : {1,…,Nd} → I_d  s.t.  D_{β0(l)} goes to goal ξ^g_l.
    # Computed by gathering.py → assign_goals() via the Hungarian algorithm.
    # Used every frame in update_gathering():
    #   goal_j = state.goals[state.beta0[j]]
    # Also used in check_gather_complete():
    #   errors = ‖rd_j − goals[beta0[j]]‖ for all j

    slot_order: Optional[np.ndarray] = None
    # Inverse of beta0: slot_order[l] = index of the defender at slot l, shape (Nd,).
    # slot_order = np.argsort(beta0)
    # Used in build_open_chain_nbrs() to find which defender occupies slot l±1,
    # and in visualization.py to draw the chain links in slot order:
    #   chain_segs = [ [rd[slot_order[l]], rd[slot_order[l+1]]] for l in range(Nd-1) ]

    open_chain_nbrs: Optional[dict] = None
    # Open-StringNet adjacency dict.
    # open_chain_nbrs[j] = list of defender indices that are chain-neighbours of j.
    # Paper Definition 2 (arXiv:2007.04407):
    #   "Open-StringNet G^s_op is a PATH graph" — defender at slot l connects
    #   to slots l−1 and l+1 (no wrap-around, unlike a cycle graph).
    # Used in update_gathering() to sum interaction forces:
    #   for k in state.open_chain_nbrs[j]:
    #       u_inter += _inter_agent_force(rd[j], vd[j], rd[k], vd[k])

    # ── Frame counter ─────────────────────────────────────────────────────────
    ph1_frames: int = 0
    # Number of frames elapsed since gathering phase started.
    # Compared against GATHER_TIMEOUT_FRAMES in update_gathering() to force
    # phase = "done" if gathering stalls.
    # Also displayed in the done_sub banner: "Frames in phase: {ph1_frames}".

    # ── Snapshot of ACoM at trigger time ──────────────────────────────────────
    r_ac_at_trigger: Optional[np.ndarray] = None
    # r_ac(t_trigger) = attacker centre-of-mass position when gathering fired.
    # shape (2,).
    # Stored for debugging and for visualizing the ACoM→r_dfg path line.
    # Not used in control law computation (current ACoM re-computed each frame).

    # ── Convergence error ─────────────────────────────────────────────────────
    gather_err: float = 0.0
    # max_j ‖rd_j − ξ^g_{β0(j)}‖ — current maximum slot-tracking error (metres).
    # Updated in-place every frame by gathering.py → check_gather_complete():
    #   errors = np.linalg.norm(rd - goals[beta0], axis=1)
    #   state.gather_err = float(errors.max())
    # Gathering is declared complete when gather_err < GATHER_TOL.
    # Displayed in the info_text box and the done_sub banner.

    # ── One-shot trigger flag ─────────────────────────────────────────────────
    triggered: bool = False
    # Set to True the moment init_gathering() is called and never reset.
    # Guards against calling init_gathering() more than once:
    #   assert not state.triggered, "init_gathering called more than once"
    # Also controls visualization: slot markers and path line are only drawn
    # after triggered == True (visualization.py):
    #   if state.triggered and state.goals is not None:
    #       arts['xig_sc'].set_offsets(...)