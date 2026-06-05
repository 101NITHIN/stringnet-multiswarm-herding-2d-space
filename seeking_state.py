"""
seeking_state.py — Annotated Version
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PURPOSE
  Defines a single dataclass SeekingState that acts as a shared "blackboard"
  passed between main.py, seeking.py, and visualization.py.
  All mutable simulation state for the SEEKING phase lives here.
  This mirrors GatheringState in gather_state.py and avoids global variables.

PAPER MAPPING
  Chipade & Panagou, TRO 2021 (TRO_2021_StringNet_Herding.pdf),
  §III-B  (Seeking Phase), Eq. (13)–(18), Theorem 3–4.

  After the gathering phase completes, defenders have converged to the
  open-line formation F^g_d.  The SEEKING phase then drives this rigid
  formation centre r_df toward the ACoM r_ac while maintaining formation
  orientation φ facing the attackers.  Seeking ends when:
      ‖r_df(t) − r_ac‖ < E^s_trans   AND   |φ − θ| < E^s_rot

  where θ = atan2(y_ac − y_df, x_ac − x_df) is the angle from r_df to r_ac.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
# Allows forward-references in type hints inside the class body,
# ensuring compatibility with Python 3.8.

from dataclasses import dataclass, field
# dataclass: auto-generates __init__, __repr__, __eq__ from annotations.
# field: used for mutable defaults (lists / arrays) to avoid shared-state bugs.

from typing import Optional
# Optional[X] means the field can be None (not yet set) or type X.

import numpy as np
# NumPy imported so type hints can reference np.ndarray.


@dataclass
class SeekingState:
    """
    Complete mutable state for the SEEKING phase.

    Passed by reference to every function that needs to read or write
    seeking-phase state so all modules stay in sync without global variables.

    LIFECYCLE
    ---------
    created     : at simulation start (or when GatheringState transitions to
                  "done"), call init_seeking() to populate all fields and
                  set phase = "seeking".
    per-frame   : update_seeking() reads & writes this object each tick.
    terminated  : phase transitions to "enclosing" when the proximity and
                  orientation conditions are both satisfied.
    """

    # ── Phase label ────────────────────────────────────────────────────────────
    phase: str = "seeking"
    # Finite-state-machine label.  Legal values:
    #   "seeking"   — formation converging toward attacker swarm.
    #   "enclosing" — seeking complete; ready to start enclosing phase.
    #   "done"      — timeout fallback; seeking stalled.
    # Checked in main.py → animate() to select the right control branch.

    # ── Formation geometry (set once by init_seeking) ─────────────────────────
    rho_s_df: float = 0.0
    # ρ^s_df = radius of the semi-circular seeking formation F^s_d.
    # Paper §III-B, Eq. (15):
    #   ξ^s_l = r_df + ρ^s_df · ô(φ^s_l)
    # Chosen to be large enough that formation slots do not overlap (Assumption 3)
    # and small enough that string barriers can bridge adjacent slots.
    # Computed by init_seeking() as FORMATION_SPACING × (Nd − 1) / 2 + margin.

    phi: float = 0.0
    # φ = current orientation angle of F^s_d [radians].
    # Paper §III-B, Eq. (16):
    #   φ̈ = −k^φ_d (φ − θ) − k^φ̇_d (φ̇ − θ̇)
    # φ aligns the formation NORMAL toward the attacker swarm.
    # Initialised to θdfg (from gathering) so the formation starts already
    # facing the attackers; updated every frame by the rotational PD law.

    phi_dot: float = 0.0
    # φ̇ = angular velocity of the formation orientation [rad/s].
    # Time-derivative of phi; updated by the PD orientation controller
    # in _update_orientation().  Drives φ toward θ = atan2(rac − r_df).

    # ── Formation centre dynamics ──────────────────────────────────────────────
    r_df: Optional[np.ndarray] = None
    # r_df(t) = current position of the formation centre [m], shape (2,).
    # Paper §III-B, Eq. (13): r̈_df = u_df − C_D ‖v_df‖ v_df
    # r_df starts at the gathering centre r_dfg (inherited from GatheringState)
    # and is driven toward r_ac (ACoM) by the seeking controller Eq. (14).

    v_df: Optional[np.ndarray] = None
    # v_df(t) = velocity of the formation centre [m/s], shape (2,).
    # Integrated every frame via Euler step:
    #   v_df_new = v_df + (u_df − C_D ‖v_df‖ v_df) × dt
    # Initialised to zero at the start of seeking (defenders at rest in gathering).

    # ── Desired slot positions ξ^s_l ─────────────────────────────────────────
    goals: Optional[np.ndarray] = None
    # ξ^s_l for l = 0, …, Nd−1 — all slot positions on F^s_d, shape (Nd, 2).
    # Paper §III-B, Eq. (15):
    #   ξ^s_l = r_df + ρ^s_df · ô(φ^s_l),   φ^s_l = φ + π/2 + π(l−1)/(Nd−1)
    # These MOVE every frame as r_df and φ evolve (semi-circular formation tracks
    # the ACoM).  Recomputed by _compute_seeking_slots() each tick.

    # ── Slot velocities η^s_l ────────────────────────────────────────────────
    slot_velocities: Optional[np.ndarray] = None
    # η^s_l for l = 0, …, Nd−1 — desired velocities of slots, shape (Nd, 2).
    # Paper §III-B, Eq. (16):
    #   ξ̇^s_l = η^s_l = v_df + ρ^s_df · φ̇ · ô(φ^s_l + π/2)
    # Recomputed each frame alongside goals.
    # Used in update_seeking() as the "target velocity" for goal_controller().

    # ── Slot accelerations η̇^s_l ─────────────────────────────────────────────
    slot_accels: Optional[np.ndarray] = None
    # η̇^s_l for l = 0, …, Nd−1 — desired accelerations of slots, shape (Nd, 2).
    # Paper §III-B, Eq. (16):
    #   η̇^s_l = v̇_df + ρ^s_df (φ̈ · ô(φ^s_l + π/2) − φ̇² · ô(φ^s_l))
    # Added as feed-forward in the control law Eq. (17):
    #   u_dj = η̇^s_{a(j)} + Ω(u^s1_dj) + Ω(u^s2_dj)
    # Recomputed each frame.

    # ── Defender-slot assignment (inherited from gathering) ───────────────────
    beta0: Optional[np.ndarray] = None
    # β0 = defender-slot bijection, shape (Nd,), dtype int64.
    # beta0[j] = index of the slot assigned to defender j.
    # Inherited from GatheringState.beta0 at init_seeking().
    # In paper §III-B the same assignment a(j) from gathering is kept throughout
    # seeking (defenders do not swap slots).

    slot_order: Optional[np.ndarray] = None
    # Inverse of beta0: slot_order[l] = defender at slot l, shape (Nd,).
    # Inherited from GatheringState.slot_order.
    # Used in build_open_chain_nbrs() and visualization chain drawing.

    open_chain_nbrs: Optional[dict] = None
    # Open-StringNet adjacency dict (inherited from gathering).
    # open_chain_nbrs[j] = list of defender indices that are chain neighbours.
    # Paper Definition 2: path graph; used to compute inter-agent forces.

    # ── Frame counter ─────────────────────────────────────────────────────────
    seek_frames: int = 0
    # Number of simulation frames elapsed since seeking phase started.
    # Compared against SEEK_TIMEOUT_FRAMES in update_seeking() to force a
    # phase transition if seeking stalls (engineering safety guard).

    # ── Convergence errors ─────────────────────────────────────────────────────
    trans_err: float = 0.0
    # ‖r_df − r_ac‖ = translational distance between formation centre and ACoM.
    # Updated every frame; seeking is "translation-complete" when
    # trans_err < E_TRANS (config.SEEK_TRANS_TOL).
    # Paper §III-B: seeking ends when krdf(t) − rack < E^s_trans.

    rot_err: float = 0.0
    # |φ − θ| = angular error between formation orientation and ACoM direction.
    # Updated every frame; seeking is "rotation-complete" when
    # rot_err < E_ROT (config.SEEK_ROT_TOL).
    # Paper §III-B: seeking ends when |φ − θ| < E^s_rot.

    # ── Snapshot of ACoM at trigger time ──────────────────────────────────────
    r_ac_at_trigger: Optional[np.ndarray] = None
    # r_ac at the moment init_seeking() was called, shape (2,).
    # Stored for debugging/visualization only; the controller re-computes
    # current ACoM every frame.

    # ── One-shot trigger flag ─────────────────────────────────────────────────
    triggered: bool = False
    # Set to True the moment init_seeking() is called and never reset.
    # Guards against calling init_seeking() more than once:
    #   assert not state.triggered, "init_seeking called more than once"
    # Mirrors the same pattern as GatheringState.triggered.

    # ── Seeking-complete flag ──────────────────────────────────────────────────
    seek_complete: bool = False
    # True once BOTH trans_err < E_TRANS and rot_err < E_ROT are satisfied
    # simultaneously.  Set by check_seek_complete() in update_seeking().
    # When True, main.py transitions to the enclosing phase.
    # ── Multi-swarm state ─────────────────────────────────────────────

    dbscan_done: bool = False

    cluster_labels: Optional[np.ndarray] = None

    cluster_count: int = 0

    teams: Optional[dict] = None

    # ── Per-sub-team formation state (set by update_multi_seeking on first call)
    # dict keyed by cluster_id → {r_df, v_df, phi, phi_dot, goals, slot_vels, slot_accs}
    sub_team_states: Optional[dict] = None
    # ── Enclosing phase state ─────────────────────────────────────────────
    enclosing_state: Optional[object] = None