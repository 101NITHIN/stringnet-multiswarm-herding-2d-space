"""
seeking.py — SEEKING PHASE (Phase 2) of StringNet Herding.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PAPER MAPPING
  Chipade & Panagou, TRO 2021 (TRO_2021_StringNet_Herding.pdf)
  §III-B  Seeking Phase, Eq. (13)–(18), Theorems 3–4.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import numpy as np
from assignment import assign_defenders_to_clusters
from dbscan import (
    compute_rho_ac,
    connectivity_violated,
    detect_clusters,
    cluster_sizes,
)

from config import (
    Nd, C_D, dt, u_max_goal, v_bar_d, FORMATION_SPACING,
    SEEK_K1, SEEK_K2, SEEK_U_S1_DF, SEEK_U_S2_DF,
    SEEK_KPD_PHI, SEEK_KPD_PHIDOT, SEEK_U_S1_D, SEEK_U_S2_D,
    SEEK_TRANS_TOL, SEEK_ROT_TOL, SEEK_TIMEOUT_FRAMES, SEEK_SINGLE_SWARM_FRAMES,
    DBSCAN_PROXIMITY_THRESHOLD, ENCLOSING_MARGIN,
    K_v, alpha_gain, rho_slow, v_term_min,
    zeta_ij, mu_ij, R_bar_ij, W_R_lo, W_R_hi,
    R_hard_def, HARD_DEF_GAIN, u_max_inter, MAX_FORMATION_WIDTH,
)
from gather_state import GatheringState
from seeking_state import SeekingState


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _sat(v: np.ndarray, limit: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v * (limit / n) if n > limit else v.copy()


def _sig_alpha(z: np.ndarray, alpha: float) -> np.ndarray:
    n = np.linalg.norm(z)
    if n < 1e-9:
        return np.zeros(2)
    return z / (n ** (1.0 - alpha))


def _wrap_angle(a: float) -> float:
    return float(np.arctan2(np.sin(a), np.cos(a)))


def init_seeking(
    rd:      np.ndarray,
    vd:      np.ndarray,
    ra:      np.ndarray,
    va:      np.ndarray,
    g_state: GatheringState,
    s_state: SeekingState,
) -> None:
    assert not s_state.triggered, "init_seeking() called more than once"

    r_ac = ra.mean(axis=0)
    r_df = rd.mean(axis=0).copy()

    diff_to_ac = r_ac - r_df
    phi_init = float(np.arctan2(diff_to_ac[1], diff_to_ac[0]))

    rho_s_df = max((Nd - 1) * FORMATION_SPACING / np.pi + 2.0, FORMATION_SPACING * 1.5)

    s_state.beta0           = g_state.beta0.copy()
    s_state.slot_order      = g_state.slot_order.copy()
    s_state.open_chain_nbrs = dict(g_state.open_chain_nbrs)

    s_state.rho_s_df        = rho_s_df
    s_state.r_df            = r_df
    s_state.v_df            = np.zeros(2)
    s_state.phi             = phi_init
    s_state.phi_dot         = 0.0
    s_state.r_ac_at_trigger = r_ac.copy()
    s_state.seek_frames     = 0
    s_state.trans_err       = float(np.linalg.norm(r_df - r_ac))
    s_state.rot_err         = 0.0
    s_state.seek_complete   = False
    s_state.triggered       = True
    s_state.phase           = 'seeking'

    goals, slot_vels, slot_accs = _compute_seeking_slots(
        r_df, s_state.v_df, np.zeros(2),
        phi_init, 0.0, 0.0,
        rho_s_df,
    )
    s_state.goals           = goals
    s_state.slot_velocities = slot_vels
    s_state.slot_accels     = slot_accs

    print("\n=== SEEKING INITIALIZED ===")
    print("===========================\n")


def _compute_seeking_slots(
    r_df:    np.ndarray,
    v_df:    np.ndarray,
    a_df:    np.ndarray,
    phi:     float,
    phi_dot: float,
    phi_ddot: float,
    rho_s:   float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    goals      = np.zeros((Nd, 2))
    slot_vels  = np.zeros((Nd, 2))
    slot_accs  = np.zeros((Nd, 2))
    e_perp = np.array([-np.sin(phi), np.cos(phi)])

    max_half_span = MAX_FORMATION_WIDTH / 2.0
    for l in range(Nd):
        raw_offset = (l - (Nd - 1) / 2.0) * FORMATION_SPACING
        offset = float(np.clip(raw_offset, -max_half_span, max_half_span))
        goals[l] = r_df + offset * e_perp
        slot_vels[l] = v_df
        slot_accs[l] = a_df

    return goals, slot_vels, slot_accs


def _update_formation_centre(
    r_df:  np.ndarray,
    v_df:  np.ndarray,
    r_ac:  np.ndarray,
    v_ac:  np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    drag = C_D * np.linalg.norm(v_df) * v_df

    u_s1 = _sat(drag - SEEK_K1 * (r_df - r_ac), SEEK_U_S1_DF)
    u_s2 = _sat(drag - SEEK_K2 * (v_df - v_ac), SEEK_U_S2_DF)

    u_df = _sat(u_s1 + u_s2, u_max_goal)
    v_df_new = v_df + (u_df - drag) * dt
    r_df_new = r_df + v_df_new * dt

    return u_df, v_df_new, r_df_new


def _update_orientation(
    phi:     float,
    phi_dot: float,
    r_df:    np.ndarray,
    v_df:    np.ndarray,
    r_ac:    np.ndarray,
    v_ac:    np.ndarray,
) -> tuple[float, float, float]:
    diff = r_ac - r_df
    dist = float(np.linalg.norm(diff))
    theta = float(np.arctan2(diff[1], diff[0]))

    if dist > 1e-3:
        v_rel    = v_ac - v_df
        theta_dot = float((diff[0] * v_rel[1] - diff[1] * v_rel[0]) / dist**2)
    else:
        theta_dot = 0.0

    phi_err     = _wrap_angle(phi - theta)
    phi_dot_err = phi_dot - theta_dot
    phi_ddot    = (-SEEK_KPD_PHI * phi_err - SEEK_KPD_PHIDOT * phi_dot_err)

    phi_dot_new = phi_dot + phi_ddot * dt
    phi_new     = _wrap_angle(phi + phi_dot_new * dt)

    return phi_ddot, phi_dot_new, phi_new


def _seeking_goal_controller(
    pos:       np.ndarray,
    vel:       np.ndarray,
    goal:      np.ndarray,
    eta_s:     np.ndarray,
    eta_s_dot: np.ndarray,
) -> np.ndarray:
    r_tilde = pos - goal
    v_tilde = vel - eta_s

    coeff = 1.0 / max(K_v * (2.0 - alpha_gain), 1e-9)
    p_dj  = r_tilde + coeff * _sig_alpha(v_tilde, 2.0 - alpha_gain)

    u_s1 = _sat(-K_v * _sig_alpha(p_dj, alpha_gain), SEEK_U_S1_D)
    drag_j = C_D * np.linalg.norm(vel) * vel
    u_s2   = _sat(-K_v * _sig_alpha(v_tilde, alpha_gain) + drag_j, SEEK_U_S2_D)

    return _sat(eta_s_dot + u_s1 + u_s2, u_max_goal)


def _inter_agent_force(
    pos_j: np.ndarray,
    vel_j: np.ndarray,
    pos_k: np.ndarray,
    vel_k: np.ndarray,
) -> np.ndarray:
    r_vec = pos_j - pos_k
    R     = float(np.linalg.norm(r_vec))

    if R < 1e-6 or R > R_bar_ij:
        return np.zeros(2)

    r_hat = r_vec / R
    dW_dR = mu_ij * (R - (W_R_lo + W_R_hi) / 2.0)
    hard = HARD_DEF_GAIN * (R_hard_def - R) * r_hat if R < R_hard_def else np.zeros(2)

    f_pot  = -dW_dR * r_hat
    f_damp = -zeta_ij * (vel_j - vel_k)
    
    return _sat(f_pot + f_damp + hard, u_max_inter)


def _check_seek_complete(r_df: np.ndarray, phi: float, r_ac: np.ndarray, s_state: SeekingState) -> bool:
    diff        = r_ac - r_df
    trans_err   = float(np.linalg.norm(diff))
    theta       = float(np.arctan2(diff[1], diff[0]))
    rot_err     = abs(_wrap_angle(phi - theta))

    s_state.trans_err = trans_err
    s_state.rot_err   = rot_err

    return trans_err < SEEK_TRANS_TOL and rot_err < SEEK_ROT_TOL


def update_seeking(
    rd:      np.ndarray,
    vd:      np.ndarray,
    ra:      np.ndarray,
    va:      np.ndarray,
    s_state: SeekingState,
) -> np.ndarray:
    """
    Execute one frame of the seeking phase.
    If a split is encountered, initializes enclosing state and jumps to it instantly.
    """
    assert s_state.phase == 'seeking', f"update_seeking called in phase {s_state.phase}"

    trans_err_now = float(np.linalg.norm(s_state.r_df - ra.mean(axis=0)))
    formation_close = (trans_err_now < DBSCAN_PROXIMITY_THRESHOLD)
    run_dbscan       = formation_close and (s_state.seek_frames % 30 == 0)

    if run_dbscan:
        rho_ac, r_hat_ac = compute_rho_ac(ra)

        if connectivity_violated(rho_ac):
            labels, n_clusters = detect_clusters(ra)

            if n_clusters >= 2:
                teams = assign_defenders_to_clusters(Nd, labels, rd, ra, s_state.slot_order)

                s_state.cluster_labels = labels
                s_state.cluster_count  = n_clusters
                s_state.teams          = teams
                s_state.dbscan_done    = True

                print("\n=== CLUSTER ASSIGNMENT ===")
                for cid in np.unique(labels):
                    if cid == -1:
                        continue

                    members = np.where(labels == cid)[0]
                    print(f"Cluster {cid}")
                    print(f"Attackers: {members.tolist()}")
                    for a in members:
                        print(f"  A{a}: {ra[a]}")

                print(f"\n[DBSCAN] SPLIT DETECTED  clusters={n_clusters}. Transitioning directly to Enclosing Phase.")
                
                # ── CRITICAL PAPER BUGFIX: INSTANT TRANSITION TO ENCLOSING ──
                # Lazy-init the sub_team_states tracking matrices directly on the frame of the split
                s_state.sub_team_states = {}
                for cid, def_indices in s_state.teams.items():
                    mask    = (s_state.cluster_labels == cid)
                    r_ac_c  = ra[mask].mean(axis=0) if mask.any() else ra.mean(axis=0)
                    r_df_c  = rd[def_indices].mean(axis=0)

                    diff = r_ac_c - r_df_c
                    phi0 = float(np.arctan2(diff[1], diff[0]))

                    s_state.sub_team_states[cid] = {
                        'r_df':      r_df_c,
                        'v_df':      np.zeros(2),
                        'phi':       phi0,
                        'phi_dot':   0.0,
                        'theta_df_star': phi0, # Freeze exact orientation heading here
                    }

                from enclosing_state import EnclosingState
                s_state.enclosing_state = EnclosingState()
                s_state.phase = "enclosing"
                return np.zeros((Nd, 2))

    r_ac = ra.mean(axis=0)
    v_ac = va.mean(axis=0)

    phi_ddot, phi_dot_new, phi_new = _update_orientation(
        s_state.phi, s_state.phi_dot, s_state.r_df, s_state.v_df, r_ac, v_ac,
    )
    s_state.phi     = phi_new
    s_state.phi_dot = phi_dot_new

    u_df, v_df_new, r_df_new = _update_formation_centre(s_state.r_df, s_state.v_df, r_ac, v_ac)
    drag_df = C_D * np.linalg.norm(s_state.v_df) * s_state.v_df
    a_df    = u_df - drag_df

    s_state.v_df = v_df_new
    s_state.r_df = r_df_new

    goals, slot_vels, slot_accs = _compute_seeking_slots(
        s_state.r_df, s_state.v_df, a_df, s_state.phi, s_state.phi_dot, phi_ddot, s_state.rho_s_df,
    )
    s_state.goals           = goals
    s_state.slot_velocities = slot_vels
    s_state.slot_accels     = slot_accs

    ud = np.zeros((Nd, 2))
    for j in range(Nd):
        slot_l     = int(s_state.beta0[j])
        u_track = _seeking_goal_controller(rd[j], vd[j], goals[slot_l], slot_vels[slot_l], slot_accs[slot_l])

        u_inter = np.zeros(2)
        for k in s_state.open_chain_nbrs[j]:
            u_inter += _inter_agent_force(rd[j], vd[j], rd[k], vd[k])

        ud[j] = _sat(u_track + u_inter, u_max_goal)

    s_state.seek_frames += 1

    if _check_seek_complete(s_state.r_df, s_state.phi, r_ac, s_state):
        s_state.seek_complete = True
        from enclosing import setup_single_swarm_enclosing
        setup_single_swarm_enclosing(rd, ra, s_state)
        s_state.phase         = 'enclosing'

    return ud
    