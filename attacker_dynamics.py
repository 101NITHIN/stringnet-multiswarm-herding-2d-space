"""
attacker_dynamics.py — Attacker control law for StringNet Herding.
"""
from __future__ import annotations

import numpy as np

from config import (
    Na, Nd, rpa, u_max_atk, attacker_cohesion, zeta_atk, R_des_atk, R_bar_atk,
    R_hard_atk, HARD_REPULSE_GAIN, R_evasion, REPULSE_GAIN, LATERAL_SPLIT_GAIN,
    EVADE_THRESHOLD, EVADE_RELEASE, TIP_FLANK_GAIN, LINE_RETREAT_GAIN,
)

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])

def _goal_force(pos_i: np.ndarray) -> np.ndarray:
    to_pa = rpa - pos_i
    dist = float(np.linalg.norm(to_pa))
    if dist < 1e-3:
        return np.zeros(2)
    return (to_pa / dist) * u_max_atk

def _peer_force(i: int, ra: np.ndarray, va: np.ndarray) -> np.ndarray:
    u_peer = np.zeros(2)
    for j in range(Na):
        if j == i:
            continue
        r_ij = ra[i] - ra[j]
        R = float(np.linalg.norm(r_ij))
        if R < 1e-6 or R > R_bar_atk:
            continue

        if R < R_hard_atk:
            # NON-LINEAR 1/R² barrier prevents attacker-attacker collapse
            repulse_mag = HARD_REPULSE_GAIN / (R ** 2 + 1e-4)
            u_peer += repulse_mag * (r_ij / R)
            continue

        r_hat = r_ij / R
        dW = attacker_cohesion * (R - R_des_atk)
        u_peer += -dW * r_hat - zeta_atk * (va[i] - va[j])

    return u_peer

def _evasion_force_single(i: int, ra: np.ndarray, rd: np.ndarray, evade_active_flags: list[bool], lateral_scale: float = 1.0) -> tuple[np.ndarray, bool]:
    u_evade = np.zeros(2)
    evade_active = evade_active_flags[i]

    for k in range(Nd):
        r_ik = ra[i] - rd[k]
        R_ik = float(np.linalg.norm(r_ik))

        if R_ik > R_evasion or R_ik < 1e-6:
            continue

        threat = (R_evasion - R_ik) / R_evasion

        if threat > EVADE_THRESHOLD:
            evade_active = True

        if evade_active and threat > EVADE_RELEASE:
            r_hat_ik = r_ik / R_ik
            # Smoothed threat to prevent violent exploding
            smoothed_threat = threat ** 2.0
            u_evade += REPULSE_GAIN * smoothed_threat * r_hat_ik

            perp = np.array([-r_hat_ik[1], r_hat_ik[0]])
            r_ac = np.mean(ra, axis=0)
            offset = ra[i] - r_ac
            side = np.sign(offset[1])
            if side == 0:
                side = 1.0

            if R_ik < R_evasion:
                u_evade += LATERAL_SPLIT_GAIN * lateral_scale * smoothed_threat * side * perp

    return u_evade, evade_active

def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq < 1e-12:
        return a.copy(), 0.0
    t = float(np.dot(p - a, ab) / ab_sq)
    t = max(0.0, min(1.0, t))
    return a + t * ab, t

def _closest_point_on_chain(pos: np.ndarray, chain_positions: np.ndarray) -> tuple[np.ndarray, int, float]:
    best_dist = np.inf
    best_pt   = chain_positions[0].copy()
    best_seg  = 0
    best_t    = 0.0

    for seg in range(len(chain_positions) - 1):
        pt, t = _closest_point_on_segment(pos, chain_positions[seg], chain_positions[seg + 1])
        d = float(np.linalg.norm(pos - pt))
        if d < best_dist:
            best_dist = d
            best_pt   = pt
            best_seg  = seg
            best_t    = t

    return best_pt, best_seg, best_t

def _evasion_force_line(i: int, ra: np.ndarray, rd: np.ndarray, slot_order: np.ndarray, evade_active_flags: list[bool]) -> tuple[np.ndarray, bool]:
    u_evade      = np.zeros(2)
    evade_active = evade_active_flags[i]
    chain = rd[slot_order]

    tip_A = chain[0]
    tip_B = chain[-1]
    chain_mid   = 0.5 * (tip_A + tip_B)
    outward_vec = _unit(ra.mean(axis=0) - chain_mid)

    closest_pt, _, _ = _closest_point_on_chain(ra[i], chain)
    d_chain = float(np.linalg.norm(ra[i] - closest_pt))
    chain_sense = R_evasion * 1.5

    if d_chain > chain_sense or d_chain < 1e-6:
        pass
    else:
        threat = max(0.0, (chain_sense - d_chain) / chain_sense)
        if threat > EVADE_THRESHOLD:
            evade_active = True

        if evade_active and threat > EVADE_RELEASE:
            smoothed_threat = threat ** 2.0
            retreat_dir = _unit(ra[i] - closest_pt)
            u_evade += LINE_RETREAT_GAIN * smoothed_threat * retreat_dir

            if i % 2 == 0:
                assigned_tip = tip_A
                lateral_dir  = _unit(tip_A - chain_mid)
            else:
                assigned_tip = tip_B
                lateral_dir  = _unit(tip_B - chain_mid)

            BYPASS_LATERAL = 55.0
            BYPASS_OUTWARD = 35.0
            bypass_target = assigned_tip + BYPASS_LATERAL * lateral_dir + BYPASS_OUTWARD * outward_vec
            to_bypass = _unit(bypass_target - ra[i])
            u_evade += TIP_FLANK_GAIN * smoothed_threat * to_bypass

    for k in range(len(rd)):
        r_ik = ra[i] - rd[k]
        R_ik = float(np.linalg.norm(r_ik))
        if R_ik < 1e-6 or R_ik > R_evasion:
            continue
        ind_threat = (R_evasion - R_ik) / R_evasion
        if ind_threat > EVADE_RELEASE:
            evade_active = True
            u_evade += REPULSE_GAIN * (ind_threat ** 2.0) * _unit(r_ik)

    return u_evade, evade_active

_evade_flags: list[bool] = [False] * Na

def compute_attacker_controls(ra: np.ndarray, va: np.ndarray, rd: np.ndarray, slot_order: np.ndarray | None = None, seek_frames: int = 0, suppress_lateral: bool = False) -> np.ndarray:
    global _evade_flags
    ua = np.zeros((Na, 2))
    use_line_evasion = (slot_order is not None)
    lateral_scale = 0.0 if suppress_lateral else 1.0

    for i in range(Na):
        u_goal = _goal_force(ra[i])
        u_peer = _peer_force(i, ra, va)

        if use_line_evasion:
            u_evade, _evade_flags[i] = _evasion_force_line(i, ra, rd, slot_order, _evade_flags)
            if _evade_flags[i]:
                u_peer = np.zeros(2)
        else:
            u_evade, _evade_flags[i] = _evasion_force_single(i, ra, rd, _evade_flags, lateral_scale=lateral_scale)

        u_total = u_goal + u_peer + u_evade
        u_norm  = float(np.linalg.norm(u_total))

        if u_norm > u_max_atk:
            u_total *= u_max_atk / u_norm
        ua[i] = u_total

    return ua

def reset_evasion_flags() -> None:
    global _evade_flags
    _evade_flags = [False] * Na