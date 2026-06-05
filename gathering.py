"""
gathering.py — Annotated Version
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PURPOSE
  Implements the GATHERING PHASE (Phase 1) of StringNet Herding.
  The paper goal: defenders converge to an open-line formation Fd^g on the
  attackers' expected path to PA, arriving BEFORE the attackers do.

PAPER SECTION: §III-A  (Gathering Phase)
  Chipade & Panagou, arXiv:2007.04407v1, July 2020
  AND TRO 2021 paper (Algorithm 1, Eq. 2, Definition 2–3, Theorem 3, Eq. 17–18)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import numpy as np
# NumPy: all vector/matrix arithmetic (positions, distances, angles).

from scipy.optimize import linear_sum_assignment
# Hungarian algorithm: finds the minimum-cost bijection between defenders and
# formation slots. Solves the assignment sub-problem of Algorithm 1 (TRO
# version) in O(n³) — exact for Euclidean costs.

from config import (
    Na, Nd,            # attacker/defender counts
    rpa, rho_pa,       # PA centre and radius
    C_D, u_max_goal, u_max_inter,  # dynamics limits
    dt,                # time step (used indirectly via step_agents in main.py)
    v_bar_d, v_bar_a,  # terminal speeds v̄_d, v̄_a  (Paper §II)
    FORMATION_SPACING, GATHER_TOL,  # line formation gap; convergence criterion
    delta_T_g_d,       # ΔT^g_d lead-time margin (Algorithm 1 line 3)
    K_v, alpha_gain, rho_slow, v_term_min,  # goal-tracking gains
    zeta_ij, mu_ij,    # inter-defender potential gains (Eq. 8)
    R_ij_under, R_bar_ij, W_R_lo, W_R_hi,  # blending / potential domains
    R_hard_def, HARD_DEF_GAIN,             # hard-exclusion guard
    GATHER_TIMEOUT_FRAMES,
)
from gather_state import GatheringState


# ──────────────────────────────────────────────────────────────────────────────
# EXCEPTION
# ──────────────────────────────────────────────────────────────────────────────

class GatheringInfeasible(RuntimeError):
    """
    Raised by compute_gather_center() when no γ satisfies:
        T_lead(γ) = γ / v̄_a  −  max_j dist(rd_j, slot_j(γ)) / v̄_d  ≥  ΔT^g_d

    WHY NEEDED
      If v̄_a is too close to v̄_d (attackers nearly as fast as defenders),
      there exists NO position between PA and ACoM where defenders can arrive
      ΔT^g_d seconds before attackers.  The paper states this is a fundamental
      infeasibility; it prescribes no recovery.  main.py catches this and
      freezes the simulation with the red banner.
    """
    pass


# ──────────────────────────────────────────────────────────────────────────────
# HELPER: safe unit vector
# ──────────────────────────────────────────────────────────────────────────────

def _unit(v: np.ndarray) -> np.ndarray:
    """
    Return unit vector of v.  Returns [1, 0] for zero vector (safe default).

    PAPER USE
      Normalises direction vectors throughout the gathering calculations,
      e.g. r̂_ij = (r_i − r_j) / ‖r_i − r_j‖ in Eq. (8),
      and ô(θ) = [cos θ, sin θ]^T in Eq. (2).
    """
    n = np.linalg.norm(v)   # Euclidean norm ‖v‖
    return v / n if n > 1e-9 else np.array([1.0, 0.0])
    # Guard 1e-9: prevents division by zero when two agents coincide.


# ══════════════════════════════════════════════════════════════════════════════
# 1. RESOURCE ALLOCATION  — Rd(Na)
# ══════════════════════════════════════════════════════════════════════════════

def resource_allocation(na: int) -> int:
    """
    Return Rd(Na): the number of defenders assigned to gathering formation Fd^g.

    PAPER §III-A (arXiv:2007.04407):
      "Let Rd(Na) : Z>0 → Z>0 be the resource allocation function that outputs
       the number of the defenders that can be assigned to the given Na attackers."
      Assuming Nd = Na, Rd(|Ack|) = |Ack| (one defender per attacker).

    APPROXIMATION
      Here we set Rd(Na) = Nd (ALL defenders gather), which is conservative
      and maximises barrier width.  The paper's full MIQP-based selection is
      not implemented (it belongs to the multi-swarm phase; in single-swarm
      gathering all defenders are needed).
    """
    return Nd   # All Nd defenders participate in gathering.


# ══════════════════════════════════════════════════════════════════════════════
# 2. ATTACKER CENTRE OF MASS  — r_ac
# ══════════════════════════════════════════════════════════════════════════════

def compute_acom(ra: np.ndarray) -> np.ndarray:
    """
    Compute attacker centre of mass (ACoM).

    PAPER §III-A (TRO Eq. before Algorithm 1):
        r_ac = (1 / Na) Σ_{i ∈ Ia} r_ai

    WHY NEEDED
      The gathering centre r_dfg is placed ON the shortest path from r_ac to PA.
      ACoM is the reference point the defenders aim to intercept.
    """
    return ra.mean(axis=0)
    # ra.mean(axis=0): averages the Na rows of the (Na, 2) position array,
    # giving a (2,) vector = (Σ r_ai) / Na.  Equivalent to the paper formula.


# ══════════════════════════════════════════════════════════════════════════════
# 3. ANGLE ACoM → PA  — θ*acm
# ══════════════════════════════════════════════════════════════════════════════

def compute_theta_acm(r_ac: np.ndarray) -> float:
    """
    Compute θ*acm: the angle from ACoM toward PA centre.

    PAPER §III-A:
        θ*acm = atan2(rp − r_ac)   (angle of the vector pointing from ACoM to PA)

    WHY NEEDED
      θ*acm defines the "expected path" of the attackers (they aim for PA).
      The formation orientation θdfg = θ*acm + π places the formation BETWEEN
      the attacker swarm and PA, facing the incoming attackers.
    """
    diff = rpa - r_ac
    # diff = displacement vector from r_ac to rpa (i.e., toward PA).Compute Direction Toward PA
    # rpa = [0,0] (origin), so diff = -r_ac.

    return float(np.arctan2(diff[1], diff[0]))
    # arctan2(y, x): four-quadrant arctangent giving the angle of diff,computes Angle of a vector relative to +X axis
    # with respect to the positive x-axis.  Returns value in (−π, π].
    #Take the vector from the attacker swarm center to the protected area and compute its angle relative to the positive X-axis."


# ══════════════════════════════════════════════════════════════════════════════
# 4. GATHERING FORMATION ANGLE  — θdfg
# ══════════════════════════════════════════════════════════════════════════════

def compute_theta_dfg(theta_acm: float) -> float:
    """
    Compute θdfg: orientation of the open-line formation Fd^g.

    PAPER §III-A:
        θdfg = θ*acm + π

    WHY NEEDED
      θ*acm points FROM ACoM TOWARD PA.
      Adding π reverses the direction: θdfg points FROM PA TOWARD ACoM.
      The gathering centre r_dfg = ρdfg · ô(θdfg) is therefore placed on
      the ray FROM PA TOWARD the attackers, i.e., between PA and ACoM.
      The formation's normal (perpendicular to the line) faces the attackers.
    """
    raw = theta_acm + np.pi
    # raw = θ*acm + π  (may fall outside (−π, π])

    return float(np.arctan2(np.sin(raw), np.cos(raw)))
    # Wrap back to (−π, π] using the atan2(sin, cos) identity.
    # Ensures consistent angle representation for downstream trig.
    #Take the direction from the attacker swarm to the protected area, reverse it by 180°,
    # and wrap the result into a standard angle range. The resulting angle points from the protected area toward the attacker swarm
    # and is used to orient the gathering formation.


# ══════════════════════════════════════════════════════════════════════════════
# 5. GATHERING CENTRE  — r_dfg = ρdfg · ô(θdfg)
# ══════════════════════════════════════════════════════════════════════════════

def compute_gather_center(
    r_ac:      np.ndarray,
    rd:        np.ndarray,
    theta_dfg: float,
) -> np.ndarray:
    """
    Find the optimal gathering centre r_dfg via bisection on the γ axis.

    PAPER §III-A, Algorithm 1 (TRO, lines 3–5):
        T_lead(γ)  =  γ / v̄_a  −  T(ř_d(0), ξ^g(γ))
        γ*         =  bisectionSearch(T_lead(γ) − ΔT^g_d,  ρpa,  Γ_ac)
        r_df       =  P_ac(γ*)            [P_ac maps arc-length → Cartesian]

    VARIABLES
        γ           distance from PA along ô(θdfg) to the candidate centre.
        v̄_a         attacker terminal speed (worst-case bound, Paper §II).
        T_def(γ)    max time for any defender to reach its assigned slot at γ.
        ΔT^g_d      required lead margin (config.delta_T_g_d).

    SIMPLIFICATION vs. PAPER
      Paper uses a C¹-Tangent Graph for shortest paths + MIQP for assignment.
      Here: straight-line distances + Hungarian algorithm (same optimal cost
      for Euclidean 1-to-1 assignment, valid in obstacle-free space).

    BISECTION LOGIC
      With the correct formula t_atk(γ) = (dist_ac − γ) / v̄_a, T_lead
      DECREASES as γ grows (as γ → dist_ac the attacker travel time → 0).
      T_lead is largest near PA (gamma_lo) and smallest near ACoM (gamma_hi).
      We binary-search for the LARGEST γ where T_lead(γ) ≥ ΔT^g_d.
      "Largest" = deepest interception point = as far from PA as possible
      while still giving defenders enough lead time.
    """
    o_hat = np.array([np.cos(theta_dfg), np.sin(theta_dfg)])
    # ô(θdfg) = unit vector along the ray from PA toward ACoM.
    # Paper: r_dfg = ρdfg · ô(θdfg)  so r_dfg lies on this ray.

    dist_ac = float(np.linalg.norm(r_ac))
    # Γ_ac ≈ ‖r_ac‖: distance of ACoM from PA (used as the upper bisection bound).
    # Paper Algorithm 1: bisection runs over [ρpa, Γ_ac].

    # ── Bisection bounds ──────────────────────────────────────────────────────
    # FIX 1: gamma_lo must keep the formation CENTRE far enough from PA so
    # that the centre slot itself is safely outside.  The formation line is
    # perpendicular to o_hat, so the closest slot to the PA centre is the
    # centre slot at distance gamma from PA.  A margin of rho_pa + 5 m
    # (instead of the previous rho_pa + 2) gives a cleaner safety buffer.
    gamma_lo = rho_pa + 5.0
# Minimum allowable γ: protected-area radius + 5 m safety buffer.
# Prevents the gathering centre from being placed too close to the PA.
    gamma_hi = max(dist_ac * 0.75, gamma_lo + 1.0)
    # Upper bisection bound for γ.
# Search no farther than 75% of the PA→ACoM distance to avoid placing
# the gathering formation unrealistically close to the attackers.
# The max(...) guard ensures gamma_hi > gamma_lo even when attackers
# are already near the protected area.

# Construct the PA→ACoM direction vector and determine the feasible γ search
# interval. γ represents the distance of the gathering centre from the
# Protected Area along this ray. The interval [gamma_lo, gamma_hi] defines
# the region in which the bisection search will look for the optimal
# gathering-centre location r_dfg.

    # ── Helper: candidate slot positions at distance γ ────────────────────────
    def _candidate_slots(gamma: float) -> np.ndarray:
        """
        Compute Nd slot positions for formation centred at γ·ô(θdfg).

        IMPLEMENTS Paper Eq. (2):
            ξ^g_l = r_dfg + R̂_l · ô(θdfg + π/2)
        where r_dfg = γ · ô(θdfg)  and  R̂_l = (l − (Nd−1)/2) · FORMATION_SPACING.

        Returns shape (Nd, 2).
        """
        r_centre = gamma * o_hat
        # r_centre = γ · ô(θdfg): the candidate gathering centre point.

        theta_perp = theta_dfg + np.pi / 2.0
        # θdfg + π/2 = perpendicular direction to the formation normal.
        # In Paper Eq. (2): ô(θdfg + π/2) is the transverse unit vector
        # along which slot positions are distributed.

        perp = np.array([np.cos(theta_perp), np.sin(theta_perp)])
        # ô(θdfg + π/2): the transverse unit vector.

        half = (Nd - 1) / 2.0
        # Centres the formation: offsets run from −(Nd−1)/2 to +(Nd−1)/2
        # times FORMATION_SPACING, so slot 0 and slot Nd−1 are symmetric.

        offsets = (np.arange(Nd) - half) * FORMATION_SPACING
        # offsets[l] = R̂_l = (l − half) · FORMATION_SPACING.
        # Paper Eq. (2): R̂_l = R̂^{d,g}_d · (Nd − 2l + 1) / 2  (equivalent form).
        # Shape: (Nd,).

        return r_centre[np.newaxis, :] + offsets[:, np.newaxis] * perp[np.newaxis, :]
        # Broadcasting: adds r_centre to each offset × perp.
        # Result shape: (Nd, 2) — one (x,y) slot position per defender.

    # ── Helper: defender travel time to assigned slot ─────────────────────────
    def _t_def(gamma: float) -> float:
        """
        Estimate the maximum defender travel time to its assigned slot at γ.

        PAPER Algorithm 1 (TRO), line 3:
            T(ř_d(0), ξ^g(γ)) = time for the SLOWEST defender to reach its slot.

        APPROXIMATION (straight-line / Hungarian, valid in open space):
            T_def(γ) = max_j ‖rd_j − ξ^g_{β0(j)}(γ)‖ / v̄_d

        No reduction factor is applied — the paper uses full v̄_d.
        """
        slots = _candidate_slots(gamma)
        # slots: (Nd, 2) array of slot positions at distance γ.

        diff = rd[:, np.newaxis, :] - slots[np.newaxis, :, :]
        # it creates the distance vector between every defender and every slot in one operation.
        # rd[:, np.newaxis, :] has shape (Nd, 1, 2).
        # slots[np.newaxis, :, :] has shape (1, Nd, 2).
        # Broadcasting gives diff of shape (Nd, Nd, 2):
        #   diff[j, l, :] = rd[j] − slots[l]  (vector from slot l to defender j).

        cost = np.linalg.norm(diff, axis=-1)
        #"For every defender-slot pair, compute the Euclidean distance between the defender and the slot."
        # cost[j, l] = ‖rd_j − slot_l‖ (Euclidean distance).
        # Shape: (Nd, Nd).  This is the cost matrix for the assignment problem.

        row_i, col_i = linear_sum_assignment(cost)
        # Hungarian algorithm: finds (row_i, col_i) such that
        #   Σ_j cost[row_i[j], col_i[j]] is minimised.
        # row_i[j] = j (each defender assigned exactly once).
        # col_i[j] = slot index assigned to defender j = β0(j).
        # This implements Paper Definition 3: the bijection β0 that minimises
        # Σ_j ‖rd_j − ξ^g_{β0(j)}‖.

        max_assigned_dist = float(cost[row_i, col_i].max())
        #The defender with the longest travel distance determines the gathering time.
        # max_j ‖rd_j − slot_{β0(j)}‖: distance the SLOWEST defender must travel.
        # Paper: T = max over all defenders, so the worst case determines feasibility.

        return max_assigned_dist / v_bar_d
        # T_def(γ) = max_dist / v̄_d.
        # v̄_d = sqrt(ū_d / C_D): defender maximum speed (Paper §II).
        # NO efficiency factor — paper uses full speed.

    # ── Helper: attacker travel time to distance γ ───────────────────────────
    def _t_atk(gamma: float) -> float:
        """
        Compute worst-case attacker travel time to reach the formation at
        distance gamma from PA.

        PAPER Algorithm 1, line 3:
            T_lead(γ) = γ / v̄_ac  −  T(ř_d(0), ξ^g(γ))
            where γ / v̄_ac is the time the attackers take to REACH γ from
            their current position r_ac.

        FIX: The attackers START at r_ac (distance dist_ac from PA) and move
        TOWARD PA.  The formation is placed at distance gamma from PA, so the
        attackers must travel (dist_ac − gamma) metres to reach it.  The
        old formula (gamma / v_bar_a) was computing how long it takes to travel
        from PA outward to gamma, which is the WRONG direction and causes the
        bisection to find a gathering point near the ACoM rather than near PA.

        Correct formula:
            t_atk(γ) = (dist_ac − γ) / v̄_a
        """
        return max(dist_ac - gamma, 0.0) / v_bar_a
       # Attacker travel time = (distance from ACoM to gathering centre) / attacker speed.
       # The max(..., 0) guard prevents negative travel distances.
       
       
    # ── Feasibility function ──────────────────────────────────────────────────
    def feasible(gamma: float) -> bool:
        """
        True if T_lead(γ) = t_atk(γ) − t_def(γ) ≥ ΔT^g_d.

        PAPER Algorithm 1, line 4 (bisectionSearch condition):
            Tlead(γ) = γ / v̄_a − T(ř_d(0), ξ^g(γ))
            feasible ↔ Tlead(γ) − ΔT^g_d ≥ 0
        """
        return (_t_atk(gamma) - _t_def(gamma)) >= delta_T_g_d
    
        # delta_T_g_d = ΔT^g_d (config): required lead margin in seconds.

    # ── Diagnostic prints ─────────────────────────────────────────────────────
    t_atk_lo = _t_atk(gamma_lo)
    t_def_lo  = _t_def(gamma_lo)
    t_atk_hi  = _t_atk(gamma_hi)
    t_def_hi  = _t_def(gamma_hi)
    # Evaluate feasibility at both ends of the bisection interval.
    # Printed to console to help diagnose parameter issues.

    print("\n===== BISECTION DEBUG (paper-compliant) =====")
    print(f"  v_bar_a            = {v_bar_a:.4f} m/s   (attacker max speed)")
    print(f"  v_bar_d            = {v_bar_d:.4f} m/s   (defender max speed)")
    print(f"  dist_ac (‖r_ac‖)  = {dist_ac:.4f} m")
    print(f"  gamma_lo           = {gamma_lo:.4f} m")
    print(f"    t_atk(lo)        = {t_atk_lo:.4f} s")
    print(f"    t_def(lo)        = {t_def_lo:.4f} s")
    print(f"    T_lead(lo)       = {t_atk_lo - t_def_lo:.4f} s  (need >= {delta_T_g_d})")
    print(f"    feasible(lo)     = {feasible(gamma_lo)}")
    print(f"  gamma_hi           = {gamma_hi:.4f} m")
    print(f"    t_atk(hi)        = {t_atk_hi:.4f} s")
    print(f"    t_def(hi)        = {t_def_hi:.4f} s")
    print(f"    T_lead(hi)       = {t_atk_hi - t_def_hi:.4f} s  (need >= {delta_T_g_d})")
    print(f"    feasible(hi)     = {feasible(gamma_hi)}")
    print("=============================================\n")

    # ── Infeasibility check ───────────────────────────────────────────────────
    # FIX 3: With the corrected t_atk = (dist_ac − γ) / v̄_a formula, T_lead
    # is LARGEST at gamma_lo (attackers are far from PA and take longest to
    # arrive) and decreases as gamma grows toward the ACoM.  Therefore the
    # BEST (easiest) interception point is gamma_lo, not gamma_hi.
    # If gamma_lo is infeasible, NO gathering point exists.
    if not feasible(gamma_lo):
        raise GatheringInfeasible(
            f"No feasible gathering point exists.\n"
            f"Best T_lead at gamma_lo={gamma_lo:.2f} m is "
            f"{_t_atk(gamma_lo) - _t_def(gamma_lo):.3f} s "
            f"(need >= {delta_T_g_d} s).\n"
            f"v̄_a={v_bar_a:.4f} m/s  v̄_d={v_bar_d:.4f} m/s  "
            f"ratio={v_bar_a/v_bar_d:.4f}.\n"
            f"Defenders cannot reach any interception point before attackers.\n"
            f"Reduce u_max_atk or increase u_max_goal."
        )

    # ── Bisection — find LARGEST feasible γ ─────────────────────────────────
    
    # -------------------------------------------------------------------------
# Feasibility check and gathering-centre search.
#
# First verify that the closest allowable gathering location (gamma_lo) is
# feasible. If defenders cannot satisfy the required lead-time constraint at
# gamma_lo, then no feasible gathering solution exists anywhere along the
# PA→ACoM ray.
#
# If feasible, perform a bisection search over γ to find the LARGEST feasible
# gathering-centre distance. At each iteration:
#
#   - Compute the midpoint gamma_mid.
#   - Evaluate whether defenders can still arrive at least ΔT_g_d seconds
#     before the attackers.
#   - If feasible, move the lower bound upward (search farther from PA).
#   - If infeasible, move the upper bound downward (search closer to PA).
#
# The search terminates once the interval width is sufficiently small.
#
# The final value rho_dfg = γ* is the deepest (farthest from PA) feasible
# interception point that still satisfies the defender lead-time constraint.
#
# Convert γ* into Cartesian coordinates:
#
#     r_dfg = γ* · ô(θdfg)
#
# and return the gathering-centre position.
# -------------------------------------------------------------------------
    for _ in range(50):
        # 50 iterations give convergence to within Δγ ≈ (gamma_hi−gamma_lo) / 2^50 ≈ 0 m.
        # In practice convergence to < 0.1 m (the break condition) takes ~10 iterations.

        gamma_mid = 0.5 * (gamma_lo + gamma_hi)
        # Standard bisection midpoint.

        if feasible(gamma_mid):
            gamma_lo = gamma_mid
            # gamma_mid is feasible → we can push the lower bound UP.
            # Goal is the LARGEST feasible γ, so we keep searching higher.
        else:
            gamma_hi = gamma_mid
            # gamma_mid is infeasible → pull the upper bound DOWN.

        if gamma_hi - gamma_lo < 0.1:
            break
        # Convergence criterion: interval width < 0.1 m (sufficient precision).

    rho_dfg = gamma_lo
    # After bisection: gamma_lo = last confirmed feasible value = γ*.
    # This is the DEEPEST (farthest from PA) feasible interception point —
    # paper Algorithm 1 goal: maximise distance from PA while satisfying
    # the lead-time constraint.

    print(f"[BISECTION RESULT] rho_dfg = {rho_dfg:.4f} m  "
          f"T_lead = {_t_atk(rho_dfg) - _t_def(rho_dfg):.4f} s")

    return rho_dfg * o_hat
    # r_dfg = ρdfg · ô(θdfg): gathering centre position.
    # Paper §III-A:  "The gathering center r_dfg = ρ^g_df · ô(θdfg)".


# ══════════════════════════════════════════════════════════════════════════════
# 6. FORMATION SLOT POSITIONS  — ξ^g_l  (Paper Eq. 2)
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Generate the gathering formation slots ξ_g.
#
# Starting from the gathering centre r_dfg, construct an open-line formation
# perpendicular to the PA→ACoM direction. Defenders are placed at equally
# spaced offsets along the transverse direction so that the formation is
# centred at r_dfg and symmetric about the gathering centre.
#
# Result:
#   goals[l] = ξ_g_l
#
# where each row contains the Cartesian coordinates of one defender slot
# in the gathering formation.
# -------------------------------------------------------------------------
def compute_xi_g(
    r_dfg:       np.ndarray,
    theta_dfg:   float,
    n_defenders: int,
) -> np.ndarray:
    """
    Compute all Nd slot positions on the open-line formation Fd^g.

    PAPER Eq. (2):
        ξ^g_l = r_dfg + R̂_l · ô(θdfg + π/2),   l = 0, …, Nd−1

    where R̂_l = (l − (Nd−1)/2) · Rd,g  centres the line at r_dfg.
    ô(θdfg + π/2) is the transverse direction (perpendicular to the normal).

    WHY THIS SHAPE
      The paper chooses a STRAIGHT LINE (not semicircle) for gathering because
      it creates the "largest blockage in the path of the attackers" for a
      given total chain length (arXiv:2007.04407, §III-A footnote 1).
    """
    theta_perp = theta_dfg + np.pi / 2.0
    # θ_⊥ = θdfg + π/2: the transverse angle.
    # ô(θdfg) points toward ACoM; ô(θ_⊥) is the perpendicular (along the line).

    perp = np.array([np.cos(theta_perp), np.sin(theta_perp)])
    # ô(θ_⊥): unit vector ALONG the formation line.
    # Shape: (2,).

    half = (n_defenders - 1) / 2.0
    # half = (Nd−1)/2: used to centre the formation at r_dfg.

    offsets = (np.arange(n_defenders) - half) * FORMATION_SPACING
    # offsets[l] = R̂_l = (l − half) · FORMATION_SPACING.
    # When l=0: offset = −(Nd−1)/2 · spacing (leftmost slot).
    # When l=Nd−1: offset = +(Nd−1)/2 · spacing (rightmost slot).
    # Central slot (l = half): offset = 0 (at r_dfg itself).
    # Shape: (n_defenders,).

    goals = r_dfg[np.newaxis, :] + offsets[:, np.newaxis] * perp[np.newaxis, :]
    # Broadcasting arithmetic:
    #   r_dfg[np.newaxis, :]      shape (1, 2)  → broadcast to (Nd, 2)
    #   offsets[:, np.newaxis]    shape (Nd, 1)
    #   perp[np.newaxis, :]       shape (1, 2)
    # offsets[:, np.newaxis] * perp[np.newaxis, :] → shape (Nd, 2)
    # Adding r_dfg: goals[l] = r_dfg + R̂_l · ô(θ_⊥).
    # Each row is one slot position ξ^g_l (Paper Eq. 2).

    return goals   # shape (Nd, 2)


# ══════════════════════════════════════════════════════════════════════════════
# 7. DEFENDER–SLOT ASSIGNMENT  — β0  (Paper Definition 3)
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Compute the defender-to-slot assignment β0.
#
# Build the pairwise defender-slot distance matrix and solve the one-to-one
# assignment problem that minimises the total travel distance required for
# defenders to reach the gathering formation.
#
# Returns:
#   beta0[j]      = slot assigned to defender j
#   slot_order[l] = defender occupying slot l
#
# Together, these provide both the defender→slot mapping and its inverse,
# which are later used to construct the Open-StringNet neighbour ordering.
# -------------------------------------------------------------------------

def assign_goals(
    rd:    np.ndarray,
    goals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the optimal defender-to-slot bijection β0.

    PAPER Definition 3 (TRO):
        "A bijective mapping β0 : {1,…,Rd(Na)} → Id such that
         defender D_{β0(l)} is assigned to goal ξ^g_l."
    Objective: minimise total travel distance Σ_j ‖rd_j − ξ^g_{β0(j)}‖.

    IMPLEMENTATION
      Builds a (Nd × Nd) cost matrix C[j,l] = ‖rd_j − ξ^g_l‖
      then solves the linear assignment problem via the Hungarian algorithm.

    Returns
    -------
    beta0      : shape (Nd,), beta0[j]  = slot assigned to defender j.
    slot_order : shape (Nd,), slot_order[l] = defender at slot l.
                 = np.argsort(beta0).
    """
    diff = rd[:, np.newaxis, :] - goals[np.newaxis, :, :]
    # diff[j, l, :] = rd[j] − goals[l]: displacement from slot l to defender j.
    # rd shape: (Nd, 2) → after np.newaxis: (Nd, 1, 2).
    # goals shape: (Nd, 2) → after np.newaxis: (1, Nd, 2).
    # diff shape: (Nd, Nd, 2).

    cost = np.linalg.norm(diff, axis=-1)
    # cost[j, l] = ‖rd_j − goals[l]‖: Euclidean distance defender j to slot l.
    # Shape: (Nd, Nd).  This is the cost matrix C in the assignment problem.

    row_ind, col_ind = linear_sum_assignment(cost)
    # Hungarian algorithm (scipy): minimises Σ_j cost[row_ind[j], col_ind[j]].
    # row_ind = [0, 1, …, Nd−1] (one entry per defender).
    # col_ind[j] = optimal slot for defender j = β0(j).

    beta0 = col_ind.astype(np.int64)
    # beta0[j] = index of the slot assigned to defender j.
    # This IS β0 from the paper: beta0[j] tells defender j which slot to go to.

    slot_order = np.argsort(beta0).astype(np.int64)
    # slot_order[l] = defender index at slot l = β0^{−1}(l).
    # np.argsort(beta0): for each slot l, find the j such that beta0[j] == l.
    # Used in build_open_chain_nbrs() and visualization to order defenders on line.

    return beta0, slot_order


# ══════════════════════════════════════════════════════════════════════════════
# 8. OPEN-STRINGNET NEIGHBOUR GRAPH  (Paper Definition 2)
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Construct the Open-StringNet neighbour graph.
#
# Using the slot assignment ordering, connect defenders according to their
# positions on the gathering line. Each defender is linked only to the
# adjacent defenders on the formation, producing an OPEN path graph:
#
#     D0 — D1 — D2 — ... — D(Nd−1)
#
# Interior defenders have two neighbours, while the two end defenders have
# one neighbour each. The resulting adjacency list is used when computing
# neighbour-based interaction forces that maintain formation spacing.
# -------------------------------------------------------------------------
def build_open_chain_nbrs(
    beta0:      np.ndarray,
    slot_order: np.ndarray,
) -> dict[int, list[int]]:
    """
    Build the Open-StringNet path-graph adjacency.

    PAPER Definition 2 (arXiv:2007.04407):
        "The Open-StringNet G^s_op(I'd) is a PATH GRAPH."
    A path graph has vertices {0,1,…,Nd−1} and edges {(l, l+1)} — each node
    connects only to its immediate neighbours; no wrap-around (unlike a cycle).

    For the open chain, defender at slot l is adjacent to slots l−1 and l+1.
    The first and last defenders (slot 0, slot Nd−1) have only ONE neighbour.

    WHY NEEDED
      During gathering, interaction forces u_inter are summed ONLY over
      open-chain neighbours (Eq. 18, u^col_dj term):
          u^col_dj = Σ_{j'∈chain_nbrs(j)} σ · u_p(x^{dj'}_{dj})
      This maintains the linear spacing of the formation line.
    """
    nd = len(beta0)
    # Total number of defenders = Nd.

    open_chain_nbrs: dict[int, list[int]] = {}
    # Result dict: key = defender index j, value = list of neighbour indices.

    for j in range(nd):
        l = int(beta0[j])
        # l = slot index assigned to defender j.
        # beta0[j] = β0(j): which slot j is going to.

        neighbours: list[int] = []
        # Will hold the 1 or 2 defender indices that are adjacent to j on chain.

        if l > 0:
            neighbours.append(int(slot_order[l - 1]))
            # slot_order[l-1] = defender at slot l−1 = left neighbour of j.
            # Not appended for slot 0 (leftmost defender has no left neighbour).

        if l < nd - 1:
            neighbours.append(int(slot_order[l + 1]))
            # slot_order[l+1] = defender at slot l+1 = right neighbour of j.
            # Not appended for slot Nd−1 (rightmost defender has no right neighbour).

        open_chain_nbrs[j] = neighbours
        # Adjacency for defender j: 2 neighbours (interior), 1 (end slots).

    return open_chain_nbrs


# ══════════════════════════════════════════════════════════════════════════════
# 9. GOAL-TRACKING CONTROLLER  (Paper Theorem 3, Eq. 17–18)
# ══════════════════════════════════════════════════════════════════════════════

def _sig_alpha(z: np.ndarray, alpha: float) -> np.ndarray:
    """
    sig^α(z) = z · ‖z‖^{α−1} = z / ‖z‖^{1−α}.  Zero-safe.

    PAPER §II (TRO preliminaries):
        "sig^α(x) = x · ‖x‖^{α−1}"
    Used in Eq. (17–18) as the nonlinear feedback shaping function.
    α ∈ (0,1): the exponent determines convergence speed vs. smoothness.
    Reduces to z/‖z‖ (unit vector) when α → 0; reduces to z (linear) when α → 1.
    """
    n = np.linalg.norm(z)
    # ‖z‖: Euclidean magnitude of the input vector.

    if n < 1e-9:
        return np.zeros(2)
    # Zero guard: avoids division by zero when z ≈ 0.

    return z / (n ** (1.0 - alpha))
    # z / ‖z‖^{1−α} = z · ‖z‖^{α−1}: the paper's sig^α function.
    # When ‖z‖ = 1: returns z (unit vector scaled by 1).
    # When ‖z‖ > 1: magnifies z (α > 0 → amplification for large errors).
    # When ‖z‖ < 1: shrinks z (smooth near-zero behaviour).

# -------------------------------------------------------------------------
# Compute the gathering-phase goal-tracking control input for a defender.
#
# The controller drives the defender toward its assigned gathering slot by:
#
#   1. Computing the position error to the goal.
#   2. Generating a desired velocity directed toward that goal.
#   3. Reducing the desired speed near the goal to avoid overshoot.
#   4. Computing the velocity-tracking error.
#   5. Applying the paper's nonlinear sig^α feedback law.
#   6. Saturating the resulting control to respect the maximum allowable
#      defender acceleration.
#
# The output is the commanded acceleration vector u_dj used by the defender
# dynamics during the gathering phase.
# -------------------------------------------------------------------------

def goal_controller(
    pos:  np.ndarray,
    vel:  np.ndarray,
    goal: np.ndarray,
) -> np.ndarray:
    """
    Compute goal-tracking control for one defender.

    PAPER Theorem 3 / Eq. (17–18) (TRO):
        u_dj = η̇^s_{a(j)} + Ω_{ū^s1_d}(u^s1_dj) + Ω_{ū^s2_d}(u^s2_dj)

        u^s1_dj = −k_0 · sig^{α1}(p_dj) + u^col_dj
        u^s2_dj = −k_0 · sig^{α2}(v_dj − η^s_{a(j)}) + C_D ‖v_dj‖ v_dj

    SIMPLIFIED VERSION (gathering phase, static goals):
      During gathering, goal positions ξ^g_l are STATIC (ξ̇^g_l = 0, ξ̈^g_l = 0).
      The paper's notation for this case:
        η^s_{a(j)} = ξ̇^g_l = 0   (goal velocity = 0)
        η̇^s_{a(j)} = 0            (goal acceleration = 0)
      So the controller reduces to:
        u ≈ −K_v · sig^α(v_des − vel)
      where v_des is set proportional to the position error.

    PHYSICAL MEANING
      The controller drives each defender toward its assigned slot ξ^g_l
      with bounded acceleration, guaranteeing finite-time convergence
      (Theorem 3) while respecting ‖u_dj‖ ≤ ū_d.
    """
    err = goal - pos
    # Positional error: err = ξ^g_{β0(j)} − r_dj.
    # This is the paper's ˜r_dj = r_dj − ξ^s_{a(j)} negated.

    dist = float(np.linalg.norm(err))
    # ‖err‖: scalar distance from defender to its goal slot.

    if dist < 1e-6:
        return np.zeros(2)
    # Already at goal — no control needed.

    speed_des = v_bar_d
    # Default desired approach speed = v̄_d (full terminal speed).
    # Allows defenders to travel at maximum speed when far from goal.

    if dist < rho_slow:
        speed_des = max(v_bar_d * (dist / rho_slow), v_term_min)
    # Near-goal slowdown: linearly reduce desired speed inside rho_slow metres.
    # v_des → v_term_min as dist → 0.
    # Engineering guard for discrete simulation: prevents overshoot at goal.
    # Not an explicit paper equation but consistent with the bounded dynamics.

    v_des = speed_des * _unit(err)
    # v_des: desired velocity vector pointing from current position to goal,
    # scaled to speed_des.
    # Plays the role of η^s_{a(j)} = desired velocity in Eq. (18).

    dv = v_des - vel
    # dv = velocity error = v_des − v_dj.
    # This is ˜v_dj = v_dj − η^s_{a(j)} negated in paper notation.

    u = K_v * _sig_alpha(dv, alpha_gain)
    # u = k_0 · sig^α(dv): nonlinear velocity feedback.
    # Paper Eq. (18), u^s2_dj term: −k_0 · sig^{α2}(v_dj − η^s_{a(j)}).
    # K_v = k_0 (config): proportional gain.
    # alpha_gain = α (config): sig^α exponent.

    u_norm = float(np.linalg.norm(u))
    if u_norm > u_max_goal:
        u = u * (u_max_goal / u_norm)
    # Saturation: Ω_{ū_d}(u) — Paper Eq. (6):
    #   Ω_ū(g) = min(‖g‖, ū) · g / ‖g‖
    # Enforces ‖u_dj‖ ≤ ū_d = u_max_goal.

    return u


# ══════════════════════════════════════════════════════════════════════════════
# 10. DEFENDER–DEFENDER INTERACTION FORCE  (Paper §II, Eq. 5–8)
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Step 1: Compute the relative position vector from neighbour k to
# defender j and measure their separation distance.
# -------------------------------------------------------------------------
# r_vec = pos_j - pos_k
# R = float(np.linalg.norm(r_vec))

# # -------------------------------------------------------------------------
# # Step 2: Exit early if the defenders are outside the interaction region
# # or effectively occupy the same position.
# # -------------------------------------------------------------------------
# if R < 1e-6 or R > R_bar_ij:
#     return np.zeros(2)

# # -------------------------------------------------------------------------
# # Step 3: Compute the unit direction vector from neighbour k toward
# # defender j. This defines the direction of spacing-related forces.
# # -------------------------------------------------------------------------
# r_hat = r_vec / R

# # -------------------------------------------------------------------------
# # Step 4: Compute the equilibrium spacing and determine how far the
# # current separation deviates from that desired spacing.
# # -------------------------------------------------------------------------
# mid = (W_R_lo + W_R_hi) / 2.0
# dW_dR = mu_ij * (R - mid)

# # -------------------------------------------------------------------------
# # Step 5: Generate a hard-repulsion force when defenders become closer
# # than the minimum allowed separation distance.
# # -------------------------------------------------------------------------
# if R < R_hard_def:
#     hard = HARD_DEF_GAIN * (R_hard_def - R) * r_hat
# else:
#     hard = np.zeros(2)

# # -------------------------------------------------------------------------
# # Step 6: Compute the spacing-restoration force.
# # If defenders are too far apart, the force pulls them together.
# # If defenders are too close, the force pushes them apart.
# # -------------------------------------------------------------------------
# f_pot = -dW_dR * r_hat

# # -------------------------------------------------------------------------
# # Step 7: Compute velocity damping to reduce relative motion between
# # neighbouring defenders and suppress oscillatory behaviour.
# # -------------------------------------------------------------------------
# f_damp = -zeta_ij * (vel_j - vel_k)

# # -------------------------------------------------------------------------
# # Step 8: Combine spacing restoration, damping, and hard-collision
# # avoidance into a single interaction force.
# # -------------------------------------------------------------------------
# force = f_pot + f_damp + hard

# # -------------------------------------------------------------------------
# # Step 9: Measure the magnitude of the combined interaction force.
# # -------------------------------------------------------------------------
# fn = float(np.linalg.norm(force))

# # -------------------------------------------------------------------------
# # Step 10: Enforce the maximum allowable interaction-force magnitude.
# # This prevents neighbour interactions from overwhelming the primary
# # goal-tracking controller.
# # -------------------------------------------------------------------------
# if fn > u_max_inter:
#     force = force * (u_max_inter / fn)

# # -------------------------------------------------------------------------
# # Step 11: Return the final bounded neighbour-interaction force.
# # -------------------------------------------------------------------------
# return force

def _inter_agent_force(
    pos_j:  np.ndarray,
    vel_j:  np.ndarray,
    pos_k:  np.ndarray,
    vel_k:  np.ndarray,
) -> np.ndarray:
    """
    Compute interaction force on defender j from its open-chain neighbour k.

    PAPER Eq. (8) (simplified bowl-potential version):
        u_p(x^{dj'}_{dj}) = −ζ(v_j − v_k) − μ · r̂_jk · ∂W/∂R

    where ∂W/∂R ≈ mu_ij · (R − R_eq)  (bowl approximation around equilibrium).

    WHY NEEDED
      The interaction force maintains the desired inter-defender spacing
      FORMATION_SPACING along the formation line, preventing the chain from
      collapsing or stretching during convergence to goals.
      Combined with goal_controller(), this is the full u^col_dj of Eq. (18).
    """
    r_vec = pos_j - pos_k
    # r_jk = r_j − r_k: position vector FROM k TO j.

    R = float(np.linalg.norm(r_vec))
    # R = ‖r_jk‖: scalar inter-agent distance.

    if R < 1e-6 or R > R_bar_ij:
        return np.zeros(2)
    # Outside interaction range (R > R_bar_ij = 17.5 m): blending σ = 0, force = 0.
    # Paper Eq. (5): σ(R) = 0 for R ≥ R̄^{dj'}_{dj}.

    r_hat = r_vec / R
    # r̂_jk = (r_j − r_k) / ‖r_j − r_k‖: unit vector FROM k TO j.
    # Used in Eq. (8): force direction is along r̂_ij.

    mid = (W_R_lo + W_R_hi) / 2.0
    # mid = equilibrium distance = FORMATION_SPACING (verified by sanity check).
    # The bowl potential W has its minimum (∂W/∂R = 0) at R = mid.

    dW_dR = mu_ij * (R - mid)
    # ∂W/∂R ≈ μ · (R − R̆_ij): linearised gradient of the potential W.
    # Positive when R > mid (repulsive), negative when R < mid (attractive).
    # Exact W from Paper Eq. (7) is used in defender_dynamics.py;
    # here a bowl approximation gives the same qualitative behaviour.

    if R < R_hard_def:
        hard = HARD_DEF_GAIN * (R_hard_def - R) * r_hat
    else:
        hard = np.zeros(2)
    # Hard-exclusion impulse: activates when R < R_hard_def = 0.65 × FORMATION_SPACING.
    # Corresponds to the ν → ∞ limit of Eq. (8):
    #   u_p → −ν  when  R < R^{dj',ν}_{dj}
    # Prevents physical overlap when defenders are very close.

    f_pot = -dW_dR * r_hat
    # Potential gradient force: −(∂W/∂R) · r̂_jk.
    # Paper Eq. (8): −μ · r̂_ij · σ(R) · ∂W/∂R.
    # Negative sign: force pushes j AWAY from k when ∂W/∂R > 0 (too close),
    # and TOWARD k when ∂W/∂R < 0 (too far).

    f_damp = -zeta_ij * (vel_j - vel_k)
    # Velocity damping: −ζ · (v_j − v_k).
    # Paper Eq. (8): −ζ^{dj'}_{dj} · (v_i − v_j).
    # Damps relative velocity between neighbours to reduce oscillation.

    force = f_pot + f_damp + hard
    # Total interaction force = potential gradient + damping + hard exclusion.

    fn = float(np.linalg.norm(force))
    if fn > u_max_inter:
        force = force * (u_max_inter / fn)
    # Saturation: Ω_{ū_inter}(force) — Paper Eq. (6).
    # Prevents interaction force from dominating the goal-tracking term.

    return force


# ══════════════════════════════════════════════════════════════════════════════
# 11. GATHERING COMPLETION CHECK
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Determine whether the gathering phase has successfully completed.
#
# For each defender, compute the distance to its assigned gathering slot and
# identify the largest remaining tracking error in the formation. Gathering
# is considered complete only when the worst-case defender error falls below
# the specified gathering tolerance. The maximum error is stored in the
# state for diagnostics, logging, and visualization.
# -------------------------------------------------------------------------

def check_gather_complete(
    rd:    np.ndarray,
    state: GatheringState,
) -> bool:
    """
    Check if all defenders have converged to their assigned slots.

    COMPLETION CONDITION:
        max_j ‖rd_j − ξ^g_{β0(j)}‖ < GATHER_TOL

    WHY THIS METRIC
      The paper (TRO §III-C) declares gathering complete when defenders
      satisfy ‖rd_j − ξ^g_{a(j)}‖ ≤ b_d for all j (tracking error ≤ b_d).
      GATHER_TOL plays the role of b_d.
    """
    assert state.goals is not None and state.beta0 is not None
    # Safety: these should always be set before check_gather_complete is called.

    errors = np.linalg.norm(rd - state.goals[state.beta0], axis=1)
    # rd - state.goals[state.beta0]:
    #   state.goals[state.beta0] fancy-indexes goals by beta0 array:
    #     row j = ξ^g_{β0(j)} = the goal slot for defender j.
    #   Subtraction: rd[j] − ξ^g_{β0(j)} for all j simultaneously.
    #   Shape: (Nd, 2).
    # np.linalg.norm(..., axis=1): per-defender Euclidean distance. Shape: (Nd,).

    state.gather_err = float(errors.max())
    # max_j ‖rd_j − ξ^g_{β0(j)}‖: worst-case slot error across all defenders.
    # Stored in state for display and for the completion threshold check.

    return state.gather_err < GATHER_TOL
    # True = all defenders within GATHER_TOL metres of their assigned slot.
    # Triggers phase transition to "done" in update_gathering().


# ══════════════════════════════════════════════════════════════════════════════
# 12. GATHERING INITIALISATION  (called ONCE at trigger time)
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Initialize the complete gathering phase.
#
# This function performs all one-time computations required before defenders
# begin moving toward the gathering formation:
#
#   Step 1 : Compute the attacker centre of mass (ACoM).
#   Step 2 : Compute the ACoM→PA direction.
#   Step 3 : Compute the gathering-formation orientation.
#   Step 4 : Determine the optimal gathering centre using the lead-time
#            feasibility search.
#   Step 5 : Generate all gathering slot positions.
#   Step 6 : Assign defenders to slots.
#   Step 7 : Build the Open-StringNet neighbour graph.
#   Step 8 : Store all gathering geometry and assignment information in
#            GatheringState.
#   Step 9 : Transition the state machine from IDLE → GATHERING.
#
# This function is executed exactly once when the gathering trigger fires.
# After initialization, update_gathering() becomes responsible for
# controlling defender motion toward the assigned formation.
# -------------------------------------------------------------------------
def init_gathering(
    rd:    np.ndarray,
    vd:    np.ndarray,
    ra:    np.ndarray,
    va:    np.ndarray,
    state: GatheringState,
) -> None:
    """
    One-shot setup of all gathering-phase geometry and assignment.

    IMPLEMENTS Algorithm 1 (TRO / arXiv:2007.04407):
        1. Find ACoM: r_ac = (1/Na) Σ r_ai
        2. P_ac = shortestPath(PA → r_ac)  [here: straight line, open space]
        3. T_lead(γ) = γ/v̄_a − T(ř_d, ξ^g(γ))
        4. γ* = bisectionSearch(T_lead(γ) − ΔT^g_d,  ρpa,  Γ_ac)
        5. r_df = P_ac(γ*);  φ = ϑac(γ*) − π      [ϑac = direction of path]
        6. return ξ^g(γ*), r_df, φ

    Side-effect: populates state fields and transitions state.phase → "gathering".
    Raises GatheringInfeasible (propagated to main.py) if bisection fails.
    """
    assert not state.triggered, "init_gathering called more than once"
    # Guards against double-initialisation (phase machine error).

    # ── Step 1: ACoM ──────────────────────────────────────────────────────────
    r_ac = compute_acom(ra)
    # r_ac = (1/Na) Σ r_ai: current attacker centre of mass.

    # ── Step 2: θ*acm ─────────────────────────────────────────────────────────
    theta_acm = compute_theta_acm(r_ac)
    # θ*acm = atan2(rpa − r_ac): angle from ACoM toward PA.

    # ── Step 3: θdfg ──────────────────────────────────────────────────────────
    theta_dfg = compute_theta_dfg(theta_acm)
    # θdfg = θ*acm + π: formation faces the attackers.

    # ── Step 4: gathering centre r_dfg via bisection ──────────────────────────
    r_dfg = compute_gather_center(r_ac, rd, theta_dfg)
    # May raise GatheringInfeasible if v̄_a too close to v̄_d.
    # On success: r_dfg = γ* · ô(θdfg).

    print("\n===== GATHER DEBUG =====")
    print(f"  r_ac      = {r_ac}")
    print(f"  r_dfg     = {r_dfg}")
    print(f"  |r_ac|    = {np.linalg.norm(r_ac):.4f} m")
    print(f"  |r_dfg|   = {np.linalg.norm(r_dfg):.4f} m")
    print(f"  |r_dfg - r_ac| = {np.linalg.norm(r_dfg - r_ac):.4f} m")
    print("========================\n")
    # Diagnostic: verifies r_dfg is between PA and ACoM (|r_dfg| < |r_ac|)
    # and that the separation |r_dfg − r_ac| is non-trivial.

    # ── Step 5: formation slot positions ──────────────────────────────────────
    n_def = resource_allocation(Na)
    # n_def = Nd: all defenders participate (conservative choice).

    goals = compute_xi_g(r_dfg, theta_dfg, n_def)
    # ξ^g_l for l = 0,…,Nd−1: Nd slot positions on the barrier line.
    # Paper Eq. (2): ξ^g_l = r_dfg + R̂_l · ô(θdfg + π/2).

    # ── Step 6: defender-slot assignment β0 ───────────────────────────────────
    beta0, slot_order = assign_goals(rd, goals)
    # beta0[j] = slot assigned to defender j (minimises total travel distance).
    # Paper Definition 3: optimal bijection β0.

    # ── Step 7: Open-StringNet adjacency ──────────────────────────────────────
    open_chain_nbrs = build_open_chain_nbrs(beta0, slot_order)
    # open_chain_nbrs[j] = chain neighbours of defender j.
    # Paper Definition 2: Open-StringNet path graph.

    # ── Step 8: populate state ─────────────────────────────────────────────────
    o_hat_dfg = np.array([np.cos(theta_dfg), np.sin(theta_dfg)])
    # ô(θdfg): unit orientation vector, stored for visualization.

    state.r_df_g          = r_dfg            # gathering centre
    state.o_hat_dfg       = o_hat_dfg        # orientation unit vector
    state.goals           = goals            # (Nd,2) slot positions ξ^g_l
    state.beta0           = beta0            # (Nd,) defender→slot mapping β0
    state.slot_order      = slot_order       # (Nd,) slot→defender mapping β0^{-1}
    state.open_chain_nbrs = open_chain_nbrs  # path graph adjacency dict
    state.r_ac_at_trigger = r_ac.copy()      # ACoM snapshot for display
    state.gather_err      = 0.0              # reset error counter
    state.ph1_frames      = 0               # reset frame counter

    print("\n=== GATHERING INITIALIZED ===")
    print(f"  r_ac      = {r_ac}")
    print(f"  r_dfg     = {r_dfg}")
    print(f"  theta_dfg = {theta_dfg:.4f} rad")
    print(f"  goals shape = {goals.shape}")
    print(f"  beta0     = {beta0}")
    print("=============================\n")

    # ── Step 9: phase transition ───────────────────────────────────────────────
    state.phase     = "gathering"
    # Switches the main loop from idle-phase controls to gathering-phase controls.
    # From this frame onward, main.py → animate() routes to the gathering branch.

    state.triggered = True
    # Prevents re-initialisation on subsequent frames.


# ══════════════════════════════════════════════════════════════════════════════
# 13. PER-FRAME GATHERING UPDATE
# ══════════════════════════════════════════════════════════════════════════════
# -------------------------------------------------------------------------
# Execute one gathering-phase simulation step.
#
# For every defender:
#
#   Step 1 : Retrieve the assigned gathering slot.
#   Step 2 : Compute goal-tracking control toward that slot.
#   Step 3 : Compute interaction forces from Open-StringNet neighbours.
#   Step 4 : Combine goal-tracking and neighbour-interaction controls.
#   Step 5 : Enforce the maximum allowable control magnitude.
#   Step 6 : Store the final control input.
#
# After all defenders are processed:
#
#   Step 7 : Update the gathering-phase frame counter.
#   Step 8 : Check whether all defenders have reached their assigned slots.
#   Step 9 : Transition to "done" if gathering has completed or if the
#            gathering timeout has been reached.
#
# Returns:
#     ud : (Nd,2) array containing the defender control inputs for the
#          current simulation frame.
# -------------------------------------------------------------------------
def update_gathering(
    rd:    np.ndarray,
    vd:    np.ndarray,
    ra:    np.ndarray,
    va:    np.ndarray,
    state: GatheringState,
) -> np.ndarray:
    """
    Execute one simulation frame of the Gathering phase.

    For each defender j:
        1. Compute goal-tracking control: u_goal_j (Theorem 3, Eq. 17–18).
        2. Sum interaction forces from open-chain neighbours: u_inter_j (Eq. 18).
        3. Combine: u_j = u_goal_j + u_inter_j, saturate to ū_d.

    Checks completion (or timeout) and updates state.phase accordingly.

    Returns ud : ndarray (Nd, 2) — defender control inputs for this frame.
    """
    assert state.phase == "gathering"
    assert state.goals  is not None
    assert state.beta0  is not None
    assert state.open_chain_nbrs is not None
    # Safety asserts: these should all be set by init_gathering().

    ud = np.zeros_like(rd)
    # ud: (Nd, 2) array of defender control inputs, initialised to zero.

    for j in range(Nd):
        # ── Goal assigned to defender j ───────────────────────────────────────
        goal_j = state.goals[state.beta0[j]]
        # goal_j = ξ^g_{β0(j)}: the slot position for defender j.
        # state.goals[state.beta0[j]] fancy-indexes the goals array with β0(j).

        # ── Goal-tracking control ─────────────────────────────────────────────
        u_goal = goal_controller(rd[j], vd[j], goal_j)
        # u_goal: drives defender j toward slot ξ^g_{β0(j)}.
        # Paper Eq. (17): u_dj = η̇^s + Ω(u^s1_dj) + Ω(u^s2_dj).
        # With static goals, η̇^s = 0, simplified to velocity feedback only.

        # ── Open-chain interaction forces ─────────────────────────────────────
        u_inter = np.zeros(2)
        for k in state.open_chain_nbrs[j]:
            u_inter += _inter_agent_force(rd[j], vd[j], rd[k], vd[k])
        # Sums pairwise forces from the 1 or 2 chain neighbours of defender j.
        # Paper Eq. (18), u^col_dj:
        #   u^col_dj = Σ_{j'∈I^j_d} σ^{dj'}_{dj} · u_p(x^{dj'}_{dj})
        # Here I^j_d is restricted to open-chain neighbours (not all defenders).

        # ── Combine and saturate ──────────────────────────────────────────────
        u_total = u_goal + u_inter
        # Full control = goal-tracking + chain interaction.
        # Paper Eq. (17): u_dj = η̇^s + Ω(u^s1_dj) + Ω(u^s2_dj)
        #   where u^s1_dj contains the u^col term.

        u_norm = float(np.linalg.norm(u_total))
        if u_norm > u_max_goal:
            u_total = u_total * (u_max_goal / u_norm)
        # Final saturation: Ω_{ū_d}(u_total).
        # Paper Eq. (6): Ω_ū(g) = min(‖g‖, ū) · g/‖g‖.
        # Enforces ‖u_dj‖ ≤ ū_d = u_max_goal.

        ud[j] = u_total
        # Store defender j's control for this frame.

    state.ph1_frames += 1
    # Increment frame counter for gathering phase (used for timeout check).
    if state.ph1_frames % 20 == 0:
         print(
        "[GATHER]",
        "frame =", state.ph1_frames,
        "gather_err =", round(state.gather_err, 2),
        "timeout =", GATHER_TIMEOUT_FRAMES,
    )

    # ── Completion / timeout check ─────────────────────────────────────────────
    if check_gather_complete(rd, state):
        state.phase = "done"
        # max_j ‖rd_j − ξ^g_{β0(j)}‖ < GATHER_TOL: all defenders at slots.
        # Paper: "gathering phase accomplished" → defenders connect strings → seeking.
        return ud

    if state.ph1_frames >= GATHER_TIMEOUT_FRAMES:
        state.phase = "done"
        # Engineering timeout: force done after GATHER_TIMEOUT_FRAMES even if
        # not fully converged.  Not in paper; prevents infinite simulation.

    return ud


# ══════════════════════════════════════════════════════════════════════════════
# TRIGGER CHECK  (used by main loop during idle phase)
# ══════════════════════════════════════════════════════════════════════════════

def check_gather_trigger(ra: np.ndarray) -> bool:
    """
    Return True when the nearest attacker enters within rho_da of PA.

    PAPER §III-A (TRO):
        "Gathering is initiated when at least one of the attackers detected
         in Z_d enters a circular region of radius ρ^a_d < ρ_d centered at rpa."

        Condition: min_i ‖r_ai − rpa‖ ≤ ρ^a_d

    rho_da in config plays the role of ρ^a_d.
    When this returns True, main.py calls init_gathering() for the first time.
    """
    from config import rho_da
    # Deferred import: avoids circular import at module load time.

    dists = np.linalg.norm(ra - rpa, axis=1)
    # dists[i] = ‖r_ai − rpa‖: distance of attacker i from PA centre.
    # ra - rpa: (Na, 2) array; broadcasting subtracts rpa (shape (2,)) from each row.
    # np.linalg.norm(..., axis=1): Euclidean norm per row → shape (Na,).

    return bool(dists.min() <= rho_da)
    # dists.min(): closest attacker distance to PA.
    # Returns True the instant ANY attacker enters the trigger radius rho_da.