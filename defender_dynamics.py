"""
defender_dynamics.py — Annotated Version
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PURPOSE
  Implements every paper equation for DEFENDER COLLISION AVOIDANCE.
  Used during the IDLE phase (before gathering trigger fires) so defenders
  hold their positions without crashing into each other.

PAPER MAPPING
  TRO 2021 paper (Chipade & Panagou):
    §II Eq. (5)  — blending function σ^j_i(R)
    §II Eq. (6)  — saturation Ω_ū(g)
    §II Eq. (7)  — potential function W^j_i(R) and ∂W/∂R
    §II Eq. (8)  — pairwise collision avoidance u_p(x^j_i)
    §III, Eq.(18)— u^col_dj: collision avoidance term (idle = this only)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import numpy as np

from config import (
    Nd,
    u_max_inter,       # ū_inter: saturation cap for inter-agent forces
    zeta_ij, mu_ij,    # ζ, μ: Eq. (8) gains
    R_ij_under, R_bar_ij,   # R̲, R̄: blending thresholds Eq. (5)
    FORMATION_SPACING,       # R̆: desired inter-defender distance
    R_hard_def, HARD_DEF_GAIN,  # hard-exclusion guard (ν→∞ limit Eq. 8)
)


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 1: Saturation function Ω_ū  (Paper §II Eq. 6)
# ══════════════════════════════════════════════════════════════════════════════

def _sat(g: np.ndarray, u_bar: float) -> np.ndarray:
    """
    Saturation function Ω_ū(g) — Paper §II Eq. (6).

    PAPER DEFINITION:
        Ω_ū(g) = min(‖g‖, ū) · g / ‖g‖

    PHYSICAL MEANING
      If ‖g‖ ≤ ū: return g unchanged (within allowable magnitude).
      If ‖g‖ > ū: clip magnitude to ū while preserving direction.
      Ensures that the control input always satisfies ‖u‖ ≤ ū (Eq. 1c).

    WHY NEEDED
      Defenders have bounded actuators: ‖u_dj‖ ≤ ū_d (paper Eq. 1c).
      Every control output must be passed through Ω_ū before use.
    """
    n = float(np.linalg.norm(g))
    # ‖g‖: magnitude of the unsaturated control input.

    if n < 1e-12:
        return np.zeros(2)
    # Zero guard: prevents 0/0. Returns zero control for zero input.

    return (min(n, u_bar) / n) * g
    # min(n, ū) clips the magnitude: no-op if n ≤ ū, clips to ū otherwise.
    # Dividing by n then multiplying by g re-applies the original direction.
    # Equivalent to:  g if ‖g‖ ≤ ū  else  ū · (g / ‖g‖).


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 2: Sigmoid-power function sig^α  (Paper §II definition)
# ══════════════════════════════════════════════════════════════════════════════

def _sig_alpha(z: np.ndarray, alpha: float) -> np.ndarray:
    """
    sig^α(z) = z · ‖z‖^{α−1}   (equivalently  z / ‖z‖^{1−α})

    PAPER DEFINITION (TRO §II Preliminaries):
        "We define sig^α(x) = x ‖x‖^{α−1}"
    α ∈ (0,1); function is zero-safe (returns 0 for z = 0).

    PHYSICAL MEANING
      Nonlinear damping: stronger correction for large errors (α < 1 → concave),
      smoother near zero than a pure linear gain, guarantees finite-time
      convergence (Theorem 3 in TRO paper).
    """
    n = float(np.linalg.norm(z))
    # ‖z‖: magnitude of the input vector.

    if n < 1e-12:
        return np.zeros(2)
    # Zero guard.

    return z * (n ** (alpha - 1.0))
    # z · ‖z‖^{α−1}: the paper's sig^α.
    # When α = 1: returns z (linear).
    # When α → 0: returns z / ‖z‖ (unit vector, bang-bang-like).


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 3: Blending function σ(R)  (Paper §II Eq. 5)
# ══════════════════════════════════════════════════════════════════════════════

def _blending(R: float, R_under: float, R_bar: float) -> float:
    """
    C¹ blending function σ(R) — Paper §II Eq. (5).

    PAPER DEFINITION:
        σ(R) = 1                                  R ≤ R_under
        σ(R) = Σ_{l=0}^{3} A_l · R^l             R_under < R < R_bar
        σ(R) = 0                                  R ≥ R_bar

    Coefficients A_l chosen so σ is C¹ (continuous + smooth first derivative):
        σ(R_under) = 1,  σ'(R_under) = 0
        σ(R_bar)   = 0,  σ'(R_bar)   = 0

    PHYSICAL MEANING
      Gates the interaction term u_p in Eq. (8): σ(R) = 1 within R_under
      (full strength), smoothly fades to 0 at R_bar (no interaction beyond).
      The C¹ smoothness ensures the control input is continuous in R (no
      chattering at the interaction boundary).

    IMPLEMENTATION NOTE
      The cubic Hermite polynomial h(t) = 2t³ − 3t² + 1 satisfies:
        h(0) = 1, h(1) = 0, h'(0) = h'(1) = 0
      Mapping R → t = (R − R_under)/(R_bar − R_under) ∈ [0,1] gives the
      required boundary conditions exactly.
    """
    if R <= R_under:
        return 1.0
    # Fully active region: all distances ≤ R_under get full interaction weight.

    if R >= R_bar:
        return 0.0
    # Inactive region: no interaction beyond R_bar.

    t = (R - R_under) / (R_bar - R_under)
    # Normalise R to t ∈ (0,1): t=0 at R_under, t=1 at R_bar.

    return 2.0 * t**3 - 3.0 * t**2 + 1.0
    # Cubic Hermite h(t) = 2t³ − 3t² + 1.
    # h(0) = 1 → σ(R_under) = 1. ✓
    # h(1) = 0 → σ(R_bar)   = 0. ✓
    # h'(t) = 6t²−6t = 6t(t−1) → h'(0) = h'(1) = 0. ✓ (C¹)


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 4: Potential constants w0, w1, w2  (Paper §II Eq. 7)
# ══════════════════════════════════════════════════════════════════════════════

def _W_constants(R_des: float, R_under_inf: float, R_bar_inf: float):
    """
    Compute constants (w0, w1, w2) for the potential W — Paper §II Eq. (7).

    PAPER Eq. (7):
        W^j_i(R) = ln((w1·R − w2)/(R − w0)) + ln((R − w0)/(w1·R − w2))

    where:
        w0 = R^{j,∞}_i  (inner singularity: W → ∞ as R → w0 from above)
        w1 = (R̆ − w0) / (R̄^{j,∞}_i − R̆)   (shape parameter)
        w2 = w1 · R̄^{j,∞}_i                  (outer singularity scaling)

    R^{j,∞}_i < R̆ < R̄^{j,∞}_i  (desired distance R̆ is between singularities).
    W has its unique minimum at R = R̆ (the desired inter-agent distance).
    """
    w0 = R_under_inf
    # w0 = R^{j,∞}_i: the inner singularity radius.
    # Below w0, agents physically overlap → W → ∞ prevents this.

    w1 = (R_des - w0) / (R_bar_inf - R_des)
    # w1 = (R̆ − w0) / (R̄ − R̆): dimensionless shape parameter > 0.
    # Ensures W achieves its minimum at R = R̆.

    w2 = w1 * R_bar_inf
    # w2 = w1 · R̄: outer scaling parameter.
    # Together with w0, w1 determines where W diverges on both sides.

    return w0, w1, w2


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 5: Potential derivative ∂W/∂R  (Paper §II Eq. 7 derivative)
# ══════════════════════════════════════════════════════════════════════════════

def _dW_dR(R: float, w0: float, w1: float, w2: float) -> float:
    """
    Compute ∂W/∂R — Paper §II Eq. (7) differentiated.

    PAPER FORMULA:
        ∂W/∂R = −(w2 − w1·w0)·K1 / [(w0 − R)(w1·R − w2)·K2]

    where:
        K1 = (w1²−1)R² − (2w1w2−2w0)R + w2²−w0²
        K2 = (w1²+1)R² − (2w1w2+2w0)R + w2²+w0²

    PHYSICAL MEANING
      ∂W/∂R < 0 for R < R̆: attractive force (pulls toward desired distance).
      ∂W/∂R > 0 for R > R̆: repulsive force (pushes away from desired distance).
      ∂W/∂R → ±∞ near singularities R → w0 or R → w2/w1.
    """
    A = w1 * R - w2
    # A = w1·R − w2: numerator argument of the outer log term.
    # A = 0 at R = w2/w1 (outer singularity).

    B = R - w0
    # B = R − w0: denominator argument of the outer log term.
    # B = 0 at R = w0 (inner singularity).

    if abs(A) < 1e-9 or abs(B) < 1e-9:
        return 1e6
    # Near singularity: return very large repulsion to prevent overlap.

    K1 = ((w1**2 - 1.0) * R**2
          - (2.0*w1*w2 - 2.0*w0) * R
          + w2**2 - w0**2)
    # K1: quadratic in R from differentiating ln(A/B).
    # Derived by applying d/dR[ln(f)] = f'/f to both log terms in W.

    K2 = ((w1**2 + 1.0) * R**2
          - (2.0*w1*w2 + 2.0*w0) * R
          + w2**2 + w0**2)
    # K2: quadratic in R from the denominators after differentiation.

    numerator   = -(w2 - w1 * w0) * K1
    # −(w2 − w1·w0)·K1: paper formula numerator.

    denominator = (w0 - R) * A * K2
    # (w0 − R)·A·K2: paper formula denominator.

    if abs(denominator) < 1e-12:
        return 1e6
    # Numerical guard for denominator near zero.

    val = numerator / denominator
    # ∂W/∂R: the signed derivative value.

    return float(np.clip(val, -1e6, 1e6))
    # Clamped to ±10^6 to prevent numerical blow-up near singularities
    # from causing NaN or Inf in the control computation.


# ══════════════════════════════════════════════════════════════════════════════
# PAPER PRIMITIVE 6: Pairwise potential law u_p  (Paper §II Eq. 8)
# ══════════════════════════════════════════════════════════════════════════════

def _up(
    pos_i:   np.ndarray,
    vel_i:   np.ndarray,
    pos_j:   np.ndarray,
    vel_j:   np.ndarray,
    zeta:    float,
    mu:      float,
    R_under: float,
    R_bar:   float,
    R_des:   float,
    R_hard:  float,
) -> np.ndarray:
    """
    Pairwise potential-based collision avoidance force on agent i from j.

    PAPER §II Eq. (8):
        u_p(x^j_i) = −ζ(v_i − v_j) − μ · r̂_ij · σ(R) · ∂W/∂R   if R ∈ Ī^j_i
                   = −ν · r̂_ij                                    if R < R^{j,ν}_i
                   = 0                                              if R > R̄^{j,ν}_i

    TERMS:
      −ζ(v_i − v_j)              velocity damping (prevents oscillation)
      −μ · r̂_ij · σ(R) · ∂W/∂R  potential gradient force (maintains spacing)
      hard exclusion (R < R_hard) impulsive repulsion for very close agents

    PHYSICAL MEANING
      The potential W creates a force that attracts agents when too far apart
      (R > R̆) and repels them when too close (R < R̆), with equilibrium at
      R = R̆ = desired spacing.  The blending σ(R) smoothly gates this force
      off at distance R_bar so distant agents don't interact.

    Parameters
    ----------
    pos_i, vel_i : state of agent i (receives the force)
    pos_j, vel_j : state of agent j (creates the force)
    zeta   : ζ — velocity damping gain
    mu     : μ — potential gradient gain
    R_under: R_under — lower blending threshold
    R_bar  : R̄ — outer cut-off distance
    R_des  : R̆ — desired inter-agent distance (minimum of W)
    R_hard : R^{ν} — hard-exclusion radius
    """
    r_vec = pos_i - pos_j
    # r_ij = r_i − r_j: displacement vector FROM j TO i.

    R = float(np.linalg.norm(r_vec))
    # R = ‖r_ij‖: scalar inter-agent distance.

    if R < 1e-9 or R > R_bar:
        return np.zeros(2)
    # R > R_bar: σ(R) = 0, force = 0 (agent j too far to affect i).
    # R < 1e-9: coincident agents — avoid division by zero.

    r_hat = r_vec / R
    # r̂_ij = (r_i − r_j) / ‖r_i − r_j‖: unit direction FROM j TO i.
    # Paper Eq. (8) uses this as the force direction for the potential term.

    # ── Hard exclusion (ν→∞ limit of Eq. 8) ──────────────────────────────────
    if R < R_hard:
        return HARD_DEF_GAIN * (R_hard - R) * r_hat
    # When R < R^{j,ν}_i (hard exclusion zone):
    #   Paper Eq. (8): u_p → −ν (very large repulsion toward j, away from i).
    # Here approximated as: HARD_DEF_GAIN × (R_hard − R) × r̂_ij.
    # Linear in the penetration depth (R_hard − R): force increases as overlap grows.
    # Returns immediately — no potential or damping term at this range.

    # ── Compute W constants ───────────────────────────────────────────────────
    w0, w1, w2 = _W_constants(R_des, R_hard, R_bar)
    # w0 = R_hard (inner singularity proxy).
    # w1, w2 derived from R_des and R_bar.
    # These parameterize the potential W (Paper Eq. 7).

    sigma = _blending(R, R_under, R_bar)
    # σ(R): blending function (Paper Eq. 5).
    # Gates the potential force: 1 when R ≤ R_under, 0 when R ≥ R_bar.

    dW = _dW_dR(R, w0, w1, w2)
    # ∂W/∂R: derivative of potential at current inter-agent distance R.
    # Paper Eq. (7) derivative formula.

    f_pot  = -mu * sigma * dW * r_hat
    # Potential gradient force: −μ · σ(R) · ∂W/∂R · r̂_ij.
    # Paper Eq. (8) second term.
    # Negative sign: force pushes i AWAY from j when ∂W/∂R > 0 (R < R̆ too close),
    # and TOWARD j when ∂W/∂R < 0 (R > R̆ too far).

    f_damp = -zeta * (vel_i - vel_j)
    # Velocity damping force: −ζ · (v_i − v_j).
    # Paper Eq. (8) first term.
    # Drives relative velocity to zero — prevents oscillation around equilibrium.

    return f_pot + f_damp
    # Total pairwise force = potential + damping.
    # Note: hard exclusion is handled separately above (early return).


# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ══════════════════════════════════════════════════════════════════════════════

def compute_defender_idle_controls(
    rd: np.ndarray,
    vd: np.ndarray,
) -> np.ndarray:
    """
    Idle-phase defender control: defender–defender collision avoidance ONLY.

    PAPER Eq. (18), u^col_dj term (restricted to defender–defender pairs):
        u^col_dj = Σ_{j'≠j} σ^{dj'}_{dj} · u_p(x^{dj'}_{dj})

    No goal-tracking term because defenders have NO assigned goal during idle
    (gathering has not yet triggered, so ξ^g_l is undefined).

    The sum is saturated to u_max_inter via Ω_ū (Eq. 6).

    Parameters
    ----------
    rd : ndarray (Nd, 2) — defender positions
    vd : ndarray (Nd, 2) — defender velocities

    Returns
    -------
    ud : ndarray (Nd, 2) — control inputs, ‖ud[j]‖ ≤ u_max_inter
    """
    ud = np.zeros((Nd, 2))
    # ud: output control array, initialised to zero.
    # Defenders with no nearby neighbours receive zero control (coast freely).

    for j in range(Nd):
        # Iterate over each defender j to compute its control.

        u_col = np.zeros(2)
        # u_col: accumulator for the collision-avoidance sum over neighbours j'.

        for jp in range(Nd):
            if jp == j:
                continue
            # Skip self-interaction (j' ≠ j in the paper's notation).

            force = _up(
                pos_i  = rd[j],
                vel_i  = vd[j],
                pos_j  = rd[jp],
                vel_j  = vd[jp],
                zeta   = zeta_ij,        # ζ^{dj'}_{dj}: velocity damping
                mu     = mu_ij,          # μ^{dj'}_{dj}: potential gain
                R_under= R_ij_under,     # R̲: lower blending threshold
                R_bar  = R_bar_ij,       # R̄: outer cut-off
                R_des  = FORMATION_SPACING,  # R̆: desired inter-defender gap
                R_hard = R_hard_def,     # R^ν: hard exclusion radius
            )
            # u_p(x^{dj'}_{dj}): pairwise force on defender j from defender j'.
            # Paper Eq. (8) with defender-defender parameters.

            R_jp = float(np.linalg.norm(rd[j] - rd[jp]))
            # R^{dj'}_{dj}: current distance between defenders j and j'.

            sigma_jp = _blending(R_jp, R_ij_under, R_bar_ij)
            # σ^{dj'}_{dj}(R): blending function value at current distance.
            # Paper Eq. (18): each u_p term is multiplied by σ.

            u_col += sigma_jp * force
            # Accumulate: u^col_dj += σ^{dj'}_{dj} · u_p(x^{dj'}_{dj}).
            # Paper Eq. (18): sum over all j' ≠ j.

        ud[j] = _sat(u_col, u_max_inter)
        # Final saturation: Ω_{ū_inter}(u_col).
        # Paper Eq. (6): Ω_ū(g) = min(‖g‖, ū) · g/‖g‖.
        # u_max_inter is kept small (0.30) so idle avoidance forces are gentle.

    return ud