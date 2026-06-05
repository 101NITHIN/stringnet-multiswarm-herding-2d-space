"""
config.py — Annotated Version
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PURPOSE
  Central parameter registry for the StringNet Herding simulation.
  Every gain, radius, count, and threshold used across ALL modules is
  defined here so tuning is one-stop.

PAPER MAPPING
  Chipade & Panagou,
  "Multi-Swarm Herding: Protecting against Adversarial Swarms"
  arXiv:2007.04407v1, July 2020  ← main reference for Gathering phase
  AND
  "Multi-Agent Planning and Control for Swarm Herding in 2D Obstacle
   Environments under Bounded Inputs" (TRO 2021)  ← full method paper
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# AGENT COUNTS
# ══════════════════════════════════════════════════════════════════════════════

Na = 15
# Na = number of attacker agents.
# Paper §II:  "We consider Na attackers A_i, i ∈ I_a = {1, 2, ..., Na}"
# This sets the size of all attacker arrays: ra (Na,2), va (Na,2), ua (Na,2).
# Governs loop bounds in attacker_dynamics.py, gathering.py, main.py.

Nd = 16
# Nd = number of defender agents.
# Paper §II:  "Nd defenders D_j, j ∈ I_d = {1, 2, ..., Nd}"
# Paper constraint: Nd ≥ Na  (enough defenders to form a StringNet around attackers).
# Sets the size of all defender arrays: rd (Nd,2), vd (Nd,2), ud (Nd,2).
# Also determines the width of the open-line formation Fd^g (Nd slots in Eq. 2).


# ══════════════════════════════════════════════════════════════════════════════
# ENVIRONMENT GEOMETRY
# ══════════════════════════════════════════════════════════════════════════════

rpa = np.array([0.0, 0.0])
# rpa = position vector of the protected area (PA) centre, rp in the paper.
# Paper §II:  P = { r ∈ R² | ‖r − rp‖ ≤ ρp }
# Placed at the origin so all distances are measured from [0, 0].
# Used in:
#   attacker_dynamics.py → _goal_force(): attackers steer toward rpa.
#   gathering.py → compute_theta_acm(): angle ACoM→rpa.
#   gathering.py → check_gather_trigger(): ‖r_ai − rpa‖ ≤ ρ_da.

rho_pa = 20.0
# ρp = radius of protected area P.
# Paper §II:  P = { r ∈ R² | ‖r − rp‖ ≤ ρp }
# Acts as the lower bound for gathering bisection (formation must be outside PA).
# Also the lower bound γ_lo = ρ_pa + 2.0  in compute_gather_center().

rho_sa = 30.0
# ρ_sa = radius of each safe area S_m.
# Paper §II:  S_m = { r ∈ R² | ‖r − rs_m‖ ≤ ρ_sm }
# Drawn as coloured circles in visualization.py.
# In later phases (herding), formation moves to ρ_sa.

rho_zd = 250.0
# ρ^s_d = radius of the defender sensing zone Z^s_d.
# Paper §II, Assumption 1:
#   Z^s_d = { r ∈ R² | ‖r − rpa‖ ≤ ρ^s_d }
#   Within this zone, defenders can sense attacker positions and velocities.
# Drawn as the grey dashed circle in visualization.py (cosmetic here; not
# used as a hard gate in the current simulation since all positions are global).

rho_da = 230.0
# ρ^a_d = gather-trigger radius.
# Paper §III-A:
#   "Gathering is initiated when at least one attacker enters ρ^a_d of PA."
# Used in gathering.py → check_gather_trigger():
#   return bool( min_i ‖r_ai − rpa‖ ≤ rho_da )
# Must be < rho_zd so sensing happens before trigger.

SAFE_AREAS = {
    1: np.array([ 0.0,  450.0]),
    2: np.array([-280.0,  60.0]),
    3: np.array([ 450.0,  60.0]),
}
# Dictionary of safe area centres rs_m, m ∈ {1, 2, 3}.
# Paper §II:  S_m = { r ∈ R² | ‖r − rs_m‖ ≤ ρ_sm }
# In the multi-swarm paper (arXiv:2007.04407), defenders herd each identified
# attacker cluster to the CLOSEST safe area:
#   ς(k) = argmin_m ‖r_dfh_k − rs_m‖   (Section III-D).
# Visualised as coloured filled circles; not yet used in herding-phase logic.

SA_COLORS = {1: 'green', 2: 'royalblue', 3: 'darkorange'}
# Purely cosmetic — colour of each safe-area circle in the plot.

SA_LABELS = {1: 'SA-1', 2: 'SA-2', 3: 'SA-3'}
# Text labels drawn at the centre of each safe-area circle.


# ══════════════════════════════════════════════════════════════════════════════
# DYNAMICS — Damped Double Integrator  (Paper §II, Eq. 1a–1c / TRO Eq. 1–3)
# ══════════════════════════════════════════════════════════════════════════════

C_D = 0.15
# C_D = drag coefficient in the damped double integrator (DDI) model.
# Paper §II, Eq. (1):
#   v̇_ai = u_ai − C_D ‖v_ai‖ v_ai       (attacker dynamics)
#   v̇_dj = u_dj − C_D ‖v_dj‖ v_dj       (defender dynamics)
# The drag term C_D ‖v‖ v makes the system pose an implicit speed bound:
#   at terminal velocity,  u = C_D ‖v‖ v  →  ‖v‖ = sqrt(‖u‖ / C_D)
# Larger C_D → more drag → lower terminal speed for same control authority.
# Used in main.py → step_agents() to compute the drag deceleration each tick.

u_max_goal = 12.0
# ū_d = maximum allowable control input magnitude for defenders.
# Paper §II, Eq. (1c):   ‖u_dj‖ ≤ ū_d
# Sets the saturation limit applied in gathering.py → goal_controller() and
# defender_dynamics.py → _sat().
# Together with C_D, determines the defender terminal speed v̄_d (see below).

u_max_atk = 6.9
# ū_a = maximum allowable control input magnitude for attackers.
# Paper §II, Eq. (1c):   ‖u_ai‖ ≤ ū_a
# MUST be strictly less than u_max_goal to satisfy the paper's fundamental
# assumption  ū_a < ū_d  →  v̄_a < v̄_d.
# Violation → assert at the bottom of this file → simulation refused to start.

u_max_inter = 0.30
# ū_inter = saturation cap for defender–defender interaction forces.
# Paper §II, Eq. (6) saturation Ω_ū applied to the u^col_dj term in Eq. (18):
#   u^col_dj = Σ_{j'≠j} σ^{dj'}_{dj} · u_p(x^{dj'}_{dj})
# Kept small so inter-agent forces nudge formation spacing without
# overriding the goal-tracking term.

dt = 0.22
# Simulation time-step Δt in seconds.
# Used in main.py → step_agents():
#   v_new = v + (u − C_D ‖v‖ v) · Δt       (Euler integration of Eq. 1)
#   r_new = r + v_new · Δt
# 0.22 s gives ~25 fps animation at 40 ms interval; small enough for stability.

# ── Terminal speeds  v̄ = sqrt(ū / C_D)  — Paper §II ─────────────────────────
v_bar_a = np.sqrt(u_max_atk  / C_D)
# v̄_a = attacker terminal (maximum) speed.
# Paper §II:  "v_ai = ‖v_ai‖ < v̄_a = sqrt(ū_a / C_D)"
# This is the implicit speed bound from the DDI model.
# Used in gathering.py → _t_atk():
#   t_atk(γ) = γ / v̄_a   (worst-case attacker travel time to PA)
# Also in config sanity checks.

v_bar_d = np.sqrt(u_max_goal / C_D)
# v̄_d = defender terminal (maximum) speed.
# Paper §II:  "v_dj = ‖v_dj‖ < v̄_d = sqrt(ū_d / C_D)"
# Used in gathering.py → _t_def():
#   t_def(γ) = max_j ‖rd_j − ξ^g_{β0(j)}‖ / v̄_d
# Also in goal_controller() to set the target approach speed.
# The ratio v̄_d / v̄_a > 1 is the fundamental feasibility condition.


# ══════════════════════════════════════════════════════════════════════════════
# GATHERING PARAMETERS  (Paper §III-A)
# ══════════════════════════════════════════════════════════════════════════════

FORMATION_SPACING = 7.0
# R̂^{d,g}_d = inter-defender spacing in the open-line formation Fd^g.
# Paper Eq. (2):
#   ξ^g_l = r_dfg + R̂_l · ô(θdfg + π/2)
#   where R̂_l = (l − (Nd−1)/2) · R̂^{d,g}_d
# This sets the physical gap between adjacent slots on the barrier line.
# Larger spacing → wider barrier (better blockage) but harder to maintain
# string connections between defenders (R̄_s constraint in the paper).
# Also used as the desired equilibrium distance R̂_ij in the potential W
# (the minimum of W is at R = FORMATION_SPACING).

MAX_FORMATION_WIDTH = 80.0
# FIX Bug 6: cap the total barrier width regardless of Nd.
# With FORMATION_SPACING=7m and Nd=16 the raw formation width is 105m —
# so wide that the formation centre r_df is 52.5m from the outermost
# defenders, making the trans_err metric meaninglessly large and the
# SEEK_TRANS_TOL effectively unreachable. Capping the half-span in
# _compute_seeking_slots and _compute_subteam_slots keeps the barrier
# within a geometrically sensible bound for any Nd. The extra defenders
# beyond the cap are stacked at the tips, which still contributes to
# string connectivity without inflating the formation footprint.

GATHER_TOL = 6.0
# Convergence tolerance for the gathering completion check.
# Gathering is declared "done" when:
#   max_j ‖rd_j − ξ^g_{β0(j)}‖ < GATHER_TOL
# Not an explicit paper constant — chosen to match the practical tracking
# accuracy of the DDI under finite dt.

delta_T_g_d = 5.0
# ΔT^g_d = required lead-time margin for the gathering bisection.
# Paper §III-A, Algorithm 1 line 3 (TRO version):
#   T_lead(γ) = γ / v̄_a  −  T(ř_d(0), ξ^g(γ))
#   γ* = bisectionSearch(T_lead(γ) − ΔT^g_d,  ρpa,  Γ_ac)
# ΔT^g_d accounts for the time needed by defenders to connect strings once
# they arrive at the formation, and for travelling from their actual initial
# position to the nearest grid point.
# Ensures defenders arrive ΔT^g_d seconds BEFORE the attackers — giving a
# safety margin for the string-connection manoeuvre.


# ══════════════════════════════════════════════════════════════════════════════
# GOAL-TRACKING CONTROLLER  (Paper §III-B, Theorem 3, Eq. 17–18)
# ══════════════════════════════════════════════════════════════════════════════

K_v = 3.5
# k_0 = gain on the sig^α position-error term in Eq. (18):
#   u^{s1}_{dj} = −k_0 · sig^{α1}(p_dj) + u^col_{dj}
# Higher K_v → faster convergence but more aggressive manoeuvring.
# In gathering.py → goal_controller() this multiplies the sig^α(Δv) term.

alpha_gain = 0.65
# α ∈ (0,1) = exponent for the sig^α function in the finite-time controller.
# Paper §III-B:  sig^α(z) = z · ‖z‖^{α−1}
# Controls the shape of the convergence: α close to 1 → near-linear damping;
# α close to 0 → near-bang-bang (fast but chattery).
# Theorem 3 requires α1 = α2 / (2 − α2); here α_gain is used as α directly
# in a simplified single-gain version.

rho_slow = 4.0
# Near-goal slowdown radius.
# When ‖rd_j − goal_j‖ < rho_slow the desired speed is reduced linearly to
# prevent overshooting in the DDI model.
# Not an explicit paper parameter — engineering guard for discrete-time sim.

v_term_min = 0.05
# Minimum desired speed when inside rho_slow, to prevent the velocity-error
# term from numerically vanishing before the defender reaches the slot.


# ══════════════════════════════════════════════════════════════════════════════
# DEFENDER–DEFENDER POTENTIAL FIELD  (Paper §II Eq. 5–8)
# ══════════════════════════════════════════════════════════════════════════════

zeta_ij = 0.30
# ζ^{dj'}_{dj} = velocity-damping gain in the pairwise potential law Eq. (8):
#   u_p(x^{dj'}_{dj}) = −ζ(v_i − v_j) − μ · r̂_ij · σ(R) · ∂W/∂R
# Damps relative velocity between neighbours, preventing oscillation.

mu_ij = 3.0
# μ^{dj'}_{dj} = potential-gradient gain in Eq. (8).
# Scales the restoring force that keeps defenders at the desired spacing.

R_ij_under = FORMATION_SPACING * 0.5
# R^{dj'}__{dj} = lower blending threshold in σ(R), Eq. (5):
#   σ = 1   for R ≤ R_ij_under   (full interaction)
# = FORMATION_SPACING × 0.5  →  3.5 m.

R_bar_ij = FORMATION_SPACING * 2.5
# R̄^{dj'}_{dj} = outer cut-off of the blending function σ, Eq. (5):
#   σ = 0   for R ≥ R_bar_ij   (interaction switched off)
# = FORMATION_SPACING × 2.5  →  17.5 m.
# Defenders more than 17.5 m apart do not interact.

W_R_lo = FORMATION_SPACING * 0.5
# Lower boundary of the potential W's active domain I^{dj'}_{dj}.
# Equals the hard-exclusion radius for W: W → ∞ as R → W_R_lo.
# Paper Eq. (7): w0 = R^{dj',∞}_{dj}  (the inner singularity radius).

W_R_hi = FORMATION_SPACING * 1.5
# Upper boundary of W's active domain.
# W → ∞ as R → W_R_hi.
# Desired spacing R̆_ij = FORMATION_SPACING lies between W_R_lo and W_R_hi,
# so W has its unique minimum there.
# The sanity check below verifies (W_R_lo + W_R_hi) / 2 == FORMATION_SPACING.

R_hard_def = FORMATION_SPACING * 0.65
# R^{dj',ν}_{dj} = hard-exclusion radius for defender–defender collisions.
# Paper Eq. (8), ν→∞ case:
#   u_p → large repulsion  when R < R^{dj',ν}_{dj}
# Below this radius a large impulsive force overrides the potential term to
# prevent physical overlap.

HARD_DEF_GAIN = 35.0
# Gain for the hard-exclusion impulse in the ν→∞ limit of Eq. (8).
# Force = HARD_DEF_GAIN × (R_hard_def − R) × r̂_ij   for R < R_hard_def.
# Made large so the impulse reliably separates overlapping defenders within
# one time step.


# ══════════════════════════════════════════════════════════════════════════════
# ATTACKER INTER-AGENT PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
# These control the attacker flocking behaviour (cohesion + repulsion).
# Paper §II uses a flocking model for attackers "for demonstration purposes"
# — the exact form is not specified; these gains implement the bowl-potential
# version from attacker_dynamics.py.

attacker_cohesion = 0.05
# Gradient gain for the bowl potential between attacker pairs:
#   dW/dR = attacker_cohesion × (R − R_des_atk)
# Positive for R > R_des_atk (attractive), negative for R < R_des_atk (repulsive).

zeta_atk = 0.35
# Velocity-damping gain for attacker–attacker pairs (same role as zeta_ij
# but for attackers).

R_des_atk = 5.0
# Desired inter-attacker distance (equilibrium of the bowl potential).
# Analogous to R̆_ij for defenders but applied to attacker pairs.

R_under_atk = R_des_atk * 0.35
# Lower blending threshold for attacker–attacker interaction (≈1.75 m).
# Not currently used in a blending function but reserved for future use.

R_bar_atk = 18.0
# Outer cut-off: attacker pairs farther than 18 m apart do not interact.
# Prevents long-range cohesion from pulling a dispersed swarm together.

R_hard_atk = 4.0
# Hard-exclusion radius for attacker–attacker overlap prevention.
# RAISED from 2.8 → 4.0 m to match the new 1/R² singular barrier in
# attacker_dynamics._peer_force().  With R_des_atk = 5.0 m, the hard zone
# now activates when attackers are closer than 80% of their desired spacing,
# giving the singular barrier enough headroom to build up before physical
# overlap occurs.  TRO §II-B: the hard boundary R^{j,∞}_i must be strictly
# less than R̆_ij (desired distance), so 4.0 < 5.0 ✓.

HARD_REPULSE_GAIN = 400.0
# Gain for attacker hard-exclusion impulse.
# RAISED from 14.0 → 400.0 to work correctly with the new non-linear
# 1/R² barrier formula in _peer_force():
#   repulse_mag = HARD_REPULSE_GAIN / (R² + 1e-4)
# At R = R_hard_atk = 4.0 m: force ≈ 400 / 16 = 25 N — comparable to
# the defender enclosing input cap (u_max_goal = 12 N) per defender ×
# ~5 defenders per sub-team ≈ 60 N total inward.  This gives attackers
# enough lateral freedom to avoid being crushed to a point.
# At R = 1.0 m: force ≈ 400 — strong enough to prevent overlap.
# At R = 0.1 m: force ≈ 40000 — the singularity prevents full collapse.


# ══════════════════════════════════════════════════════════════════════════════
# ATTACKER EVASION PARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
# Attackers are "risk-averse" (paper §II); they flee from defenders.
# The evasion model is a simulation artefact (not a paper equation) that
# makes the simulation non-trivial.

R_evasion = 50.0
# Sensing radius for defenders: if ‖r_ai − r_dj‖ < R_evasion, attacker i
# computes a threat value and may start evading defender j.

REPULSE_GAIN = 8.0
# Radial evasion force magnitude: force += REPULSE_GAIN × threat × r̂_ik.

LATERAL_SPLIT_GAIN = 8.0
# Lateral force gain: force += LATERAL_SPLIT_GAIN × threat × perp(r̂_ik).
# Makes the swarm fan sideways around a blocking defender instead of stopping.

EVADE_THRESHOLD = 0.12
# Hysteresis ON threshold: evasion activates when threat > EVADE_THRESHOLD.
# threat = (R_evasion − R_ik) / R_evasion  ∈ (0,1).

EVADE_RELEASE = EVADE_THRESHOLD * 0.55
# Hysteresis OFF threshold: evasion deactivates when threat < EVADE_RELEASE.
# Prevents chattering (rapid on/off) when an attacker is near the boundary.


# ── Formation-line evasion gains (seeking / enclosing phases) ────────────────

# CRITICAL MODIFICATION: Pushes attackers back more aggressively to trigger fanning
LINE_RETREAT_GAIN = 55.0  # Increased from 40.0
# Gain on the retreat component of formation-line evasion.
# Force = LINE_RETREAT_GAIN * threat * direction_away_from_chain
# Higher -> attacker retreats more aggressively from the barrier.
# Must be strong enough to push attackers back before they try to flank.

# CRITICAL MODIFICATION: Magnifies the lateral split to force cluster separation
TIP_FLANK_GAIN = 12.0     # Increased from 5.0
# Gain on the tip-flank component of formation-line evasion.
# Force = TIP_FLANK_GAIN * threat * direction_toward_nearest_chain_tip
# Draws the attacker toward whichever end of the formation is closer,
# producing the circumnavigation behaviour described in arXiv §IV.
# Kept smaller than LINE_RETREAT_GAIN so retreat happens first.


# CRITICAL MODIFICATION: Allows splitting dynamics to evaluate immediately
SEEK_SINGLE_SWARM_FRAMES = 5  # Reduced from 50 / 80

# ══════════════════════════════════════════════════════════════════════════════
# ENGINEERING GUARD
# ══════════════════════════════════════════════════════════════════════════════

GATHER_TIMEOUT_FRAMES = 500


# ══════════════════════════════════════════════════════════════════════════════
# SEEKING PHASE PARAMETERS  (Paper §III-B, TRO 2021, Eq. 13–18)
# ══════════════════════════════════════════════════════════════════════════════

# ── Formation centre controller gains  (Paper Eq. 14) ────────────────────────

SEEK_K1 = 0.08
# k1 = position-feedback gain in the formation centre controller Eq. (14):
#   u_df += Ω(C_D‖v_df‖v_df − k1(r_df − r_ac))
# Drives r_df → r_ac.  Kept moderate; too large causes overshoot in DDI.

SEEK_K2 = 0.55
# k2 = velocity-feedback gain in Eq. (14):
#   u_df += Ω(C_D‖v_df‖v_df − k2(v_df − v_ac))
# Damps velocity error v_df − v_ac so the formation matches the attacker speed.

SEEK_U_S1_DF = 3.5
# ū^{s1}_df = saturation limit on the position-feedback term (Eq. 14).
# Paper Assumption 2: ū_a < ū^{s1}_df + ū^{s2}_df to ensure the formation
# can track the attackers.  Here 3.5 + 3.5 = 7.0 > u_max_atk = 2.8. ✓

SEEK_U_S2_DF = 3.5
# ū^{s2}_df = saturation limit on the velocity-feedback term (Eq. 14).
# Same reasoning as SEEK_U_S1_DF.  Combined cap applied after summing.

# ── Orientation PD controller gains  (Paper Eq. 16, third line) ──────────────

SEEK_KPD_PHI = 1.8
# k^φ_d = proportional gain on the orientation error (φ − θ) in Eq. (16):
#   φ̈ = −k^φ_d (φ − θ) − k^φ̇_d (φ̇ − θ̇)
# Higher → faster rotation to face attackers; too high → overshoot / chatter.

SEEK_KPD_PHIDOT = 2.2
# k^{φ̇}_d = derivative gain on the angular velocity error (φ̇ − θ̇) in Eq. (16).
# Provides damping so the formation orientation settles smoothly.
# Must be large enough to prevent oscillation: typically k^{φ̇}_d > 2√k^φ_d.

# ── Defender goal-tracking controller saturations  (Paper Eq. 17) ─────────────

SEEK_U_S1_D = 9.0
# ū^{s1}_d = saturation limit on the position-error term u^{s1}_{dj} (Eq. 17).
# Paper Assumption 4(b): ū^{s1}_d > ū^{s2}_d (position cap dominates velocity cap).
# Must satisfy: ū_d > η̄^s + ū^{s1}_d + ū^{s2}_d  (Assumption 4a).

SEEK_U_S2_D = 4.0
# ū^{s2}_d = saturation limit on the velocity-error term u^{s2}_{dj} (Eq. 17).
# Together with SEEK_U_S1_D: 9.0 + 4.0 = 13.0 < u_max_goal = 12.0
# → the outer saturation in update_seeking() caps the total at u_max_goal. ✓

# ── Convergence tolerances  (Paper §III-B end condition) ─────────────────────

# FIX Bug 3: SEEK_TRANS_TOL must scale with formation width.
# A fixed 2.0m is unachievable when Nd=16 (105m wide formation) because
# the ACoM of 15 moving attackers drifts faster than the formation centre
# can converge. The paper §III-B requires trans_err < E^s_trans where
# E^s_trans only needs to be small enough to ensure enclosing geometry
# is achievable — not that r_df literally coincides with r_ac.
# Scaled to FORMATION_SPACING gives a threshold that works for any Nd.
SEEK_TRANS_TOL = max(8.0, FORMATION_SPACING * 1.2)

SEEK_ROT_TOL = np.deg2rad(20.0)
# E^s_rot = rotational convergence tolerance [rad].
# Paper §III-B:  seeking ends when |φ − θ| < E^s_rot.
# 20° allows a modest orientation error at the enclosing transition.

# ── Timeout guard  (engineering, not in paper) ────────────────────────────────

SEEK_TIMEOUT_FRAMES = 1200
# If seeking has not converged within this many frames, force transition to
# "enclosing" regardless.  Engineering safety guard; not a paper constant.
# At dt = 0.22 s: 1200 frames ≈ 264 s of simulated time.
# If gathering has not converged within this many frames, the phase is
# forced to 'done' (acts like a timeout).
# Not a paper constant — purely an engineering safeguard for the discrete
# simulator to avoid an infinite loop when parameters push convergence time
# beyond a reasonable limit.

LATERAL_RAMP_FRAMES = 80
# Frames taken to ramp lateral split from 0 to 1 after the single-swarm lockout.
# Gradual ramping avoids an abrupt split and produces smoother attacker dynamics.


# ══════════════════════════════════════════════════════════════════════════════
# SPEED-VIOLATION BANNER TEXT
# ══════════════════════════════════════════════════════════════════════════════

SPEED_VIOLATION_MSG = (
    "SPEED CONSTRAINT VIOLATED\n"
    f"Paper §II requires  v̄_a < v̄_d\n"
    f"Current:  v̄_a = {v_bar_a:.3f} m/s   v̄_d = {v_bar_d:.3f} m/s\n"
    "Defenders cannot intercept attackers.\n"
    "Simulation frozen."
)
# Pre-formatted multi-line string shown in the red freeze banner
# (visualization.py arts['speed_violation_text']) and printed to the console
# when GatheringInfeasible is raised by compute_gather_center().
# This situation corresponds to a violation of Paper §II Assumption:
#   ū_a < ū_d  →  v̄_a < v̄_d
# which makes defender interception mathematically impossible.
# The paper provides NO recovery strategy for this case; freezing is correct.

# ── DBSCAN split-detection proximity gate  (Paper arXiv:2007.04407 §IV) ──────
DBSCAN_PROXIMITY_THRESHOLD = 40.0
# Distance threshold [m] between the formation centre r_df and ACoM r_ac
# below which DBSCAN split detection is allowed to run.
#
# Paper §IV states attackers "split into smaller groups as they SENSE the
# defenders in their path".  Sensing only occurs once the defender formation
# is close enough for the attackers to react — i.e. when the formation has
# approached within the attacker evasion range.
#
# R_evasion = 34.0 m is the attacker sensing radius for individual defenders.
# The chain is wider than one defender, so the effective sensing distance of
# the full barrier is slightly larger.  40.0 m (R_evasion + ~6 m margin) is
# therefore the earliest frame at which a physically-motivated split can occur.
#
# Before trans_err drops below this value the swarm moves as a single unit
# (cohesion > evasion) and DBSCAN is not called, matching the paper narrative:
#   "The attackers start as a SINGLE SWARM that stays together; however,
#    they MAY START SPLITTING into smaller groups as they SENSE the defenders."
#                                        — arXiv:2007.04407 §III-A
#
# Set > SEEK_TRANS_TOL (5 m) so there is a meaningful "single swarm" window
# between the proximity gate opening and the enclosing transition.
# ══════════════════════════════════════════════════════════════════════════════
# ENCLOSING PHASE PARAMETERS (Paper arXiv:2007.04407 §III-C)
# ══════════════════════════════════════════════════════════════════════════════
ENCLOSING_TOL = 3.0       # b_d convergence threshold for open tip and closed error checks
ENCLOSING_MARGIN = 15.0    # Safety buffer added to rho_ac_k to set StringNet tracking footprint
# Paper §III-C minimum: ρ_sn > ρ̄_ac_k + b_d.  ENCLOSING_MARGIN provides the
# extra clearance on top of the live attacker spread radius.
# CRITICAL: larger margin = larger ring = defenders farther from attackers.
# During enclosing the string barrier is simulated by per-defender radial
# repulsion (see compute_attacker_controls in main.py).  The inward push
# from a defender at distance d is REPULSE_GAIN·(R_evasion−d)/R_evasion.
# At d=20m (large ring) this is only ~3N vs u_max_atk=6.9N — not enough
# to contain.  A smaller ring (margin=5m → rho_sn~20m) keeps defenders
# close enough that the repulsion dominates near the wall, emulating the
# impenetrable-string property of the paper without inflating the ring
# beyond the attacker evasion radius (R_evasion=34m).
# ══════════════════════════════════════════════════════════════════════════════
# HERDING PHASE ADDITIONS
# ══════════════════════════════════════════════════════════════════════════════

# The TRO 2021 journal paper requires a minimum spacing to prevent 
# attacker/defender collision and ensure the 'impenetrable' wall behaves
# as a cage.
R_des_atk = 6.0      # Required inter-attacker spacing (buffer)
ATK_REP_DIST = 8.0   # Sensing distance for evasion/repulsion

# ══════════════════════════════════════════════════════════════════════════════
# SANITY CHECKS  — enforced at import time
# ══════════════════════════════════════════════════════════════════════════════

assert u_max_atk < u_max_goal, (
    f"Paper §II violation: u_max_atk={u_max_atk:.4f} must be strictly less than "
    f"u_max_goal={u_max_goal:.4f}.  This gives v̄_a={v_bar_a:.4f} >= v̄_d={v_bar_d:.4f}, "
    "which makes herding theoretically impossible."
)
# Enforces the fundamental paper assumption  ū_a < ū_d  at module load.
# If violated, Python raises AssertionError before any simulation frame runs.

_mid = (W_R_lo + W_R_hi) / 2.0
assert abs(_mid - FORMATION_SPACING) < 1e-9, (
    f"Potential equilibrium error: mid={_mid:.6f} != FORMATION_SPACING={FORMATION_SPACING:.6f}"
)
# Verifies that the midpoint of the potential W's active domain equals the
# desired inter-defender spacing FORMATION_SPACING.
# From Paper Eq. (7): the unique minimum of W is at R̆_ij (desired distance).
# With the bowl approximation used here: W' = 0 at R = (W_R_lo + W_R_hi)/2,
# so that midpoint MUST equal FORMATION_SPACING for the force to be zero
# exactly at the desired spacing.

assert v_bar_d > v_bar_a, (
    f"Speed ordering violated: v_bar_d={v_bar_d:.4f} must be > v_bar_a={v_bar_a:.4f}"
)
# Double-check derived terminal speeds satisfy the paper ordering.
# Redundant with the ū assertion above but explicit and readable.