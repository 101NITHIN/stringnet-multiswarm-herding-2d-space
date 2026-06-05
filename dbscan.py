"""
dbscan.py — Paper-Correct DBSCAN Clustering for Multi-Swarm Herding
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PAPER MAPPING
  Chipade & Panagou, arXiv:2007.04407v1, §IV-A "Identifying Swarms of Attackers"

PARAMETER DERIVATION
─────────────────────────────────────────────────────────────────────────────
  The paper derives DBSCAN parameters from the geometry of the StringNet:

  1.  ρ̄_ac  =  (R̄_s / 2) · cot(π / Nd)
      Largest circle inscribed in the largest Closed-StringNet of Nd defenders
      (each pair separated by at most R̄_s = R_bar_ij).

  2.  ε_nb  =  ρ̄_ac · (mpts − 1) / (Na − 1)
      DBSCAN neighbourhood radius chosen so that all Na attackers are
      identified as a SINGLE cluster when they lie within ρ̄_ac.

  3.  Connectivity threshold for a swarm of |Ack| attackers:
          ρ̄_ack  =  ρ̄_ac · (|Ack| − 1) / (Na − 1)
      DBSCAN is only called when ρ_ac = max_i ‖r_ai − r̂_ac‖ exceeds ρ̄_ack.
      For the full single swarm (|Ack| = Na) this simplifies to ρ̄_ac itself.

WHY THIS MATTERS
─────────────────────────────────────────────────────────────────────────────
  With ρ̄_ack ≈ 32.66 m for our parameters and the initial rho_ac ≈ 28.28 m,
  the connectivity check correctly returns False at the start of seeking —
  the swarm is within the allowed connectivity radius and DBSCAN is not
  triggered.  The single-swarm seeking phase runs naturally until the
  defenders close in, attackers evade laterally, and rho_ac genuinely grows
  beyond the paper threshold.  No artificial frame-gate is needed.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import numpy as np
from sklearn.cluster import DBSCAN

# ── Import the parameters needed to compute the paper formulae ────────────────
# These come from config.py; the paper derives ε_nb and ρ̄_ack from:
#   R̄_s  → maximum string-barrier length  (config: R_bar_ij)
#   Nd   → total number of defenders
#   Na   → total number of attackers
#   mpts → minimum samples for DBSCAN (we fix to 3 per paper §IV-A)
from config import R_bar_ij, Nd, Na

# ── DBSCAN fixed parameter  (paper §IV-A) ─────────────────────────────────────
DBSCAN_MIN_SAMPLES: int = 3
# Paper §IV-A: "since we want to identify even clusters with as low as 3
# agents we need to choose mpts = 3."

# ── Paper-derived parameters (computed once at import time) ───────────────────

# R̄_s = maximum string-barrier length = R_bar_ij in config
_R_bar_s: float = R_bar_ij   # 17.5 m

# ρ̄_ac = (R̄_s / 2) · cot(π / Nd)
# Largest inscribed circle radius for the full Closed-StringNet of Nd defenders.
# Paper §IV-A: "The largest circle inscribed in the largest Closed-StringNet
# formation formed by the Nd defenders has radius ρ̄_ac = (R̄_s/2)·cot(π/Nd)."
RHO_BAR_AC: float = (_R_bar_s / 2.0) / np.tan(np.pi / Nd)

# ε_nb = ρ̄_ac · (mpts − 1) / (Na − 1)
# DBSCAN neighbourhood radius.
# Paper §IV-A: "So we choose ε_nb = ρ̄_ac(mpts−1) / (Na−1)"
DBSCAN_EPS: float = RHO_BAR_AC * (DBSCAN_MIN_SAMPLES - 1) / (Na - 1)

print("[DBSCAN] Paper-derived parameters:")
print(f"  R_bar_s     = {_R_bar_s:.4f} m")
print(f"  RHO_BAR_AC  = {RHO_BAR_AC:.4f} m  [RHO_BAR_AC = (R_BAR_S/2) * cot(pi/Nd)]")
print(f"  DBSCAN_EPS  = {DBSCAN_EPS:.4f} m  [DBSCAN_EPS = RHO_BAR_AC*(mpts-1)/(Na-1)]")
print(f"  mpts        = {DBSCAN_MIN_SAMPLES}")


# ═════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

def compute_rho_ac(ra: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Compute the radius of the attacker swarm.

    Paper §IV-A (and §IV-B):
        ρ_ac  =  max_i  ‖r_ai − r̂_ac‖
        r̂_ac  =  (1/|Ack|) Σ r_ai      (centre of mass of the swarm)

    Parameters
    ----------
    ra : (Na, 2)  attacker positions

    Returns
    -------
    rho_ac  : float       — swarm radius
    r_hat_ac: (2,) array  — attacker centre of mass
    """
    r_hat_ac = np.mean(ra, axis=0)
    rho_ac   = float(np.max(np.linalg.norm(ra - r_hat_ac, axis=1)))
    return rho_ac, r_hat_ac


def _rho_bar_ack(n_ack: int) -> float:
    """
    Paper §IV-A connectivity threshold for a sub-swarm of n_ack attackers.

        ρ̄_ack  =  ρ̄_ac  ·  (|Ack| − 1) / (Na − 1)

    For the full swarm (n_ack == Na) this equals RHO_BAR_AC.
    For smaller sub-swarms the threshold scales down proportionally.
    """
    return RHO_BAR_AC * (n_ack - 1) / (Na - 1)


def connectivity_violated(rho_ac: float, n_ack: int | None = None) -> bool:
    """
    Return True when the swarm's radius exceeds the paper connectivity threshold.

    Paper §IV-A:
        "DBSCAN is run only … whenever the connectivity constraint is violated
         by them, i.e., when the radius of the swarm of attackers Ack defined
         as ρ_ack = max_i ‖r_ai − r̂_ack‖ exceeds the value
         ρ̄_ack = (R̄_s/2) · cot(π/Nd) · (|Ack|−1) / (Na−1)."

    Parameters
    ----------
    rho_ac : float  — computed swarm radius (from compute_rho_ac)
    n_ack  : int    — number of attackers in the swarm.
                      Defaults to Na (full swarm) if not supplied.
    """
    if n_ack is None:
        n_ack = Na
    threshold = _rho_bar_ack(n_ack)
    return rho_ac > threshold


def detect_clusters(ra: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Run DBSCAN with paper-derived parameters and return cluster labels.

    Uses position-only distance (ϕ = 0 weighting on velocity), which is
    a simplification of the full weighted metric in §IV-A:
        d(x_ai, x_ai') = (x_ai − x_ai')^T M (x_ai − x_ai')
    For the split-detection trigger, spatial proximity dominates (ϕ < 1).

    Parameters
    ----------
    ra : (Na, 2)  attacker positions

    Returns
    -------
    labels     : (Na,)  DBSCAN label array (-1 = noise)
    n_clusters : int    number of valid clusters (noise excluded)
    """
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    labels = db.fit_predict(ra)

    unique = set(labels)
    if -1 in unique:
        unique.remove(-1)   # noise is not a cluster
    n_clusters = len(unique)

    return labels, n_clusters


def cluster_sizes(labels: np.ndarray) -> dict[int, int]:
    """
    Return a dict mapping cluster_id → attacker count (noise excluded).

    Parameters
    ----------
    labels : (Na,)  DBSCAN label array

    Returns
    -------
    sizes : { cluster_id (int) → count (int) }
    """
    sizes: dict[int, int] = {}
    for cid in np.unique(labels):
        if cid == -1:
            continue
        sizes[int(cid)] = int(np.sum(labels == cid))
    return sizes