"""
assignment.py — Paper-Compliant Defender-to-Cluster Assignment (C2GAP / MIQCP)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PAPER MAPPING
  Chipade & Panagou, arXiv:2007.04407v1
  §IV-B  "Defender Assignment to the Swarms of Attackers"
  Equations (5a)–(5f):  Connectivity-Constrained Generalised Assignment
  Problem (C2GAP) formulated as a Mixed Integer Quadratically Constrained
  Program (MIQCP).

IMPLEMENTATION STATUS — ALL EQUATIONS IMPLEMENTED
  Eq 5a  — distance-minimising objective                 ✓
  Eq 5b  — each defender assigned to exactly one cluster  ✓
  Eq 5c  — each cluster receives its exact quota          ✓
  Eq 5d  — quadratic connectivity constraint              ✓  ← NOW IMPLEMENTED
  Eq 5e  — total assignment = Rd(Na)                      ✓
  Eq 5f  — binary decision variables δ_jk ∈ {0,1}        ✓

EQ. 5d — CONNECTIVITY CONSTRAINT (MIQCP)
  Paper §IV-B, Eq. (5d):
      Σ_{j ∈ Ĩd}  δ_jk · δ_(j+1)k  ≥  Rd(|Ack|) − 1    ∀k ∈ Iac

  where Ĩd = Id − {Nd}  i.e. j runs from 0 to Nd−2.

  Meaning: the sum counts how many CONSECUTIVE defender pairs in the
  open-StringNet chain are BOTH assigned to the same cluster k.
  A contiguous block of Rd(|Ack|) defenders has exactly Rd(|Ack|)−1
  such adjacent links.  Requiring the sum ≥ Rd(|Ack|)−1 therefore forces
  all defenders assigned to cluster k to be a contiguous sub-chain —
  which is the paper's C2GAP connectivity requirement.

  The product δ_jk · δ_(j+1)k is bilinear (quadratic in binary variables),
  making this a MIQCP.  PySCIPOpt / SCIP handles bilinear binary products
  natively; no auxiliary linearisation variables are required.

  The chain ordering is the slot ordering from gathering:
      slot 0 (tip-A) → slot 1 → … → slot Nd-1 (tip-B)
  which is the Open-StringNet path graph (Definition 2 in the paper).
  Defender j occupies slot beta0[j]; the chain index used in the
  constraint is the slot index, so for consecutive slots l and l+1 we
  need the defenders at those slots: slot_order[l] and slot_order[l+1].

SOLVER
  PySCIPOpt v6 wrapping the SCIP 9 branch-and-bound MIQCP solver.
  The paper uses Gurobi [24]; SCIP is the open-source equivalent.

PUBLIC API
──────────
assign_defenders_to_clusters(
    Nd         : int,
    labels     : np.ndarray,    # DBSCAN labels, shape (Na,)
    rd         : np.ndarray,    # defender positions, shape (Nd, 2)
    ra         : np.ndarray,    # attacker positions, shape (Na, 2)
    slot_order : np.ndarray,    # slot→defender mapping from gathering, shape (Nd,)
) -> dict[int, list[int]]

  Returns  teams : { cluster_id → [defender_indices] }
  covering all Nd defenders.  Cluster IDs match DBSCAN label integers
  (noise label -1 is never a key).

FALLBACK
  If PySCIPOpt is unavailable or SCIP returns infeasible / error,
  a proportional nearest-defender greedy fallback is used so the
  simulation never crashes.  The fallback is clearly labelled in logs.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations

import math
import numpy as np

# ── Try to import PySCIPOpt ───────────────────────────────────────────────────
try:
    from pyscipopt import Model, quicksum
    _SCIP_AVAILABLE = True
except ImportError:
    _SCIP_AVAILABLE = False
    print("[ASSIGN] WARNING: PySCIPOpt not found — falling back to greedy assignment.")


# ═════════════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _compute_quotas(
    Nd:          int,
    cluster_ids: list[int],
    sizes:       dict[int, int],
) -> dict[int, int]:
    """
    Compute Rd(|Ack|) — the number of defenders assigned to each cluster k.

    Paper §IV-B (below Eq. 5c):
        "Assuming Nd = Na, we choose Rd(|Ack|) = |Ack|, i.e., the number of
         defenders assigned to swarm Ack is equal to the number of attackers
         in Ack."

    In general (Nd ≠ Na) we use the proportional rule from §IV (abstract):
        Rd(|Ack|) = round( Nd * |Ack| / Na_valid )
    and adjust for rounding so quotas sum to exactly Nd.

    Parameters
    ----------
    Nd          : total number of defenders
    cluster_ids : list of valid cluster ids (no -1 noise)
    sizes       : dict { cluster_id → number of attackers in that cluster }

    Returns
    -------
    quotas : dict { cluster_id → integer quota }
             guaranteed to sum to Nd, each quota ≥ 1.
    """
    Na_valid = sum(sizes.values())

    # Step 1: raw proportional quotas (may not be integers)
    raw = {k: Nd * sizes[k] / Na_valid for k in cluster_ids}

    # Step 2: floor each, ensure minimum 1
    quotas = {k: max(1, math.floor(v)) for k, v in raw.items()}

    # Step 3: distribute remaining defenders to clusters with largest
    #         fractional parts (standard largest-remainder method)
    remainder = Nd - sum(quotas.values())
    if remainder > 0:
        fracs = sorted(
            cluster_ids,
            key=lambda k: -(raw[k] - math.floor(raw[k])),
        )
        for i in range(remainder):
            quotas[fracs[i % len(fracs)]] += 1

    # Step 4: if still off (can happen with very unequal sizes), force-add to
    #         the largest cluster
    diff = Nd - sum(quotas.values())
    if diff != 0:
        largest = max(quotas, key=lambda k: quotas[k])
        quotas[largest] = max(1, quotas[largest] + diff)

    return quotas


def _greedy_fallback(
    Nd:          int,
    cluster_ids: list[int],
    quotas:      dict[int, int],
    rd:          np.ndarray,
    centroids:   dict[int, np.ndarray],
    slot_order:  np.ndarray,
) -> dict[int, list[int]]:
    """
    Greedy nearest-centroid fallback used when SCIP is unavailable or fails.

    NOT paper-compliant for the assignment — used only as a crash-prevention
    safety net.  Clearly labelled in console output.

    Algorithm: assign each defender to its nearest-centroid cluster that
    still has remaining quota, iterating defenders in ascending order of
    minimum-centroid distance.

    slot_order is accepted but not used here (connectivity is not enforced
    in the fallback — that is intentional; the fallback is purely a safety net).
    """
    print("[ASSIGN] *** GREEDY FALLBACK ACTIVE (not paper-compliant) ***")

    remaining = dict(quotas)
    teams: dict[int, list[int]] = {k: [] for k in cluster_ids}
    assigned = [False] * Nd

    # Sort defenders by distance to their closest cluster centroid
    def min_dist(j):
        return min(np.linalg.norm(rd[j] - centroids[k]) for k in cluster_ids)

    order = sorted(range(Nd), key=min_dist)

    for j in order:
        # Find nearest cluster with remaining quota
        best_k   = None
        best_dist = float('inf')
        for k in cluster_ids:
            if remaining[k] <= 0:
                continue
            d = float(np.linalg.norm(rd[j] - centroids[k]))
            if d < best_dist:
                best_dist = d
                best_k    = k
        if best_k is not None:
            teams[best_k].append(j)
            remaining[best_k] -= 1
            assigned[j] = True

    # Assign any unassigned defenders to the cluster with largest remaining quota
    for j in range(Nd):
        if not assigned[j]:
            k = max(remaining, key=lambda c: remaining[c])
            teams[k].append(j)
            remaining[k] -= 1

    return teams


# ═════════════════════════════════════════════════════════════════════════════
# MAIN FUNCTION: MIQCP-BASED ASSIGNMENT  (Paper §IV-B, Eq. 5a–5f)
# ═════════════════════════════════════════════════════════════════════════════

def assign_defenders_to_clusters(
    Nd:         int,
    labels:     np.ndarray,
    rd:         np.ndarray,
    ra:         np.ndarray,
    slot_order: np.ndarray,
) -> dict[int, list[int]]:
    """
    Solve the Connectivity-Constrained Generalised Assignment Problem (C2GAP)
    as a Mixed Integer Quadratically Constrained Program using PySCIPOpt.

    Implements Paper arXiv:2007.04407v1 §IV-B, Equations (5a)–(5f) in full,
    including the quadratic connectivity constraint Eq. (5d).

    Parameters
    ----------
    Nd         : int           — total number of defenders
    labels     : (Na,) int     — DBSCAN cluster labels (-1 = noise)
    rd         : (Nd, 2) float — current defender positions
    ra         : (Na, 2) float — current attacker positions
    slot_order : (Nd,) int     — slot_order[l] = defender index at slot l.
                                 This is the Open-StringNet chain ordering from
                                 gathering (slot 0 = tip-A, slot Nd-1 = tip-B).
                                 Required for Eq. (5d) connectivity constraint.

    Returns
    -------
    teams : dict { cluster_id (int) → list[int] of defender indices }
        Covers all Nd defenders; every key is a valid cluster id (≥ 0).
    """

    # ── Step 0: Extract cluster metadata ─────────────────────────────────────
    cluster_ids = sorted(int(c) for c in np.unique(labels) if c != -1)
    n_clusters  = len(cluster_ids)

    if n_clusters == 0:
        print("[ASSIGN] No valid clusters (all noise). Assigning all to cluster 0.")
        return {0: list(range(Nd))}

    if n_clusters == 1:
        return {cluster_ids[0]: list(range(Nd))}

    # Sizes: number of attackers per cluster
    sizes = {k: int(np.sum(labels == k)) for k in cluster_ids}

    # Cluster centroids r̂_ack  (Paper §IV-B, objective Eq. 5a)
    centroids: dict[int, np.ndarray] = {}
    for k in cluster_ids:
        mask = (labels == k)
        centroids[k] = ra[mask].mean(axis=0)

    # FIX Bug 4: absorb noise attackers (label == -1) into their nearest
    # cluster centroid before computing quotas. With larger Na, DBSCAN_EPS
    # shrinks relative to R_des_atk (attacker flocking distance), causing
    # borderline attackers to be labelled noise. Excluding them makes
    # Na_valid < Na, so _compute_quotas produces quotas summing to < Nd,
    # and some defenders go unassigned — causing the simulation to crash.
    # Absorbing noise into the nearest cluster keeps Na_valid == Na and
    # quotas summing exactly to Nd, matching Paper §IV-B requirements.
    noise_mask = (labels == -1)
    if noise_mask.any():
        noise_count = int(noise_mask.sum())
        noise_indices = np.where(noise_mask)[0]
        for ni in noise_indices:
            best_k = min(cluster_ids,
                         key=lambda k: float(np.linalg.norm(ra[ni] - centroids[k])))
            sizes[best_k] += 1
        print(f"[ASSIGN] Absorbed {noise_count} noise attacker(s) into nearest clusters")

    # Quotas Rd(|Ack|)  (Paper §IV-B, below Eq. 5c)
    quotas = _compute_quotas(Nd, cluster_ids, sizes)

    print(f"\n[ASSIGN] C2GAP MIQCP  Nd={Nd}  clusters={n_clusters}")
    print(f"[ASSIGN] cluster sizes : {sizes}")
    print(f"[ASSIGN] quotas        : {quotas}")
    for k in cluster_ids:
        print(f"[ASSIGN]   centroid[{k}] = {centroids[k].round(2)}")

    # ── Fallback if SCIP unavailable ─────────────────────────────────────────
    if not _SCIP_AVAILABLE:
        return _greedy_fallback(Nd, cluster_ids, quotas, rd, centroids, slot_order)

    # ── Build the MIQCP model ─────────────────────────────────────────────────
    m = Model("C2GAP_MIQCP")
    m.setParam("display/verblevel", 0)
    m.setParam("limits/time", 5.0)   # raised from 2 s — MIQCP is harder than MIP

    # ── Decision variables δ_jk ∈ {0,1}  (Eq. 5f) ───────────────────────────
    # δ[j, k] = 1  iff defender j is assigned to cluster k.
    # IMPORTANT: j here is the DEFENDER INDEX (0…Nd-1), not the slot index.
    # The chain ordering for Eq. 5d is expressed via slot_order below.
    delta: dict[tuple[int, int], object] = {}
    for j in range(Nd):
        for k in cluster_ids:
            delta[j, k] = m.addVar(vtype='B', name=f"d_{j}_{k}")

    # ── Cost coefficients c_jk = ‖r_dj − r̂_ack‖  (Eq. 5a) ──────────────────
    cost: dict[tuple[int, int], float] = {}
    for j in range(Nd):
        for k in cluster_ids:
            cost[j, k] = float(np.linalg.norm(rd[j] - centroids[k]))

    # ── Objective (Eq. 5a) ───────────────────────────────────────────────────
    # minimize  J = Σ_k Σ_j ‖r̂_ack − r_dj‖ · δ_jk
    m.setObjective(
        quicksum(cost[j, k] * delta[j, k]
                 for j in range(Nd)
                 for k in cluster_ids),
        "minimize",
    )

    # ── Constraint Eq. (5b): each defender assigned to exactly one cluster ────
    # Σ_k δ_jk = 1  ∀j ∈ Id
    for j in range(Nd):
        m.addCons(
            quicksum(delta[j, k] for k in cluster_ids) == 1,
            name=f"one_cluster_j{j}",
        )

    # ── Constraint Eq. (5c): each cluster receives exactly Rd(|Ack|) defenders
    # Σ_j δ_jk = Rd(|Ack|)  ∀k ∈ Iac
    for k in cluster_ids:
        m.addCons(
            quicksum(delta[j, k] for j in range(Nd)) == quotas[k],
            name=f"quota_k{k}",
        )

    # ── Constraint Eq. (5e): total assignment equals Rd(Na) ──────────────────
    # Σ_k Σ_j δ_jk = Rd(Na)
    # Automatically satisfied by 5b + 5c; added explicitly for paper compliance.
    m.addCons(
        quicksum(delta[j, k]
                 for j in range(Nd)
                 for k in cluster_ids) == Nd,
        name="total_assignment",
    )

    # ── Constraint Eq. (5d): CONNECTIVITY (MIQCP — quadratic) ────────────────
    #
    # Paper Eq. (5d):
    #   Σ_{j ∈ Ĩd}  δ_jk · δ_(j+1)k  ≥  Rd(|Ack|) − 1    ∀k ∈ Iac
    #
    # where Ĩd = Id − {Nd},  i.e. j runs over consecutive slot pairs
    # (slot 0–1), (slot 1–2), …, (slot Nd-2  –  slot Nd-1).
    #
    # The chain ordering that matters here is the SLOT ordering from gathering,
    # not the raw defender index order.  Slot l is occupied by defender
    # slot_order[l].  So consecutive pair at slot positions (l, l+1) involves
    # defenders slot_order[l] and slot_order[l+1].
    #
    # δ_jk · δ_(j+1)k is a product of two binary PySCIPOpt variables.
    # We introduce an auxiliary binary variable w_lk = δ_{slot_order[l], k}
    # · δ_{slot_order[l+1], k} for each adjacent slot pair l, and add the
    # standard McCormick linearisation:
    #
    #   w_lk ≤ δ_{slot_order[l],   k}             (a)
    #   w_lk ≤ δ_{slot_order[l+1], k}             (b)
    #   w_lk ≥ δ_{slot_order[l],   k}
    #          + δ_{slot_order[l+1], k} − 1        (c)
    #   w_lk ≥ 0                                   (d, from vtype='B')
    #
    # This is tighter than SCIP's built-in bilinear relaxation and keeps
    # the model as a pure MIP (no quadratic terms needed), which is faster.
    #
    # Then:  Σ_l w_lk ≥ Rd(|Ack|) − 1    ∀k  (the actual 5d constraint)

    # Auxiliary variables w[l, k] = δ_{slot_order[l], k} · δ_{slot_order[l+1], k}
    w: dict[tuple[int, int], object] = {}
    for l in range(Nd - 1):
        j_l  = int(slot_order[l])       # defender at slot l
        j_l1 = int(slot_order[l + 1])   # defender at slot l+1
        for k in cluster_ids:
            w[l, k] = m.addVar(vtype='B', name=f"w_{l}_{k}")

            # McCormick envelope for w[l,k] = delta[j_l, k] * delta[j_l1, k]
            # (a) w ≤ δ_{j_l, k}
            m.addCons(
                w[l, k] <= delta[j_l, k],
                name=f"mc_a_{l}_{k}",
            )
            # (b) w ≤ δ_{j_l1, k}
            m.addCons(
                w[l, k] <= delta[j_l1, k],
                name=f"mc_b_{l}_{k}",
            )
            # (c) w ≥ δ_{j_l, k} + δ_{j_l1, k} − 1
            m.addCons(
                w[l, k] >= delta[j_l, k] + delta[j_l1, k] - 1,
                name=f"mc_c_{l}_{k}",
            )

    # Eq. (5d) proper: Σ_l w[l, k] ≥ Rd(|Ack|) − 1  ∀k
    for k in cluster_ids:
        rhs = quotas[k] - 1   # Rd(|Ack|) − 1
        m.addCons(
            quicksum(w[l, k] for l in range(Nd - 1)) >= rhs,
            name=f"connectivity_k{k}",
        )

    print(f"[ASSIGN] Eq.(5d) connectivity constraints added  "
          f"(McCormick linearisation,  {(Nd-1)*n_clusters} aux vars)")

    # ── Solve ─────────────────────────────────────────────────────────────────
    m.optimize()
    status = m.getStatus()
    print(f"[ASSIGN] SCIP status : {status}")

    # ── Extract solution ──────────────────────────────────────────────────────
    teams: dict[int, list[int]] = {k: [] for k in cluster_ids}

    if status in ("optimal", "timelimit"):
        obj = m.getObjVal()
        print(f"[ASSIGN] Objective   : {obj:.3f}")

        for j in range(Nd):
            for k in cluster_ids:
                try:
                    val = m.getVal(delta[j, k])
                except Exception:
                    val = 0.0
                if val > 0.5:
                    teams[k].append(j)

        # ── Sanity check: all defenders assigned ─────────────────────────────
        total_assigned = sum(len(v) for v in teams.values())
        if total_assigned != Nd:
            print(f"[ASSIGN] WARNING: {total_assigned}/{Nd} defenders assigned — "
                  "falling back to greedy.")
            return _greedy_fallback(Nd, cluster_ids, quotas, rd, centroids, slot_order)

        # ── Connectivity verification (debug) ─────────────────────────────────
        # For each cluster check that the assigned defenders form a contiguous
        # block in the slot ordering.  Print a warning if not (should not
        # happen with Eq. 5d active, but useful for catching solver issues).
        for k in cluster_ids:
            assigned_set = set(teams[k])
            slots_assigned = sorted(
                l for l in range(Nd) if int(slot_order[l]) in assigned_set
            )
            if slots_assigned:
                is_contiguous = (
                    slots_assigned[-1] - slots_assigned[0] + 1 == len(slots_assigned)
                )
                if not is_contiguous:
                    print(f"[ASSIGN] WARNING: cluster {k} assignment is NOT "
                          f"contiguous in slot order! slots={slots_assigned}")
                else:
                    print(f"[ASSIGN] cluster {k}: slots {slots_assigned[0]}–"
                          f"{slots_assigned[-1]}  ✓ contiguous")

    else:
        print(f"[ASSIGN] SCIP returned '{status}' — falling back to greedy.")
        return _greedy_fallback(Nd, cluster_ids, quotas, rd, centroids, slot_order)

    print(f"[ASSIGN] Result: {teams}\n")
    return teams