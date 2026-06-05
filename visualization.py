"""
visualization.py — Live matplotlib figure and dynamic artist management.

Supports: IDLE → GATHERING → SEEKING → ENCLOSING (+ SPEED_VIOLATION freeze).

Changes vs previous version
-----------------------------
- Added seeking-phase artists:
    seek_slot_sc    — slot positions ξ^s_l on the semicircular formation F^s_d
    seek_chain_lc   — open chain links between defenders in seeking formation
    seek_centre_sc  — formation centre r_df marker
    seek_slot_prev  — dashed preview of the semicircular F^s_d arc
    seeking_banner  — "SEEKING" phase overlay banner
- update_artists() extended with seeking/enclosing branches.
- 'speed_violation_text' artist retained from previous version.

Paper mapping:
  Chipade & Panagou, TRO 2021 §III-B (Seeking Phase, Eq. 13–18).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button

from config import (
    Na, Nd,
    rho_pa, rho_sa, rho_zd, rho_da,
    SAFE_AREAS, SA_COLORS, SA_LABELS, rpa,
    SPEED_VIOLATION_MSG,
)


# ──────────────────────────────────────────────────────────────────────────────
# build_figure
# ──────────────────────────────────────────────────────────────────────────────

def build_figure():
    """
    Build the simulation window.

    Static objects (drawn once, never moved):
      • Protected area P            — gold filled circle, radius ρ_p
      • Defender sensing zone Z^s_d — grey dashed circle, radius ρ^s_d
      • Gather-trigger zone         — orange dotted circle, radius ρ_da
      • Safe areas S_m              — coloured filled circles + labels

    Dynamic artists (updated every frame by update_artists):
      att_sc               — attacker scatter
      def_sc               — defender scatter
      rac_sc               — ACoM marker
      xig_sc               — gathering centre marker
      goal_sc              — slot position markers
      chain_lc             — open-chain links  (LineCollection)
      form_prev_lc         — formation preview (LineCollection)
      assign_lines         — defender→slot lines  (list of Nd Line2D)
      path_line            — ACoM→r_df_g dotted line
      atk_labels           — A1…ANa text labels
      def_labels           — D1…DNd text labels
      phase_text           — current phase string
      info_text            — debug info block
      done_overlay         — "GATHERING COMPLETE" banner
      done_sub             — subtitle showing final slot error
      speed_violation_text — red freeze banner for speed-constraint violation

    Returns
    -------
    fig, ax, arts, pause_btn
    """

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f9f9f9")

    # ── Protected area  P ─────────────────────────────────────────────────────
    pa_patch = plt.Circle(rpa, rho_pa, color='gold', alpha=0.45, zorder=4)
    ax.add_patch(pa_patch)
    ax.text(rpa[0], rpa[1], "PA",
            ha='center', va='center', fontsize=10,
            fontweight='bold', color='darkgoldenrod', zorder=5)

    # ── Defender sensing zone  Z^s_d ──────────────────────────────────────────
    zd_patch = plt.Circle(rpa, rho_zd, fill=False, linestyle='--',
                          color='gray', linewidth=1.4, zorder=2)
    ax.add_patch(zd_patch)
    ax.text(rpa[0] + rho_zd - 8, rpa[1] + 4,
            "Z^s_d", fontsize=7, color='gray', zorder=2)

    # ── Gather-trigger zone  (radius ρ_da) ────────────────────────────────────
    da_patch = plt.Circle(rpa, rho_da, fill=False, linestyle=':',
                          color='darkorange', linewidth=2.0, zorder=2)
    ax.add_patch(da_patch)
    ax.text(rpa[0] + rho_da - 8, rpa[1] + 4,
            "ρ_da", fontsize=7, color='darkorange', zorder=2)

    # ── Safe areas  S_m ───────────────────────────────────────────────────────
    for sid, spos in SAFE_AREAS.items():
        circ = plt.Circle(spos, rho_sa, color=SA_COLORS[sid], alpha=0.30, zorder=2)
        ax.add_patch(circ)
        ax.text(spos[0], spos[1], SA_LABELS[sid],
                ha='center', va='center', fontsize=9,
                fontweight='bold', color=SA_COLORS[sid], zorder=3)

    # ── World bounds ──────────────────────────────────────────────────────────
    ax.set_xlim(-350, 550)
    ax.set_ylim(-200, 500)
    ax.set_aspect('equal')
    ax.set_xlabel("x [m]", fontsize=9)
    ax.set_ylabel("y [m]", fontsize=9)
    ax.set_title("StringNet Herding — Gathering Phase", fontsize=11)
    ax.grid(True, alpha=0.25, zorder=0)

    # ══════════════════════════════════════════════════════════════════════════
    # DYNAMIC ARTISTS
    # ══════════════════════════════════════════════════════════════════════════
    arts = {}

    # Attackers
    arts['att_sc'] = ax.scatter([], [], color='crimson', s=70,
                                label='Attackers', zorder=8, edgecolors='darkred',
                                linewidths=0.5)

    # Defenders
    arts['def_sc'] = ax.scatter([], [], color='royalblue', s=70,
                                label='Defenders', zorder=8, edgecolors='navy',
                                linewidths=0.5, marker='^')

    # ACoM  r_ac
    arts['rac_sc'] = ax.scatter([], [], color='black', s=160,
                                marker='*', zorder=10, label='ACoM r_ac')

    # Gathering centre  r_df_g
    arts['xig_sc'] = ax.scatter([], [], color='purple', s=200,
                                marker='D', zorder=10, label='r_df_g')

    # Slot positions  ξ^g_l
    arts['goal_sc'] = ax.scatter([], [], color='darkcyan', s=110,
                                 marker='x', linewidths=2.5, zorder=9,
                                 label='Slots ξ^g')

    # Open-chain links
    arts['chain_lc'] = LineCollection([], color='royalblue', linewidth=2.5,
                                      zorder=7, label='Open-StringNet')
    ax.add_collection(arts['chain_lc'])

    # Formation preview (slot-to-slot dashed)
    arts['form_prev_lc'] = LineCollection([], linestyle='--', color='darkcyan',
                                          linewidth=1.2, alpha=0.7, zorder=6)
    ax.add_collection(arts['form_prev_lc'])

    # ACoM → r_df_g path line
    arts['path_line'], = ax.plot([], [], ':k', linewidth=1.4, alpha=0.6,
                                 zorder=5)

    # Defender → slot assignment lines  β_0
    arts['assign_lines'] = [
        ax.plot([], [], '--', color='orange', lw=0.7, alpha=0.45, zorder=5)[0]
        for _ in range(Nd)
    ]

    # Agent index labels
    arts['atk_labels'] = [
        ax.text(0, 0, f'A{i+1}', fontsize=6, color='darkred',
                visible=Na <= 12, zorder=11)
        for i in range(Na)
    ]
    arts['def_labels'] = [
        ax.text(0, 0, f'D{j+1}', fontsize=6, color='navy',
                visible=Nd <= 15, zorder=11)
        for j in range(Nd)
    ]

    # Phase label  (bottom-left)
    arts['phase_text'] = ax.text(
        0.02, 0.03, '', transform=ax.transAxes,
        fontsize=11, verticalalignment='bottom',
        fontweight='bold', color='darkslategray', zorder=12
    )

    # Debug / validation info block  (top-left)
    arts['info_text'] = ax.text(
        0.02, 0.97, '', transform=ax.transAxes,
        fontsize=8, verticalalignment='top', family='monospace',
        color='#222222', zorder=12,
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                  alpha=0.80, edgecolor='lightgray')
    )

    # ── Seeking slot positions  ξ^s_l ────────────────────────────────────────
    arts['seek_slot_sc'] = ax.scatter([], [], color='darkorchid', s=90,
                                      marker='o', zorder=9,
                                      label='Seek slots ξ^s')

    # ── Seeking formation centre  r_df ────────────────────────────────────────
    arts['seek_centre_sc'] = ax.scatter([], [], color='deeppink', s=220,
                                        marker='P', zorder=11,
                                        label='r_df (seek)')

    # ── Seeking open-chain links ──────────────────────────────────────────────
    arts['seek_chain_lc'] = LineCollection([], color='darkorchid', linewidth=2.2,
                                           zorder=7, linestyle='-',
                                           label='Seek chain')
    ax.add_collection(arts['seek_chain_lc'])

    # ── Seeking slot arc preview (dashed semicircle outline) ─────────────────
    arts['seek_slot_prev'] = LineCollection([], linestyle='--', color='darkorchid',
                                            linewidth=1.0, alpha=0.55, zorder=6)
    ax.add_collection(arts['seek_slot_prev'])

    # ── "SEEKING" phase overlay banner ────────────────────────────────────────
    arts['seeking_banner'] = ax.text(
        0.5, 0.95,
        "SEEKING ATTACKERS",
        transform=ax.transAxes,
        fontsize=20, fontweight='bold',
        color='darkorchid',
        ha='center', va='center',
        zorder=20,
        visible=False,
        bbox=dict(
            boxstyle='round,pad=0.6',
            facecolor='lavenderblush',
            edgecolor='darkorchid',
            linewidth=2.2,
            alpha=0.88,
        )
    )

    # ── "GATHERING COMPLETE" banner ───────────────────────────────────────────
    arts['done_overlay'] = ax.text(
        0.5, 0.54,
        "GATHERING COMPLETE",
        transform=ax.transAxes,
        fontsize=22, fontweight='bold',
        color='darkgreen',
        ha='center', va='center',
        zorder=20,
        visible=False,
        bbox=dict(
            boxstyle='round,pad=0.7',
            facecolor='honeydew',
            edgecolor='darkgreen',
            linewidth=2.5,
            alpha=0.92,
        )
    )

    arts['done_sub'] = ax.text(
        0.5, 0.46,
        "",
        transform=ax.transAxes,
        fontsize=11,
        color='seagreen',
        ha='center', va='center',
        zorder=20,
        visible=False,
        bbox=dict(
            boxstyle='round,pad=0.4',
            facecolor='honeydew',
            edgecolor='darkgreen',
            linewidth=1.2,
            alpha=0.88,
        )
    )

    # ── SPEED VIOLATION freeze banner ─────────────────────────────────────────
    # Shown when GatheringInfeasible is raised, i.e. the paper's assumption
    # v̄_a < v̄_d is violated for the current parameter set.
    # Uses a multi-line string pre-formatted in config.SPEED_VIOLATION_MSG.
    arts['speed_violation_text'] = ax.text(
        0.5, 0.50,
        SPEED_VIOLATION_MSG,
        transform=ax.transAxes,
        fontsize=13, fontweight='bold',
        color='white',
        ha='center', va='center',
        zorder=25,
        visible=False,
        linespacing=1.6,
        bbox=dict(
            boxstyle='round,pad=0.9',
            facecolor='firebrick',
            edgecolor='darkred',
            linewidth=3.0,
            alpha=0.95,
        )
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    ax.legend(loc='upper right', fontsize=8, framealpha=0.85)

    # ── Pause / Resume button ─────────────────────────────────────────────────
    pause_ax  = plt.axes([0.84, 0.01, 0.12, 0.05])
    pause_btn = Button(pause_ax, 'Pause', color='#eeeeee', hovercolor='#dddddd')

    return fig, ax, arts, pause_btn


# ──────────────────────────────────────────────────────────────────────────────
# update_artists
# ──────────────────────────────────────────────────────────────────────────────

def update_artists(arts, ra, rd, state, frame, s_state=None):
    """
    Mutate all dynamic artists in-place for the current simulation frame.

    Parameters
    ----------
    arts    : dict            — artist dict returned by build_figure()
    ra      : ndarray (Na,2)  — current attacker positions
    rd      : ndarray (Nd,2)  — current defender positions
    state   : GatheringState  — phase FSM state (also carries seeking phase label)
    frame   : int             — current frame index
    s_state : SeekingState | None — seeking state (None during idle/gathering)
    """

    # ── Speed-violation freeze ────────────────────────────────────────────────
    if state.phase == 'speed_violation':
        arts['speed_violation_text'].set_visible(True)
        arts['att_sc'].set_offsets(ra)
        arts['def_sc'].set_offsets(rd)
        for key in ('xig_sc', 'goal_sc', 'seek_slot_sc', 'seek_centre_sc'):
            arts[key].set_offsets(np.empty((0, 2)))
        for key in ('form_prev_lc', 'chain_lc', 'seek_chain_lc', 'seek_slot_prev'):
            arts[key].set_segments([])
        arts['path_line'].set_data([], [])
        for line in arts['assign_lines']:
            line.set_data([], [])
        arts['done_overlay'].set_visible(False)
        arts['done_sub'].set_visible(False)
        arts['seeking_banner'].set_visible(False)
        arts['phase_text'].set_text("Phase: SPEED VIOLATION — FROZEN")
        arts['phase_text'].set_color('firebrick')
        arts['info_text'].set_text(
            f"Frame: {frame}\nSIMULATION FROZEN\nSee red banner for details."
        )
        offset = 2.5
        for i, txt in enumerate(arts['atk_labels']):
            txt.set_position((ra[i, 0] + offset, ra[i, 1] + offset))
        for j, txt in enumerate(arts['def_labels']):
            txt.set_position((rd[j, 0] + offset, rd[j, 1] + offset))
        return

    # ── Always update: hide violation banner, set agent positions ────────────
    arts['speed_violation_text'].set_visible(False)
    arts['att_sc'].set_offsets(ra)
    arts['def_sc'].set_offsets(rd)

    r_ac = ra.mean(axis=0)
    arts['rac_sc'].set_offsets(r_ac[np.newaxis, :])

    # ── Offset for agent labels ───────────────────────────────────────────────
    offset = 2.5
    for i, txt in enumerate(arts['atk_labels']):
        txt.set_position((ra[i, 0] + offset, ra[i, 1] + offset))
    for j, txt in enumerate(arts['def_labels']):
        txt.set_position((rd[j, 0] + offset, rd[j, 1] + offset))

    # ══════════════════════════════════════════════════════════════════════════
    # SEEKING / ENCLOSING branch
    # ══════════════════════════════════════════════════════════════════════════
    in_seek_enc = state.phase in ('seeking', 'enclosing', 'multi_seeking', 'herding')

    if in_seek_enc and s_state is not None and s_state.triggered:
        # ── Hide gathering artists ────────────────────────────────────────────
        arts['xig_sc'].set_offsets(np.empty((0, 2)))
        arts['goal_sc'].set_offsets(np.empty((0, 2)))
        arts['form_prev_lc'].set_segments([])
        arts['chain_lc'].set_segments([])
        arts['path_line'].set_data([], [])
        for line in arts['assign_lines']:
            line.set_data([], [])
        arts['done_overlay'].set_visible(False)
        arts['done_sub'].set_visible(False)

        # ── Seeking / Enclosing slot positions ───────────────────────────────
        if state.phase in ('enclosing', 'herding') and s_state.enclosing_state is not None:
            # ── ENCLOSING PHASE: draw per-team rings from EnclosingState ──────
            # The old s_state.goals still holds the pre-split full-chain goals
            # for all 12 defenders.  We must NOT use it here — that is exactly
            # what caused the cross-team seeking chain to persist after the split.
            # Instead we read e_state.cluster_goals (set by update_enclosing())
            # which contains one goal-array per sub-team sized to that team only.
            e_state = s_state.enclosing_state

            # Always hide the single-swarm seeking decorations in enclosing
            arts['seek_slot_sc'].set_offsets(np.empty((0, 2)))
            arts['seek_centre_sc'].set_offsets(np.empty((0, 2)))

            combined_chain_segs = []   # physical defender links (blue ring)
            combined_prev_segs  = []   # target slot arcs (dashed preview)

            order_lookup = {def_id: idx for idx, def_id in enumerate(s_state.slot_order)}

            for cid, raw_def_indices in s_state.teams.items():
                # Sort defenders by their original slot-order index so the
                # ring segments connect adjacent slots, not arbitrary pairs.
                def_indices = sorted(raw_def_indices, key=lambda x: order_lookup[x])
                n_def_team  = len(def_indices)

                # ── Target slot arcs (dashed preview) ─────────────────────────
                goals_k = e_state.cluster_goals.get(cid)
                if goals_k is not None and len(goals_k) >= 2:
                    stage = e_state.cluster_stage.get(cid, 'open_semi')
                    for l in range(n_def_team - 1):
                        combined_prev_segs.append([goals_k[l], goals_k[l + 1]])
                    if stage == 'closed_circle':
                        # Close the ring with the wrap-around segment
                        combined_prev_segs.append([goals_k[-1], goals_k[0]])

                # ── Physical defender links (solid chain within this team) ─────
                # Connects actual defender positions in slot order — strictly
                # intra-team; never bridges across the split boundary.
                if n_def_team >= 2:
                    stage = e_state.cluster_stage.get(cid, 'open_semi')
                    for l in range(n_def_team - 1):
                        combined_chain_segs.append(
                            [rd[def_indices[l]], rd[def_indices[l + 1]]]
                        )
                    if stage == 'closed_circle':
                        combined_chain_segs.append(
                            [rd[def_indices[-1]], rd[def_indices[0]]]
                        )

            arts['seek_slot_prev'].set_segments(combined_prev_segs)
            arts['seek_chain_lc'].set_segments(combined_chain_segs)

        elif state.phase == 'multi_seeking' and hasattr(s_state, 'sub_team_states') and s_state.sub_team_states:
            combined_goals = []
            combined_chain_segs = []
            combined_prev_segs = []
            combined_centres = []

            order_lookup = {def_id: idx for idx, def_id in enumerate(s_state.slot_order)}

            for cid, raw_def_indices in s_state.teams.items():
                def_indices = sorted(raw_def_indices, key=lambda x: order_lookup[x])
                n_def_team = len(def_indices)
                st = s_state.sub_team_states[cid]

                if 'goals' in st and st['goals'] is not None:
                    combined_goals.append(st['goals'])
                    current_stage = st.get('enclosing_phase', 'open_semi')

                    # Target slot guidance lines (dashed previews)
                    combined_prev_segs.extend([
                        [st['goals'][l], st['goals'][l + 1]]
                        for l in range(n_def_team - 1)
                    ])
                    if current_stage == 'closed_circle':
                        combined_prev_segs.append([st['goals'][-1], st['goals'][0]])

                    # Physical string links ONLY between agents in the same team
                    combined_chain_segs.extend([
                        [rd[def_indices[l]], rd[def_indices[l + 1]]]
                        for l in range(n_def_team - 1)
                    ])
                    if current_stage == 'closed_circle':
                        combined_chain_segs.append([rd[def_indices[-1]], rd[def_indices[0]]])

                if 'r_df' in st and st['r_df'] is not None:
                    combined_centres.append(st['r_df'])

            if combined_goals:
                arts['seek_slot_sc'].set_offsets(np.vstack(combined_goals))
                arts['seek_slot_prev'].set_segments(combined_prev_segs)
                arts['seek_chain_lc'].set_segments(combined_chain_segs)
            else:
                arts['seek_slot_sc'].set_offsets(np.empty((0, 2)))
                arts['seek_slot_prev'].set_segments([])
                arts['seek_chain_lc'].set_segments([])

            if combined_centres:
                arts['seek_centre_sc'].set_offsets(np.vstack(combined_centres))
            else:
                arts['seek_centre_sc'].set_offsets(np.empty((0, 2)))

        elif state.phase == 'seeking' and s_state.goals is not None:
            # ── SINGLE-SWARM SEEKING: one unified chain for all defenders ─────
            arts['seek_slot_sc'].set_offsets(s_state.goals)

            # Slot arc preview: connect successive slot positions
            n_s     = len(s_state.goals)
            arc_seg = [[s_state.goals[l], s_state.goals[l + 1]]
                       for l in range(n_s - 1)]
            arts['seek_slot_prev'].set_segments(arc_seg)

            # Open-chain links (defenders in slot order)
            chain_seg = [
                [rd[s_state.slot_order[l]], rd[s_state.slot_order[l + 1]]]
                for l in range(n_s - 1)
            ]
            arts['seek_chain_lc'].set_segments(chain_seg)
            arts['seek_centre_sc'].set_offsets(s_state.r_df[np.newaxis, :])

        else:
            arts['seek_slot_sc'].set_offsets(np.empty((0, 2)))
            arts['seek_slot_prev'].set_segments([])
            arts['seek_chain_lc'].set_segments([])
            arts['seek_centre_sc'].set_offsets(np.empty((0, 2)))

        # ── Seeking banner (shown only while actively seeking) ─────────────
        arts['seeking_banner'].set_visible(state.phase == 'seeking')

        # ── Info text ─────────────────────────────────────────────────────────
        if state.phase in ('enclosing', 'herding') and s_state.enclosing_state is not None:
            e_state = s_state.enclosing_state
            teams   = getattr(s_state, 'teams', {}) or {}
            stage_strs = []
            for cid in sorted(teams.keys()):
                stage = e_state.cluster_stage.get(cid, '?')
                done  = e_state.cluster_complete.get(cid, False)
                stage_strs.append(f"  T{cid}: {stage}{'  DONE' if done else ''}")
            stages_text = "\n".join(stage_strs) if stage_strs else "  (none)"
            info = (
                f"Frame          : {frame}\n"
                f"Phase          : enclosing\n"
                f"Clusters       : {getattr(s_state, 'cluster_count', '?')}\n"
                f"Sub-team stages:\n{stages_text}"
            )
        elif state.phase == 'multi_seeking' and s_state is not None:
            n_clusters = getattr(s_state, 'cluster_count', '?')
            teams      = getattr(s_state, 'teams', {}) or {}
            team_sizes = {cid: len(defs) for cid, defs in teams.items()}
            info = (
                f"Frame          : {frame}\n"
                f"Phase          : multi_seeking\n"
                f"Clusters       : {n_clusters}  sizes={team_sizes}\n"
                f"Seek frames    : {s_state.seek_frames}"
            )
        else:
            t_err = getattr(s_state, 'trans_err', 0.0)
            r_err = getattr(s_state, 'rot_err', 0.0)
            info = (
                f"Frame          : {frame}\n"
                f"Phase          : {state.phase}\n"
                f"Trans error    : {t_err:.2f} m\n"
                f"Rot  error     : {np.degrees(r_err):.1f} °\n"
                f"Seek frames    : {s_state.seek_frames}"
            )
        arts['info_text'].set_text(info)

    # ══════════════════════════════════════════════════════════════════════════
    # GATHERING / IDLE / DONE branch
    # ══════════════════════════════════════════════════════════════════════════
    else:
        # ── Hide seeking artists ──────────────────────────────────────────────
        arts['seek_slot_sc'].set_offsets(np.empty((0, 2)))
        arts['seek_centre_sc'].set_offsets(np.empty((0, 2)))
        arts['seek_chain_lc'].set_segments([])
        arts['seek_slot_prev'].set_segments([])
        arts['seeking_banner'].set_visible(False)

        # ── Gathering decorations ─────────────────────────────────────────────
        if state.triggered and state.goals is not None:
            arts['xig_sc'].set_offsets(state.r_df_g[np.newaxis, :])
            arts['goal_sc'].set_offsets(state.goals)

            n_slots   = len(state.goals)
            prev_segs = [[state.goals[l], state.goals[l + 1]]
                         for l in range(n_slots - 1)]
            arts['form_prev_lc'].set_segments(prev_segs)

            chain_segs = [[rd[state.slot_order[l]], rd[state.slot_order[l + 1]]]
                          for l in range(n_slots - 1)]
            arts['chain_lc'].set_segments(chain_segs)

            for j in range(len(rd)):
                goal_j = state.goals[state.beta0[j]]
                arts['assign_lines'][j].set_data(
                    [rd[j, 0], goal_j[0]],
                    [rd[j, 1], goal_j[1]],
                )

            arts['path_line'].set_data(
                [r_ac[0], state.r_df_g[0]],
                [r_ac[1], state.r_df_g[1]],
            )
        else:
            arts['xig_sc'].set_offsets(np.empty((0, 2)))
            arts['goal_sc'].set_offsets(np.empty((0, 2)))
            arts['form_prev_lc'].set_segments([])
            arts['chain_lc'].set_segments([])
            arts['path_line'].set_data([], [])
            for line in arts['assign_lines']:
                line.set_data([], [])

        # ── Info text ─────────────────────────────────────────────────────────
        max_slot_err  = state.gather_err
        triggered_str = "YES" if state.triggered else "NO"
        info = (
            f"Frame          : {frame}\n"
            f"Phase          : {state.phase}\n"
            f"Triggered      : {triggered_str}\n"
            f"Gather Error   : {state.gather_err:.3f} m\n"
            f"Max Slot Error : {max_slot_err:.3f} m"
        )
        arts['info_text'].set_text(info)

        # ── Done banner ───────────────────────────────────────────────────────
        if state.phase == 'done':
            arts['done_overlay'].set_visible(True)
            arts['done_sub'].set_visible(True)
            arts['done_sub'].set_text(
                f"Final slot error: {state.gather_err:.2f} m  |  "
                f"Frame: {frame}  |  "
                f"Frames in phase: {state.ph1_frames}"
            )
        else:
            arts['done_overlay'].set_visible(False)
            arts['done_sub'].set_visible(False)

    # ── Phase label (always updated) ──────────────────────────────────────────
    phase_colours = {
        'idle':          'steelblue',
        'gathering':     'darkorange',
        'seeking':       'mediumvioletred',
        'multi_seeking': 'darkorange',
        'enclosing':     'forestgreen',
        'herding':       'navy',
        'done':          'darkgreen',
    }
    colour = phase_colours.get(state.phase, 'black')
    arts['phase_text'].set_text(f"Phase: {state.phase.upper()}")
    arts['phase_text'].set_color(colour)


# ──────────────────────────────────────────────────────────────────────────────
# all_artists
# ──────────────────────────────────────────────────────────────────────────────

def all_artists(arts):
    """Return flat list of every dynamic artist for FuncAnimation blit."""
    out = []
    for v in arts.values():
        if isinstance(v, list):
            out.extend(v)
        else:
            out.append(v)
    return out