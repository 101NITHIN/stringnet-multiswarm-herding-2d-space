"""
main.py — Live simulation driver: IDLE → GATHERING → DONE.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# ── Domain modules ────────────────────────────────────────────────────────────
from attacker_dynamics import compute_attacker_controls, reset_evasion_flags
from defender_dynamics import compute_defender_idle_controls
from config import (
    Na, Nd, rpa, rho_da, C_D, dt, v_bar_a, v_bar_d,
    GATHER_TOL, SPEED_VIOLATION_MSG, SEEK_SINGLE_SWARM_FRAMES,
)
from gather_state import GatheringState
from seeking_state import SeekingState
from gathering import GatheringInfeasible, check_gather_trigger, init_gathering, update_gathering
from seeking import init_seeking, update_seeking
from visualization import build_figure, update_artists, all_artists

def load_initial_positions():
    print("=" * 60)
    print(f"[LOAD] Generating dynamic initial positions from config.py: Na={Na}, Nd={Nd}")
    np.random.seed(42)
    cluster_center = np.array([260.0, 180.0], dtype=float)
    ra = cluster_center + np.random.uniform(-25.0, 25.0, size=(Na, 2))

    rd_list = []
    columns = int(np.ceil(np.sqrt(Nd)))
    for j in range(Nd):
        row = j // columns
        col = j % columns
        rd_list.append([-20.0 + col * 4.0, -20.0 + row * 4.0])
    rd = np.array(rd_list, dtype=float)
    print("=" * 60)
    return ra, np.zeros((Na, 2), dtype=float), rd, np.zeros((Nd, 2), dtype=float)

def step_agents(r: np.ndarray, v: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    drag  = C_D * np.linalg.norm(v, axis=1, keepdims=True) * v
    v_new = v + (u - drag) * dt
    return r + v_new * dt, v_new

ra, va, rd, vd = load_initial_positions()
reset_evasion_flags()
state, s_state, frame_n, paused = GatheringState(), SeekingState(), [0], [False]

fig, ax, arts, pause_btn = build_figure()

def _toggle_pause(event):
    paused[0] = not paused[0]
    pause_btn.label.set_text('Resume' if paused[0] else 'Pause')

pause_btn.on_clicked(_toggle_pause)

def animate(_):
    global ra, va, rd, vd

    if paused[0]: return all_artists(arts)

    f, ua, ud = frame_n[0], np.zeros((Na, 2)), np.zeros((Nd, 2))

    if state.phase == 'idle':
        ua = compute_attacker_controls(ra, va, rd, suppress_lateral=True)
        ud = compute_defender_idle_controls(rd, vd)
        if check_gather_trigger(ra):
            try: init_gathering(rd, vd, ra, va, state)
            except GatheringInfeasible as exc:
                print(f"\n[SPEED VIOLATION]\n{exc}\n{SPEED_VIOLATION_MSG}\n")
                state.phase = 'speed_violation'

    elif state.phase == 'gathering':
        ua = compute_attacker_controls(ra, va, rd, suppress_lateral=True)
        ud = update_gathering(rd, vd, ra, va, state)
        if state.phase == 'done' and not s_state.triggered:
            init_seeking(rd, vd, ra, va, state, s_state)
            state.phase = 'seeking'

    elif state.phase == 'seeking':
        ud = update_seeking(rd, vd, ra, va, s_state)
        ua = compute_attacker_controls(ra, va, rd, slot_order=s_state.slot_order, seek_frames=s_state.seek_frames)
        if s_state.phase == 'enclosing': state.phase = 'enclosing'

    if state.phase == 'enclosing':
        from enclosing import init_enclosing, update_enclosing
        # Safely check initialization
        if not getattr(s_state.enclosing_state, 'initialized', False):
            init_enclosing(ra, rd, s_state)
            reset_evasion_flags()

        # SUPPRESS LATERAL: Force attackers to bounce radially inward off the defenders
        ua = compute_attacker_controls(ra, va, rd, slot_order=None, suppress_lateral=True)
        ud = update_enclosing(rd, vd, ra, va, s_state)

        if s_state.phase == "herding": state.phase = "herding"

    elif state.phase == 'herding':
        from enclosing import update_herding
        ua = compute_attacker_controls(ra, va, rd, slot_order=None, suppress_lateral=True)
        ud = update_herding(rd, vd, ra, va, s_state)

    elif state.phase == 'speed_violation':
        update_artists(arts, ra, rd, state, f, s_state)
        return all_artists(arts)

    ra, va = step_agents(ra, va, ua)
    rd, vd = step_agents(rd, vd, ud)
    frame_n[0] += 1
    update_artists(arts, ra, rd, state, f, s_state)
    return all_artists(arts)

if __name__ == '__main__':
    ani = animation.FuncAnimation(fig, animate, interval=40, blit=True, cache_frame_data=False)
    plt.tight_layout()
    plt.show()