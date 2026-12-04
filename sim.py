"""Planar navigation environment, immutable scene geometry, and paired trials."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ASSET = json.loads((ROOT / 'assets/scenes.json').read_text())
R = ASSET['robot']
W, H = ASSET['room_size']
CENTER = ASSET['route_y']
PATCH = tuple(ASSET['floor_patch_x'])
DT = R['dt']
N_STEPS = round(R['horizon_s'] / DT)
ALPHA = 1 - math.exp(-DT / R['yaw_time_constant'])
CONDITIONS = {'generic': (False, False), 'twin': (True, True),
              'wide_matched': (False, False), 'geometry_only': (True, False),
              'contact_only': (False, True)}
DEV_GENERIC = range(3000, 3064)
DEV_TWIN = range(4000, 4064)
TEST = range(10000, 10400)


@dataclass(frozen=True)
class Trial:
    seed: int
    start: tuple
    boxes: tuple
    bias: float
    patch: tuple


def make_trial(seed, condition):
    site_geometry, site_contact = CONDITIONS[condition]
    u = np.random.default_rng(seed).random(12)
    start = (0.55 + 0.65 * u[0], CENTER + 0.56 * (u[1] - 0.5),
             0.56 * (u[2] - 0.5), 0.0)
    if site_geometry:
        boxes = tuple((row['name'], *row['box']) for row in ASSET['site_layout'])
        patch = PATCH
    else:
        x1 = 3.65 + 0.95 * u[4]
        x2 = x1 + 1.15 + 1.35 * u[5]
        lo = CENTER - (0.66 + 0.45 * u[6])
        hi = CENTER + (0.66 + 0.45 * u[7])
        boxes = (('south rack', x1, 0.45, x2, lo),
                 ('north rack', x1, hi, x2, H - 0.5),
                 ('packing bench', 6.85, 0.40, 8.35, 1.25 + 0.15 * u[8]),
                 ('return bins', 0.95, 3.28 + 0.2 * u[9], 2.55, 4.10))
        patch = ((2.55 + 0.55 * u[10], 6.4 + 0.4 * u[11])
                 if condition == 'generic' else PATCH)
    contact = 'site_contact' if site_contact else 'generic_contact'
    bottom, top = ASSET[contact]['yaw_bias_range']
    return Trial(seed, start, boxes, float(bottom + (top - bottom) * u[3]), patch)


def features(state, patch):
    x, y, heading, _ = state
    return (y - CENTER, math.sin(heading), float(patch[0] <= x < patch[1]))


def overlaps(x, y, boxes):
    r = R['radius']
    if not (r < x < W - r and r < y < H - r):
        return 'wall'
    for name, x0, y0, x1, y1 in boxes:
        dx = max(x0 - x, 0.0, x - x1)
        dy = max(y0 - y, 0.0, y - y1)
        if dx * dx + dy * dy <= r * r:
            return name
    return None


def clip_yaw(action):
    limit = R['yaw_limit']
    return min(limit, max(-limit, action))


def step(state, requested_yaw, on_patch, trial):
    x, y, heading, yaw = state
    yaw += ALPHA * (clip_yaw(requested_yaw) - yaw)
    turn = (yaw + trial.bias * on_patch) * DT
    distance = DT * R['speed']
    midpoint_heading = heading + turn / 2
    dx = distance * math.cos(midpoint_heading)
    dy = distance * math.sin(midpoint_heading)
    # Collision queries spaced 2 cm apart along the integrated chord.
    mid_hit = overlaps(x + dx / 2, y + dy / 2, trial.boxes)
    if mid_hit:
        return (x + dx / 2, y + dy / 2, midpoint_heading, yaw), mid_hit
    new = (x + dx, y + dy, heading + turn, yaw)
    return new, overlaps(new[0], new[1], trial.boxes)


def rollout(trial, weights=None, collect=False, trace=False):
    """No weights selects the teacher with episode-specific drift access."""
    controller = (-2.7, -3.1, -trial.bias) if weights is None else tuple(weights)
    state = trial.start
    assert not overlaps(state[0], state[1], trial.boxes)
    states = [state] if trace else None
    observations, commands = [], []
    outcome, hit = 'timeout', None
    for t in range(1, N_STEPS + 1):
        f = features(state, trial.patch)
        action = clip_yaw(sum(w * v for w, v in zip(controller, f)))
        if collect:
            observations.append(f)
            commands.append(action)
        state, hit = step(state, action, f[2], trial)
        if trace:
            states.append(state)
        if hit:
            outcome = 'collision'
            break
        if state[0] >= ASSET['goal_x'] and abs(state[1] - CENTER) <= ASSET['goal_y_tolerance']:
            outcome = 'success'
            break
    return {'outcome': outcome, 'hit': hit, 'steps': t, 'final_x': state[0],
            'observations': observations, 'commands': commands, 'states': states}
