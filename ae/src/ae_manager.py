"""AE Manager — Local Bellman value iteration on viewcone.

Each step:
  1. Build intrinsic reward grid R[7,5] from viewcone channels.
  2. Run ~20 sweeps of value iteration with walls blocking propagation.
  3. Pick action toward neighbour with highest V (FORWARD/BACKWARD/RIGHT only).
  4. Place bomb if adjacent to enemy_base / enemy_agent and bombs available.
"""

import numpy as np
import random
import math

# ── ViewChannel indices ─────────────────────────────────────────────
VISIBLE = 0
WALL_RIGHT = 1; WALL_DOWN = 2; WALL_LEFT = 3; WALL_UP = 4
TILE_RECON = 6; TILE_MISSION = 7; TILE_RESOURCE = 8
ALLY_AGENT = 9; ENEMY_AGENT = 10
ALLY_BASE = 11; ENEMY_BASE = 12
DESTR_WALL_RIGHT = 13; DESTR_WALL_DOWN = 14
DESTR_WALL_LEFT = 15; DESTR_WALL_UP = 16
ALLY_BOMB = 17; ENEMY_BOMB = 18
ALLY_BOMB_TIMER = 19; ENEMY_BOMB_TIMER = 20

# ── Actions ─────────────────────────────────────────────────────────
FORWARD = 0; BACKWARD = 1; LEFT = 2; RIGHT = 3; STAY = 4; PLACE_BOMB = 5

# ── Viewcone layout ─────────────────────────────────────────────────
VC_ROWS, VC_COLS = 7, 5
AGENT_ROW, AGENT_COL = 2, 2  # agent sits here; row>AGENT_ROW = forward

# ── Intrinsic per-cell rewards ──────────────────────────────────────
REWARDS = {
    ENEMY_BASE:    80.0,
    ENEMY_AGENT:    4.0,
    TILE_MISSION:  25.0,
    TILE_RESOURCE: 18.0,
    TILE_RECON:     5.0,
    ENEMY_BOMB:   -80.0,
    ALLY_BOMB:    -40.0,
}
DESTR_BONUS = 0.5

GAMMA = 0.85
SWEEPS = 20


def epsilon(step):
    if step < 80:  return 0.25
    elif step < 150: return 0.15
    else: return 0.05


def _wall_counts(viewcone):
    """Inspect 5 cells (agent + 4 cardinal neighbours):
    returns (total_walls, destructible_walls). Higher = more boxed in.
    """
    total = 0
    destr = 0
    for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        r, c = AGENT_ROW + dr, AGENT_COL + dc
        if not (0 <= r < VC_ROWS and 0 <= c < VC_COLS):
            continue
        if viewcone[r, c, VISIBLE] == 0:
            continue
        for ch in (WALL_RIGHT, WALL_DOWN, WALL_LEFT, WALL_UP):
            if viewcone[r, c, ch] > 0:
                total += 1
        for ch in (DESTR_WALL_RIGHT, DESTR_WALL_DOWN, DESTR_WALL_LEFT, DESTR_WALL_UP):
            if viewcone[r, c, ch] > 0:
                total += 1
                destr += 1
    return total, destr


def dynamic_epsilon(step, wall_count):
    """Very-early-game exploration boost when boxed in at spawn."""
    base = epsilon(step)
    if step < 20 and wall_count >= 8:
        # Heavily walled spawn — boost to 0.35 to help escape
        return 0.35
    return base


def _view_to_world(agent_loc, direction, dr, dc):
    """Convert (forward_offset, right_offset) from agent into world (x, y).
    Mirror of til_environment.helpers.view_to_world.
    Directions: RIGHT=0, DOWN=1, LEFT=2, UP=3
    """
    ax, ay = agent_loc
    if direction == 0:    # RIGHT
        return ax + dr, ay + dc
    elif direction == 1:  # DOWN
        return ax - dc, ay + dr
    elif direction == 2:  # LEFT
        return ax - dr, ay - dc
    else:                 # UP
        return ax + dc, ay - dr


START_PENALTY        = -25.0
START_PENALTY_STEPS  = 10

COMPASS_PULL  = 3.0
COMPASS_DISC  = 2      # tile radius — estimate is "seen" if we see within this of it



def _build_reward(viewcone):
    """Per-cell intrinsic reward + visibility mask."""
    R = np.zeros((VC_ROWS, VC_COLS), dtype=np.float32)
    visible = np.zeros((VC_ROWS, VC_COLS), dtype=bool)

    for r in range(VC_ROWS):
        for c in range(VC_COLS):
            if viewcone[r, c, VISIBLE] == 0:
                continue
            visible[r, c] = True

            for ch, w in REWARDS.items():
                if viewcone[r, c, ch] > 0:
                    R[r, c] += w

            # destructible wall hint
            for dw in (DESTR_WALL_RIGHT, DESTR_WALL_DOWN, DESTR_WALL_LEFT, DESTR_WALL_UP):
                if viewcone[r, c, dw] > 0:
                    R[r, c] += DESTR_BONUS
                    break

            # urgency: imminent bomb = extra penalty
            if viewcone[r, c, ENEMY_BOMB] > 0:
                timer = viewcone[r, c, ENEMY_BOMB_TIMER]
                if timer <= 1:
                    R[r, c] -= 60.0
            if viewcone[r, c, ALLY_BOMB] > 0:
                timer = viewcone[r, c, ALLY_BOMB_TIMER]
                if timer <= 1:
                    R[r, c] -= 40.0

    # ── Blast projection: spread enemy bomb danger to actual blast cells ──
    BLAST_RADIUS = 2
    for r in range(VC_ROWS):
        for c in range(VC_COLS):
            if not visible[r, c] or viewcone[r, c, ENEMY_BOMB] == 0:
                continue
            timer = viewcone[r, c, ENEMY_BOMB_TIMER]
            urgency = 2.0 if timer <= 1 else 1.0
            base_penalty = -50.0 * urgency
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                for dist in range(1, BLAST_RADIUS + 1):
                    br, bc = r + dr * dist, c + dc * dist
                    if not (0 <= br < VC_ROWS and 0 <= bc < VC_COLS):
                        break
                    if not visible[br, bc]:
                        break
                    R[br, bc] += base_penalty / dist

    return R, visible


def _blocked(viewcone, r, c, dr, dc):
    """True if moving from (r,c) by (dr,dc) crosses a wall."""
    if dr == 1:  return viewcone[r, c, WALL_DOWN] > 0
    if dr == -1: return viewcone[r, c, WALL_UP] > 0
    if dc == 1:  return viewcone[r, c, WALL_RIGHT] > 0
    if dc == -1: return viewcone[r, c, WALL_LEFT] > 0
    return True


def _value_iterate(R, visible, viewcone, sweeps=SWEEPS, gamma=GAMMA):
    """V[r,c] = R[r,c] + γ · max V[passable neighbours]."""
    V = R.copy()
    for _ in range(sweeps):
        V_new = R.copy()
        for r in range(VC_ROWS):
            for c in range(VC_COLS):
                if not visible[r, c]:
                    continue
                best = 0.0
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < VC_ROWS and 0 <= nc < VC_COLS):
                        continue
                    if not visible[nr, nc]:
                        continue
                    # NOTE: skipping wall block for propagation — see if it helps
                    if V[nr, nc] > best:
                        best = V[nr, nc]
                V_new[r, c] = R[r, c] + gamma * best
        V = V_new
    return V


def _estimate_enemy_bases(base_location, grid_size=16, num_teams=6):
    """Equal-angular spread: infer enemy base positions from our base location."""
    cx = cy = (grid_size - 1) / 2.0
    spawn_r = 0.38 * grid_size
    bx, by = base_location
    phase = math.atan2(by - cy, bx - cx)
    estimates = []
    for k in range(1, num_teams):
        theta = phase + 2.0 * math.pi * k / num_teams
        ex = int(np.clip(round(cx + spawn_r * math.cos(theta)), 0, grid_size - 1))
        ey = int(np.clip(round(cy + spawn_r * math.sin(theta)), 0, grid_size - 1))
        estimates.append((ex, ey))
    return estimates


class AEManager:

    def __init__(self):
        self.last_enemy_base_dir = None
        self.last_action = None
        self.start_location = None
        self.estimated_bases = None       # computed on first call from base_location
        self.discovered_estimates = set() # indices of estimates we've verified

    # actions that exactly reverse each other
    REVERSE = {0: 1, 1: 0, 2: 3, 3: 2}  # FORWARD↔BACKWARD, LEFT↔RIGHT
    ANTI_REVERSAL = 3.0

    def ae(self, observation: dict[str, int | list[int]]) -> int:
        viewcone = np.array(observation["agent_viewcone"])
        action_mask = np.array(observation["action_mask"])
        team_bombs = observation["team_bombs"]
        step = observation["step"]
        location = tuple(observation["location"])
        direction = int(observation["direction"])

        def can(action):
            return bool(action_mask[action])

        base_location = tuple(int(x) for x in observation["base_location"])

        if self.start_location is None:
            self.start_location = location
        if self.estimated_bases is None:
            self.estimated_bases = _estimate_enemy_bases(base_location)

        # 1. Build reward + propagate
        R, visible = _build_reward(viewcone)

        # 1a. Bomb-starved: boost resource tiles dynamically
        if team_bombs <= 1:
            boost = 15.0 if team_bombs == 0 else 6.0
            for vr in range(VC_ROWS):
                for vc in range(VC_COLS):
                    if visible[vr, vc] and viewcone[vr, vc, TILE_RESOURCE] > 0:
                        R[vr, vc] += boost

        # 1b. Spawn-escape: penalize starting tile if visible, for first 10 steps
        if step < START_PENALTY_STEPS:
            sx, sy = self.start_location
            for vr in range(VC_ROWS):
                for vc in range(VC_COLS):
                    if not visible[vr, vc]:
                        continue
                    gx, gy = _view_to_world(location, direction,
                                            vr - AGENT_ROW, vc - AGENT_COL)
                    if (gx, gy) == (sx, sy):
                        R[vr, vc] += START_PENALTY

        # 1c. Compass: pour reward toward nearest unvisited estimated enemy base
        ax, ay = location
        # Mark estimates discovered when we can see their vicinity
        for i, (ex, ey) in enumerate(self.estimated_bases):
            if i in self.discovered_estimates:
                continue
            for vr in range(VC_ROWS):
                for vc in range(VC_COLS):
                    if not visible[vr, vc]:
                        continue
                    gx, gy = _view_to_world(location, direction,
                                            vr - AGENT_ROW, vc - AGENT_COL)
                    if abs(gx - ex) <= COMPASS_DISC and abs(gy - ey) <= COMPASS_DISC:
                        self.discovered_estimates.add(i)
                        break
                if i in self.discovered_estimates:
                    break
        # Pull toward nearest active estimate only
        active = [(i, ex, ey) for i, (ex, ey) in enumerate(self.estimated_bases)
                  if i not in self.discovered_estimates]
        if active:
            i, ex, ey = min(active, key=lambda t: abs(t[1]-ax) + abs(t[2]-ay))
            ddx, ddy = ex - ax, ey - ay
            if direction == 0:   tdr, tdc = ddx,  ddy
            elif direction == 1: tdr, tdc = ddy, -ddx
            elif direction == 2: tdr, tdc = -ddx, -ddy
            else:                tdr, tdc = -ddy,  ddx
            norm = math.sqrt(tdr ** 2 + tdc ** 2)
            if norm >= 0.5:
                fw = abs(tdr) / norm
                rt = abs(tdc) / norm
                edge_r = VC_ROWS - 1 if tdr >= 0 else 0
                for vc in range(VC_COLS):
                    if visible[edge_r, vc]:
                        R[edge_r, vc] += COMPASS_PULL * fw
                if abs(tdc) > 0.1:
                    edge_c = VC_COLS - 1 if tdc > 0 else 0
                    for vr in range(VC_ROWS):
                        if visible[vr, edge_c]:
                            R[vr, edge_c] += COMPASS_PULL * rt

        V = _value_iterate(R, visible, viewcone)

        # 2. Remember last enemy base direction (for epsilon nudge)
        for r in range(VC_ROWS):
            for c in range(VC_COLS):
                if visible[r, c] and viewcone[r, c, ENEMY_BASE] > 0:
                    self.last_enemy_base_dir = (r - AGENT_ROW, c - AGENT_COL)

        # 3. Bomb adjacent enemy/base OR if standing ON one.
        #    Bombs damage their own tile + all in-radius tiles (dynamics.py:602).
        #    Same-team filter in dynamics.py:679 means own bombs can't damage us.
        for dr, dc in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = AGENT_ROW + dr, AGENT_COL + dc
            if 0 <= nr < VC_ROWS and 0 <= nc < VC_COLS and visible[nr, nc]:
                if viewcone[nr, nc, ENEMY_BASE] > 0 or viewcone[nr, nc, ENEMY_AGENT] > 0:
                    if team_bombs > 0 and can(PLACE_BOMB):
                        return PLACE_BOMB

        # 4. Epsilon exploration — boosted in walled-in early-game spawns
        wall_count, _ = _wall_counts(viewcone)
        if random.random() < dynamic_epsilon(step, wall_count):
            if self.last_enemy_base_dir is not None:
                dr, dc = self.last_enemy_base_dir
                if dr > 0 and can(FORWARD):
                    return FORWARD
                if dr < 0 and can(BACKWARD):
                    return BACKWARD
                if dc > 0 and can(RIGHT):
                    return RIGHT
                if dc < 0 and can(LEFT):
                    return LEFT
            else:
                legal = [a for a in range(6) if can(a) and a != STAY]
                if legal:
                    return random.choice(legal)

        # 5. Pick best neighbour by V — all 4 directions
        # action_mask already guarantees the move is legal — no extra wall check
        candidates = []
        if can(FORWARD) and AGENT_ROW + 1 < VC_ROWS and visible[AGENT_ROW + 1, AGENT_COL]:
            candidates.append((float(V[AGENT_ROW + 1, AGENT_COL]), FORWARD))
        if can(BACKWARD) and AGENT_ROW - 1 >= 0 and visible[AGENT_ROW - 1, AGENT_COL]:
            candidates.append((float(V[AGENT_ROW - 1, AGENT_COL]), BACKWARD))
        if can(RIGHT) and AGENT_COL + 1 < VC_COLS and visible[AGENT_ROW, AGENT_COL + 1]:
            candidates.append((float(V[AGENT_ROW, AGENT_COL + 1]), RIGHT))
        if can(LEFT) and AGENT_COL - 1 >= 0 and visible[AGENT_ROW, AGENT_COL - 1]:
            candidates.append((float(V[AGENT_ROW, AGENT_COL - 1]), LEFT))

        if candidates:
            # Penalize reversing last action to break FORWARD↔BACKWARD oscillation.
            # Small enough that fleeing a bomb (-80) still wins, large enough
            # to break ties on equal-value cells.
            reverse_of_last = self.REVERSE.get(self.last_action)
            scored = [
                (v - self.ANTI_REVERSAL if a == reverse_of_last else v, a)
                for v, a in candidates
            ]
            best_v = max(v for v, _ in scored)
            tied = [a for v, a in scored if v == best_v]
            chosen = tied[0]
            self.last_action = chosen
            return chosen

        # 6. Fallback
        for a in (FORWARD, RIGHT, LEFT, BACKWARD):
            if can(a):
                self.last_action = a
                return a
        self.last_action = STAY
        return STAY
