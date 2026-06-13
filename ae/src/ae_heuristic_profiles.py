"""Training and submission-time heuristic personality variants.

These profiles intentionally share the same AEManager base logic while changing
high-level priorities enough to produce materially different opponent behavior.
They are used for:
  1. local benchmarking of "how different is this policy family?"
  2. leaderboard submissions of heuristic-only personalities
  3. future training-opponent experiments
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

import ae_manager as base
from ae_manager import (
    AEManager,
    AGENT_COL,
    AGENT_ROW,
    ALLY_BOMB,
    ALLY_BOMB_TIMER,
    BACKWARD,
    ENEMY_AGENT,
    ENEMY_BASE,
    ENEMY_BOMB,
    ENEMY_BOMB_TIMER,
    FORWARD,
    LEFT,
    PLACE_BOMB,
    RIGHT,
    STAY,
    TILE_MISSION,
    TILE_RECON,
    TILE_RESOURCE,
    VC_COLS,
    VC_ROWS,
    VISIBLE,
    _view_to_world,
)


@dataclass(frozen=True)
class PersonalitySpec:
    name: str
    rewards: dict[int, float]
    module_overrides: dict[str, float | int]
    phase_fn: Callable[[int], dict[int, float]] | None = None
    wall_bombing: bool = False
    enemy_chase: bool = False
    late_base_step: int | None = None


def _can(action_mask, action: int) -> bool:
    return bool(action_mask[action])


def _adjacent_destructible_wall(viewcone: np.ndarray) -> bool:
    for row, col in (
        (AGENT_ROW, AGENT_COL),
        (AGENT_ROW + 1, AGENT_COL),
        (AGENT_ROW - 1, AGENT_COL),
        (AGENT_ROW, AGENT_COL + 1),
        (AGENT_ROW, AGENT_COL - 1),
    ):
        if not (0 <= row < VC_ROWS and 0 <= col < VC_COLS):
            continue
        if viewcone[row, col, VISIBLE] == 0:
            continue
        if any(viewcone[row, col, channel] > 0 for channel in (13, 14, 15, 16)):
            return True
    return False


def _nearest_visible_enemy(viewcone: np.ndarray) -> tuple[int, int] | None:
    target = None
    best_dist = None
    for row in range(VC_ROWS):
        for col in range(VC_COLS):
            if viewcone[row, col, VISIBLE] == 0 or viewcone[row, col, ENEMY_AGENT] == 0:
                continue
            dist = abs(row - AGENT_ROW) + abs(col - AGENT_COL)
            if best_dist is None or dist < best_dist:
                best_dist = dist
                target = (row, col)
    return target


def _chase_visible_enemy(observation: dict) -> int | None:
    viewcone = np.array(observation["agent_viewcone"])
    action_mask = np.array(observation["action_mask"])
    target = _nearest_visible_enemy(viewcone)
    if target is None:
        return None

    row, col = target
    vertical = FORWARD if row > AGENT_ROW else BACKWARD if row < AGENT_ROW else None
    horizontal = RIGHT if col > AGENT_COL else LEFT if col < AGENT_COL else None
    for action in (vertical, horizontal):
        if action is not None and _can(action_mask, action):
            return action
    return None


def _bomb_is_imminent(viewcone: np.ndarray) -> bool:
    for row in range(VC_ROWS):
        for col in range(VC_COLS):
            if viewcone[row, col, VISIBLE] == 0:
                continue
            if viewcone[row, col, ENEMY_BOMB] > 0 and viewcone[row, col, ENEMY_BOMB_TIMER] <= 1:
                return True
            if viewcone[row, col, ALLY_BOMB] > 0 and viewcone[row, col, ALLY_BOMB_TIMER] <= 1:
                return True
    return False


def _blitz_commander_rewards(step: int) -> dict[int, float]:
    """Ultra-aggressive early base rush, then balanced mid/late game."""
    if step < 50:
        return {
            ENEMY_BASE: 200.0,
            ENEMY_AGENT: 5.0,
            TILE_MISSION: 4.0,
            TILE_RESOURCE: 3.0,
            TILE_RECON: 2.0,
            ENEMY_BOMB: -40.0,
            ALLY_BOMB: -20.0,
        }
    if step < 120:
        return {
            ENEMY_BASE: 110.0,
            ENEMY_AGENT: 12.0,
            TILE_MISSION: 8.0,
            TILE_RESOURCE: 7.0,
            TILE_RECON: 3.0,
            ENEMY_BOMB: -50.0,
            ALLY_BOMB: -25.0,
        }
    return {
        ENEMY_BASE: 85.0,
        ENEMY_AGENT: 10.0,
        TILE_MISSION: 9.0,
        TILE_RESOURCE: 8.0,
        TILE_RECON: 4.0,
        ENEMY_BOMB: -55.0,
        ALLY_BOMB: -28.0,
    }


def _phase_raider_rewards(step: int) -> dict[int, float]:
    if step < 70:
        return {
            ENEMY_BASE: 35.0,
            ENEMY_AGENT: 4.0,
            TILE_MISSION: 24.0,
            TILE_RESOURCE: 20.0,
            TILE_RECON: 10.0,
            ENEMY_BOMB: -90.0,
            ALLY_BOMB: -45.0,
        }
    if step < 140:
        return {
            ENEMY_BASE: 70.0,
            ENEMY_AGENT: 15.0,
            TILE_MISSION: 10.0,
            TILE_RESOURCE: 9.0,
            TILE_RECON: 5.0,
            ENEMY_BOMB: -45.0,
            ALLY_BOMB: -20.0,
        }
    return {
        ENEMY_BASE: 130.0,
        ENEMY_AGENT: 8.0,
        TILE_MISSION: 4.0,
        TILE_RESOURCE: 4.0,
        TILE_RECON: 2.0,
        ENEMY_BOMB: -60.0,
        ALLY_BOMB: -30.0,
    }


PERSONALITY_SPECS: dict[str, PersonalitySpec] = {
    "blitz_commander": PersonalitySpec(
        name="blitz_commander",
        rewards=_blitz_commander_rewards(0),
        module_overrides={"COMPASS_PULL": 12.0, "SWEEPS": 32, "ANTI_REVERSAL": 1.2},
        phase_fn=_blitz_commander_rewards,
        wall_bombing=True,
    ),
    "evasive_striker": PersonalitySpec(
        name="evasive_striker",
        rewards={
            ENEMY_BASE: 115.0,
            ENEMY_AGENT: 5.0,
            TILE_MISSION: 12.0,
            TILE_RESOURCE: 10.0,
            TILE_RECON: 6.0,
            ENEMY_BOMB: -150.0,
            ALLY_BOMB: -80.0,
        },
        module_overrides={"COMPASS_PULL": 6.0, "SWEEPS": 28, "ANTI_REVERSAL": 0.6},
        late_base_step=110,
    ),
    "canonical": PersonalitySpec(
        name="canonical",
        rewards=base.REWARDS.copy(),
        module_overrides={},
    ),
    "siege_engineer": PersonalitySpec(
        name="siege_engineer",
        rewards={
            ENEMY_BASE: 145.0,
            ENEMY_AGENT: 3.0,
            TILE_MISSION: 8.0,
            TILE_RESOURCE: 6.0,
            TILE_RECON: 4.0,
            ENEMY_BOMB: -55.0,
            ALLY_BOMB: -25.0,
        },
        module_overrides={"COMPASS_PULL": 8.5, "SWEEPS": 30, "ANTI_REVERSAL": 1.0},
        wall_bombing=True,
    ),
    "duelist_ambusher": PersonalitySpec(
        name="duelist_ambusher",
        rewards={
            ENEMY_BASE: 55.0,
            ENEMY_AGENT: 18.0,
            TILE_MISSION: 7.0,
            TILE_RESOURCE: 7.0,
            TILE_RECON: 4.0,
            ENEMY_BOMB: -25.0,
            ALLY_BOMB: -15.0,
        },
        module_overrides={"COMPASS_PULL": 4.0, "SWEEPS": 24, "ANTI_REVERSAL": 0.5},
        enemy_chase=True,
    ),
    "nomad_forager": PersonalitySpec(
        name="nomad_forager",
        rewards={
            ENEMY_BASE: 45.0,
            ENEMY_AGENT: 5.0,
            TILE_MISSION: 32.0,
            TILE_RESOURCE: 26.0,
            TILE_RECON: 12.0,
            ENEMY_BOMB: -110.0,
            ALLY_BOMB: -60.0,
        },
        module_overrides={"COMPASS_PULL": 1.0, "SWEEPS": 26, "START_PENALTY": -40.0},
        late_base_step=135,
    ),
    "phase_raider": PersonalitySpec(
        name="phase_raider",
        rewards=_phase_raider_rewards(0),
        module_overrides={"COMPASS_PULL": 3.5, "SWEEPS": 26, "ANTI_REVERSAL": 0.8},
        phase_fn=_phase_raider_rewards,
        enemy_chase=True,
        wall_bombing=True,
    ),
}


class ProfiledAEManager(AEManager):
    spec: PersonalitySpec = PERSONALITY_SPECS["canonical"]

    def _effective_rewards(self, step: int) -> dict[int, float]:
        if self.spec.phase_fn is not None:
            return self.spec.phase_fn(step)
        return self.spec.rewards

    def _maybe_force_base_rush(self, observation: dict) -> int | None:
        if self.spec.late_base_step is None or observation["step"] < self.spec.late_base_step:
            return None

        direction = int(observation["direction"])
        location = tuple(observation["location"])
        base_location = tuple(int(value) for value in observation["base_location"])
        estimates = self.estimated_bases or base._estimate_enemy_bases(base_location)
        active = [
            (enemy_x, enemy_y)
            for index, (enemy_x, enemy_y) in enumerate(estimates)
            if index not in self.discovered_estimates
        ]
        if not active:
            return None

        enemy_x, enemy_y = min(active, key=lambda pair: abs(pair[0] - location[0]) + abs(pair[1] - location[1]))
        delta_x, delta_y = enemy_x - location[0], enemy_y - location[1]
        if direction == 0:
            target_row, target_col = delta_x, delta_y
        elif direction == 1:
            target_row, target_col = delta_y, -delta_x
        elif direction == 2:
            target_row, target_col = -delta_x, -delta_y
        else:
            target_row, target_col = -delta_y, delta_x

        action_mask = np.array(observation["action_mask"])
        if abs(target_row) >= abs(target_col):
            candidate = FORWARD if target_row > 0 else BACKWARD
            if _can(action_mask, candidate):
                return candidate
        candidate = RIGHT if target_col > 0 else LEFT
        if _can(action_mask, candidate):
            return candidate
        return None

    def _maybe_wall_bomb(self, observation: dict) -> int | None:
        if not self.spec.wall_bombing:
            return None
        if observation["team_bombs"] <= 1 or not _can(np.array(observation["action_mask"]), PLACE_BOMB):
            return None
        viewcone = np.array(observation["agent_viewcone"])
        if _bomb_is_imminent(viewcone):
            return None
        if _adjacent_destructible_wall(viewcone):
            return PLACE_BOMB
        return None

    def _maybe_enemy_chase(self, observation: dict) -> int | None:
        if not self.spec.enemy_chase:
            return None
        return _chase_visible_enemy(observation)

    def ae(self, observation: dict[str, int | list[int]]) -> int:
        import ae_manager as module

        step = int(observation["step"])
        rewards = self._effective_rewards(step)
        chase_action = self._maybe_enemy_chase(observation)
        wall_bomb_action = self._maybe_wall_bomb(observation)
        late_rush_action = self._maybe_force_base_rush(observation)

        original_rewards = module.REWARDS.copy()
        original_module_values: dict[str, float | int] = {}
        for key, value in self.spec.module_overrides.items():
            if hasattr(module, key):
                original_module_values[key] = getattr(module, key)
                setattr(module, key, value)

        module.REWARDS = rewards
        try:
            if wall_bomb_action is not None:
                self.last_action = wall_bomb_action
                return wall_bomb_action
            if chase_action is not None:
                self.last_action = chase_action
                return chase_action
            if late_rush_action is not None:
                self.last_action = late_rush_action
                return late_rush_action
            return super().ae(observation)
        finally:
            module.REWARDS = original_rewards
            for key, value in original_module_values.items():
                setattr(module, key, value)


def build_manager(profile: str) -> AEManager:
    normalized = profile.strip().lower()
    if normalized not in PERSONALITY_SPECS:
        valid = ", ".join(sorted(PERSONALITY_SPECS))
        raise ValueError(f"Unknown heuristic profile '{profile}'. Valid profiles: {valid}")

    spec = PERSONALITY_SPECS[normalized]
    if normalized == "canonical":
        return AEManager()

    class ConcreteProfileManager(ProfiledAEManager):
        pass

    ConcreteProfileManager.spec = spec
    ConcreteProfileManager.__name__ = f"{spec.name.title().replace('_', '')}Manager"
    return ConcreteProfileManager()


def list_profiles() -> list[str]:
    return sorted(PERSONALITY_SPECS)
