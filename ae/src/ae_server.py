"""Configurable AE server.

Default mode is the 10M LSTM RL policy submission. The same entrypoint can also
serve heuristic personalities for leaderboard A/B submissions by changing
`submission_profile.py` (or the env-var overrides used by the queue script).

Architecture: RecurrentPPO with MlpLstmPolicy, lstm_hidden=64, net_arch=[128].
Obs: 891-float vector (viewcone + step + direction + bombs + loc + base + mask)
     matching til-26-ae/train/bomberman_gym_lstm.py:_flat_obs exactly.

The LSTM hidden state and episode_starts flag are maintained across /ae calls
within a round and reset on /reset (or when an instance arrives with step==0).

To roll back to the rule-based 0.441 heuristic submission, restore
ae_server.py from ae_server_heuristic.py.
"""

import os
import numpy as np
from fastapi import FastAPI, Request
from sb3_contrib import RecurrentPPO
from ae_heuristic_profiles import build_manager
from submission_profile import (
    HEURISTIC_PROFILE as DEFAULT_HEURISTIC_PROFILE,
    POLICY_PATH as DEFAULT_POLICY_PATH,
    SUBMISSION_MODE as DEFAULT_SUBMISSION_MODE,
)

SUBMISSION_MODE = os.environ.get("AE_SUBMISSION_MODE", DEFAULT_SUBMISSION_MODE).strip().lower()
HEURISTIC_PROFILE = os.environ.get("AE_HEURISTIC_PROFILE", DEFAULT_HEURISTIC_PROFILE).strip().lower()
POLICY_PATH = os.environ.get("POLICY_PATH", DEFAULT_POLICY_PATH)
N_ACTIONS = 6
STAY = 4

app = FastAPI()

# Per-game LSTM state (reset on /reset or step==0)
_lstm_states = None
_episode_starts = np.ones((1,), dtype=bool)
_heuristic_manager = None


def _load_runtime():
    global _heuristic_manager
    if SUBMISSION_MODE == "heuristic":
        print(f"[ae_server] Loading heuristic profile '{HEURISTIC_PROFILE}'...", flush=True)
        _heuristic_manager = build_manager(HEURISTIC_PROFILE)
        return None

    print(f"[ae_server] Loading LSTM policy from {POLICY_PATH}...", flush=True)
    policy = RecurrentPPO.load(POLICY_PATH, device="cpu")
    print(f"[ae_server] Loaded. obs_dim={policy.observation_space.shape}", flush=True)
    return policy


model = _load_runtime()


def _flat_obs(obs: dict) -> np.ndarray:
    """Build 891-dim vector — must match bomberman_gym_lstm._flat_obs exactly."""
    vc = np.array(obs["agent_viewcone"], dtype=np.float32).flatten()
    step = np.array([obs["step"] / 200.0], dtype=np.float32)
    d = int(obs["direction"])
    direction = np.zeros(4, dtype=np.float32)
    direction[d] = 1.0
    bombs = np.array([min(obs["team_bombs"], 20) / 20.0], dtype=np.float32)
    loc = np.array(obs["location"], dtype=np.float32) / 15.0
    base = np.array(obs["base_location"], dtype=np.float32) / 15.0
    mask = np.array(obs["action_mask"], dtype=np.float32)
    return np.concatenate([vc, step, direction, bombs, loc, base, mask])


def _snap_to_valid(action: int, mask) -> int:
    """If predicted action is masked-invalid, snap to first valid (or STAY)."""
    if 0 <= action < len(mask) and mask[action]:
        return action
    valid = [i for i, v in enumerate(mask) if v]
    return valid[0] if valid else STAY


def _reset_state():
    global _lstm_states, _episode_starts
    _lstm_states = None
    _episode_starts = np.ones((1,), dtype=bool)


@app.post("/ae")
async def ae(request: Request) -> dict[str, list[dict[str, int]]]:
    """Predict action for each observation. Maintains LSTM state across calls."""
    global _lstm_states, _episode_starts, _heuristic_manager

    input_json = await request.json()
    predictions = []

    for instance in input_json["instances"]:
        obs = instance["observation"]

        # Auto-reset at start of a new round if reset wasn't called externally
        if obs["step"] == 0:
            _reset_state()

        if SUBMISSION_MODE == "heuristic":
            action = _heuristic_manager.ae(obs)
        else:
            flat = _flat_obs(obs)
            action, _lstm_states = model.predict(
                flat[np.newaxis],
                state=_lstm_states,
                episode_start=_episode_starts,
                deterministic=True,
            )
            _episode_starts = np.zeros((1,), dtype=bool)
            action = int(action[0])

        action = _snap_to_valid(int(action), obs["action_mask"])
        predictions.append({"action": action})

    return {"predictions": predictions}


@app.post("/reset")
async def reset(_: Request) -> None:
    """Reset LSTM state for a new round."""
    global _heuristic_manager
    _reset_state()
    if SUBMISSION_MODE == "heuristic":
        _heuristic_manager = build_manager(HEURISTIC_PROFILE)
        print(f"[ae_server] Heuristic profile reset: {HEURISTIC_PROFILE}", flush=True)
    else:
        print("[ae_server] LSTM state reset", flush=True)
    return


@app.get("/health")
def health() -> dict[str, str]:
    return {"message": "health ok"}
