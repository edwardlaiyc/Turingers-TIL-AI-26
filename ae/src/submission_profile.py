"""Sanitized public default profile for ae_server.py.

The private competition repo served a RecurrentPPO checkpoint from /workspace.
Model checkpoint files are intentionally omitted from this public showcase export,
so the default is set to the heuristic profile.
"""

SUBMISSION_MODE = "heuristic"
HEURISTIC_PROFILE = "canonical"
POLICY_PATH = "/workspace/policy_435.zip"
