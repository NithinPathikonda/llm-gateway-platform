"""Names shared by ``control/`` (starts eval runs) and ``worker/`` (carries them out)."""

from __future__ import annotations

EVAL_JOBS_STREAM = "eval_jobs"
EVAL_STREAM_MAXLEN = 1_000

# A run's status moves from queued to running, then to one of the finished states.
# "partial" means some answers are missing, and the run can be resumed to get them.
ACTIVE_STATUSES = ("queued", "running")
RESUMABLE_STATUSES = ("partial", "failed", "cancelled")
