"""curriculum_controller.py — Curriculum auto-advance controller.

Manages the on-disk curriculum state consumed by the dashboard and by the
autonomous training pipeline.  Advancement is gated on BOTH ``pc_success``
(the training metric reported by the policy trainer) and ``task_success``
(the RLVR-verified success rate from the sim evaluator).  Requiring the
second gate prevents a policy that game-plays the training metric from
being promoted before it demonstrably solves the task.

On-disk contract (matches ``lerobot_isaac_dashboard.loaders.curriculum``)
--------------------------------------------------------------------------
``outputs/curriculum_stage.json`` — current snapshot::

    {
        "stage":          str,   # e.g. "2"
        "pc_success":     float,
        "task_success":   float,
        "updated":        str    # ISO-8601 UTC
    }

``outputs/curriculum_history.jsonl`` — one record appended per advance::

    {
        "ts":                str,   # ISO-8601 UTC
        "stage":             str,   # NEW stage after advance
        "advancement_reason":str,
        "task_config_diff":  dict   # {"LEROBOT_ISAAC_STAGE": str(new_stage)}
    }

Usage (from the orchestrator or a CLI script)::

    from lerobot_isaac_autoresearch.curriculum_controller import advance

    result = advance(
        outputs_dir="outputs",
        pc_success=0.87,
        task_success=0.86,
    )
    # result == {"advanced": True, "stage": 3, "reason": "..."}
    if result["advanced"]:
        env_val = stage_env_value(result["stage"])
        # set LEROBOT_ISAAC_STAGE=env_val in the next training subprocess
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Per-stage minimum combined threshold (pc_success AND task_success must both
#: meet or exceed this value before the stage advances).
STAGE_THRESHOLDS: dict[int, float] = {2: 0.85, 3: 0.80, 4: 0.75}

#: Highest valid stage (stages 5/6 are stubs and out of scope).
MAX_STAGE: int = 4

#: Lowest valid stage.
MIN_STAGE: int = 2

# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------


def decide_advance(
    stage: int,
    pc_success: float,
    task_success: float,
    thresholds: dict[int, float] = STAGE_THRESHOLDS,
) -> bool:
    """Decide whether the curriculum should advance from *stage*.

    The advance rule requires ALL three conditions to hold:

    1. *stage* is below ``MAX_STAGE`` — there is a next stage to advance to.
    2. *pc_success* meets or exceeds the per-stage threshold — the training
       metric (policy-checkpoint success proxy) is sufficiently high.
    3. **task_success** meets or exceeds the same per-stage threshold — the
       RLVR-verified evaluation success rate confirms the policy actually
       solves the task.  This is the load-bearing gate: it prevents a policy
       that game-plays the training metric from being promoted prematurely.

    Parameters
    ----------
    stage:
        Current stage integer (2, 3, or 4).
    pc_success:
        Policy-checkpoint success rate reported by the training run.
    task_success:
        Verified task-success rate from the sim evaluator (RLVR signal).
    thresholds:
        Per-stage threshold mapping.  Defaults to ``STAGE_THRESHOLDS``.

    Returns
    -------
    bool
        ``True`` iff the curriculum should advance to ``stage + 1``.
    """
    if stage >= MAX_STAGE:
        return False
    threshold = thresholds.get(stage, 1.0)
    return pc_success >= threshold and task_success >= threshold


# ---------------------------------------------------------------------------
# State I/O
# ---------------------------------------------------------------------------


def load_state(outputs_dir: str | Path = "outputs") -> dict[str, Any]:
    """Read the current curriculum stage from disk.

    Parameters
    ----------
    outputs_dir:
        Directory where ``curriculum_stage.json`` lives.

    Returns
    -------
    dict
        Parsed ``curriculum_stage.json``, or ``{"stage": str(MIN_STAGE)}``
        when the file is absent or unreadable.  The ``stage`` key is always
        a **string** to match the dashboard contract.
    """
    path = Path(outputs_dir) / "curriculum_stage.json"
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        if "stage" not in data:
            return {"stage": str(MIN_STAGE)}
        return data
    except (OSError, json.JSONDecodeError):
        return {"stage": str(MIN_STAGE)}


def current_stage_int(outputs_dir: str | Path = "outputs") -> int:
    """Return the current stage as an integer.

    Reads ``outputs/curriculum_stage.json`` and coerces the ``stage`` value
    to ``int``.  Returns ``MIN_STAGE`` when the file is absent or the value
    is not a valid integer.

    Parameters
    ----------
    outputs_dir:
        Directory where ``curriculum_stage.json`` lives.
    """
    state = load_state(outputs_dir)
    try:
        return int(state.get("stage", MIN_STAGE))
    except (ValueError, TypeError):
        return MIN_STAGE


# ---------------------------------------------------------------------------
# Advance
# ---------------------------------------------------------------------------


def advance(
    outputs_dir: str | Path,
    pc_success: float,
    task_success: float,
    reason: str | None = None,
) -> dict[str, Any]:
    """Attempt to advance the curriculum stage.

    Reads the current stage, evaluates ``decide_advance``, and — when the
    advance is warranted — atomically writes:

    * ``curriculum_stage.json`` (overwritten with the new stage snapshot via
      ``os.replace`` on a same-directory temp file, so the rename is atomic
      and a crash mid-write cannot leave a truncated file).
    * ``curriculum_history.jsonl`` (one record appended; a torn single-line
      append is acceptable and self-evident, so plain append-mode is used).

    The history record matches the schema consumed by
    ``lerobot_isaac_dashboard.loaders.curriculum.load_curriculum`` exactly.

    Parameters
    ----------
    outputs_dir:
        Workspace ``outputs/`` directory (created if missing).
    pc_success:
        Policy-checkpoint success rate for the current run.
    task_success:
        Verified task success rate from the sim evaluator.
    reason:
        Optional human-readable explanation.  When ``None``, an automatic
        reason string that names both metrics and the threshold is generated.

    Returns
    -------
    dict
        ``{"advanced": bool, "stage": int, "reason": str}``

        * ``advanced`` — whether the stage was bumped.
        * ``stage`` — the stage value **after** the call (new if advanced,
          unchanged otherwise).
        * ``reason`` — the advancement reason string (or a no-advance note).
    """
    outputs_path = Path(outputs_dir)
    outputs_path.mkdir(parents=True, exist_ok=True)

    current = current_stage_int(outputs_dir)
    threshold = STAGE_THRESHOLDS.get(current, 1.0)

    if not decide_advance(current, pc_success, task_success):
        no_advance_reason = (
            f"No advance from stage {current}: "
            f"pc_success={pc_success:.3f}, task_success={task_success:.3f} "
            f"(threshold={threshold:.2f})"
        )
        return {"advanced": False, "stage": current, "reason": no_advance_reason}

    new_stage = current + 1
    ts = datetime.now(timezone.utc).isoformat()

    if reason is None:
        reason = (
            f"Auto-advance stage {current}→{new_stage}: "
            f"pc_success={pc_success:.3f} >= {threshold:.2f} AND "
            f"task_success={task_success:.3f} >= {threshold:.2f}"
        )

    # Atomically overwrite curriculum_stage.json using a same-directory temp
    # file + os.replace (POSIX rename — atomic, overwrites destination).
    # This prevents a crash mid-write from leaving a truncated/zero-byte file
    # that load_state would silently interpret as a reset to MIN_STAGE.
    stage_snapshot: dict[str, Any] = {
        "stage": str(new_stage),
        "pc_success": pc_success,
        "task_success": task_success,
        "updated": ts,
    }
    stage_path = outputs_path / "curriculum_stage.json"
    tmp_path = stage_path.with_name(stage_path.name + ".tmp")
    tmp_path.write_text(json.dumps(stage_snapshot, indent=2), encoding="utf-8")
    os.replace(tmp_path, stage_path)

    # Append one record to curriculum_history.jsonl.
    history_record: dict[str, Any] = {
        "ts": ts,
        "stage": str(new_stage),
        "advancement_reason": reason,
        "task_config_diff": {"LEROBOT_ISAAC_STAGE": str(new_stage)},
    }
    history_path = outputs_path / "curriculum_history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_record) + "\n")

    return {"advanced": True, "stage": new_stage, "reason": reason}


# ---------------------------------------------------------------------------
# Env-var helper
# ---------------------------------------------------------------------------


def stage_env_value(stage: int) -> str:
    """Return the string value to set for ``LEROBOT_ISAAC_STAGE``.

    Parameters
    ----------
    stage:
        Stage integer (2, 3, or 4).

    Returns
    -------
    str
        ``str(stage)`` — the value to pass to the next training subprocess
        so advancement is reflected without manual edits.
    """
    return str(stage)
