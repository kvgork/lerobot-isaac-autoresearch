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


# ---------------------------------------------------------------------------
# Distance-curriculum constants
# ---------------------------------------------------------------------------

#: Five die (OBJECT_X, OBJECT_Y) spawn-position steps for the carry-place
#: curriculum.  Each step moves the die closer to the bin along the approach
#: path.  Driven via ``LEROBOT_ISAAC_OBJECT_X`` / ``LEROBOT_ISAAC_OBJECT_Y``.
DISTANCE_LADDER: list[tuple[float, float]] = [
    (0.16, -0.10),
    (0.165, -0.06),
    (0.17, -0.02),
    (0.175, 0.02),
    (0.18, 0.05),
]

#: Fixed bin position — the place target (does not change across steps).
TARGET_POS: tuple[float, float] = (0.22, -0.13)

#: Minimum place-success rate (trailing-60 window) required to advance a step.
PLACE_SUCCESS_THRESHOLD: float = 0.50

#: Lowest valid distance-curriculum step index.
MIN_DISTANCE_STEP: int = 0

#: Highest valid distance-curriculum step index (= len(DISTANCE_LADDER) - 1).
MAX_DISTANCE_STEP: int = len(DISTANCE_LADDER) - 1  # 4

# ---------------------------------------------------------------------------
# Distance-curriculum decision logic
# ---------------------------------------------------------------------------


def decide_advance_distance(
    step_idx: int,
    place_success_rate: float,
    threshold: float = PLACE_SUCCESS_THRESHOLD,
) -> bool:
    """Decide whether the distance curriculum should advance from *step_idx*.

    Returns ``True`` iff both:

    1. ``step_idx < MAX_DISTANCE_STEP`` — there is a harder step to advance to.
    2. ``place_success_rate >= threshold`` — the agent meets the success bar.

    Mirrors the structure of :func:`decide_advance`.

    Parameters
    ----------
    step_idx:
        Current distance-curriculum step (0–4).
    place_success_rate:
        Trailing-60-episode place-success rate reported by the evaluator.
    threshold:
        Minimum success rate required to advance.  Defaults to
        ``PLACE_SUCCESS_THRESHOLD`` (0.50).
    """
    if step_idx >= MAX_DISTANCE_STEP:
        return False
    return place_success_rate >= threshold


# ---------------------------------------------------------------------------
# Distance-curriculum env-var helper
# ---------------------------------------------------------------------------


def distance_step_env_values(step_idx: int) -> dict[str, str]:
    """Return the env-var dict for a distance-curriculum step.

    Parameters
    ----------
    step_idx:
        Distance step index (0–``MAX_DISTANCE_STEP``).

    Returns
    -------
    dict
        ``{"LEROBOT_ISAAC_OBJECT_X": "<x>", "LEROBOT_ISAAC_OBJECT_Y": "<y>"}``
        where the coordinate strings are plain ``str(float)`` representations
        (no ``repr``-style trailing zeros or scientific notation for these
        values).

    Raises
    ------
    ValueError
        When *step_idx* is outside ``[MIN_DISTANCE_STEP, MAX_DISTANCE_STEP]``.
    """
    if not (MIN_DISTANCE_STEP <= step_idx <= MAX_DISTANCE_STEP):
        raise ValueError(
            f"step_idx {step_idx!r} is out of range "
            f"[{MIN_DISTANCE_STEP}, {MAX_DISTANCE_STEP}]"
        )
    x, y = DISTANCE_LADDER[step_idx]
    return {
        "LEROBOT_ISAAC_OBJECT_X": str(x),
        "LEROBOT_ISAAC_OBJECT_Y": str(y),
    }


# ---------------------------------------------------------------------------
# Distance-curriculum state I/O
# ---------------------------------------------------------------------------


def load_distance_step(outputs_dir: str | Path = "outputs") -> int:
    """Read the current distance-curriculum step from disk.

    Reads ``outputs/curriculum_distance.json``.  Returns ``MIN_DISTANCE_STEP``
    when the file is absent, unreadable, or does not contain a valid ``step``
    integer — mirroring :func:`current_stage_int`'s try/except pattern.

    Parameters
    ----------
    outputs_dir:
        Directory where ``curriculum_distance.json`` lives.
    """
    path = Path(outputs_dir) / "curriculum_distance.json"
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        return int(data["step"])
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
        return MIN_DISTANCE_STEP


# ---------------------------------------------------------------------------
# Distance-curriculum advance
# ---------------------------------------------------------------------------


def advance_distance(
    outputs_dir: str | Path,
    place_success_rate: float,
    reason: str | None = None,
) -> dict[str, Any]:
    """Attempt to advance the distance-curriculum step.

    Reads the current step via :func:`load_distance_step`, evaluates
    :func:`decide_advance_distance`, and — when the advance is warranted —
    atomically writes:

    * ``curriculum_distance.json`` (overwritten via temp + ``os.replace``,
      same atomic pattern as :func:`advance`).
    * ``curriculum_distance_history.jsonl`` (one record appended).

    These files are SEPARATE from ``curriculum_stage.json`` and
    ``curriculum_history.jsonl`` so the DR-stage state is never disturbed.

    Parameters
    ----------
    outputs_dir:
        Workspace ``outputs/`` directory (created if missing).
    place_success_rate:
        Trailing-60-episode place-success rate from the evaluator.
    reason:
        Optional human-readable explanation.  Auto-generated when ``None``.

    Returns
    -------
    dict
        ``{"advanced": bool, "step": int, "object_xy": (x, y), "reason": str}``

        * ``advanced`` — whether the step was bumped.
        * ``step`` — the step value **after** the call.
        * ``object_xy`` — the ``(OBJECT_X, OBJECT_Y)`` tuple for the current step.
        * ``reason`` — the advancement reason string (or a no-advance note).
    """
    outputs_path = Path(outputs_dir)
    outputs_path.mkdir(parents=True, exist_ok=True)

    current = load_distance_step(outputs_dir)

    if not decide_advance_distance(current, place_success_rate):
        no_advance_reason = (
            f"No distance advance from step {current}: "
            f"place_success_rate={place_success_rate:.3f} "
            f"(threshold={PLACE_SUCCESS_THRESHOLD:.2f})"
        )
        return {
            "advanced": False,
            "step": current,
            "object_xy": DISTANCE_LADDER[current],
            "reason": no_advance_reason,
        }

    new_step = current + 1
    ts = datetime.now(timezone.utc).isoformat()
    x, y = DISTANCE_LADDER[new_step]

    if reason is None:
        reason = (
            f"Auto-advance distance step {current}→{new_step}: "
            f"place_success_rate={place_success_rate:.3f} "
            f">= {PLACE_SUCCESS_THRESHOLD:.2f}"
        )

    # Atomically overwrite curriculum_distance.json.
    distance_snapshot: dict[str, Any] = {
        "step": new_step,
        "object_x": x,
        "object_y": y,
        "place_success": place_success_rate,
        "updated": ts,
    }
    dist_path = outputs_path / "curriculum_distance.json"
    tmp_path = dist_path.with_name(dist_path.name + ".tmp")
    tmp_path.write_text(json.dumps(distance_snapshot, indent=2), encoding="utf-8")
    os.replace(tmp_path, dist_path)

    # Append one record to curriculum_distance_history.jsonl.
    history_record: dict[str, Any] = {
        "ts": ts,
        "step": new_step,
        "advancement_reason": reason,
        "task_config_diff": distance_step_env_values(new_step),
    }
    history_path = outputs_path / "curriculum_distance_history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(history_record) + "\n")

    return {
        "advanced": True,
        "step": new_step,
        "object_xy": DISTANCE_LADDER[new_step],
        "reason": reason,
    }
