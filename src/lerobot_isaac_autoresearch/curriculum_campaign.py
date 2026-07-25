"""curriculum_campaign.py — Autonomous distance-curriculum driver.

Chains DreamerV3 carry-place curriculum stages without manual env-var edits.

For each distance step (from the persisted checkpoint up to MAX_DISTANCE_STEP)
this driver:

1. Resolves the ``LEROBOT_ISAAC_OBJECT_X`` / ``LEROBOT_ISAAC_OBJECT_Y`` env
   values for the step via :func:`distance_step_env_values`.
2. Launches the DreamerV3 training subprocess
   (``scripts/_run_wm_isaac_overnight.sh``) with the step's object coordinates
   and a per-stage step budget, resuming from the prior stage's checkpoint.
   In ``--dry_run`` mode the command is printed without execution.
3. Derives ``place_success_rate`` for the finished stage from the run's own
   TensorBoard scalars: ``Game/ep_len_avg``.  Episodes that terminate early
   (``ep_len_avg < max_episode_steps``) are counted as successes — the sole
   reliable signal from sheeprl DreamerV3 runs (sim-eval only handles lerobot
   policies, not sheeprl checkpoints).
4. Calls :func:`advance_distance` with the derived rate, which persists state
   and decides whether to advance.
5. If advanced, chains the next stage by passing ``resume_from`` pointing to
   the latest checkpoint from the completed stage; otherwise stops.

Entry point::

    python -m lerobot_isaac_autoresearch.curriculum_campaign \\
        --dry_run \\
        --mock_place_success 0.6 \\
        --outputs_dir outputs/curriculum_campaign

CLI flags:

``--dry_run``
    Print the resolved per-stage train command and exercise the full advance
    loop using ``--mock_place_success`` instead of real TB reads.  No GPU
    or Isaac Lab required.

``--mock_place_success FLOAT``
    Success rate fed to :func:`advance_distance` in dry-run mode (default 0.6).
    Values >= 0.50 advance, < 0.50 stop.

``--outputs_dir PATH``
    Root outputs directory for curriculum state files and per-stage logs
    (default ``outputs``).

``--stage_steps INT``
    Training steps budget per distance stage (default 20000).

``--max_stages INT``
    Hard cap on the number of stages to attempt in this campaign run
    (default ``MAX_DISTANCE_STEP + 1 = 5``).

``--max_episode_steps INT``
    Episode step limit used to classify TB episodes as successes
    (ep_len_avg < this → early termination → counted as success).
    Matches ``MAX_EPISODE_STEPS`` in the overnight script (default 300).

``--tb_trailing_n INT``
    Number of trailing TB ``Game/ep_len_avg`` scalar entries used to compute
    place_success_rate (default 60).

``--workspace PATH``
    Workspace root containing ``scripts/`` and ``outputs/`` (default: auto-
    detected two levels above this file's installed location).
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from lerobot_isaac_autoresearch.curriculum_controller import (
    MAX_DISTANCE_STEP,
    advance_distance,
    distance_step_env_values,
    load_distance_step,
)

# ---------------------------------------------------------------------------
# Workspace auto-detection
# ---------------------------------------------------------------------------

_THIS_FILE = Path(__file__).resolve()
# Installed at  <workspace>/src/lerobot-isaac-autoresearch/src/lerobot_isaac_autoresearch/
# → parents[3] is <workspace>/src/lerobot-isaac-autoresearch
# → parents[4] is <workspace>/src
# → parents[5] is <workspace>
_DEFAULT_WORKSPACE = _THIS_FILE.parents[5]

# ---------------------------------------------------------------------------
# TensorBoard place-success derivation
# ---------------------------------------------------------------------------


def _derive_place_success_from_tb(
    run_dir: str | Path,
    max_episode_steps: int = 300,
    trailing_n: int = 60,
    tag: str = "Game/ep_len_avg",
) -> float:
    """Derive place-success rate from a sheeprl TensorBoard run directory.

    Reads the ``Game/ep_len_avg`` scalar from the most recent TensorBoard
    event file under *run_dir*/``version_0``.  Episodes with
    ``ep_len_avg < max_episode_steps`` terminated early via the place-
    termination signal and are counted as successes.

    Soft-import: ``tensorboard`` is imported inside this function so the
    module is importable on CPU without heavy deps.

    Parameters
    ----------
    run_dir:
        The sheeprl run directory that contains ``version_0/events.out.*``.
        Typically ``logs/runs/dreamer_v3/isaac_so101/<session>/``.
    max_episode_steps:
        Episode step ceiling.  Episodes ending before this are successes.
    trailing_n:
        Number of trailing scalar entries to average over.
    tag:
        TensorBoard scalar tag to read (default ``"Game/ep_len_avg"``).

    Returns
    -------
    float
        Fraction of trailing *trailing_n* entries with value < *max_episode_steps*.
        Returns 0.0 when the event file is absent or the tag is not logged.
    """
    try:
        from tensorboard.backend.event_processing import event_accumulator  # type: ignore
    except ImportError:
        print(
            "[campaign] WARNING: tensorboard not installed; cannot read TB scalars. "
            "Returning place_success=0.0",
            file=sys.stderr,
        )
        return 0.0

    version_dir = Path(run_dir) / "version_0"
    if not version_dir.is_dir():
        print(
            f"[campaign] WARNING: TB version_0 dir not found at {version_dir}; "
            "returning place_success=0.0",
            file=sys.stderr,
        )
        return 0.0

    try:
        ea = event_accumulator.EventAccumulator(
            str(version_dir),
            size_guidance={event_accumulator.SCALARS: 0},
        )
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        if tag not in tags:
            print(
                f"[campaign] WARNING: tag '{tag}' not in TB scalars {tags}; "
                "returning place_success=0.0",
                file=sys.stderr,
            )
            return 0.0
        scalars = ea.Scalars(tag)
        if not scalars:
            return 0.0
        window = scalars[-trailing_n:]
        n_success = sum(1 for s in window if s.value < max_episode_steps)
        return n_success / len(window)
    except Exception as exc:  # noqa: BLE001
        print(
            f"[campaign] WARNING: TB read failed ({exc!r}); returning place_success=0.0",
            file=sys.stderr,
        )
        return 0.0


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------


def _find_latest_checkpoint(outputs_dir: Path, stage_session: str) -> str | None:
    """Return the path to the latest sheeprl checkpoint for a stage session.

    Searches ``logs/runs/dreamer_v3/isaac_so101/<stage_session>/**/ckpt/``
    for ``*.pt`` files and returns the one with the highest step number
    (inferred from the filename).

    Returns ``None`` when no checkpoint is found.
    """
    # sheeprl checkpoints live under workspace logs/, not outputs_dir.
    # Walk up from outputs_dir to find the workspace root.
    workspace = outputs_dir.parent
    pattern = str(
        workspace / "logs" / "runs" / "dreamer_v3" / "isaac_so101" / stage_session / "**" / "*.pt"
    )
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        return None
    # Sort by mtime (most recent last) — sheeprl names checkpoints by step.
    candidates.sort(key=os.path.getmtime)
    return candidates[-1]


# ---------------------------------------------------------------------------
# TB run directory discovery
# ---------------------------------------------------------------------------


def _find_tb_run_dir(workspace: Path, session_id: str) -> Path | None:
    """Return the sheeprl TB run directory for *session_id*, or None."""
    pattern = str(
        workspace / "logs" / "runs" / "dreamer_v3" / "isaac_so101" / session_id
    )
    matches = glob.glob(pattern)
    if matches:
        return Path(matches[0])
    # Try wildcard — session_id might be a prefix.
    pattern_wild = str(
        workspace / "logs" / "runs" / "dreamer_v3" / "isaac_so101" / f"{session_id}*"
    )
    matches_wild = glob.glob(pattern_wild)
    if matches_wild:
        matches_wild.sort(key=os.path.getmtime, reverse=True)
        return Path(matches_wild[0])
    return None


# ---------------------------------------------------------------------------
# Train command builder
# ---------------------------------------------------------------------------


def _build_train_cmd(
    workspace: Path,
    step_idx: int,
    stage_steps: int,
    session_id: str,
    resume_from: str | None,
    extra_env: dict[str, str],
) -> list[str]:
    """Build the shell command list for one distance-curriculum stage.

    Delegates to ``scripts/_run_wm_isaac_overnight.sh`` with per-stage
    environment variables injected via the ``env`` prefix (passed as a
    ``env VAR=val ... bash script`` invocation so the subprocess inherits
    the full current environment plus the overrides).

    Parameters
    ----------
    workspace:
        Workspace root path.
    step_idx:
        Distance step index (0–MAX_DISTANCE_STEP).
    stage_steps:
        Training steps budget for this stage.
    session_id:
        Unique session ID for this stage (used for log routing).
    resume_from:
        Path to prior stage checkpoint, or None for fresh start.
    extra_env:
        Additional environment variable overrides (merged over the step vars).

    Returns
    -------
    list[str]
        Command list suitable for ``subprocess.run`` / ``subprocess.Popen``.
    """
    step_env = distance_step_env_values(step_idx)

    script = str(workspace / "scripts" / "_run_wm_isaac_overnight.sh")

    # Build env ... bash <script> invocation.
    cmd = ["env"]
    for k, v in step_env.items():
        cmd.append(f"{k}={v}")
    cmd.append(f"STEPS={stage_steps}")
    cmd.append(f"SESSION_ID={session_id}")
    if resume_from:
        # Pass as a Hydra override appended to EXTRA_HYDRA.
        cmd.append(f"EXTRA_HYDRA=checkpoint.resume_from={resume_from}")
    for k, v in extra_env.items():
        cmd.append(f"{k}={v}")
    cmd += ["bash", script]
    return cmd


# ---------------------------------------------------------------------------
# Main driver loop
# ---------------------------------------------------------------------------


def run_campaign(args: argparse.Namespace) -> int:
    """Execute the autonomous distance-curriculum campaign.

    Returns exit code: 0 on clean finish (all stages attempted or plateau),
    non-zero on unrecoverable error.
    """
    outputs_dir = Path(args.outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    workspace = Path(args.workspace)

    start_step = load_distance_step(outputs_dir)
    print(
        f"[campaign] Starting distance-curriculum campaign from step {start_step}."
    )
    print(
        f"[campaign] outputs_dir={outputs_dir} workspace={workspace} "
        f"stage_steps={args.stage_steps} max_stages={args.max_stages} "
        f"dry_run={args.dry_run}"
    )

    resume_from: str | None = None
    stages_run = 0

    for step_idx in range(start_step, MAX_DISTANCE_STEP + 1):
        if stages_run >= args.max_stages:
            print(
                f"[campaign] Reached max_stages={args.max_stages} budget. Stopping."
            )
            break

        env_vals = distance_step_env_values(step_idx)
        session_id = f"dist-step{step_idx}-{_ts_slug()}"

        print(
            f"\n[campaign] ── Stage {stages_run + 1}/{args.max_stages} "
            f"| distance step {step_idx}/{MAX_DISTANCE_STEP} "
            f"| OBJECT_X={env_vals['LEROBOT_ISAAC_OBJECT_X']} "
            f"OBJECT_Y={env_vals['LEROBOT_ISAAC_OBJECT_Y']} "
            f"| session={session_id}"
        )
        if resume_from:
            print(f"[campaign] resume_from={resume_from}")

        cmd = _build_train_cmd(
            workspace=workspace,
            step_idx=step_idx,
            stage_steps=args.stage_steps,
            session_id=session_id,
            resume_from=resume_from,
            extra_env={},
        )

        print("[campaign] Train command:\n  " + " ".join(cmd))

        if args.dry_run:
            # In dry-run: skip real training, use mock success rate.
            place_success_rate = args.mock_place_success
            print(
                f"[campaign] (dry_run) Skipping real train. "
                f"Using mock place_success_rate={place_success_rate:.3f}"
            )
            # Simulate a checkpoint path so resume_from chaining is testable.
            mock_ckpt = str(
                outputs_dir / f"mock_ckpt_step{step_idx}.pt"
            )
            stage_ckpt = mock_ckpt
        else:
            # Real training: launch subprocess, block until done.
            print("[campaign] Launching training subprocess ...")
            rc = subprocess.run(cmd, cwd=str(workspace)).returncode
            if rc != 0:
                print(
                    f"[campaign] ERROR: train subprocess exited with code {rc}. "
                    "Stopping campaign.",
                    file=sys.stderr,
                )
                return rc

            # Derive place_success_rate from TensorBoard.
            tb_run_dir = _find_tb_run_dir(workspace, session_id)
            if tb_run_dir is None:
                print(
                    f"[campaign] WARNING: no TB run dir found for session={session_id}; "
                    "treating as place_success=0.0"
                )
                place_success_rate = 0.0
            else:
                place_success_rate = _derive_place_success_from_tb(
                    run_dir=tb_run_dir,
                    max_episode_steps=args.max_episode_steps,
                    trailing_n=args.tb_trailing_n,
                )

            # Find latest checkpoint for resume chaining.
            stage_ckpt_path = _find_latest_checkpoint(outputs_dir, session_id)
            stage_ckpt = stage_ckpt_path or ""

        print(
            f"[campaign] Step {step_idx} finished — "
            f"place_success_rate={place_success_rate:.3f}"
        )

        result: dict[str, Any] = advance_distance(
            outputs_dir=outputs_dir,
            place_success_rate=place_success_rate,
        )

        print(f"[campaign] advance_distance result: {result['reason']}")

        stages_run += 1

        if result["advanced"]:
            # Chain resume_from for next stage.
            resume_from = stage_ckpt if stage_ckpt else None
            new_step = result["step"]
            print(
                f"[campaign] Advanced to distance step {new_step}. "
                f"resume_from={resume_from}"
            )
            if new_step >= MAX_DISTANCE_STEP and step_idx >= MAX_DISTANCE_STEP - 1:
                # We just advanced to the last step; next loop iteration handles it.
                pass
        else:
            print(
                f"[campaign] Plateau at step {step_idx} "
                f"(place_success_rate={place_success_rate:.3f} "
                f"< threshold). Stopping campaign."
            )
            break
    else:
        print(
            f"[campaign] All distance steps attempted (MAX_DISTANCE_STEP={MAX_DISTANCE_STEP}). "
            "Campaign complete."
        )

    print(f"\n[campaign] Campaign finished. Stages run: {stages_run}.")
    return 0


# ---------------------------------------------------------------------------
# Timestamp slug helper
# ---------------------------------------------------------------------------


def _ts_slug() -> str:
    """Return a compact UTC timestamp string for use in session IDs."""
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m lerobot_isaac_autoresearch.curriculum_campaign",
        description=(
            "Autonomous distance-curriculum driver: chains DreamerV3 carry-place "
            "stages along DISTANCE_LADDER without manual env-var edits."
        ),
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help=(
            "Print resolved per-stage train commands and exercise the full "
            "advance loop using --mock_place_success (no GPU / Isaac Lab needed)."
        ),
    )
    parser.add_argument(
        "--mock_place_success",
        type=float,
        default=0.6,
        metavar="RATE",
        help=(
            "Place-success rate fed to advance_distance in --dry_run mode. "
            "Values >= 0.50 advance; < 0.50 stop. (default: 0.6)"
        ),
    )
    parser.add_argument(
        "--outputs_dir",
        type=str,
        default="outputs",
        metavar="PATH",
        help="Root outputs directory for curriculum state files (default: outputs).",
    )
    parser.add_argument(
        "--stage_steps",
        type=int,
        default=20000,
        metavar="N",
        help="Training steps budget per distance stage (default: 20000).",
    )
    parser.add_argument(
        "--max_stages",
        type=int,
        default=MAX_DISTANCE_STEP + 1,
        metavar="N",
        help=(
            f"Hard cap on the number of stages to attempt in this campaign run "
            f"(default: {MAX_DISTANCE_STEP + 1})."
        ),
    )
    parser.add_argument(
        "--max_episode_steps",
        type=int,
        default=300,
        metavar="N",
        help=(
            "Episode step ceiling for place-success classification: "
            "ep_len_avg < N counts as a successful (early-termination) episode "
            "(default: 300)."
        ),
    )
    parser.add_argument(
        "--tb_trailing_n",
        type=int,
        default=60,
        metavar="N",
        help=(
            "Number of trailing Game/ep_len_avg TB scalar entries used to compute "
            "place_success_rate (default: 60)."
        ),
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=str(_DEFAULT_WORKSPACE),
        metavar="PATH",
        help=(
            "Workspace root containing scripts/ and outputs/ "
            f"(default: auto-detected as {_DEFAULT_WORKSPACE})."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m lerobot_isaac_autoresearch.curriculum_campaign``."""
    args = _parse_args(argv)
    return run_campaign(args)


if __name__ == "__main__":
    sys.exit(main())
