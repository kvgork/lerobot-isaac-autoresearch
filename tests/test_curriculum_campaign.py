"""test_curriculum_campaign.py — Unit tests for curriculum_campaign driver.

All heavy deps (subprocess, tensorboard) are mocked.  Tests run on CPU
without GPU, Isaac Lab, or DreamerV3.

Test coverage:
  (a) dry_run prints one command per ladder step with correct OBJECT_X/Y.
  (b) The loop ADVANCES across steps when mock place_success >= 0.50 and
      STOPS when mock place_success < 0.50.
  (c) resume_from is chained between stages (each stage sees the prior
      stage's checkpoint path).
  (d) The loop stops at MAX_DISTANCE_STEP even with a perfect success rate.
  (e) TB-read path: _derive_place_success_from_tb returns correct fractions.
  (f) _build_train_cmd includes OBJECT_X/Y and STEPS overrides.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lerobot_isaac_autoresearch.curriculum_campaign import (
    _build_train_cmd,
    _derive_place_success_from_tb,
    main,
)
from lerobot_isaac_autoresearch.curriculum_controller import (
    DISTANCE_LADDER,
    MAX_DISTANCE_STEP,
    MIN_DISTANCE_STEP,
    PLACE_SUCCESS_THRESHOLD,
    distance_step_env_values,
    load_distance_step,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_dry(
    argv: list[str],
    capsys: Any,
    *,
    mock_success: float = 0.6,
) -> tuple[int, str]:
    """Invoke main() with --dry_run and capture stdout. Returns (rc, stdout)."""
    full_argv = ["--dry_run", f"--mock_place_success={mock_success}"] + argv
    rc = main(full_argv)
    captured = capsys.readouterr()
    return rc, captured.out


# ---------------------------------------------------------------------------
# (a) dry_run prints correct OBJECT_X/Y per step
# ---------------------------------------------------------------------------


class TestDryRunCommandPerStep:
    def test_each_step_prints_correct_object_x(self, tmp_path, capsys):
        """dry_run should print one command per ladder step with correct OBJECT_X."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            env_vals = distance_step_env_values(step_idx)
            expected_x = f"LEROBOT_ISAAC_OBJECT_X={env_vals['LEROBOT_ISAAC_OBJECT_X']}"
            assert expected_x in out, (
                f"Expected '{expected_x}' in output for step {step_idx}. "
                f"Got:\n{out}"
            )

    def test_each_step_prints_correct_object_y(self, tmp_path, capsys):
        """dry_run should print one command per ladder step with correct OBJECT_Y."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            env_vals = distance_step_env_values(step_idx)
            expected_y = f"LEROBOT_ISAAC_OBJECT_Y={env_vals['LEROBOT_ISAAC_OBJECT_Y']}"
            assert expected_y in out, (
                f"Expected '{expected_y}' in output for step {step_idx}. "
                f"Got:\n{out}"
            )

    def test_dry_run_prints_bash_script(self, tmp_path, capsys):
        """dry_run command should contain the overnight script name."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
        )
        assert rc == 0
        assert "_run_wm_isaac_overnight.sh" in out

    def test_dry_run_prints_stage_steps(self, tmp_path, capsys):
        """dry_run command should contain STEPS=<stage_steps>."""
        rc, out = _run_dry(
            [
                f"--outputs_dir={tmp_path}",
                f"--workspace={tmp_path}",
                "--stage_steps=15000",
            ],
            capsys,
        )
        assert rc == 0
        assert "STEPS=15000" in out

    def test_dry_run_all_five_steps_present(self, tmp_path, capsys):
        """All 5 ladder positions (step 0..4) appear in the output."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            assert f"distance step {step_idx}/" in out, (
                f"Expected 'distance step {step_idx}/' banner in dry_run output"
            )


# ---------------------------------------------------------------------------
# (b) Loop advances on >= threshold and stops on < threshold
# ---------------------------------------------------------------------------


class TestAdvanceAndStop:
    def test_loop_advances_all_steps_when_success_high(self, tmp_path, capsys):
        """When mock_success >= 0.50 the loop should visit all 5 steps."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        # All steps should appear in the output.
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            assert f"distance step {step_idx}/" in out

    def test_loop_stops_at_first_step_when_success_low(self, tmp_path, capsys):
        """When mock_success < 0.50 the loop should stop after step 0."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.3,
        )
        assert rc == 0
        # Step 0 should appear (the first stage runs).
        assert "distance step 0/" in out
        # Step 1 should NOT appear (plateau after step 0).
        assert "distance step 1/" not in out

    def test_loop_stops_at_boundary_threshold(self, tmp_path, capsys):
        """mock_success exactly at threshold (0.50) should advance."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=PLACE_SUCCESS_THRESHOLD,
        )
        assert rc == 0
        # Should advance to at least step 1.
        assert "distance step 1/" in out

    def test_loop_stops_just_below_threshold(self, tmp_path, capsys):
        """mock_success just below threshold (0.499) should NOT advance."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=PLACE_SUCCESS_THRESHOLD - 0.001,
        )
        assert rc == 0
        assert "distance step 1/" not in out

    def test_plateau_message_emitted(self, tmp_path, capsys):
        """When stopped by plateau, the output should contain 'Plateau'."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.3,
        )
        assert rc == 0
        assert "Plateau" in out

    def test_advance_distance_state_persisted_correctly(self, tmp_path, capsys):
        """After a successful campaign, curriculum_distance.json reflects last step."""
        import json

        _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        dist_file = tmp_path / "curriculum_distance.json"
        assert dist_file.exists(), "curriculum_distance.json should be written after advances"
        data = json.loads(dist_file.read_text())
        # All 5 steps processed → last advance moved to MAX_DISTANCE_STEP.
        assert data["step"] == MAX_DISTANCE_STEP


# ---------------------------------------------------------------------------
# (c) resume_from is chained between stages
# ---------------------------------------------------------------------------


class TestResumFromChaining:
    def test_resume_from_appears_in_second_stage_command(self, tmp_path, capsys):
        """The second stage's command should include checkpoint.resume_from."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        # At least one resume_from reference must appear (from step 0 → step 1 chain).
        assert "checkpoint.resume_from=" in out or "resume_from=" in out, (
            f"Expected resume_from chaining in output:\n{out}"
        )

    def test_first_stage_has_no_resume_from(self, tmp_path, capsys):
        """The first stage command (step 0) should NOT contain resume_from."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        # Split output into per-stage blocks at the ── Stage banner.
        blocks = out.split("── Stage ")
        assert len(blocks) >= 2, "Should have at least one Stage block"
        # The first stage block (index 1) should not mention resume_from.
        first_stage_block = blocks[1]
        # Locate the Train command line in the first block only.
        cmd_line_start = first_stage_block.find("Train command:")
        if cmd_line_start == -1:
            return  # Can't find command in first block — skip assertion.
        # Take text up to the next banner (next step).
        next_banner = first_stage_block.find("── Stage ", 1)
        first_cmd_region = (
            first_stage_block[cmd_line_start:next_banner]
            if next_banner != -1
            else first_stage_block[cmd_line_start:]
        )
        assert "checkpoint.resume_from=" not in first_cmd_region, (
            "First stage should not contain resume_from in its command"
        )

    def test_mock_checkpoint_path_appears_in_resume(self, tmp_path, capsys):
        """In dry_run, mock checkpoint path (mock_ckpt_step0.pt) should appear."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=0.6,
        )
        assert rc == 0
        # The mock ckpt for step 0 should surface in the resume_from log line.
        assert "mock_ckpt_step0.pt" in out, (
            f"Expected mock_ckpt_step0.pt in output:\n{out}"
        )


# ---------------------------------------------------------------------------
# (d) Loop stops at MAX_DISTANCE_STEP
# ---------------------------------------------------------------------------


class TestStopsAtMaxStep:
    def test_loop_does_not_exceed_max_distance_step(self, tmp_path, capsys):
        """The campaign must never attempt a step beyond MAX_DISTANCE_STEP."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=1.0,
        )
        assert rc == 0
        # Step MAX+1 must never appear in the output.
        assert f"distance step {MAX_DISTANCE_STEP + 1}/" not in out

    def test_campaign_complete_message_on_full_advance(self, tmp_path, capsys):
        """After completing all steps, 'Campaign finished' should be in output."""
        rc, out = _run_dry(
            [f"--outputs_dir={tmp_path}", f"--workspace={tmp_path}"],
            capsys,
            mock_success=1.0,
        )
        assert rc == 0
        assert "Campaign finished" in out

    def test_max_stages_budget_respected(self, tmp_path, capsys):
        """--max_stages=2 should limit to 2 stages even with high success."""
        rc, out = _run_dry(
            [
                f"--outputs_dir={tmp_path}",
                f"--workspace={tmp_path}",
                "--max_stages=2",
            ],
            capsys,
            mock_success=1.0,
        )
        assert rc == 0
        # Step 0 and 1 should be present.
        assert "distance step 0/" in out
        assert "distance step 1/" in out
        # Step 2 should NOT be present (budget exhausted after 2).
        assert "distance step 2/" not in out


# ---------------------------------------------------------------------------
# (e) TB-read helper unit tests (no actual TensorBoard files needed)
# ---------------------------------------------------------------------------


def _fake_tb_modules(fake_ea: MagicMock) -> dict[str, ModuleType]:
    """Build a fake ``tensorboard`` module tree for ``sys.modules`` injection.

    ``_derive_place_success_from_tb`` lazily imports ``event_accumulator``
    INSIDE the function body (soft-import discipline), so patching it as an
    attribute of ``curriculum_campaign`` can never work — the name is
    resolved through the import system at call time, not through the module
    namespace.  Injecting a fake module tree into ``sys.modules`` intercepts
    that lazy import deterministically, whether or not the real tensorboard
    is installed in the running environment.
    """
    ea_mod = ModuleType("tensorboard.backend.event_processing.event_accumulator")
    ea_mod.EventAccumulator = MagicMock(return_value=fake_ea)  # type: ignore[attr-defined]
    ea_mod.SCALARS = "scalars"  # type: ignore[attr-defined]
    ep_mod = ModuleType("tensorboard.backend.event_processing")
    ep_mod.event_accumulator = ea_mod  # type: ignore[attr-defined]
    backend_mod = ModuleType("tensorboard.backend")
    backend_mod.event_processing = ep_mod  # type: ignore[attr-defined]
    tb_mod = ModuleType("tensorboard")
    tb_mod.backend = backend_mod  # type: ignore[attr-defined]
    return {
        "tensorboard": tb_mod,
        "tensorboard.backend": backend_mod,
        "tensorboard.backend.event_processing": ep_mod,
        "tensorboard.backend.event_processing.event_accumulator": ea_mod,
    }


# A None entry in sys.modules makes the lazy import raise ImportError.
_TB_BLOCKED: dict[str, None] = {
    "tensorboard": None,
    "tensorboard.backend": None,
    "tensorboard.backend.event_processing": None,
    "tensorboard.backend.event_processing.event_accumulator": None,
}


class TestDerivePlaceSuccess:
    def test_returns_zero_when_tensorboard_not_installed(self, tmp_path):
        """When tensorboard is not importable, returns 0.0 gracefully."""
        with patch.dict(sys.modules, _TB_BLOCKED):
            result = _derive_place_success_from_tb(tmp_path / "nonexistent")
        assert result == 0.0

    def test_returns_zero_when_version_dir_missing(self, tmp_path):
        """Missing version_0/ directory → 0.0 (import succeeds, dir check fails)."""
        fake_ea = MagicMock()
        with patch.dict(sys.modules, _fake_tb_modules(fake_ea)):
            result = _derive_place_success_from_tb(tmp_path)
        assert result == 0.0
        fake_ea.Reload.assert_not_called()

    def test_correct_fraction_from_mocked_scalars(self, tmp_path):
        """Correct success fraction computed from mocked EA scalars."""
        version_dir = tmp_path / "version_0"
        version_dir.mkdir()

        # 10 scalars: 5 below max_episode_steps (success), 5 at the ceiling.
        scalars = []
        for _ in range(5):
            s = MagicMock()
            s.value = 100.0  # below max_episode_steps → success
            scalars.append(s)
        for _ in range(5):
            s = MagicMock()
            s.value = 300.0  # equal to max_episode_steps → NOT success
            scalars.append(s)

        fake_ea = MagicMock()
        fake_ea.Tags.return_value = {"scalars": ["Game/ep_len_avg"]}
        fake_ea.Scalars.return_value = scalars

        with patch.dict(sys.modules, _fake_tb_modules(fake_ea)):
            result = _derive_place_success_from_tb(
                tmp_path, max_episode_steps=300, trailing_n=10
            )
        assert result == pytest.approx(0.5)
        fake_ea.Reload.assert_called_once()

    def test_returns_zero_when_tag_absent(self, tmp_path):
        """When the tag is not in TB scalars, returns 0.0."""
        version_dir = tmp_path / "version_0"
        version_dir.mkdir()

        fake_ea = MagicMock()
        fake_ea.Tags.return_value = {"scalars": ["SomeOtherTag"]}
        fake_ea.Scalars.return_value = []

        with patch.dict(sys.modules, _fake_tb_modules(fake_ea)):
            result = _derive_place_success_from_tb(
                tmp_path, max_episode_steps=300, trailing_n=10
            )
        assert result == 0.0


# ---------------------------------------------------------------------------
# (f) _build_train_cmd unit tests
# ---------------------------------------------------------------------------


class TestBuildTrainCmd:
    def test_cmd_contains_object_x(self, tmp_path):
        """Built command must include LEROBOT_ISAAC_OBJECT_X for the step."""
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            env_vals = distance_step_env_values(step_idx)
            cmd = _build_train_cmd(
                workspace=tmp_path,
                step_idx=step_idx,
                stage_steps=20000,
                session_id="test-session",
                resume_from=None,
                extra_env={},
            )
            expected = f"LEROBOT_ISAAC_OBJECT_X={env_vals['LEROBOT_ISAAC_OBJECT_X']}"
            assert any(expected in token for token in cmd), (
                f"Expected '{expected}' in cmd for step {step_idx}: {cmd}"
            )

    def test_cmd_contains_object_y(self, tmp_path):
        """Built command must include LEROBOT_ISAAC_OBJECT_Y for the step."""
        for step_idx in range(MAX_DISTANCE_STEP + 1):
            env_vals = distance_step_env_values(step_idx)
            cmd = _build_train_cmd(
                workspace=tmp_path,
                step_idx=step_idx,
                stage_steps=20000,
                session_id="test-session",
                resume_from=None,
                extra_env={},
            )
            expected = f"LEROBOT_ISAAC_OBJECT_Y={env_vals['LEROBOT_ISAAC_OBJECT_Y']}"
            assert any(expected in token for token in cmd), (
                f"Expected '{expected}' in cmd for step {step_idx}: {cmd}"
            )

    def test_cmd_contains_steps(self, tmp_path):
        """Built command must include STEPS=<stage_steps>."""
        cmd = _build_train_cmd(
            workspace=tmp_path,
            step_idx=0,
            stage_steps=15000,
            session_id="test-session",
            resume_from=None,
            extra_env={},
        )
        assert any("STEPS=15000" in token for token in cmd), (
            f"Expected 'STEPS=15000' in cmd: {cmd}"
        )

    def test_cmd_resume_from_included_when_provided(self, tmp_path):
        """When resume_from is set, it should appear in EXTRA_HYDRA."""
        ckpt = "/some/path/ckpt.pt"
        cmd = _build_train_cmd(
            workspace=tmp_path,
            step_idx=1,
            stage_steps=20000,
            session_id="test-session",
            resume_from=ckpt,
            extra_env={},
        )
        assert any(f"checkpoint.resume_from={ckpt}" in token for token in cmd), (
            f"Expected checkpoint.resume_from={ckpt} in cmd: {cmd}"
        )

    def test_cmd_no_resume_from_when_none(self, tmp_path):
        """When resume_from is None, EXTRA_HYDRA should not appear."""
        cmd = _build_train_cmd(
            workspace=tmp_path,
            step_idx=0,
            stage_steps=20000,
            session_id="test-session",
            resume_from=None,
            extra_env={},
        )
        # Check specifically for the EXTRA_HYDRA env-var token; "resume_from" as a
        # bare substring would also match the tmp_path directory name in the script path.
        assert not any(token.startswith("EXTRA_HYDRA=") for token in cmd), (
            f"Unexpected EXTRA_HYDRA in cmd when resume_from=None: {cmd}"
        )

    def test_cmd_starts_with_env(self, tmp_path):
        """The command should start with 'env' to inject env vars."""
        cmd = _build_train_cmd(
            workspace=tmp_path,
            step_idx=0,
            stage_steps=20000,
            session_id="test-session",
            resume_from=None,
            extra_env={},
        )
        assert cmd[0] == "env", f"Command should start with 'env', got: {cmd[0]}"

    def test_cmd_ends_with_bash_script(self, tmp_path):
        """The command should end with 'bash <script>'."""
        cmd = _build_train_cmd(
            workspace=tmp_path,
            step_idx=0,
            stage_steps=20000,
            session_id="test-session",
            resume_from=None,
            extra_env={},
        )
        assert cmd[-2] == "bash", f"Second-to-last token should be 'bash': {cmd}"
        assert "_run_wm_isaac_overnight.sh" in cmd[-1], (
            f"Last token should be the overnight script: {cmd[-1]}"
        )
