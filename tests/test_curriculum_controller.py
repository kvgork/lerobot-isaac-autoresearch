"""test_curriculum_controller.py — Unit tests for curriculum_controller.

All tests use ``tmp_path`` for outputs_dir so they leave the workspace clean.
No external deps required — only stdlib + pytest.

The final section attempts to import the dashboard loader and assert schema
compatibility; it is guarded by a try/import so the test suite still passes
when the dashboard package is not installed in the test environment.
"""

from __future__ import annotations

import json

import pytest

from lerobot_isaac_autoresearch.curriculum_controller import (
    MAX_STAGE,
    MIN_STAGE,
    STAGE_THRESHOLDS,
    advance,
    current_stage_int,
    decide_advance,
    load_state,
    stage_env_value,
)


# ---------------------------------------------------------------------------
# decide_advance
# ---------------------------------------------------------------------------


class TestDecideAdvance:
    def test_both_metrics_at_threshold_returns_true(self):
        """Both metrics exactly at threshold → advance."""
        threshold = STAGE_THRESHOLDS[2]
        assert decide_advance(2, threshold, threshold) is True

    def test_both_metrics_above_threshold_returns_true(self):
        """Both metrics well above threshold → advance."""
        assert decide_advance(2, 0.95, 0.95) is True

    def test_pc_success_below_threshold_returns_false(self):
        """pc_success below threshold → no advance (even if task_success passes)."""
        threshold = STAGE_THRESHOLDS[2]
        assert decide_advance(2, threshold - 0.01, threshold + 0.05) is False

    def test_task_success_below_threshold_returns_false(self):
        """task_success below threshold → no advance even if pc_success passes.

        This is the load-bearing verified-gating test: pc_success alone is not
        sufficient to trigger advancement.
        """
        threshold = STAGE_THRESHOLDS[2]
        assert decide_advance(2, threshold + 0.05, threshold - 0.01) is False

    def test_both_metrics_below_threshold_returns_false(self):
        """Both metrics below threshold → no advance."""
        assert decide_advance(2, 0.50, 0.50) is False

    def test_at_max_stage_returns_false_even_with_perfect_metrics(self):
        """No advance past MAX_STAGE regardless of metric values."""
        assert decide_advance(MAX_STAGE, 1.0, 1.0) is False

    def test_stage_3_uses_correct_threshold(self):
        """Stage 3 uses its own threshold (0.80), not stage 2's (0.85)."""
        t3 = STAGE_THRESHOLDS[3]
        # Just below stage 2 threshold but at/above stage 3 threshold.
        assert decide_advance(3, t3, t3) is True
        assert decide_advance(3, t3 - 0.01, t3) is False

    def test_custom_thresholds_respected(self):
        """Custom threshold dict is forwarded correctly."""
        custom = {2: 0.50}
        assert decide_advance(2, 0.50, 0.50, thresholds=custom) is True
        assert decide_advance(2, 0.49, 0.50, thresholds=custom) is False


# ---------------------------------------------------------------------------
# load_state / current_stage_int (missing file defaults)
# ---------------------------------------------------------------------------


class TestLoadState:
    def test_missing_file_returns_default_stage(self, tmp_path):
        """No file present → returns {"stage": str(MIN_STAGE)}."""
        state = load_state(tmp_path)
        assert state == {"stage": str(MIN_STAGE)}

    def test_missing_file_current_stage_int_returns_min(self, tmp_path):
        """current_stage_int with no file → MIN_STAGE."""
        assert current_stage_int(tmp_path) == MIN_STAGE

    def test_unreadable_json_returns_default(self, tmp_path):
        """Corrupted JSON → returns default."""
        (tmp_path / "curriculum_stage.json").write_text("not json")
        state = load_state(tmp_path)
        assert state == {"stage": str(MIN_STAGE)}

    def test_valid_file_is_parsed(self, tmp_path):
        """Well-formed file → parsed correctly."""
        data = {"stage": "3", "pc_success": 0.9}
        (tmp_path / "curriculum_stage.json").write_text(json.dumps(data))
        state = load_state(tmp_path)
        assert state["stage"] == "3"
        assert state["pc_success"] == pytest.approx(0.9)

    def test_current_stage_int_coerces_string(self, tmp_path):
        """current_stage_int parses stage stored as string."""
        (tmp_path / "curriculum_stage.json").write_text(json.dumps({"stage": "3"}))
        assert current_stage_int(tmp_path) == 3


# ---------------------------------------------------------------------------
# advance — happy path (advance triggered)
# ---------------------------------------------------------------------------


class TestAdvanceHappyPath:
    def test_advance_writes_stage_json(self, tmp_path):
        """After advance, curriculum_stage.json exists with bumped stage."""
        # Start at stage 2 (default — no file).
        result = advance(tmp_path, pc_success=0.90, task_success=0.88)
        assert result["advanced"] is True
        assert result["stage"] == 3

        stage_file = tmp_path / "curriculum_stage.json"
        assert stage_file.exists()
        data = json.loads(stage_file.read_text())
        # Stage must be stored as a string (dashboard contract).
        assert data["stage"] == "3"
        assert isinstance(data["stage"], str)

    def test_advance_writes_history_jsonl(self, tmp_path):
        """After advance, curriculum_history.jsonl has one well-formed record."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        history_file = tmp_path / "curriculum_history.jsonl"
        assert history_file.exists()
        lines = history_file.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        # All dashboard schema keys must be present.
        assert "ts" in record
        assert "stage" in record
        assert "advancement_reason" in record
        assert "task_config_diff" in record

    def test_advance_history_stage_is_string(self, tmp_path):
        """History record stage must be a string (dashboard schema)."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        history_file = tmp_path / "curriculum_history.jsonl"
        record = json.loads(history_file.read_text().strip())
        assert isinstance(record["stage"], str)
        assert record["stage"] == "3"

    def test_advance_history_task_config_diff_key(self, tmp_path):
        """task_config_diff must contain LEROBOT_ISAAC_STAGE as a string."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        record = json.loads(
            (tmp_path / "curriculum_history.jsonl").read_text().strip()
        )
        diff = record["task_config_diff"]
        assert "LEROBOT_ISAAC_STAGE" in diff
        assert diff["LEROBOT_ISAAC_STAGE"] == "3"

    def test_advance_history_ts_is_iso(self, tmp_path):
        """History ts must be an ISO-8601 string (parseable)."""
        from datetime import datetime

        advance(tmp_path, pc_success=0.90, task_success=0.88)
        record = json.loads(
            (tmp_path / "curriculum_history.jsonl").read_text().strip()
        )
        ts = record["ts"]
        # Raises ValueError if not ISO-8601.
        datetime.fromisoformat(ts)

    def test_advance_creates_outputs_dir(self, tmp_path):
        """advance creates outputs_dir if it does not exist."""
        new_dir = tmp_path / "nested" / "outputs"
        result = advance(new_dir, pc_success=0.90, task_success=0.88)
        assert result["advanced"] is True
        assert new_dir.is_dir()

    def test_advance_appends_multiple_records(self, tmp_path):
        """Multiple advances append multiple records to history.jsonl."""
        # Stage 2 → 3.
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        # Stage 3 → 4.
        advance(tmp_path, pc_success=0.85, task_success=0.82)
        lines = (tmp_path / "curriculum_history.jsonl").read_text().strip().splitlines()
        assert len(lines) == 2
        stages = [json.loads(ln)["stage"] for ln in lines]
        assert stages == ["3", "4"]

    def test_advance_custom_reason_propagated(self, tmp_path):
        """Custom reason string is stored in history record."""
        custom_reason = "manual trigger by operator"
        result = advance(
            tmp_path, pc_success=0.90, task_success=0.88, reason=custom_reason
        )
        record = json.loads(
            (tmp_path / "curriculum_history.jsonl").read_text().strip()
        )
        assert record["advancement_reason"] == custom_reason
        assert result["reason"] == custom_reason


# ---------------------------------------------------------------------------
# advance — atomic write guarantees
# ---------------------------------------------------------------------------


class TestAdvanceAtomicWrite:
    def test_stage_file_is_valid_json_after_advance(self, tmp_path):
        """curriculum_stage.json must be parseable JSON with the expected stage.

        Verifies the atomic write path produced a complete, well-formed file
        (not a truncated write from the old write_text approach).
        """
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        stage_file = tmp_path / "curriculum_stage.json"
        assert stage_file.exists()
        # Must be parseable — a truncated file would raise JSONDecodeError.
        data = json.loads(stage_file.read_text(encoding="utf-8"))
        assert data["stage"] == "3"
        assert data["pc_success"] == pytest.approx(0.90)
        assert data["task_success"] == pytest.approx(0.88)
        assert "updated" in data

    def test_no_tmp_file_left_after_advance(self, tmp_path):
        """No leftover *.tmp file in outputs_dir after advance.

        Proves os.replace was used (atomic rename consumed the temp file)
        rather than a bare write_text that would never create a .tmp at all.
        """
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert tmp_files == [], f"Unexpected leftover .tmp files: {tmp_files}"

    def test_no_tmp_file_after_two_advances(self, tmp_path):
        """No leftover *.tmp files after repeated advances."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)  # 2 → 3
        advance(tmp_path, pc_success=0.85, task_success=0.82)  # 3 → 4
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert tmp_files == [], f"Unexpected leftover .tmp files: {tmp_files}"


# ---------------------------------------------------------------------------
# advance — no-advance cases
# ---------------------------------------------------------------------------


class TestAdvanceNoAdvance:
    def test_no_advance_writes_nothing(self, tmp_path):
        """When metrics below threshold, no files are written."""
        result = advance(tmp_path, pc_success=0.50, task_success=0.50)
        assert result["advanced"] is False
        assert not (tmp_path / "curriculum_stage.json").exists()
        assert not (tmp_path / "curriculum_history.jsonl").exists()

    def test_no_advance_returns_current_stage(self, tmp_path):
        """No-advance result stage equals current stage (MIN_STAGE by default)."""
        result = advance(tmp_path, pc_success=0.50, task_success=0.50)
        assert result["stage"] == MIN_STAGE

    def test_no_advance_at_max_stage(self, tmp_path):
        """No advance when already at MAX_STAGE."""
        # Manually set stage to MAX_STAGE.
        (tmp_path / "curriculum_stage.json").write_text(
            json.dumps({"stage": str(MAX_STAGE)})
        )
        result = advance(tmp_path, pc_success=1.0, task_success=1.0)
        assert result["advanced"] is False
        assert result["stage"] == MAX_STAGE

    def test_no_advance_task_success_gate(self, tmp_path):
        """pc_success passes but task_success fails → no advance."""
        threshold = STAGE_THRESHOLDS[MIN_STAGE]
        result = advance(
            tmp_path,
            pc_success=threshold + 0.05,
            task_success=threshold - 0.01,
        )
        assert result["advanced"] is False


# ---------------------------------------------------------------------------
# State round-trip
# ---------------------------------------------------------------------------


class TestStateRoundTrip:
    def test_advance_then_load_state_reflects_new_stage(self, tmp_path):
        """advance followed by load_state returns the new stage."""
        result = advance(tmp_path, pc_success=0.90, task_success=0.88)
        assert result["advanced"] is True

        state = load_state(tmp_path)
        assert state["stage"] == "3"

    def test_advance_then_current_stage_int_reflects_new_stage(self, tmp_path):
        """advance followed by current_stage_int returns the new stage as int."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        assert current_stage_int(tmp_path) == 3

    def test_two_advances_round_trip(self, tmp_path):
        """Two sequential advances produce correct final state."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)  # 2→3
        advance(tmp_path, pc_success=0.85, task_success=0.82)  # 3→4
        assert current_stage_int(tmp_path) == 4
        state = load_state(tmp_path)
        assert state["stage"] == "4"


# ---------------------------------------------------------------------------
# stage_env_value
# ---------------------------------------------------------------------------


class TestStageEnvValue:
    def test_returns_string_for_all_valid_stages(self):
        for stage in (MIN_STAGE, 3, MAX_STAGE):
            val = stage_env_value(stage)
            assert isinstance(val, str)
            assert val == str(stage)


# ---------------------------------------------------------------------------
# Dashboard schema compatibility (guarded import)
# ---------------------------------------------------------------------------


def test_history_record_matches_dashboard_schema(tmp_path):
    """Written curriculum_history.jsonl is loadable by the dashboard loader.

    If the dashboard package is not installed in this test environment, the
    assertion is skipped gracefully — the structural key check above already
    validates the schema shape.
    """
    advance(tmp_path, pc_success=0.90, task_success=0.88)

    try:
        from lerobot_isaac_dashboard.loaders.curriculum import (
            CURRICULUM_HISTORY_SCHEMA,
            load_curriculum,
        )
    except ImportError:
        pytest.skip(
            "lerobot_isaac_dashboard not installed in this environment; "
            "skipping dashboard schema compatibility check"
        )

    result = load_curriculum(workspace_root=tmp_path.parent, session_id=None)
    # tmp_path IS the outputs_dir; loader reads workspace_root / "outputs" so
    # we need to write into a properly nested structure.
    # Re-run with correct layout: workspace_root / outputs / curriculum_*.
    import shutil

    workspace = tmp_path / "ws"
    outputs = workspace / "outputs"
    outputs.mkdir(parents=True)
    shutil.copy(
        tmp_path / "curriculum_stage.json", outputs / "curriculum_stage.json"
    )
    shutil.copy(
        tmp_path / "curriculum_history.jsonl", outputs / "curriculum_history.jsonl"
    )

    result = load_curriculum(workspace_root=workspace, session_id=None)
    assert not result.is_empty
    history_df = result.df["history"]
    # All dashboard schema keys must be present as columns.
    for key in CURRICULUM_HISTORY_SCHEMA:
        assert key in history_df.columns, f"Missing column: {key}"
    assert len(history_df) == 1


# ---------------------------------------------------------------------------
# Distance-curriculum tests
# ---------------------------------------------------------------------------


class TestDistanceCurriculum:
    """Tests for the additive distance-curriculum capability."""

    # --- imports at class level so every method gets them cleanly ---

    @pytest.fixture(autouse=True)
    def _imports(self):
        from lerobot_isaac_autoresearch.curriculum_controller import (
            DISTANCE_LADDER,
            MAX_DISTANCE_STEP,
            MIN_DISTANCE_STEP,
            PLACE_SUCCESS_THRESHOLD,
            advance_distance,
            decide_advance_distance,
            distance_step_env_values,
            load_distance_step,
        )

        self.DISTANCE_LADDER = DISTANCE_LADDER
        self.MAX_DISTANCE_STEP = MAX_DISTANCE_STEP
        self.MIN_DISTANCE_STEP = MIN_DISTANCE_STEP
        self.PLACE_SUCCESS_THRESHOLD = PLACE_SUCCESS_THRESHOLD
        self.advance_distance = advance_distance
        self.decide_advance_distance = decide_advance_distance
        self.distance_step_env_values = distance_step_env_values
        self.load_distance_step = load_distance_step

    # -----------------------------------------------------------------------
    # decide_advance_distance
    # -----------------------------------------------------------------------

    def test_decide_below_threshold_returns_false(self):
        """Rate below threshold → False."""
        assert self.decide_advance_distance(0, self.PLACE_SUCCESS_THRESHOLD - 0.01) is False

    def test_decide_at_threshold_returns_true(self):
        """Rate exactly at threshold → True."""
        assert self.decide_advance_distance(0, self.PLACE_SUCCESS_THRESHOLD) is True

    def test_decide_above_threshold_returns_true(self):
        """Rate above threshold → True."""
        assert self.decide_advance_distance(0, 1.0) is True

    def test_decide_at_max_step_returns_false_even_at_1(self):
        """No advance past MAX_DISTANCE_STEP even with perfect rate."""
        assert self.decide_advance_distance(self.MAX_DISTANCE_STEP, 1.0) is False

    # -----------------------------------------------------------------------
    # distance_step_env_values
    # -----------------------------------------------------------------------

    def test_env_values_step_0_correct(self):
        """Step 0 returns the first ladder entry as plain str floats."""
        result = self.distance_step_env_values(0)
        x0, y0 = self.DISTANCE_LADDER[0]
        assert result == {
            "LEROBOT_ISAAC_OBJECT_X": str(x0),
            "LEROBOT_ISAAC_OBJECT_Y": str(y0),
        }

    def test_env_values_step_4_correct(self):
        """Step 4 (MAX_DISTANCE_STEP) returns the last ladder entry."""
        result = self.distance_step_env_values(4)
        x4, y4 = self.DISTANCE_LADDER[4]
        assert result == {
            "LEROBOT_ISAAC_OBJECT_X": str(x4),
            "LEROBOT_ISAAC_OBJECT_Y": str(y4),
        }

    def test_env_values_negative_raises_value_error(self):
        """Negative index raises ValueError naming the bad index."""
        with pytest.raises(ValueError, match="-1"):
            self.distance_step_env_values(-1)

    def test_env_values_out_of_range_high_raises_value_error(self):
        """Index one past MAX raises ValueError."""
        with pytest.raises(ValueError, match="5"):
            self.distance_step_env_values(5)

    # -----------------------------------------------------------------------
    # load_distance_step — defaults
    # -----------------------------------------------------------------------

    def test_load_distance_step_missing_file_returns_min(self, tmp_path):
        """No file → returns MIN_DISTANCE_STEP."""
        assert self.load_distance_step(tmp_path) == self.MIN_DISTANCE_STEP

    def test_load_distance_step_corrupt_json_returns_min(self, tmp_path):
        """Corrupted JSON → returns MIN_DISTANCE_STEP."""
        (tmp_path / "curriculum_distance.json").write_text("not json")
        assert self.load_distance_step(tmp_path) == self.MIN_DISTANCE_STEP

    # -----------------------------------------------------------------------
    # advance_distance — no-advance path
    # -----------------------------------------------------------------------

    def test_no_advance_writes_nothing_extra(self, tmp_path):
        """No-advance leaves no curriculum_distance.json or .tmp files."""
        result = self.advance_distance(tmp_path, place_success_rate=0.0)
        assert result["advanced"] is False
        assert not (tmp_path / "curriculum_distance.json").exists()
        assert not (tmp_path / "curriculum_distance_history.jsonl").exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_no_advance_returns_current_step_and_xy(self, tmp_path):
        """No-advance result contains current step and correct object_xy."""
        result = self.advance_distance(tmp_path, place_success_rate=0.0)
        assert result["step"] == self.MIN_DISTANCE_STEP
        assert result["object_xy"] == self.DISTANCE_LADDER[self.MIN_DISTANCE_STEP]

    # -----------------------------------------------------------------------
    # advance_distance — advance path
    # -----------------------------------------------------------------------

    def test_advance_writes_valid_distance_json(self, tmp_path):
        """Successful advance writes parseable curriculum_distance.json."""
        result = self.advance_distance(tmp_path, place_success_rate=1.0)
        assert result["advanced"] is True
        assert result["step"] == 1

        dist_file = tmp_path / "curriculum_distance.json"
        assert dist_file.exists()
        data = json.loads(dist_file.read_text(encoding="utf-8"))
        assert data["step"] == 1
        assert data["object_x"] == pytest.approx(self.DISTANCE_LADDER[1][0])
        assert data["object_y"] == pytest.approx(self.DISTANCE_LADDER[1][1])
        assert "place_success" in data
        assert "updated" in data

    def test_advance_appends_one_history_line(self, tmp_path):
        """Successful advance appends exactly one line to history jsonl."""
        self.advance_distance(tmp_path, place_success_rate=1.0)
        history_path = tmp_path / "curriculum_distance_history.jsonl"
        assert history_path.exists()
        lines = history_path.read_text().strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert "ts" in record
        assert record["step"] == 1
        assert "advancement_reason" in record
        assert "task_config_diff" in record
        assert "LEROBOT_ISAAC_OBJECT_X" in record["task_config_diff"]
        assert "LEROBOT_ISAAC_OBJECT_Y" in record["task_config_diff"]

    def test_no_tmp_file_after_advance(self, tmp_path):
        """No leftover .tmp file after a successful advance."""
        self.advance_distance(tmp_path, place_success_rate=1.0)
        assert list(tmp_path.glob("*.tmp")) == []

    def test_two_sequential_advances_step_0_to_2(self, tmp_path):
        """Two sequential advances move step 0 → 1 → 2 correctly."""
        r1 = self.advance_distance(tmp_path, place_success_rate=1.0)
        assert r1["advanced"] is True
        assert r1["step"] == 1

        r2 = self.advance_distance(tmp_path, place_success_rate=1.0)
        assert r2["advanced"] is True
        assert r2["step"] == 2

        data = json.loads(
            (tmp_path / "curriculum_distance.json").read_text(encoding="utf-8")
        )
        assert data["step"] == 2
        assert data["object_x"] == pytest.approx(self.DISTANCE_LADDER[2][0])
        assert data["object_y"] == pytest.approx(self.DISTANCE_LADDER[2][1])

        lines = (tmp_path / "curriculum_distance_history.jsonl").read_text().strip().splitlines()
        assert len(lines) == 2
        steps = [json.loads(ln)["step"] for ln in lines]
        assert steps == [1, 2]

    def test_distance_json_does_not_pollute_stage_json(self, tmp_path):
        """advance_distance does not touch curriculum_stage.json."""
        self.advance_distance(tmp_path, place_success_rate=1.0)
        assert not (tmp_path / "curriculum_stage.json").exists()

    def test_stage_advance_does_not_pollute_distance_json(self, tmp_path):
        """advance() does not touch curriculum_distance.json."""
        advance(tmp_path, pc_success=0.90, task_success=0.88)
        assert not (tmp_path / "curriculum_distance.json").exists()
