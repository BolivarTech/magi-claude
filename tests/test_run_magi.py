# Author: Julian Bolivar
# Version: 8.2.2
# Date: 2026-12-16
"""Tests for run_magi.py — async Python orchestrator."""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

import run_magi
from _magi_rs_fakes import _CR_FIXTURE, _StreamingProcess, _cr_payload
from magi_rs_code_review import MagiRsCodeReview
from magi_rs_result import CodeReviewResult
from magi_rs_targets import ReviewTarget
from run_magi import code_review_report_blocks, format_review_banner, format_target_banner
from magi_key import KeyExposedError, KeyHardeningError, KeyStore, KeyUnverifiableError, MagiKey
from magi_key_rotation import RotationFailedError, RotationNotAuthorisedError, RotationReport
from magi_rs_bootstrap import DigestMismatchError, VersionMismatchError
from models import ModelSpec
from ollama_init import OllamaInitError
from rotation_harness import (
    _run,
    _trio_from_launch,
    _valid,
)
from validate import ValidationError
from prompt_guard import PromptContractError
from verdict_markers import (
    AgentIdentityError,
    AmbiguousVerdictMarkers,
    EchoedExampleRejected,
    MissingVerdictMarkers,
    UnterminatedVerdictBlock,
)


class TestParseArgs:
    """Verify CLI argument parsing."""

    def test_minimal_args(self):
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py"])
        assert args.mode == "code-review"
        assert args.input == "input.py"
        # MS3 (R6): the flag itself now defaults to None -- not 900 -- so the TOML
        # `timeout` can win when the flag is absent. _resolve_timeout applies the
        # flag > TOML > 900 precedence; see test_timeout_precedence_flag_over_toml_
        # over_default and test_timeout_flag_defaults_to_none_so_toml_is_consulted.
        assert args.timeout is None
        assert args.output_dir is None

    def test_custom_timeout(self):
        from run_magi import parse_args

        args = parse_args(["analysis", "file.txt", "--timeout", "60"])
        assert args.timeout == 60

    def test_custom_output_dir(self):
        from run_magi import parse_args

        args = parse_args(["design", "spec.md", "--output-dir", "/tmp/out"])
        assert args.output_dir == "/tmp/out"

    def test_invalid_mode_rejected(self):
        from run_magi import parse_args

        with pytest.raises(SystemExit):
            parse_args(["invalid-mode", "input.py"])

    def test_all_valid_modes(self):
        from run_magi import parse_args

        for mode in ("code-review", "design", "analysis"):
            args = parse_args([mode, "input.py"])
            assert args.mode == mode

    def test_default_model_for_code_review_is_opus(self):
        """code-review keeps opus as the default — dense technical reasoning
        warrants the cost. Backward-compatible with the 2.0.x-2.2.x default.
        """
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py"])
        assert args.model == "opus"

    def test_default_model_for_design_is_opus(self):
        """design defaults to opus — multi-level abstraction (architecture,
        scaling, hidden coupling) where smaller models drop confidence sharply.
        """
        from run_magi import parse_args

        args = parse_args(["design", "spec.md"])
        assert args.model == "opus"

    def test_default_model_for_analysis_is_opus(self):
        """analysis defaults to opus.

        2.2.3 (released 2026-04-25) switched analysis to sonnet for cost
        relief. 2.2.5 (this release, 2026-04-26) reverts based on
        production evidence: Caspar (the most-output agent by design,
        consistently producing 4-7K output tokens vs Mel/Bal at 2-3K)
        failed in ≥33% of sbtdd Loop verifications under the sonnet
        default. That is an order of magnitude above the 3.3% design
        assumption documented in CLAUDE.md "Post-release hardening".

        The 2.2.4 retry could not recover Caspar consistently because
        the failure was structural (output-ceiling pressure on sonnet's
        ~8K max), not stochastic. The second attempt with the same
        model hit the same ceiling. Reverting analysis to opus restores
        the 32K max-output budget and gives Caspar headroom.

        The 2.2.4 retry path remains active for all three modes; only
        the per-mode default for analysis flips back to opus.
        ``code-review`` and ``design`` were never on sonnet.
        """
        from run_magi import parse_args

        args = parse_args(["analysis", "input.txt"])
        assert args.model == "opus"

    def test_explicit_model_overrides_mode_default(self):
        """``--model X`` always wins over any per-mode default. Without this,
        operators who want to force opus for analysis (or haiku for code-review)
        would have no way to do it.
        """
        from run_magi import parse_args

        # sonnet for analysis (override the opus default re-established in 2.2.5)
        args = parse_args(["analysis", "input.txt", "--model", "sonnet"])
        assert args.model == "sonnet"

        # haiku for code-review (override the opus default)
        args = parse_args(["code-review", "input.py", "--model", "haiku"])
        assert args.model == "haiku"

        # sonnet for design (override the opus default)
        args = parse_args(["design", "spec.md", "--model", "sonnet"])
        assert args.model == "sonnet"

    def test_custom_model(self):
        from run_magi import parse_args

        for model in ("opus", "sonnet", "haiku"):
            args = parse_args(["code-review", "input.py", "--model", model])
            assert args.model == model

    def test_invalid_model_rejected(self):
        from run_magi import parse_args

        with pytest.raises(SystemExit):
            parse_args(["code-review", "input.py", "--model", "gpt4"])

    def test_default_show_status_true(self):
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py"])
        assert args.show_status is True

    def test_no_status_flag_sets_false(self):
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py", "--no-status"])
        assert args.show_status is False

    def test_keep_runs_default(self):
        """Default --keep-runs value lines up with MAX_HISTORY_RUNS."""
        from run_magi import MAX_HISTORY_RUNS, parse_args

        args = parse_args(["code-review", "input.py"])
        assert args.keep_runs == MAX_HISTORY_RUNS

    def test_keep_runs_zero_rejected(self):
        """``--keep-runs 0`` is ambiguous and must be rejected at argparse.

        Regression for the v2.1.1 fix: previously, ``--keep-runs 0`` was
        silently interpreted as ``cleanup_old_runs(-1)`` ("disable
        cleanup"), producing unbounded accumulation — the opposite of
        what a user passing 0 would reasonably expect. The CLI now
        rejects 0 with an error that points to ``--keep-runs 1``
        (wipe-all) or ``--keep-runs -1`` (disable) as the disambiguating
        replacements.
        """
        from run_magi import parse_args

        with pytest.raises(SystemExit):
            parse_args(["code-review", "input.py", "--keep-runs", "0"])

    def test_keep_runs_negative_accepted(self):
        """``--keep-runs -1`` is the explicit "disable cleanup" value."""
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py", "--keep-runs", "-1"])
        assert args.keep_runs == -1

    def test_keep_runs_one_accepted(self):
        """``--keep-runs 1`` is the explicit "wipe all prior" value."""
        from run_magi import parse_args

        args = parse_args(["code-review", "input.py", "--keep-runs", "1"])
        assert args.keep_runs == 1

    def test_warn_input_tokens_zero_or_negative_rejected(self):
        """``--warn-input-tokens`` must be a positive integer.

        A value <= 0 makes ``check_input_size`` flag every input as
        oversize (``chars > 0`` is always True), producing spurious
        warnings on trivial inputs. The CLI rejects non-positive values
        at argparse, mirroring the ``--keep-runs 0`` guard.
        """
        import run_magi

        for bad in ("0", "-1"):
            with pytest.raises(SystemExit):
                run_magi.parse_args(["code-review", "x", "--warn-input-tokens", bad])


class TestModeModelLockstepInvariant:
    """Pin the lockstep invariant claimed by the 2.2.3 docstrings.

    `MODE_DEFAULT_MODELS` (in models.py) and the inline comment in
    `run_magi.parse_args` both promise the test suite enforces:

      * Every key of MODE_DEFAULT_MODELS is a valid analysis mode.
      * Every value of MODE_DEFAULT_MODELS is a registered model.

    Without these tests, a future contributor adding a fourth mode to
    VALID_MODES (or removing one from MODE_DEFAULT_MODELS) would slip
    past CI and surface as a runtime KeyError on the
    `MODE_DEFAULT_MODELS[args.mode]` lookup. These tests convert the
    docstring promise into a regression-blocking guarantee.
    """

    def test_every_mode_has_a_default_model(self):
        from models import MODE_DEFAULT_MODELS
        from run_magi import VALID_MODES

        assert set(MODE_DEFAULT_MODELS.keys()) == set(VALID_MODES), (
            f"MODE_DEFAULT_MODELS keys {sorted(MODE_DEFAULT_MODELS.keys())} "
            f"must equal VALID_MODES {sorted(VALID_MODES)} — adding a mode "
            f"requires adding its default; removing a mode requires removing "
            f"its default. The post-parse resolution at run_magi.parse_args "
            f"depends on this set equality holding."
        )

    def test_every_mode_default_is_a_registered_model(self):
        from models import MODE_DEFAULT_MODELS, MODEL_IDS

        unknown = set(MODE_DEFAULT_MODELS.values()) - set(MODEL_IDS.keys())
        assert not unknown, (
            f"MODE_DEFAULT_MODELS contains short names not in MODEL_IDS: "
            f"{sorted(unknown)}. Every default must resolve through "
            f"resolve_model() at orchestrator startup, so the set of "
            f"values must be a subset of MODEL_IDS keys."
        )


class TestCreateOutputDir:
    """Verify cross-platform temp directory creation."""

    def test_uses_tempfile_mkdtemp(self):
        from run_magi import create_output_dir

        output_dir = create_output_dir(None)
        assert os.path.isdir(output_dir)
        assert "magi-run-" in os.path.basename(output_dir)
        os.rmdir(output_dir)

    def test_respects_explicit_output_dir(self, tmp_path):
        from run_magi import create_output_dir

        output_dir = create_output_dir(str(tmp_path / "custom"))
        assert output_dir == str(tmp_path / "custom")
        assert os.path.isdir(output_dir)

    def test_create_output_dir_uses_run_root(self, tmp_path):
        from temp_dirs import MAGI_DIR_PREFIX, create_output_dir

        out = create_output_dir(None, str(tmp_path))
        assert os.path.dirname(out) == str(tmp_path)
        assert os.path.basename(out).startswith(MAGI_DIR_PREFIX)


class TestRunOrchestrator:
    """Verify full orchestration with mocked agents."""

    @pytest.mark.asyncio
    async def test_all_three_agents_success(self, tmp_path):
        from run_magi import run_orchestrator

        agent_results = {}
        for name in ("melchior", "balthasar", "caspar"):
            agent_results[name] = {
                "agent": name,
                "verdict": "approve",
                "confidence": 0.9,
                "summary": f"{name} OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            return agent_results[agent_name]

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result["consensus"]["consensus"] == "STRONG GO"
            assert result.get("degraded") is not True
            assert len(result["agents"]) == 3

    @pytest.mark.asyncio
    async def test_agents_dispatched_and_reported_caspar_first(self, tmp_path):
        """Caspar leads the dispatch and the report (order Caspar→Melchior→Balthasar).

        The AGENTS order is deliberately Caspar-first so the adversarial critic
        leads the live status display and the report, mirroring the fallback's
        anti-anchoring 'Caspar first' ordering. Parallel execution is unchanged
        (all three still run concurrently via asyncio.gather); only the kickoff
        and stable output order change.
        """
        from run_magi import run_orchestrator

        launch_order: list[str] = []

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            launch_order.append(agent_name)
            return {
                "agent": agent_name,
                "verdict": "approve",
                "confidence": 0.9,
                "summary": f"{agent_name} OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )

        expected = ["caspar", "melchior", "balthasar"]
        assert launch_order == expected, f"dispatch order {launch_order} != {expected}"
        assert [a["agent"] for a in result["agents"]] == expected

    @pytest.mark.asyncio
    async def test_one_agent_fails_degraded_mode(self, tmp_path):
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name == "caspar":
                raise TimeoutError(f"Agent {agent_name} timed out")
            return {
                "agent": agent_name,
                "verdict": "approve",
                "confidence": 0.85,
                "summary": "OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result["degraded"] is True
            assert "caspar" in result["failed_agents"]
            assert len(result["agents"]) == 2

    @pytest.mark.asyncio
    async def test_all_agents_fail_raises(self, tmp_path):
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            raise TimeoutError(f"Agent {agent_name} timed out")

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            with pytest.raises(RuntimeError, match="fewer than 2"):
                await run_orchestrator(
                    agents_dir=str(tmp_path),
                    prompt="test",
                    output_dir=str(tmp_path),
                    timeout=300,
                )

    @pytest.mark.asyncio
    async def test_model_passed_to_launch_agent(self, tmp_path):
        """Verify that the model propagates to launch_agent as a ModelSpec (T9)."""
        from run_magi import run_orchestrator

        captured: list[Any] = []

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, spec=None, backend=None
        ):
            captured.append(spec)
            return {
                "agent": agent_name,
                "verdict": "approve",
                "confidence": 0.9,
                "summary": "OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
                model="sonnet",
            )
            # MS1/D1 changed this contract deliberately: `run_trio` receives the
            # model SHORT NAME, already extracted from the ModelSpec by the
            # caller -- the executor has no business knowing about specs. What
            # the test verifies is unchanged: the right model reaches each mage.
            assert all(s == "sonnet" for s in captured)
            assert len(captured) == 3

    @pytest.mark.asyncio
    async def test_two_fail_one_succeeds_raises(self, tmp_path):
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name != "melchior":
                raise TimeoutError(f"Agent {agent_name} timed out")
            return {
                "agent": "melchior",
                "verdict": "approve",
                "confidence": 0.9,
                "summary": "OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            with pytest.raises(RuntimeError, match="fewer than 2"):
                await run_orchestrator(
                    agents_dir=str(tmp_path),
                    prompt="test",
                    output_dir=str(tmp_path),
                    timeout=300,
                )


class TestCleanupOldRuns:
    """Verify LRU cleanup of old MAGI temp directories."""

    def test_negative_keep_disables_cleanup(self, tmp_path):
        """keep < 0 should not scan or delete anything."""
        from run_magi import cleanup_old_runs

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            magi_dir = tmp_path / "magi-run-abc123"
            magi_dir.mkdir()
            cleanup_old_runs(-1)
            assert magi_dir.exists()

    def test_keep_zero_deletes_all_magi_dirs(self, tmp_path):
        """keep == 0 should remove every magi-run-* dir (reserves slot for new run)."""
        from run_magi import cleanup_old_runs

        magi_dirs = []
        for i in range(3):
            d = tmp_path / f"magi-run-{i:04d}"
            d.mkdir()
            magi_dirs.append(d)

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            cleanup_old_runs(0)

        for d in magi_dirs:
            assert not d.exists(), f"{d} should have been deleted"

    def test_keeps_most_recent(self, tmp_path):
        """Should keep the N most recent and remove the rest."""
        from run_magi import cleanup_old_runs

        dirs = []
        for i in range(4):
            d = tmp_path / f"magi-run-{i:04d}"
            d.mkdir()
            # Set different mtimes
            os.utime(d, (1000 + i, 1000 + i))
            dirs.append(d)

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            cleanup_old_runs(2)

        # Most recent (dirs[2], dirs[3]) should remain
        assert dirs[3].exists()
        assert dirs[2].exists()
        assert not dirs[0].exists()
        assert not dirs[1].exists()

    def test_mtime_tie_uses_path_ascending_tiebreaker(self, tmp_path):
        """B-2: on mtime ties, cleanup must keep the lex-smallest path.

        Two or more ``magi-run-*`` dirs with identical ``st_mtime`` must
        produce a deterministic survivor. The contract is: sort by mtime
        descending, then by path ascending. The lex-smallest path is
        treated as the canonical survivor — not whatever ``os.scandir``
        happened to yield first.
        """
        from run_magi import cleanup_old_runs

        names = ["magi-run-0003", "magi-run-0001", "magi-run-0002"]
        for name in names:
            d = tmp_path / name
            d.mkdir()
            os.utime(d, (1000, 1000))  # identical mtime across all three

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            cleanup_old_runs(1)

        survivors = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("magi-run-"))
        assert survivors == ["magi-run-0001"], (
            f"Under mtime ties, the lex-smallest path must be kept, got {survivors}"
        )

    def test_mtime_tie_tiebreaker_keeps_top_n(self, tmp_path):
        """B-2: with keep=2 and all mtimes tied, the two lex-smallest survive."""
        from run_magi import cleanup_old_runs

        for name in ("magi-run-b", "magi-run-d", "magi-run-a", "magi-run-c"):
            d = tmp_path / name
            d.mkdir()
            os.utime(d, (2000, 2000))

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            cleanup_old_runs(2)

        survivors = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("magi-run-"))
        assert survivors == ["magi-run-a", "magi-run-b"]

    def test_cleanup_noop_when_no_magi_dirs(self, tmp_path):
        """B-2: with no magi-run-* entries, cleanup is a no-op.

        Unrelated files and directories in the temp root must survive
        and no exception must escape.
        """
        from run_magi import cleanup_old_runs

        (tmp_path / "other-dir").mkdir()
        (tmp_path / "readme.txt").write_text("keep me")

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            cleanup_old_runs(1)

        assert (tmp_path / "other-dir").exists()
        assert (tmp_path / "readme.txt").exists()

    def test_cleanup_works_when_tmpdir_itself_is_symlink(self, tmp_path, monkeypatch):
        """D-1a: a symlinked TMPDIR must not disable cleanup entirely.

        On macOS ``/tmp`` is a symlink to ``/private/tmp``; ``gettempdir()``
        returns ``/tmp`` but ``os.path.realpath(entry.path)`` resolves
        through the root symlink, so every candidate appears to live
        outside the ``/tmp/`` prefix and the traversal guard skips
        everything. The fix is to resolve the temp root the same way
        before building the safe prefix.

        This test simulates the scenario by monkeypatching ``realpath``
        so it runs identically on platforms without symlink support
        (e.g. Windows under a non-admin pytest run).
        """
        import temp_dirs
        from run_magi import cleanup_old_runs

        older = tmp_path / "magi-run-0001"
        older.mkdir()
        os.utime(older, (1000, 1000))
        newer = tmp_path / "magi-run-0002"
        newer.mkdir()
        os.utime(newer, (2000, 2000))

        advertised_root = str(tmp_path).replace(os.sep + "tmp", os.sep + "resolved_tmp", 1)
        if advertised_root == str(tmp_path):
            # Fallback: prepend a fake segment so realpath differs from the advertised path.
            advertised_root = str(tmp_path) + "_advertised"
        real_root_str = str(tmp_path)

        real_realpath = os.path.realpath

        def fake_realpath(path: str) -> str:
            # Rewrite the advertised (symlinked) root to the real one so
            # both the candidate entries and — crucially — the temp
            # root itself resolve to the same physical directory.
            if path == advertised_root or path.startswith(advertised_root + os.sep):
                return real_realpath(real_root_str + path[len(advertised_root) :])
            return real_realpath(path)

        monkeypatch.setattr(temp_dirs.os.path, "realpath", fake_realpath)
        monkeypatch.setattr(temp_dirs.tempfile, "gettempdir", lambda: advertised_root)

        # Rewrite scandir so it iterates the real tmp_path when asked
        # for the advertised symlinked root. This mirrors the OS-level
        # behavior on macOS: scandir follows the symlink transparently.
        real_scandir = os.scandir

        def fake_scandir(path):
            if path == advertised_root:
                return real_scandir(real_root_str)
            return real_scandir(path)

        monkeypatch.setattr(temp_dirs.os, "scandir", fake_scandir)

        cleanup_old_runs(1)

        assert newer.exists(), "Newest magi-run dir must be retained"
        assert not older.exists(), (
            "Oldest magi-run dir must be deleted even when TMPDIR is a symlink to its realpath"
        )

    def test_symlink_outside_temp_root_skipped(self, tmp_path):
        """Symlinks resolving outside temp root should be skipped."""
        from run_magi import cleanup_old_runs

        # The temp root is a SUBDIRECTORY of tmp_path, so "outside" is genuinely
        # outside it. The first CI run (a runner with the symlink privilege, which
        # this project's development machine lacks) showed the earlier layout put
        # the target inside the root: the realpath check then rightly allowed the
        # removal, deleted the target, and the test failed on its own dangling link.
        temp_root = tmp_path / "root"
        temp_root.mkdir()
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        symlink_path = temp_root / "magi-run-evil"
        try:
            symlink_path.symlink_to(outside_dir, target_is_directory=True)
        except OSError:
            pytest.skip("Symlinks not supported on this platform")

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(temp_root)):
            cleanup_old_runs(0)
            # keep=0 removes every non-live dir; the link must be skipped, not followed
            real_dir = temp_root / "magi-run-real"
            real_dir.mkdir()
            os.utime(real_dir, (2000, 2000))
            os.utime(symlink_path, (1000, 1000))
            cleanup_old_runs(1)

        # Outside dir should not be deleted
        assert outside_dir.exists()

    def test_skips_live_locked_dir_even_when_oldest(self, tmp_path):
        """BDD-2: a dir whose lock PID is alive is never pruned."""
        from run_lock import write_lock
        from temp_dirs import cleanup_old_runs

        live = tmp_path / "magi-run-0000"
        live.mkdir()
        os.utime(live, (1000, 1000))  # oldest by mtime
        write_lock(str(live))  # our own (alive) PID

        for i in (1, 2, 3):
            d = tmp_path / f"magi-run-{i:04d}"
            d.mkdir()
            os.utime(d, (2000 + i, 2000 + i))

        cleanup_old_runs(1, str(tmp_path))

        assert live.exists(), "Live-locked dir must survive even as the oldest"

    def test_deletes_dead_locked_dir(self, tmp_path, monkeypatch):
        """BDD-3/11: a lock with a dead PID stays eligible for LRU pruning."""
        import run_lock
        from run_lock import write_lock
        from temp_dirs import cleanup_old_runs

        dead = tmp_path / "magi-run-0000"
        dead.mkdir()
        write_lock(str(dead))
        # Set mtime AFTER write_lock so the atomic rename does not overwrite
        # the backdated timestamp with the current time.
        os.utime(dead, (1000, 1000))
        newer = tmp_path / "magi-run-0001"
        newer.mkdir()
        os.utime(newer, (2000, 2000))

        monkeypatch.setattr(run_lock, "is_pid_alive", lambda pid: False)
        cleanup_old_runs(1, str(tmp_path))

        assert not dead.exists()
        assert newer.exists()

    def test_run_root_param_overrides_gettempdir(self, tmp_path):
        """The explicit run_root is scanned; gettempdir is not consulted."""
        from temp_dirs import cleanup_old_runs

        for i in range(3):
            d = tmp_path / f"magi-run-{i:04d}"
            d.mkdir()
            os.utime(d, (1000 + i, 1000 + i))

        # No gettempdir patch: correctness depends on the run_root arg.
        cleanup_old_runs(1, str(tmp_path))

        # Run directories only: ``tmp_path`` also carries the prompts seeded by the
        # ``seeded_agents_dir`` fixture (the orchestrator demands a real agents_dir).
        survivors = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("magi-run-"))
        assert survivors == ["magi-run-0002"]

    def test_missing_run_root_is_noop(self, tmp_path):
        """BDD-15: a non-existent run_root degrades to no-op (no raise)."""
        from temp_dirs import cleanup_old_runs

        cleanup_old_runs(1, str(tmp_path / "does-not-exist"))  # must not raise

    def test_cleanup_total_on_out_of_range_pid_lock(self, tmp_path):
        """cleanup_old_runs must not raise when a lock contains an out-of-range PID.

        A corrupt lock whose first line is an astronomically large integer
        causes os.kill(huge, 0) to raise OverflowError (POSIX) or the ctypes
        call to raise ctypes.ArgumentError (Windows). Without the fix, that
        exception propagates through is_dir_live into the comprehension and
        out of cleanup_old_runs, breaking every subsequent launch.
        The dir must be treated as live (conservative) so it is NOT deleted.
        """
        from run_lock import LOCK_FILENAME
        from temp_dirs import cleanup_old_runs

        run_dir = tmp_path / "magi-run-poisoned"
        run_dir.mkdir()
        # Write a lock whose PID line is out of range for any OS call.
        (run_dir / LOCK_FILENAME).write_text("99999999999999999999\n", encoding="utf-8")

        # Must not raise; and the dir must survive (treated as live).
        cleanup_old_runs(0, str(tmp_path))
        assert run_dir.exists(), "Out-of-range-PID dir must be treated as live (not deleted)"


class TestStderrShimModule:
    """C-2: the stderr-buffering machinery lives in its own module.

    ``_StderrBufferShim``, ``_BinaryStderrBufferShim``, and the
    ``_buffered_stderr_while`` context manager were embedded in
    run_magi.py, bloating the orchestrator. Extracting them to
    stderr_shim.py keeps run_magi focused on orchestration and makes
    the shim machinery independently testable.
    """

    def test_stderr_shim_module_importable(self):
        """The stderr_shim module must be importable by its short name."""
        import importlib

        module = importlib.import_module("stderr_shim")
        assert module is not None

    def test_stderr_shim_exposes_expected_symbols(self):
        """stderr_shim must export the three shim primitives."""
        import stderr_shim

        assert hasattr(stderr_shim, "_StderrBufferShim")
        assert hasattr(stderr_shim, "_BinaryStderrBufferShim")
        assert hasattr(stderr_shim, "_buffered_stderr_while")

    def test_run_magi_does_not_reexport_private_shim_names(self):
        """Regression (v2.1.1): ``run_magi`` must not re-export the
        underscored shim names.

        The earlier pattern ``__all__ = [..., "_StderrBufferShim", ...]``
        was contradictory: an underscore says "private", yet ``__all__``
        says "part of the star-import contract". Tests that need the
        shims import them from ``stderr_shim`` directly — the single
        owner of that API.
        """
        import run_magi

        for private in ("_StderrBufferShim", "_BinaryStderrBufferShim"):
            assert not hasattr(run_magi, private), (
                f"run_magi must not re-export {private}; import from stderr_shim instead."
            )
        # ``_buffered_stderr_while`` is still imported for internal use,
        # so it is reachable as an attribute, but it must not appear in
        # ``__all__`` — asserted separately in
        # ``TestAllDoesNotExportPrivateShimNames``.


class TestModelsModule:
    """C-1: MODEL_IDS and VALID_MODELS live in a dedicated models module.

    Bumping a model ID must be a one-line change to a data module, not
    an edit to the orchestration code in run_magi.py.
    """

    def test_models_module_importable(self):
        """The models module must be importable by its short name."""
        import importlib

        module = importlib.import_module("models")
        assert module is not None

    def test_model_ids_contains_expected_keys(self):
        """MODEL_IDS must map the three short names to Anthropic model IDs."""
        from models import MODEL_IDS

        assert set(MODEL_IDS.keys()) == {"opus", "sonnet", "haiku"}
        assert all(isinstance(v, str) and v for v in MODEL_IDS.values())

    def test_every_short_name_resolves_to_its_pinned_id(self):
        """All three resolved IDs are pinned, not just the one the backend test covers.

        `test_trio_executor` asserts the resolved ID for ``opus`` only, so a
        typo in the ``sonnet`` or ``haiku`` value would ship invisible to the
        suite: nothing else in the repository reads a model ID, and the CLI
        rejects a bad one only at runtime, on a paid call.
        """
        from models import MODEL_IDS

        assert dict(MODEL_IDS) == {
            "opus": "claude-opus-5",
            "sonnet": "claude-sonnet-5",
            "haiku": "claude-haiku-4-5",
        }

    def test_no_model_id_carries_a_date_suffix(self):
        """The 5.4.0 aliases-only invariant, executed rather than asserted in prose.

        ``haiku`` was pinned to ``claude-haiku-4-5-20251001`` until 5.4.0. A
        dated snapshot ages out silently, so the registry docstring now claims
        every ID is a bare alias — a claim worth nothing unless something runs
        it.

        Yes, the pinned-dict test above already implies this for *today's*
        values. This one outlives them: it is what a future contributor editing
        the registry trips over, and it states the rule rather than the data.
        The pattern is deliberately **unanchored** — a date is a date wherever
        it sits (``claude-opus-4-5@20251101`` is the Vertex form), so anchoring
        it to the end would advertise a wider invariant than it enforces.
        """
        import re

        from models import MODEL_IDS

        dated = {k: v for k, v in MODEL_IDS.items() if re.search(r"\d{8}", v)}
        assert not dated, (
            f"model IDs carrying a date: {dated}. The registry promises aliases "
            f"only; use the bare alias (e.g. 'claude-haiku-4-5')."
        )

    def test_valid_models_derived_from_model_ids(self):
        """VALID_MODELS must stay in lockstep with MODEL_IDS.keys()."""
        from models import MODEL_IDS, VALID_MODELS

        assert set(VALID_MODELS) == set(MODEL_IDS.keys())

    def test_run_magi_reexports_model_ids_from_models_module(self):
        """run_magi.MODEL_IDS must be the same object as models.MODEL_IDS.

        Reference identity (``is``) — not merely equality — rules out
        accidental shadowing where run_magi keeps its own local copy
        that could drift from the canonical source.
        """
        import models
        import run_magi

        assert run_magi.MODEL_IDS is models.MODEL_IDS

    def test_run_magi_reexports_valid_models_from_models_module(self):
        """Same identity guarantee for VALID_MODELS."""
        import models
        import run_magi

        assert run_magi.VALID_MODELS is models.VALID_MODELS


class _FakeDisplay:
    """Test double that records update() calls without writing to any stream."""

    def __init__(self, *args, **kwargs):
        self.calls: list[tuple[str, str]] = []

    def update(self, agent: str, state: str) -> None:
        self.calls.append((agent, state))

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass


def _ok_result(name: str) -> dict:
    return {
        "agent": name,
        "verdict": "approve",
        "confidence": 0.9,
        "summary": f"{name} OK",
        "reasoning": "Fine",
        "findings": [],
        "recommendation": "Merge",
    }


class TestTrackedLaunchStatusUpdates:
    """Verify tracked_launch wiring between run_orchestrator and StatusDisplay."""

    @pytest.mark.asyncio
    async def test_success_path_emits_running_then_success(self, tmp_path, monkeypatch):
        import run_magi

        instances: list[_FakeDisplay] = []

        def factory(*args, **kwargs):
            inst = _FakeDisplay()
            instances.append(inst)
            return inst

        monkeypatch.setattr(run_magi, "StatusDisplay", factory)

        async def mock_launch(agent_name, *args, **kwargs):
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert len(instances) == 1
        calls = instances[0].calls
        for name in ("melchior", "balthasar", "caspar"):
            assert (name, "running") in calls
            assert (name, "success") in calls
            assert (name, "failed") not in calls
            assert (name, "timeout") not in calls

    @pytest.mark.asyncio
    async def test_builtin_timeout_error_emits_timeout(self, tmp_path, monkeypatch):
        import run_magi

        instances: list[_FakeDisplay] = []
        monkeypatch.setattr(
            run_magi,
            "StatusDisplay",
            lambda *a, **kw: instances.append(_FakeDisplay()) or instances[-1],
        )

        async def mock_launch(agent_name, *args, **kwargs):
            if agent_name == "caspar":
                raise TimeoutError("builtin timeout")
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert ("caspar", "timeout") in instances[0].calls
        assert ("caspar", "failed") not in instances[0].calls

    @pytest.mark.asyncio
    async def test_asyncio_timeout_error_emits_timeout(self, tmp_path, monkeypatch):
        """Python 3.9/3.10: asyncio.TimeoutError must be treated as timeout too."""
        import run_magi

        instances: list[_FakeDisplay] = []
        monkeypatch.setattr(
            run_magi,
            "StatusDisplay",
            lambda *a, **kw: instances.append(_FakeDisplay()) or instances[-1],
        )

        async def mock_launch(agent_name, *args, **kwargs):
            if agent_name == "caspar":
                raise asyncio.TimeoutError("asyncio timeout")
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert ("caspar", "timeout") in instances[0].calls
        assert ("caspar", "failed") not in instances[0].calls

    @pytest.mark.asyncio
    async def test_generic_exception_emits_failed(self, tmp_path, monkeypatch):
        import run_magi

        instances: list[_FakeDisplay] = []
        monkeypatch.setattr(
            run_magi,
            "StatusDisplay",
            lambda *a, **kw: instances.append(_FakeDisplay()) or instances[-1],
        )

        async def mock_launch(agent_name, *args, **kwargs):
            if agent_name == "caspar":
                raise RuntimeError("boom")
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert ("caspar", "failed") in instances[0].calls
        assert ("caspar", "timeout") not in instances[0].calls

    @pytest.mark.asyncio
    async def test_show_status_false_skips_display(self, tmp_path, monkeypatch):
        import run_magi

        created: list[int] = []
        monkeypatch.setattr(
            run_magi,
            "StatusDisplay",
            lambda *a, **kw: created.append(1) or _FakeDisplay(),
        )

        async def mock_launch(agent_name, *args, **kwargs):
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
            show_status=False,
        )

        assert created == []

    @pytest.mark.asyncio
    async def test_cancelled_error_marks_display_failed(self, tmp_path, monkeypatch):
        """W4: CancelledError in an agent must mark its display row as failed."""
        import run_magi

        instances: list[_FakeDisplay] = []
        monkeypatch.setattr(
            run_magi,
            "StatusDisplay",
            lambda *a, **kw: instances.append(_FakeDisplay()) or instances[-1],
        )

        async def mock_launch(agent_name, *args, **kwargs):
            if agent_name == "caspar":
                raise asyncio.CancelledError()
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        result = await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert ("caspar", "running") in instances[0].calls
        assert ("caspar", "failed") in instances[0].calls
        # caspar's row must not be left in "running" state and must not
        # be marked as "success".
        assert ("caspar", "success") not in instances[0].calls
        assert result.get("degraded") is True

    @pytest.mark.asyncio
    async def test_display_start_failure_falls_through_gracefully(
        self, tmp_path, monkeypatch, capsys
    ):
        """A raised ``display.start()`` must not block the analysis."""
        import run_magi

        class _FailingStartDisplay:
            def __init__(self, *args, **kwargs):
                self.updates: list[tuple[str, str]] = []
                self.stop_called = False

            def update(self, agent: str, state: str) -> None:
                self.updates.append((agent, state))

            async def start(self) -> None:
                raise RuntimeError("simulated start failure")

            async def stop(self) -> None:
                self.stop_called = True

        instances: list[_FailingStartDisplay] = []

        def factory(*args, **kwargs):
            inst = _FailingStartDisplay()
            instances.append(inst)
            return inst

        monkeypatch.setattr(run_magi, "StatusDisplay", factory)

        async def mock_launch(agent_name, *args, **kwargs):
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        result = await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        assert result["consensus"]["consensus"] == "STRONG GO"
        assert len(instances) == 1
        # Display was dropped, so stop() is never called and no further
        # ``update()`` calls reach it after the start() failure — the
        # tracked_launch closure must see ``display is None``.
        assert instances[0].stop_called is False
        assert instances[0].updates == [], (
            f"No updates must reach a failed-start display, got {instances[0].updates}"
        )

        captured = capsys.readouterr()
        assert "status display failed to start" in captured.err

    @pytest.mark.asyncio
    async def test_display_update_errors_do_not_mask_original_exception(
        self, tmp_path, monkeypatch
    ):
        """If display.update() raises during shutdown, the real error must win."""
        import run_magi

        class _BrokenDisplay:
            def __init__(self, *args, **kwargs):
                self.stop_called = False

            def update(self, agent: str, state: str) -> None:
                raise RuntimeError("display is broken")

            async def start(self) -> None:
                pass

            async def stop(self) -> None:
                self.stop_called = True

        monkeypatch.setattr(run_magi, "StatusDisplay", _BrokenDisplay)

        async def mock_launch(agent_name, *args, **kwargs):
            if agent_name == "caspar":
                raise ValueError("original failure")
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        # The orchestrator must still return (degraded) — the BrokenDisplay
        # update call must not propagate and mask caspar's ValueError.
        result = await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )
        assert result.get("degraded") is True
        assert "caspar" in result.get("failed_agents", [])


# The ``claude -p --output-format json`` envelope wraps the agent's TEXT as a string
# under ``result`` -- and that text, since MS2, is the delimited block.


class TestTaskkillTimeoutBudget:
    """Regression (v2.1.1): ``_TASKKILL_TIMEOUT`` must be independent of
    ``_PROC_WAIT_REAP_TIMEOUT`` so a slow ``taskkill`` does not consume
    the ``proc.wait()`` budget and fire a misleading orphan warning.
    """

    def test_taskkill_timeout_is_separate_constant(self):
        """The two timeouts are distinct module-level constants and
        operators can tune them without conflating the budgets.
        """
        from subprocess_utils import PROC_WAIT_REAP_TIMEOUT, TASKKILL_TIMEOUT

        # Both are floats > 0 — the exact values may change over time,
        # but they must live in separate constants so one slow call does
        # not poison the other's observability.
        assert isinstance(TASKKILL_TIMEOUT, float)
        assert isinstance(PROC_WAIT_REAP_TIMEOUT, float)
        assert TASKKILL_TIMEOUT > 0
        assert PROC_WAIT_REAP_TIMEOUT > 0

    def test_windows_kill_tree_uses_taskkill_timeout(self, monkeypatch):
        """``windows_kill_tree`` must pass ``TASKKILL_TIMEOUT`` to
        ``subprocess.run``, not ``PROC_WAIT_REAP_TIMEOUT`` — otherwise
        collapsing the two constants back into one would pass silently.
        """
        import sys as _sys

        if _sys.platform != "win32":
            pytest.skip("Windows-only path")

        import subprocess_utils

        captured: dict = {}

        def fake_run(argv, **kwargs):
            captured.update(kwargs)

            class _Completed:
                returncode = 0

            return _Completed()

        monkeypatch.setattr(subprocess_utils.subprocess, "run", fake_run)
        subprocess_utils.windows_kill_tree(54321)
        assert captured.get("timeout") == subprocess_utils.TASKKILL_TIMEOUT


class TestAllDoesNotExportPrivateShimNames:
    """Regression (v2.1.1): ``__all__`` must not expose underscore-prefixed
    names from ``stderr_shim`` — the shims are private to that module
    and tests should import them from ``stderr_shim`` directly.
    """

    def test_all_has_no_underscore_entries(self):
        from run_magi import __all__

        underscored = [name for name in __all__ if name.startswith("_")]
        assert not underscored, (
            f"__all__ must not expose private names: {underscored!r}. "
            "Tests needing the shims should import from stderr_shim."
        )

    def test_all_exposes_public_api(self):
        """The public API kept in __all__ must still be reachable."""
        from run_magi import __all__

        assert "MODEL_IDS" in __all__
        assert "VALID_MODELS" in __all__
        assert "resolve_model" in __all__


class TestSafeDisplayUpdate:
    """Verify ``_safe_display_update`` swallows display errors during shutdown."""

    def test_none_display_is_noop(self):
        from run_magi import _DisplayLogGate, _safe_display_update

        _safe_display_update(None, "melchior", "running", _DisplayLogGate())  # must not raise

    def test_exception_is_swallowed(self):
        from run_magi import _DisplayLogGate, _safe_display_update

        class _Broken:
            def update(self, agent: str, state: str) -> None:
                raise RuntimeError("broken")

        _safe_display_update(_Broken(), "melchior", "running", _DisplayLogGate())

    def test_first_exception_logged_subsequent_silent(self, capsys):
        """A broken display must surface its first error to stderr so the
        operator knows the live tree is blind, but subsequent errors stay
        silent to prevent the redraw path from flooding the log on every
        tick. The real shutdown signal from the caller is still preserved
        because ``_safe_display_update`` never re-raises."""
        from run_magi import _DisplayLogGate, _safe_display_update

        gate = _DisplayLogGate()

        class _Broken:
            def update(self, agent: str, state: str) -> None:
                raise RuntimeError("boom")

        broken = _Broken()
        _safe_display_update(broken, "melchior", "running", gate)
        _safe_display_update(broken, "balthasar", "running", gate)
        _safe_display_update(broken, "caspar", "running", gate)

        captured = capsys.readouterr()
        assert captured.err.count("status display") == 1, (
            "First failure must be logged exactly once; subsequent failures must stay silent."
        )
        assert "boom" in captured.err

    def test_fresh_gate_per_run_rearms_log(self, capsys):
        """Each run gets a new ``_DisplayLogGate``, so the first failure of
        every run surfaces to stderr. Without per-run isolation a long-lived
        host that reuses the module would never see display failures after
        the first run.
        """
        from run_magi import _DisplayLogGate, _safe_display_update

        class _Broken:
            def update(self, agent: str, state: str) -> None:
                raise RuntimeError("boom")

        broken = _Broken()
        # Run 1.
        _safe_display_update(broken, "melchior", "running", _DisplayLogGate())
        # Run 2 (separate gate).
        _safe_display_update(broken, "melchior", "running", _DisplayLogGate())

        captured = capsys.readouterr()
        assert captured.err.count("status display") == 2, (
            "A fresh gate per run must re-arm the first-failure log."
        )

    def test_successful_update_propagates(self):
        from run_magi import _DisplayLogGate, _safe_display_update

        class _Recorder:
            def __init__(self):
                self.calls: list[tuple[str, str]] = []

            def update(self, agent: str, state: str) -> None:
                self.calls.append((agent, state))

        rec = _Recorder()
        _safe_display_update(rec, "melchior", "running", _DisplayLogGate())
        assert rec.calls == [("melchior", "running")]

    def test_base_exception_is_swallowed(self):
        """The helper's contract explicitly names ``CancelledError`` and
        ``KeyboardInterrupt`` (both ``BaseException`` subclasses) as
        shutdown-path failures it must not propagate. ``tracked_launch``
        is wrapped in ``except BaseException`` and relies on this helper
        returning normally so the outer ``raise`` re-raises the *original*
        signal instead of whatever the display raised on the way down.
        """
        import asyncio

        from run_magi import _DisplayLogGate, _safe_display_update

        gate = _DisplayLogGate()

        class _CancelledRaiser:
            def update(self, agent: str, state: str) -> None:
                raise asyncio.CancelledError("display cancelled mid-shutdown")

        class _SystemExitRaiser:
            def update(self, agent: str, state: str) -> None:
                raise SystemExit(2)

        # Neither call may propagate — the documented contract says the
        # helper swallows shutdown-path failures so the caller's own
        # ``raise`` preserves the original exception.
        _safe_display_update(_CancelledRaiser(), "melchior", "failed", gate)
        _safe_display_update(_SystemExitRaiser(), "caspar", "failed", gate)


class TestReapAndDrainStderr:
    """Verify timeout warning when a killed subprocess fails to exit."""

    def test_warns_when_proc_wait_times_out(self, capsys, monkeypatch):
        """If ``proc.wait()`` still hasn't returned within
        ``_PROC_WAIT_REAP_TIMEOUT`` seconds after ``kill()``, the caller
        must emit a warning to stderr so an operator can notice an
        orphaned subprocess (Windows child-process-tree case). The
        function must still return the best-effort stderr buffer and
        must not raise."""
        import asyncio

        from subprocess_utils import PROC_WAIT_REAP_TIMEOUT, reap_and_drain_stderr

        class _FakeStderr:
            async def read(self) -> bytes:
                return b""

        class _FakeProc:
            pid = 9999
            stderr = _FakeStderr()
            kill_called = False

            def kill(self) -> None:
                type(self).kill_called = True

            async def wait(self) -> int:
                await asyncio.sleep(10)  # simulate hang
                return 0

        async def _fake_wait_for(awaitable, timeout):
            # Consume the coroutine so asyncio doesn't warn about it,
            # then raise to simulate the reap timeout on the wait() call.
            if timeout == PROC_WAIT_REAP_TIMEOUT:
                if asyncio.iscoroutine(awaitable):
                    awaitable.close()
                raise asyncio.TimeoutError
            return await awaitable

        monkeypatch.setattr("subprocess_utils.asyncio.wait_for", _fake_wait_for)

        proc = _FakeProc()
        result = asyncio.run(reap_and_drain_stderr(proc))  # type: ignore[arg-type]

        assert result == b""
        assert _FakeProc.kill_called is True
        captured = capsys.readouterr()
        assert "9999" in captured.err, (
            "Warning must name the unreaped subprocess so operators can identify the orphan."
        )
        assert "did not exit" in captured.err or "orphan" in captured.err.lower()

    def test_windows_invokes_taskkill_tree(self, monkeypatch):
        """On Windows, the reap path must also issue ``taskkill /F /T /PID``
        so orphan child processes (a real hazard when ``claude`` spawns
        its own helpers) do not survive a MAGI timeout.

        The existing ``proc.kill()`` is kept for signalling, and
        ``taskkill`` is invoked in addition to it — not as a replacement
        — because ``taskkill`` may fail if the binary is missing or a
        timeout cuts it off. Calling both makes the reap more robust
        without regressing the single-process case.
        """
        import asyncio
        import sys as _sys

        if _sys.platform != "win32":
            pytest.skip("Windows-only path")

        import subprocess_utils

        recorded_argv: list[list[str]] = []

        def fake_run(argv, **kwargs):
            recorded_argv.append(list(argv))

            class _Completed:
                returncode = 0

            return _Completed()

        monkeypatch.setattr(subprocess_utils.subprocess, "run", fake_run)

        class _FakeStderr:
            async def read(self) -> bytes:
                return b""

        class _FakeProc:
            pid = 12345
            stderr = _FakeStderr()

            def kill(self) -> None:
                pass

            async def wait(self) -> int:
                return 0

        asyncio.run(subprocess_utils.reap_and_drain_stderr(_FakeProc()))  # type: ignore[arg-type]

        assert any(
            argv[:4] == ["taskkill", "/F", "/T", "/PID"] and argv[4] == "12345"
            for argv in recorded_argv
        ), f"Expected taskkill invocation for pid 12345, recorded: {recorded_argv!r}"

    def test_windows_taskkill_runs_before_proc_kill(self, monkeypatch):
        """On Windows, ``taskkill /F /T /PID`` must be invoked BEFORE
        ``proc.kill()``. Calling ``proc.kill()`` first issues
        ``TerminateProcess`` against the parent, after which the
        kernel may have torn down the parent-child relationship that
        ``taskkill /T`` walks to enumerate descendants — leaving the
        orphan window the function exists to close still open.

        This is a regression guard: pre-2.1.2 the order was inverted
        and the tree-kill was effectively a no-op for child processes
        the ``claude`` CLI had spawned.
        """
        import sys as _sys

        if _sys.platform != "win32":
            pytest.skip("Windows-only path")

        import subprocess_utils

        call_order: list[str] = []

        def fake_run(argv, **kwargs):
            call_order.append("taskkill")

            class _Completed:
                returncode = 0

            return _Completed()

        monkeypatch.setattr(subprocess_utils.subprocess, "run", fake_run)

        class _FakeStderr:
            async def read(self) -> bytes:
                return b""

        class _FakeProc:
            pid = 99999
            stderr = _FakeStderr()

            def kill(self) -> None:
                call_order.append("proc_kill")

            async def wait(self) -> int:
                return 0

        asyncio.run(subprocess_utils.reap_and_drain_stderr(_FakeProc()))  # type: ignore[arg-type]

        assert call_order, "expected at least one of taskkill / proc_kill to fire"
        assert call_order[0] == "taskkill", (
            f"taskkill must run before proc.kill(); recorded order: {call_order!r}"
        )
        assert "proc_kill" in call_order, (
            "proc.kill() must still be invoked after the tree-kill so the "
            "asyncio.subprocess wrapper observes the exit cleanly."
        )


class TestBufferedStderrWhile:
    """Structural enforcement of the display-active stderr-quiet invariant (W3)."""

    def test_noop_when_inactive(self):
        """When active=False, sys.stderr is untouched and writes pass through."""
        from run_magi import _buffered_stderr_while

        original = sys.stderr
        with _buffered_stderr_while(active=False):
            assert sys.stderr is original

    def test_buffers_writes_when_active(self, capsys):
        """When active=True, writes are buffered and replayed on context exit."""
        from run_magi import _buffered_stderr_while

        with _buffered_stderr_while(active=True):
            print("line 1", file=sys.stderr)
            print("line 2", file=sys.stderr)
            # Nothing should have reached real stderr yet.
            captured_mid = capsys.readouterr()
            assert captured_mid.err == ""

        # After context exit, buffered content is replayed.
        captured_after = capsys.readouterr()
        assert "line 1" in captured_after.err
        assert "line 2" in captured_after.err

    def test_restores_original_stderr_on_exit(self):
        """The original sys.stderr reference must be restored after the context."""
        from run_magi import _buffered_stderr_while

        original = sys.stderr
        with _buffered_stderr_while(active=True):
            assert sys.stderr is not original
        assert sys.stderr is original

    def test_proxies_non_write_attributes(self):
        """The shim must proxy encoding/isatty/fileno to the real stderr."""
        from run_magi import _buffered_stderr_while

        real_encoding = getattr(sys.stderr, "encoding", None)
        with _buffered_stderr_while(active=True):
            # isatty() and encoding come from the real stderr via __getattr__.
            assert sys.stderr.encoding == real_encoding
            # The shim is not the real stream.
            assert sys.stderr is not sys.__stderr__

    def test_restores_stderr_even_on_exception(self):
        """Context manager must restore stderr when the body raises."""
        from run_magi import _buffered_stderr_while

        original = sys.stderr
        with pytest.raises(RuntimeError):
            with _buffered_stderr_while(active=True):
                raise RuntimeError("boom")
        assert sys.stderr is original

    def test_binary_buffer_writes_are_intercepted(self, capsys):
        """Writes through ``sys.stderr.buffer.write`` must also be buffered."""
        from run_magi import _buffered_stderr_while

        with _buffered_stderr_while(active=True):
            shim_buffer = getattr(sys.stderr, "buffer", None)
            if shim_buffer is None:
                pytest.skip("pytest capture stream has no .buffer attribute")
            shim_buffer.write(b"binary diag line\n")
            captured_mid = capsys.readouterr()
            assert captured_mid.err == ""

        captured_after = capsys.readouterr()
        assert "binary diag line" in captured_after.err

    def test_shim_buffer_attribute_exists_when_real_has_buffer(self):
        """The shim must expose a ``.buffer`` shim when the real stderr has one."""
        from stderr_shim import _BinaryStderrBufferShim, _StderrBufferShim

        class _FakeBinary:
            def write(self, data: bytes) -> int:
                return len(data)

            def flush(self) -> None:
                pass

        class _FakeStderr:
            def __init__(self):
                self.buffer = _FakeBinary()

            def write(self, data: str) -> int:
                return len(data)

            def flush(self) -> None:
                pass

        text_buffer: list[str] = []
        shim = _StderrBufferShim(_FakeStderr(), text_buffer)
        assert shim.buffer is not None
        assert isinstance(shim.buffer, _BinaryStderrBufferShim)

        shim.buffer.write(b"hello\n")
        assert text_buffer == ["hello\n"]

    def test_shim_buffer_none_when_real_has_no_buffer(self):
        """When the real stderr lacks ``.buffer``, the shim's ``.buffer`` is None."""
        import io

        from stderr_shim import _StderrBufferShim

        text_buffer: list[str] = []
        shim = _StderrBufferShim(io.StringIO(), text_buffer)
        assert shim.buffer is None

    @pytest.mark.asyncio
    async def test_orchestrator_buffers_stderr_during_gather(self, tmp_path, monkeypatch, capsys):
        """End-to-end: writes from tracked tasks are buffered, then flushed."""
        import run_magi

        monkeypatch.setattr(run_magi, "StatusDisplay", lambda *a, **kw: _FakeDisplay())

        async def mock_launch(agent_name, *args, **kwargs):
            # Simulate a task that writes to stderr mid-run.
            print(f"diag from {agent_name}", file=sys.stderr)
            return _ok_result(agent_name)

        monkeypatch.setattr(run_magi, "ClaudeTrio", _trio_from_launch(mock_launch))

        await run_magi.run_orchestrator(
            agents_dir=str(tmp_path),
            prompt="test",
            output_dir=str(tmp_path),
            timeout=300,
        )

        captured = capsys.readouterr()
        # Diagnostic writes must have been replayed after the display stopped.
        assert "diag from melchior" in captured.err
        assert "diag from balthasar" in captured.err
        assert "diag from caspar" in captured.err

    def test_replay_oserror_does_not_mask_body_exception(self):
        """If the buffered-stderr replay raises ``OSError`` (the real
        stderr is closed, the parent pipe is dead, the file descriptor
        is gone), the original exception in flight from the body must
        propagate — the write failure during cleanup must not shadow
        the root cause.

        Pre-2.1.2 the ``finally`` clause did ``saved.write(...);
        saved.flush()`` unguarded. A ``BrokenPipeError`` during replay
        would raise out of the context manager and overwrite the body's
        exception, hiding the real failure from the operator.
        """
        from stderr_shim import _buffered_stderr_while

        class _BrokenStderr:
            encoding = "utf-8"
            buffer = None

            def write(self, data: str) -> int:
                raise BrokenPipeError("pipe closed during replay")

            def flush(self) -> None:
                pass

            def isatty(self) -> bool:
                return False

        saved = sys.stderr
        sys.stderr = _BrokenStderr()  # type: ignore[assignment]
        try:
            with pytest.raises(RuntimeError, match="root cause"):
                with _buffered_stderr_while(active=True):
                    print("buffered diagnostic", file=sys.stderr)
                    raise RuntimeError("root cause")
        finally:
            sys.stderr = saved

    def test_replay_oserror_alone_is_swallowed(self):
        """When the body succeeds but the replay raises ``OSError``,
        the context manager must exit cleanly. Re-raising the write
        failure from a cleanup-only path would crash the orchestrator
        on the way out for what is purely a diagnostics-delivery
        problem.
        """
        from stderr_shim import _buffered_stderr_while

        class _BrokenStderr:
            encoding = "utf-8"
            buffer = None

            def write(self, data: str) -> int:
                raise OSError(32, "Broken pipe")

            def flush(self) -> None:
                pass

            def isatty(self) -> bool:
                return False

        saved = sys.stderr
        sys.stderr = _BrokenStderr()  # type: ignore[assignment]
        try:
            with _buffered_stderr_while(active=True):
                print("diag that will fail to replay", file=sys.stderr)
        finally:
            sys.stderr = saved


class TestSingleShotRetry:
    """2.2.0: single-shot retry when an agent fails schema validation.

    Contract driven by these tests:

    * When :func:`launch_agent` raises :class:`ValidationError`,
      :func:`run_orchestrator` retries that specific agent **once** with
      corrective feedback appended to the prompt.
    * Retry fires **only** on :class:`ValidationError`. ``TimeoutError``,
      ``RuntimeError``, ``ValueError``, ``asyncio.CancelledError``, and any
      other exception flow through the existing degraded-mode path
      unchanged.
    * Each attempt receives the full ``--timeout`` budget. The retry is
      not given a reduced ceiling, so operators never see a doubled wall
      clock but always see the full configured per-attempt budget.
    * A ``retrying`` display state is emitted between ``running`` and the
      terminal state (``success`` / ``failed``) for the retried agent.
    * If the retry succeeds, the run completes with full 3-agent
      consensus and ``degraded`` is **not** set.
    * If the retry also raises ``ValidationError`` (or any other
      exception), the agent is dropped and the run continues on the
      surviving agents under the pre-existing 2-agent minimum rule.
    """

    @staticmethod
    def _valid(agent: str) -> dict[str, Any]:
        """Helper: build a schema-valid agent output dict."""
        return {
            "agent": agent,
            "verdict": "approve",
            "confidence": 0.85,
            "summary": f"{agent} OK",
            "reasoning": "Fine",
            "findings": [],
            "recommendation": "Merge",
        }

    @pytest.mark.asyncio
    async def test_schema_failure_triggers_retry_success(self, tmp_path):
        """First call raises ValidationError, second call succeeds.

        The orchestrator must retry the single failing agent and emerge
        with a full 3-agent consensus, no ``degraded`` flag set.
        """
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar" and call_counts[agent_name] == 1:
                raise ValidationError("missing keys: ['recommendation']")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result.get("degraded") is not True, (
                "retry that succeeds must not leave degraded flag set"
            )
            assert len(result["agents"]) == 3
            assert call_counts["caspar"] == 2, "caspar must be retried exactly once"
            assert call_counts["melchior"] == 1, "melchior must not be retried"
            assert call_counts["balthasar"] == 1, "balthasar must not be retried"

    @pytest.mark.asyncio
    async def test_retry_also_fails_degraded_mode(self, tmp_path):
        """Both attempts raise ValidationError → agent dropped, degraded=True."""
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar":
                raise ValidationError("missing keys: ['recommendation']")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result["degraded"] is True
            assert "caspar" in result["failed_agents"]
            assert len(result["agents"]) == 2
            assert call_counts["caspar"] == 2, (
                "caspar must be attempted exactly twice (initial + one retry)"
            )

    @pytest.mark.asyncio
    async def test_two_agents_both_exhaust_retries_raises(self, tmp_path):
        """Two agents fail both attempts → only one survivor → RuntimeError.

        The 2-agent minimum is unchanged by retry. If two agents burn
        through their retry budget, the run must raise the same
        ``RuntimeError`` it raises today — retry does not lower the
        consensus floor.
        """
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name in ("caspar", "melchior"):
                raise ValidationError(f"missing keys for {agent_name}")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            with pytest.raises(RuntimeError, match="fewer than 2"):
                await run_orchestrator(
                    agents_dir=str(tmp_path),
                    prompt="test",
                    output_dir=str(tmp_path),
                    timeout=300,
                )

    @pytest.mark.asyncio
    async def test_timeout_does_not_trigger_retry(self, tmp_path):
        """``TimeoutError`` must not trigger retry (non-goal for 2.2.0)."""
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar":
                raise TimeoutError(f"agent {agent_name} timed out")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result["degraded"] is True
            assert "caspar" in result["failed_agents"]
            assert call_counts["caspar"] == 1, (
                "timeout must not be retried — retry scope is schema only"
            )

    @pytest.mark.asyncio
    async def test_runtime_error_does_not_trigger_retry(self, tmp_path):
        """``RuntimeError`` (non-zero exit) must not trigger retry."""
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar":
                raise RuntimeError(f"agent {agent_name} exited non-zero")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
            assert result["degraded"] is True
            assert call_counts["caspar"] == 1, "subprocess exit errors must not be retried"

    @pytest.mark.asyncio
    async def test_retry_uses_full_timeout_budget(self, tmp_path):
        """Each attempt receives the full ``timeout`` kwarg, not a reduced one.

        Operators configure ``--timeout`` as a per-attempt ceiling. The
        retry must honor the same ceiling; halving it (or consuming the
        first attempt's remaining budget) would introduce silent behavior
        the docs do not promise.
        """
        from run_magi import run_orchestrator

        captured_timeouts: dict[str, list[int]] = {
            "melchior": [],
            "balthasar": [],
            "caspar": [],
        }
        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            captured_timeouts[agent_name].append(timeout)
            call_counts[agent_name] += 1
            if agent_name == "caspar" and call_counts[agent_name] == 1:
                raise ValidationError("schema fail, retry please")
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert captured_timeouts["caspar"] == [300, 300], (
            "retry must be launched with the full per-agent timeout budget"
        )

    @pytest.mark.asyncio
    async def test_retry_injects_validation_error_feedback(self, tmp_path):
        """The retry prompt must carry corrective feedback from the error.

        Contract: the second call to ``launch_agent`` receives a prompt
        that (a) contains the original user prompt and (b) contains the
        ValidationError message so the model can self-correct. The
        feedback block format is implementation-defined but the error
        text must be substring-present.
        """
        from run_magi import run_orchestrator

        error_msg = "Agent output missing keys: ['recommendation']"
        captured_prompts: dict[str, list[str]] = {
            "melchior": [],
            "balthasar": [],
            "caspar": [],
        }
        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            captured_prompts[agent_name].append(prompt)
            call_counts[agent_name] += 1
            if agent_name == "caspar" and call_counts[agent_name] == 1:
                raise ValidationError(error_msg)
            return TestSingleShotRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="ORIGINAL-USER-PROMPT-TOKEN",
                output_dir=str(tmp_path),
                timeout=300,
            )

        assert len(captured_prompts["caspar"]) == 2
        first_prompt, retry_prompt = captured_prompts["caspar"]
        assert first_prompt == "ORIGINAL-USER-PROMPT-TOKEN", (
            "first call must receive the untouched user prompt"
        )
        assert "ORIGINAL-USER-PROMPT-TOKEN" in retry_prompt, (
            "retry prompt must preserve the original user prompt"
        )
        assert "recommendation" in retry_prompt, (
            "retry prompt must surface the ValidationError message so the "
            "model can self-correct the specific missing field"
        )

    @pytest.mark.asyncio
    async def test_retry_emits_retrying_display_state(self, tmp_path):
        """A ``retrying`` display state must appear between running and the
        terminal state for the agent that hit ValidationError.

        Other agents must not see a ``retrying`` update.
        """
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}
        display_events: list[tuple[str, str]] = []

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar" and call_counts[agent_name] == 1:
                raise ValidationError("schema fail")
            return TestSingleShotRetry._valid(agent_name)

        def capture_update(display, name, state, log_gate):
            display_events.append((name, state))

        with (
            patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)),
            patch("run_magi._safe_display_update", side_effect=capture_update),
        ):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
                show_status=True,
            )

        caspar_states = [state for name, state in display_events if name == "caspar"]
        assert "retrying" in caspar_states, (
            "caspar must transition through a 'retrying' state before success"
        )
        # Order: running → retrying → success
        running_idx = caspar_states.index("running")
        retrying_idx = caspar_states.index("retrying")
        success_idx = caspar_states.index("success")
        assert running_idx < retrying_idx < success_idx, (
            f"caspar state order violated: {caspar_states}"
        )

        for other in ("melchior", "balthasar"):
            other_states = [state for name, state in display_events if name == other]
            assert "retrying" not in other_states, (
                f"{other} must not emit 'retrying' — only the failing agent retries"
            )


class TestJsonDecodeRetry:
    """2.2.4: retry also fires on ``json.JSONDecodeError`` from parse_agent_output.

    Background: 2.2.0 scoped retry to :class:`ValidationError` only. A
    production ``iter 2 catastrophic failure`` (post-2.2.3) lost two of
    three agents to ``json.JSONDecodeError`` raised inside
    :func:`parse_agent_output.parse_agent_output` BEFORE
    :func:`validate.load_agent_output` could wrap the failure into
    ``ValidationError``. Without retry, both agents were dropped and
    synthesis aborted on the 2-agent minimum.

    2.2.4 widens the retry trigger to ``(ValidationError,
    json.JSONDecodeError)``. ``ValueError`` is **not** added to the
    trigger set: ``ValueError`` is also raised by ``resolve_model`` for
    invalid model short names (where retry is pointless — same input
    yields the same error) and by ``parse_agent_output._extract_text``
    for unrecognized Anthropic CLI output shapes (a structural change
    that needs a parser update, not a retry).

    Telemetry contract is unchanged: the `retried_agents` field
    introduced in 2.2.1 records the agent regardless of whether the
    triggering exception was ValidationError or JSONDecodeError.
    """

    @staticmethod
    def _valid(agent: str) -> dict[str, Any]:
        return {
            "agent": agent,
            "verdict": "approve",
            "confidence": 0.85,
            "summary": f"{agent} OK",
            "reasoning": "Fine",
            "findings": [],
            "recommendation": "Merge",
        }

    @pytest.mark.asyncio
    async def test_json_decode_error_triggers_retry_success(self, tmp_path):
        """First attempt raises json.JSONDecodeError, retry succeeds.

        The orchestrator must retry the agent and emerge with a full
        3-agent consensus, no `degraded` flag, and the agent listed in
        `retried_agents` so downstream telemetry sees the recovery.
        """
        import json as _json

        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "melchior" and call_counts[agent_name] == 1:
                # Simulate the exact failure mode reported in production:
                # parse_agent_output called json.loads on truncated text
                # and json raised JSONDecodeError.
                raise _json.JSONDecodeError("Expecting value", "truncated output...", 142)
            return TestJsonDecodeRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result.get("degraded") is not True, (
            "JSONDecodeError that recovered on retry must not leave "
            "degraded set — full 3-agent consensus is restored"
        )
        assert len(result["agents"]) == 3
        assert result.get("retried_agents") == ["melchior"], (
            "retried_agents must record the recovery regardless of "
            "whether the triggering exception was ValidationError or "
            "JSONDecodeError"
        )
        assert call_counts["melchior"] == 2

    @pytest.mark.asyncio
    async def test_json_decode_error_retry_also_fails_degrades(self, tmp_path):
        """Both attempts raise json.JSONDecodeError → agent dropped.

        Mirrors the ValidationError "retry-also-fails" path: the agent
        appears in BOTH `retried_agents` (it took the retry path) AND
        `failed_agents` (it ultimately failed). The intersection
        identifies the retry-also-failed cohort downstream tooling
        cares about.
        """
        import json as _json

        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name == "balthasar":
                raise _json.JSONDecodeError("Unterminated string", "broken", 50)
            return TestJsonDecodeRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result["degraded"] is True
        assert "balthasar" in result["failed_agents"]
        assert result.get("retried_agents") == ["balthasar"], (
            "retried_agents records every agent that took the retry "
            "path, including those whose retry also failed"
        )

    @pytest.mark.asyncio
    async def test_value_error_from_parse_does_not_retry(self, tmp_path):
        """``ValueError`` is **out of scope** for retry — explicit boundary.

        ``ValueError`` is raised by both ``parse_agent_output`` (for
        unrecognized output shapes) and ``resolve_model`` (for invalid
        model short names). The latter is a configuration error where
        retry is pointless; the former is a structural change that
        needs a parser fix, not a retry. Catching ValueError would
        retry on both paths, masking the configuration bug and wasting
        a subprocess on a structural one.

        This test pins the boundary so a future ``except (ValidationError,
        JSONDecodeError, ValueError)`` change cannot slip past CI.
        """
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar":
                raise ValueError("Unexpected Claude CLI output type: int")
            return TestJsonDecodeRetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result["degraded"] is True
        assert "caspar" in result["failed_agents"]
        assert call_counts["caspar"] == 1, (
            "ValueError must not trigger retry — that path is reserved "
            "for JSON parse failures, not parser-shape or config errors"
        )
        assert "retried_agents" not in result, (
            "no agent took the retry path, so the field must be omitted "
            "(conditional-presence convention)"
        )


class TestRetryTelemetry:
    """2.2.1: report exposes ``retried_agents`` for downstream telemetry.

    Until 2.2.0 the only auditable signal of retry activity was
    ``degraded=true`` + ``failed_agents`` — i.e. the worst-case where
    the retry also failed. A successful retry was indistinguishable
    from a clean first-attempt run, which is exactly the case
    operators need to size to evaluate the retry budget and count.

    Contract for the new ``retried_agents`` report field:

    * Lists every agent name that hit the retry path, regardless of
      whether the retry recovered or also failed.
    * Sorted alphabetically so the JSON serialisation is byte-stable
      across runs and platforms (cleanly diff-able in audit logs).
    * Conditionally present, mirroring the existing ``degraded`` and
      ``failed_agents`` keys: omitted entirely when no retry fired,
      so 2.2.0 consumers that ignore unknown keys are unaffected.
    * Composes with ``failed_agents`` to give two derived sets:
      ``set(retried_agents) - set(failed_agents)`` is "retry recovered",
      ``set(retried_agents) & set(failed_agents)`` is "retry also failed".
    """

    @staticmethod
    def _valid(agent: str) -> dict[str, Any]:
        return {
            "agent": agent,
            "verdict": "approve",
            "confidence": 0.85,
            "summary": f"{agent} OK",
            "reasoning": "Fine",
            "findings": [],
            "recommendation": "Merge",
        }

    @pytest.mark.asyncio
    async def test_report_lists_retried_agent_when_retry_succeeds(self, tmp_path):
        """Retry-recovered: agent in ``agents`` and in ``retried_agents``."""
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            if agent_name == "caspar" and call_counts[agent_name] == 1:
                raise ValidationError("missing keys: ['recommendation']")
            return TestRetryTelemetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result.get("retried_agents") == ["caspar"], (
            "successful retry must still be recorded in retried_agents"
        )
        assert result.get("degraded") is not True
        assert "failed_agents" not in result, (
            "no failures => failed_agents must be omitted (2.1.x contract preserved)"
        )

    @pytest.mark.asyncio
    async def test_report_lists_retried_agent_when_retry_also_fails(self, tmp_path):
        """Retry-also-failed: agent in retried_agents AND failed_agents."""
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name == "caspar":
                raise ValidationError("missing keys: ['recommendation']")
            return TestRetryTelemetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result.get("retried_agents") == ["caspar"]
        assert result.get("degraded") is True
        assert result.get("failed_agents") == ["caspar"]
        # Composability check: the intersection identifies retry-also-failed
        retried = set(result["retried_agents"])
        failed = set(result["failed_agents"])
        assert retried & failed == {"caspar"}

    @pytest.mark.asyncio
    async def test_report_omits_retried_agents_field_when_no_retry(self, tmp_path):
        """Field absent (not empty list) on a clean run.

        Mirrors the conditional-presence convention used by ``degraded``
        and ``failed_agents``: keys are introduced only when their value
        is informative, so 2.2.0 consumers reading these reports never
        see a meaningless ``"retried_agents": []`` they have to filter.
        """
        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            return TestRetryTelemetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert "retried_agents" not in result, (
            "retried_agents must be omitted entirely when no agent retried "
            "(do not emit an empty list)"
        )

    @pytest.mark.asyncio
    async def test_report_lists_multiple_retried_agents_sorted(self, tmp_path):
        """Two retries (one recovers, one fails) → both listed, sorted."""
        from run_magi import run_orchestrator

        call_counts = {"melchior": 0, "balthasar": 0, "caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            call_counts[agent_name] += 1
            # melchior recovers on retry; caspar fails twice.
            if agent_name == "melchior" and call_counts[agent_name] == 1:
                raise ValidationError("missing keys for melchior")
            if agent_name == "caspar":
                raise ValidationError("missing keys for caspar")
            return TestRetryTelemetry._valid(agent_name)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
            )
        assert result.get("retried_agents") == ["caspar", "melchior"], (
            "retried_agents must list every agent that took the retry path, "
            "sorted alphabetically for byte-stable JSON"
        )
        # caspar failed both attempts; melchior recovered on retry.
        assert result.get("failed_agents") == ["caspar"]
        retried = set(result["retried_agents"])
        failed = set(result["failed_agents"])
        assert retried - failed == {"melchior"}, "retry-recovered set"
        assert retried & failed == {"caspar"}, "retry-also-failed set"


class TestCp1252Resilience:
    """2.2.6: orchestrator must not crash on Windows cp1252 environments.

    Two reproducible crash sites existed under cp1252:

    1. ``print(f"\\u26a0 WARNING: ...", file=sys.stderr)``: the warning sign
       ``\\u26a0`` (⚠) is not in cp1252's codepage (cp1252 covers
       U+0000-U+00FF plus a 0x80-0x9F extension; U+26A0 is outside).
       When MAGI runs as a subprocess (sbtdd's ``subprocess.run`` with
       ``capture_output=True``), ``sys.stderr`` is the locale-encoding
       text wrapper, which on Windows is cp1252. The print encodes
       with ``errors='strict'`` and raises ``UnicodeEncodeError``,
       crashing the orchestrator before the report is written.

    2. ``open(args.input, encoding='utf-8')``: any user input file
       written by Windows tooling with the default cp1252 encoding
       (Notepad, VS Code without explicit BOM, Python ``open()`` on
       Windows without ``encoding=``) raises ``UnicodeDecodeError`` on
       the first byte ≥0x80 that is not a valid UTF-8 start byte.

    These tests pin the contract that both sites stay non-crashing
    after 2.2.6 even when the environment locale is cp1252.
    """

    @pytest.mark.asyncio
    async def test_warning_print_does_not_crash_on_cp1252_stderr(self, tmp_path, monkeypatch):
        """Repro for crash site 1: WARNING about a failed agent must not
        encode-fail when ``sys.stderr`` is a cp1252-strict text stream.

        Pre-fix: the ``\\u26a0`` warning sign in run_orchestrator's
        WARNING messages crashes Python's ``print`` with
        ``UnicodeEncodeError`` on cp1252 locales.

        Post-fix: the message uses ASCII-only markers (``[!]`` instead
        of ``⚠``) so the print survives any encoding the parent process
        chooses for the captured stderr.
        """
        import codecs
        import io

        from run_magi import run_orchestrator

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, model="opus", backend=None
        ):
            if agent_name == "caspar":
                # Use a non-retryable error class so retry does not fire
                # and we go straight to the WARNING-then-degraded path.
                raise RuntimeError("subprocess died for the test")
            return {
                "agent": agent_name,
                "verdict": "approve",
                "confidence": 0.85,
                "summary": f"{agent_name} OK",
                "reasoning": "Fine",
                "findings": [],
                "recommendation": "Merge",
            }

        # Cp1252-strict stream: bytes that fall outside cp1252 will raise
        # UnicodeEncodeError on write. This mirrors what Python gives the
        # orchestrator when it runs as a subprocess on Windows.
        cp1252_buffer = io.BytesIO()
        cp1252_stderr = codecs.getwriter("cp1252")(cp1252_buffer, errors="strict")

        monkeypatch.setattr(sys, "stderr", cp1252_stderr)

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            # Must not raise UnicodeEncodeError. Pre-fix: it does.
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="test",
                output_dir=str(tmp_path),
                timeout=300,
                show_status=False,  # keep stderr writes direct, no buffer shim
            )

        assert result["degraded"] is True
        assert "caspar" in result["failed_agents"]

        # Sanity: the WARNING actually made it through to the cp1252 stream.
        cp1252_stderr.flush()
        emitted = cp1252_buffer.getvalue().decode("cp1252", errors="replace")
        assert "WARNING" in emitted, (
            "the test must actually exercise the WARNING-emitting path; "
            "if this assert fails the mock arrangement is wrong"
        )
        assert "⚠" not in emitted, (
            "the warning sign \\u26a0 must not be emitted to stderr — "
            "it is the exact codepoint that breaks cp1252 environments"
        )

    def test_input_file_read_handles_cp1252_bytes(self, tmp_path):
        """Repro for crash site 2: a cp1252-encoded input file must not
        crash MAGI's input loader.

        Pre-fix: the ``open(args.input, encoding='utf-8')`` at the top of
        ``main()`` raises ``UnicodeDecodeError`` on any byte ≥0x80 that
        is not a valid UTF-8 start byte (e.g., the cp1252 em dash 0x97).

        Post-fix: the read uses ``errors='replace'`` so the file content
        is decoded with replacement characters in place of invalid bytes,
        and MAGI continues with whatever readable content remains.
        """
        from run_magi import _load_input_content

        cp1252_file = tmp_path / "cp1252-input.txt"
        # b'Hello \x97 world' — \x97 is the cp1252 em dash, NOT a valid
        # UTF-8 start byte. Reading this with strict UTF-8 raises.
        cp1252_file.write_bytes("Hello — world".encode("cp1252"))

        # Must not raise UnicodeDecodeError. Pre-fix: it does.
        content, label = _load_input_content(str(cp1252_file))

        assert "Hello" in content, "ASCII portions of the file must survive"
        assert "world" in content, "ASCII portions on either side of the bad byte"
        assert label == f"File: {cp1252_file}"

    def test_load_input_content_treats_inline_text_as_string(self):
        """``_load_input_content`` returns inline text untouched when the
        argument is not a file path. This pins the boundary between
        file-read (cp1252-tolerant) and inline-text (no decode) paths.
        """
        from run_magi import _load_input_content

        content, label = _load_input_content("inline analysis text — not a path")
        assert content == "inline analysis text — not a path"
        assert label == "Inline input"


class TestUtf8ConsoleReconfigure:
    """2.2.7: structural fix for the Windows encode-side cp1252 problem.

    The 2.2.6 hotfix removed the four ``\\u26a0`` warning signs that
    were the immediate crash trigger, but ``sys.stdout`` /
    ``sys.stderr`` themselves were left bound to the cp1252 locale
    wrapper Python gives child processes on Windows. Any **future**
    non-cp1252 codepoint emitted through ``print`` — a finding title
    that the LLM rolls with ``→``, ``≥``, curly quotes, or
    any character outside cp1252's 256-codepoint range — would
    re-introduce the same ``UnicodeEncodeError`` crash.

    The fix is a single helper, ``_enable_utf8_console_io()``, called
    at the top of ``main()``. On Windows it switches both standard
    streams to UTF-8 with ``errors="backslashreplace"``. On every
    other platform it is a no-op so POSIX shells (which already
    default to UTF-8) keep their existing byte contract.

    These tests pin:

    * the helper exists and is exported from ``run_magi``,
    * win32 reconfigures both streams to ``utf-8`` /
      ``backslashreplace``,
    * non-win32 platforms are untouched,
    * streams lacking ``reconfigure`` (e.g., a logger that wrapped
      stderr) are skipped silently rather than crashing,
    * after the helper runs, a print of a non-cp1252 codepoint
      survives without raising — the end-to-end guarantee the
      structural fix exists to provide.
    """

    def test_helper_is_exported(self):
        """The helper must be importable from run_magi — call sites
        live in main() and tests both depend on the public name.
        """
        from run_magi import _enable_utf8_console_io

        assert callable(_enable_utf8_console_io)

    def test_reconfigures_streams_on_win32(self, monkeypatch):
        """On win32, both stdout and stderr are reconfigured to utf-8
        with the backslashreplace error policy. ``backslashreplace``
        is non-negotiable: ``strict`` would re-introduce the crash,
        ``ignore`` would silently drop diagnostic content, and
        ``replace`` substitutes U+FFFD which is itself non-ASCII and
        thus pointless under cp1252. ``backslashreplace`` always
        produces ASCII output (``\\u26a0``) so the printed bytes are
        guaranteed encodable in any codepage.
        """
        import io

        from run_magi import _enable_utf8_console_io

        monkeypatch.setattr(sys, "platform", "win32")
        fake_stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        fake_stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stdout", fake_stdout)
        monkeypatch.setattr(sys, "stderr", fake_stderr)

        _enable_utf8_console_io()

        assert sys.stdout.encoding.lower() == "utf-8"
        assert sys.stdout.errors == "backslashreplace"
        assert sys.stderr.encoding.lower() == "utf-8"
        assert sys.stderr.errors == "backslashreplace"

    def test_noop_on_non_win32(self, monkeypatch):
        """On Linux / macOS the function is a no-op. POSIX shells
        already default to UTF-8 and changing the encoding could
        break downstream tooling that captured stdout assuming the
        locale-derived bytes contract.

        Compares via :func:`codecs.lookup` rather than raw string
        equality so the test is stable across Python versions
        (Python <=3.13 reports ``iso8859-1``, 3.14+ reports
        ``latin-1`` — both are aliases of the same codec).
        """
        import codecs
        import io

        from run_magi import _enable_utf8_console_io

        canonical_latin1 = codecs.lookup("latin-1").name

        monkeypatch.setattr(sys, "platform", "linux")
        fake_stdout = io.TextIOWrapper(io.BytesIO(), encoding="latin-1", errors="strict")
        fake_stderr = io.TextIOWrapper(io.BytesIO(), encoding="latin-1", errors="strict")
        monkeypatch.setattr(sys, "stdout", fake_stdout)
        monkeypatch.setattr(sys, "stderr", fake_stderr)

        _enable_utf8_console_io()

        # Untouched: encoding and errors policy still match the
        # pre-call values.
        assert codecs.lookup(sys.stdout.encoding).name == canonical_latin1
        assert sys.stdout.errors == "strict"
        assert codecs.lookup(sys.stderr.encoding).name == canonical_latin1
        assert sys.stderr.errors == "strict"

    def test_streams_without_reconfigure_method_are_skipped(self, monkeypatch):
        """If a parent process replaced ``sys.stderr`` with a custom
        object that lacks ``reconfigure`` — a logger sink, a buffer
        proxy, a pytest capture wrapper — the helper must not crash.

        The reconfigure method is a TextIOWrapper feature; nothing in
        Python's standard library guarantees every stdout-like object
        has it. Skipping silently is the right behavior because
        custom streams have already chosen their encoding contract;
        forcing UTF-8 would either fail or violate that contract.
        """

        class FakeStreamWithoutReconfigure:
            encoding = "ascii"
            errors = "strict"

            def write(self, _data):
                pass

            def flush(self):
                pass

        from run_magi import _enable_utf8_console_io

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys, "stdout", FakeStreamWithoutReconfigure())
        monkeypatch.setattr(sys, "stderr", FakeStreamWithoutReconfigure())

        # Must not raise AttributeError or any other exception.
        _enable_utf8_console_io()

    def test_print_of_non_cp1252_codepoint_survives_after_reconfigure(self, monkeypatch):
        """End-to-end guarantee: after the helper runs, ``print`` of a
        codepoint that is **not** in cp1252 (e.g., U+2192 right arrow,
        U+2265 greater-or-equal, U+2018 left single quote) does not
        raise UnicodeEncodeError, even though the underlying byte
        buffer was originally created as cp1252-strict.

        This is the test that would have caught the entire 2.2.6
        whack-a-mole pattern: it does not care which specific
        codepoint the LLM emits, only that the output path tolerates
        anything Unicode permits.
        """
        import io

        from run_magi import _enable_utf8_console_io

        monkeypatch.setattr(sys, "platform", "win32")
        stderr_buffer = io.BytesIO()
        fake_stderr = io.TextIOWrapper(stderr_buffer, encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stderr", fake_stderr)

        _enable_utf8_console_io()

        # All three are codepoints outside cp1252's range — pre-fix
        # any one of these would crash a strict cp1252 stream.
        for codepoint in ("→", "≥", "‘"):
            print(f"finding title: {codepoint}", file=sys.stderr)
        sys.stderr.flush()

        emitted = stderr_buffer.getvalue().decode("utf-8", errors="replace")
        assert "→" in emitted
        assert "≥" in emitted
        assert "‘" in emitted

    def test_main_invokes_reconfigure_before_any_print(self, monkeypatch):
        """``main()`` must call ``_enable_utf8_console_io`` *before*
        any ``print``, ``sys.exit``, or other output operation. If the
        call moved later (e.g., after the input-file load or after the
        ``claude`` PATH check), a crash on those code paths would
        re-introduce the original failure mode.

        Verified by stubbing the helper to raise a sentinel exception
        and a second function (``parse_args``) to raise a different
        sentinel. Whichever exception escapes ``main()`` was called
        first. We expect the helper's exception, proving ``main()``
        invoked the helper before any other output-bearing code.
        """

        class HelperCalledFirst(RuntimeError):
            pass

        class ParseArgsCalledFirst(RuntimeError):
            pass

        def fake_enable():
            raise HelperCalledFirst("helper ran first")

        def fake_parse_args():
            raise ParseArgsCalledFirst("parse_args ran first")

        monkeypatch.setattr("run_magi._enable_utf8_console_io", fake_enable)
        monkeypatch.setattr("run_magi.parse_args", fake_parse_args)

        from run_magi import main

        with pytest.raises(HelperCalledFirst):
            main()


class TestInputLabelBannerRegression:
    """Pin: the init banner in ``run_magi.main`` renders ``input_label``.

    Source-level grep — brittle to a banner refactor but cheap to update.
    Catches the regression where a future cleanup deletes the operator
    visibility into which file the user passed. Per Balthasar MAGI
    finding 2026-05-16, sanitize spec §7.
    """

    def test_main_banner_renders_input_label(self):
        from pathlib import Path

        src = Path(__file__).parent.parent / "skills" / "magi" / "scripts" / "run_magi.py"
        contents = src.read_text(encoding="utf-8")
        # The exact f-string used in main() to print the input source.
        # Changing the format is fine — update this assertion to match.
        assert 'f"|  Input: {input_label}"' in contents, (
            "Init banner must render input_label; see sanitize spec §7 and "
            "the Balthasar 2026-05-16 finding. If you intentionally refactored "
            "the banner, update this pin to match the new rendering."
        )


class TestEnrichIntegration:
    """Task 7: fail-safe code-review enrichment wired into run_magi."""

    def test_args_defaults(self):
        import run_magi

        a = run_magi.parse_args(["code-review", "in.txt"])
        assert a.base is None and a.enrich is True and a.enrich_max_chars == 512_000

    def test_no_enrich(self):
        import run_magi

        assert run_magi.parse_args(["code-review", "x", "--no-enrich"]).enrich is False

    def test_codereview_calls_lib(self, monkeypatch):
        import run_magi

        seen = {}

        def fake(c, **kw):
            seen.update(kw)
            return c + "\n[E]", "enriched: 1 file(s)"

        monkeypatch.setattr(run_magi, "enrich_code_review_context", fake)
        out, note = run_magi._maybe_enrich(
            "code-review", "D", base_ref="main", enrich=True, max_chars=99
        )
        assert "[E]" in out and seen["max_chars"] == 99 and note

    def test_passthrough_design(self, monkeypatch):
        import run_magi

        monkeypatch.setattr(run_magi, "enrich_code_review_context", lambda *a, **k: ("X", "x"))
        out, note = run_magi._maybe_enrich(
            "design", "D", base_ref="main", enrich=True, max_chars=99
        )
        assert out == "D" and note is None

    def test_boundary_failsafe(self, monkeypatch):
        import run_magi

        monkeypatch.setattr(
            run_magi,
            "enrich_code_review_context",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")),
        )
        out, note = run_magi._maybe_enrich(
            "code-review", "D", base_ref="main", enrich=True, max_chars=99
        )
        assert out == "D" and "error" in note.lower()


class TestProjectRootResolution:
    """BDD-13: git toplevel with cwd fallback."""

    def test_uses_git_toplevel_when_available(self, monkeypatch):
        import run_magi

        class FakeCompleted:
            returncode = 0
            stdout = "/repo/root\n"

        monkeypatch.setattr(run_magi.subprocess, "run", lambda *a, **k: FakeCompleted())
        assert run_magi._resolve_project_root() == "/repo/root"

    def test_falls_back_to_cwd_when_not_a_repo(self, monkeypatch):
        import os

        import run_magi

        class FakeCompleted:
            returncode = 128
            stdout = ""

        monkeypatch.setattr(run_magi.subprocess, "run", lambda *a, **k: FakeCompleted())
        assert run_magi._resolve_project_root() == os.path.realpath(os.getcwd())

    def test_falls_back_to_cwd_when_git_missing(self, monkeypatch):
        import os

        import run_magi

        def boom(*a, **k):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(run_magi.subprocess, "run", boom)
        assert run_magi._resolve_project_root() == os.path.realpath(os.getcwd())


class TestMainLockWiring:
    """BDD-8/9/14: lock written for temp runs, removed on success, bypassed
    for explicit --output-dir."""

    def _patch_run(self, monkeypatch, *, output_dir_arg=None):
        """Stub everything around main() except the temp/lock wiring."""
        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(
            run_magi,
            "format_report",
            lambda agents, consensus, **kw: "REPORT",
        )

        async def fake_orch(*a, **k):
            return {"agents": [], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)

    def test_lock_written_then_removed_on_success(self, tmp_path, monkeypatch):
        import run_lock
        import run_magi

        self._patch_run(monkeypatch)
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)

        cleanup_calls = {}

        def fake_cleanup(keep, run_root=None):
            cleanup_calls["keep"] = keep
            cleanup_calls["root"] = run_root

        monkeypatch.setattr(run_magi, "cleanup_old_runs", fake_cleanup)

        seen = {"lock_present_during_run": None}
        created = {}

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-xyz"
            d.mkdir()
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a, **k):
            # Lock must exist while the orchestrator runs.
            seen["lock_present_during_run"] = os.path.exists(
                os.path.join(created["dir"], run_lock.LOCK_FILENAME)
            )
            return {"agents": [], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        run_magi.main()

        assert seen["lock_present_during_run"] is True
        assert not os.path.exists(os.path.join(created["dir"], run_lock.LOCK_FILENAME)), (
            "Lock must be removed after a successful run"
        )
        # Off-by-one (Bal/Cas): default keep_runs=5 -> cleanup gets 4, namespaced root.
        assert cleanup_calls["keep"] == 4
        assert cleanup_calls["root"] == str(tmp_path)

    def test_failure_path_removes_dir_and_lock(self, tmp_path, monkeypatch):
        """BDD-10: when the orchestrator raises, the run dir AND its lock go."""
        import run_lock
        import run_magi

        self._patch_run(monkeypatch)
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)

        created = {}

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-fail"
            d.mkdir()
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def boom_orch(*a, **k):
            raise RuntimeError("agents failed")

        monkeypatch.setattr(run_magi, "run_orchestrator", boom_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        with pytest.raises(RuntimeError):
            run_magi.main()

        assert not os.path.exists(created["dir"]), "Failed run's temp dir must be removed"
        assert not os.path.exists(os.path.join(created["dir"], run_lock.LOCK_FILENAME))

    def test_cleanup_receives_keep_runs_minus_one_for_keep_1(self, tmp_path, monkeypatch):
        """Boundary: --keep-runs 1 -> cleanup_old_runs(0) (wipe all non-live)."""
        import run_magi

        self._patch_run(monkeypatch)
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)

        cleanup_calls = {}
        monkeypatch.setattr(
            run_magi,
            "cleanup_old_runs",
            lambda keep, run_root=None: cleanup_calls.update(keep=keep),
        )
        monkeypatch.setattr(
            run_magi, "create_output_dir", lambda output_dir, run_root=None: str(tmp_path)
        )
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello", "--keep-runs", "1"])

        run_magi.main()
        assert cleanup_calls["keep"] == 0

    def test_write_lock_receives_timeout_derived_bound(self, tmp_path, monkeypatch):
        """Cas iter-3: main() writes the staleness_bound_for_timeout(--timeout)."""
        import run_magi
        from run_lock import staleness_bound_for_timeout

        self._patch_run(monkeypatch)
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(
            run_magi, "create_output_dir", lambda output_dir, run_root=None: str(tmp_path)
        )
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)

        captured = {}
        monkeypatch.setattr(
            run_magi,
            "write_lock",
            lambda d, max_age_seconds=None: captured.update(bound=max_age_seconds),
        )
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello", "--timeout", "14400"])

        run_magi.main()
        assert captured["bound"] == staleness_bound_for_timeout(14400)

    def test_explicit_output_dir_writes_no_lock(self, tmp_path, monkeypatch):
        import run_lock
        import run_magi

        self._patch_run(monkeypatch)
        out = tmp_path / "explicit"
        monkeypatch.setattr(
            sys, "argv", ["run_magi.py", "design", "hello", "--output-dir", str(out)]
        )

        run_magi.main()

        assert not (out / run_lock.LOCK_FILENAME).exists()


class TestNamespaceIntegration:
    """Cas finding: non-stubbed composition of project_run_root +
    create_output_dir + write_lock + cleanup_old_runs (real filesystem,
    no mocks of the units under test)."""

    def test_live_namespaced_dir_survives_peer_cleanup(self, tmp_path):
        from run_lock import LOCK_FILENAME, write_lock
        from temp_dirs import cleanup_old_runs, create_output_dir, project_run_root

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            root = project_run_root(str(tmp_path / "projA"))
            live = create_output_dir(None, root)
            write_lock(live)  # current (alive) PID
            # A peer session prunes as aggressively as possible.
            cleanup_old_runs(0, root)

        assert os.path.isdir(live), "Live namespaced dir must survive peer cleanup"
        assert os.path.exists(os.path.join(live, LOCK_FILENAME))

    def test_cross_project_cleanup_does_not_touch_other_project(self, tmp_path):
        """BDD-1 end-to-end: project B's cleanup never sees project A's dirs."""
        from temp_dirs import cleanup_old_runs, create_output_dir, project_run_root

        with patch("temp_dirs.tempfile.gettempdir", return_value=str(tmp_path)):
            root_a = project_run_root(str(tmp_path / "projA"))
            a_dir = create_output_dir(None, root_a)  # no lock -> eligible if scanned
            root_b = project_run_root(str(tmp_path / "projB"))
            cleanup_old_runs(0, root_b)  # wipe-all within B's namespace

        assert os.path.isdir(a_dir), "Project A's dir must be untouched by B's cleanup"


def _guard_agent(findings):
    """Build a minimal valid agent dict carrying the given findings."""
    return {
        "agent": "melchior",
        "verdict": "approve",
        "confidence": 0.9,
        "summary": "s",
        "reasoning": "r",
        "recommendation": "rec",
        "findings": findings,
    }


class TestFindingGuardWiring:
    """v3.0.0 Block A: code-review applies the diff guard per agent before
    consensus; design/analysis do not; cost is aggregated in all modes."""

    def test_resolve_diff_for_guard_returns_files_and_ranges(self):
        import run_magi

        diff = (
            "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
            "@@ -1,2 +1,3 @@\n ctx\n+added\n ctx2\n"
        )
        files, ranges = run_magi._diff_files_and_ranges(diff)
        assert files == {"x.py"} and 2 in ranges["x.py"]

    def test_diff_files_and_ranges_failsafe_returns_empty(self, monkeypatch):
        """A malformed-diff failure degrades to empty, never raises (R10)."""
        import run_magi

        monkeypatch.setattr(
            run_magi,
            "parse_diff_ranges",
            lambda diff: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        files, ranges = run_magi._diff_files_and_ranges("anything")
        assert files == set() and ranges == {}

    def test_guard_applied_only_in_code_review(self):
        import run_magi

        agents = [
            {
                "agent": "melchior",
                "verdict": "approve",
                "confidence": 0.9,
                "summary": "s",
                "reasoning": "r",
                "recommendation": "rec",
                "findings": [
                    {
                        "severity": "warning",
                        "title": "t",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 1,
                        "category": "other",
                    }
                ],
            }
        ]
        files, ranges = {"x.py"}, {"x.py": {2}}
        cr = run_magi._apply_finding_guard(agents, "code-review", files, ranges)
        assert cr[0]["findings"] == []
        dz = run_magi._apply_finding_guard(agents, "design", files, ranges)
        assert len(dz[0]["findings"]) == 1

    def test_guard_noop_when_no_diff(self):
        """Empty file-set (no diff resolved) -> guard is a no-op even in code-review."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "warning",
                        "title": "t",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 1,
                        "category": "other",
                    }
                ]
            )
        ]
        out = run_magi._apply_finding_guard(agents, "code-review", set(), {})
        assert len(out[0]["findings"]) == 1

    def test_guard_logs_dropped_finding_titles(self, capsys):
        """FIX 3a: when a finding is dropped, its title must appear in the
        [guard] stderr line so operators can identify false-drops."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "Null deref in parser",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 5,
                        "category": "null-deref",
                    },
                    {
                        "severity": "warning",
                        "title": "Real finding",
                        "detail": "d2",
                        "file": "x.py",
                        "line": 2,
                        "category": "other",
                    },
                ]
            )
        ]
        run_magi._apply_finding_guard(agents, "code-review", {"x.py"}, {"x.py": {2}})
        captured = capsys.readouterr()
        assert "Null deref in parser" in captured.err, (
            "dropped finding title must appear in [guard] stderr line"
        )
        assert "Real finding" not in captured.err, (
            "kept finding title must NOT appear in the dropped-titles list"
        )

    def test_guard_dropped_titles_excludes_annotated_findings(self, capsys):
        """BUG 1: annotated (soft-annotated, KEPT) findings must NOT appear in the
        [guard] dropped-titles list; only hard-dropped findings must be listed."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "Fabricated ghost finding",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 5,
                        "category": "null-deref",
                    },
                    {
                        "severity": "warning",
                        "title": "Line outside range",
                        "detail": "d2",
                        "file": "x.py",
                        "line": 999,
                        "category": "other",
                    },
                ]
            )
        ]
        # x.py is in the diff (ranges {2}), ghost.py is not.
        # ghost.py -> hard-dropped (dropped=1); x.py line 999 -> soft-annotated (annotated=1).
        run_magi._apply_finding_guard(agents, "code-review", {"x.py"}, {"x.py": {2}})
        captured = capsys.readouterr()
        # The hard-dropped finding's title must appear.
        assert "Fabricated ghost finding" in captured.err, (
            "hard-dropped finding title must appear in [guard] dropped_titles"
        )
        # The soft-annotated finding's title must NOT appear in dropped_titles.
        assert "Line outside range" not in captured.err, (
            "annotated (KEPT) finding title must NOT be listed as dropped"
        )
        # Counts must be: dropped 1, annotated 1.
        assert "dropped 1" in captured.err, "stderr must report dropped 1"
        assert "annotated 1" in captured.err, "stderr must report annotated 1"

    def test_guard_active_signal_with_diff(self, tmp_path, monkeypatch):
        """FIX 3b: code-review with a resolvable diff emits '[guard] active: N file(s)'."""
        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 1.0},
        )
        # Return non-empty files/ranges so the guard reports "active".
        monkeypatch.setattr(
            run_magi,
            "_diff_files_and_ranges",
            lambda diff: ({"x.py"}, {"x.py": {1}}),
        )

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-active"
            d.mkdir(exist_ok=True)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {"agents": [], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        import io

        buf = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()
        assert "[guard] active:" in buf.getvalue(), (
            "code-review with diff must emit '[guard] active: N file(s)' to stderr"
        )

    def test_guard_skipped_signal_when_no_diff(self, tmp_path, monkeypatch):
        """FIX 3b: code-review without a resolvable diff emits '[guard] skipped: no resolvable diff'."""
        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 1.0},
        )
        # Empty files -> no diff resolved.
        monkeypatch.setattr(
            run_magi,
            "_diff_files_and_ranges",
            lambda diff: (set(), {}),
        )

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-skipped"
            d.mkdir(exist_ok=True)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {"agents": [], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        import io

        buf = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()
        assert "[guard] skipped:" in buf.getvalue(), (
            "code-review without diff must emit '[guard] skipped: no resolvable diff' to stderr"
        )

    def test_cost_block_in_saved_report(self, tmp_path, monkeypatch):
        """BDD-13 wiring half: magi-report.json on disk carries a cost block."""
        import run_magi

        # Mirror TestMainLockWiring._patch_run: stub everything but the wiring
        # under test (cost aggregation into the saved report).
        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)

        created = {}

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-cost"
            d.mkdir()
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a, **k):
            return {"agents": [_guard_agent([])], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        # Stub cost aggregation so the test does not depend on raw-envelope files.
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {"melchior": 0.25}, "total_usd": 0.25},
        )
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        run_magi.main()

        report_path = os.path.join(created["dir"], "magi-report.json")
        import json

        with open(report_path, encoding="utf-8") as fh:
            saved = json.load(fh)
        assert "cost" in saved
        assert saved["cost"]["total_usd"] == 0.25
        assert saved["cost"]["per_agent"] == {"melchior": 0.25}

    def test_score_invariant_under_fabricated_finding(self):
        """BDD-14: a finding the guard would drop does not change the consensus
        verdict/score/label. The guard filters findings, never the score."""
        from synthesize import determine_consensus

        clean = [
            _guard_agent([]),
            {
                "agent": "balthasar",
                "verdict": "reject",
                "confidence": 0.8,
                "summary": "s2",
                "reasoning": "r2",
                "recommendation": "rec2",
                "findings": [],
            },
        ]
        fabricated = [
            _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "ghost",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 1,
                        "category": "other",
                    }
                ]
            ),
            {
                "agent": "balthasar",
                "verdict": "reject",
                "confidence": 0.8,
                "summary": "s2",
                "reasoning": "r2",
                "recommendation": "rec2",
                "findings": [],
            },
        ]
        c1 = determine_consensus(clean)
        c2 = determine_consensus(fabricated)
        assert c1["consensus"] == c2["consensus"]
        assert c1["consensus_verdict"] == c2["consensus_verdict"]
        assert c1["confidence"] == c2["confidence"]

    def test_shared_diff_source_feeds_enrichment_and_guard(self, tmp_path, monkeypatch):
        """A2: under code-review, main() resolves the diff ONCE and the SAME
        value flows to both the enrichment path and the finding guard.

        This drives the REAL ``_maybe_enrich`` + enrichment path (only the
        orchestrator/temp/lock are stubbed). ``resolve_diff`` is monkeypatched
        on BOTH the ``run_magi`` namespace (where ``main`` resolves it) and the
        ``review_context`` namespace (where ``_enrich`` would re-resolve it) so
        a single shared counter sees every resolution attempt. With A2 realized,
        ``main`` resolves once and threads that value into enrichment, so the
        counter is exactly 1; if enrichment re-resolves internally the counter
        would read 2 (the bug this test pins shut)."""
        import review_context
        import run_magi

        sentinel = "SENTINEL-DIFF-VALUE"
        resolve_calls = {"n": 0}

        def fake_resolve(input_content, repo_root, base_ref):
            resolve_calls["n"] += 1
            return sentinel

        # resolve_diff is referenced both in run_magi's namespace (main()
        # resolves it once) and in review_context's namespace (_enrich would
        # re-resolve it if it ignored the threaded value). Patch BOTH so the
        # single shared counter catches a double-resolution.
        monkeypatch.setattr(run_magi, "resolve_diff", fake_resolve)
        monkeypatch.setattr(review_context, "resolve_diff", fake_resolve)

        # Force the enrichment git gates open deterministically (independent of
        # the test runner's own working-tree state) so _enrich proceeds to the
        # point where the bug would re-resolve the diff.
        monkeypatch.setattr(review_context, "_git_toplevel", lambda start: str(tmp_path))
        monkeypatch.setattr(review_context, "_tree_is_clean", lambda root: True)

        seen = {"enrich_diff": None, "guard_diff": None}

        # Spy on enrich_code_review_context's diff kwarg by WRAPPING the real
        # function (not replacing it), so the REAL _maybe_enrich -> _enrich path
        # runs. With the bug, _enrich re-invokes review_context.resolve_diff
        # (the shared counter then reads 2); with A2 realized, the wrapper sees
        # the diff threaded from main() and _enrich consumes it (counter == 1).
        real_enrich = review_context.enrich_code_review_context

        def spy_enrich_lib(content, **kwargs):
            seen["enrich_diff"] = kwargs.get("diff")
            return real_enrich(content, **kwargs)

        monkeypatch.setattr(run_magi, "enrich_code_review_context", spy_enrich_lib)

        def fake_files_and_ranges(diff):
            seen["guard_diff"] = diff
            return {"x.py"}, {"x.py": {1}}

        monkeypatch.setattr(run_magi, "_diff_files_and_ranges", fake_files_and_ranges)

        # Stub the rest of main()'s wiring.
        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.0},
        )

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-shared"
            d.mkdir()
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        captured = {"guard_agents": None}

        def fake_guard(agents, mode, files, ranges, summary=None):
            captured["guard_agents"] = agents
            return agents

        monkeypatch.setattr(run_magi, "_apply_finding_guard", fake_guard)

        async def fake_orch(*a, **k):
            return {"agents": [_guard_agent([])], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        run_magi.main()

        assert resolve_calls["n"] == 1, (
            f"resolve_diff must be called exactly once (got {resolve_calls['n']}): "
            f"main() resolves it; enrichment must consume that value, not re-resolve."
        )
        assert seen["enrich_diff"] == sentinel, (
            "enrichment must receive the diff resolved once by main()"
        )
        assert seen["guard_diff"] == sentinel, (
            "the guard must receive the same diff resolved once by main()"
        )

    def test_cost_aggregates_all_launched_agents_in_degraded_mode(self, tmp_path, monkeypatch):
        """Finding #1 regression: cost must include all 3 launched agents even
        when the orchestrator returns only 2 (degraded mode).

        The failed/timed-out third agent may have already burned tokens and
        written its raw envelope to output_dir. Aggregating only over
        ``report["agents"]`` (the survivors) under-reports cost. This test
        verifies that the saved magi-report.json sums all 3 canonical agents
        (AGENTS constant) rather than just the 2 returned by the orchestrator.
        """
        import json as _json

        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)

        created: dict[str, str] = {}

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-degraded"
            d.mkdir(exist_ok=True)
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        # Orchestrator returns only melchior + balthasar (degraded: caspar failed).
        def _survivor(name: str) -> dict[str, Any]:
            return {
                "agent": name,
                "verdict": "approve",
                "confidence": 0.8,
                "summary": "s",
                "reasoning": "r",
                "recommendation": "rec",
                "findings": [],
            }

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            # Write raw envelopes for ALL 3 agents (caspar burned tokens too).
            out = created["dir"]
            for agent_name, cost in [
                ("melchior", 0.30),
                ("balthasar", 0.25),
                ("caspar", 0.20),
            ]:
                raw = {"total_cost_usd": cost, "result": "{}"}
                with open(os.path.join(out, f"{agent_name}.raw.json"), "w", encoding="utf-8") as fh:
                    _json.dump(raw, fh)
            # Only 2 survivors in the report (degraded).
            return {
                "agents": [_survivor("melchior"), _survivor("balthasar")],
                "consensus": {},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        run_magi.main()

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = _json.load(fh)

        assert "cost" in saved
        # Must include caspar's 0.20 even though it is not in report["agents"].
        expected_total = round(0.30 + 0.25 + 0.20, 6)
        assert saved["cost"]["total_usd"] == expected_total, (
            f"Expected total_usd={expected_total} (all 3 agents), "
            f"got {saved['cost']['total_usd']} (only survivors counted)"
        )
        assert "caspar" in saved["cost"]["per_agent"], (
            "caspar must appear in per_agent cost even in degraded mode"
        )

    def test_a5_mode_strip_nulls_file_and_line_in_design_mode(self, tmp_path, monkeypatch):
        """Finding #2 coverage pin: A5 mode-strip zeroes file/line on every
        finding in non-code-review modes.

        The existing design-mode tests use empty findings, so the strip loop
        was never exercised on a populated finding. This test passes a finding
        with file and line set through a design-mode main() and asserts that
        the saved magi-report.json has both fields as None, confirming the
        existing strip code works on real data.
        """
        import json as _json

        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.0},
        )

        created: dict[str, str] = {}

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-a5strip"
            d.mkdir(exist_ok=True)
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        # Return an agent whose finding has file and line set (non-null).
        agent_with_fields = {
            "agent": "melchior",
            "verdict": "approve",
            "confidence": 0.9,
            "summary": "s",
            "reasoning": "r",
            "recommendation": "rec",
            "findings": [
                {
                    "severity": "info",
                    "title": "T",
                    "detail": "d",
                    "file": "src/foo.py",
                    "line": 42,
                    "category": "style",
                }
            ],
        }
        second_agent = {
            "agent": "balthasar",
            "verdict": "approve",
            "confidence": 0.8,
            "summary": "s2",
            "reasoning": "r2",
            "recommendation": "rec2",
            "findings": [],
        }

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {"agents": [agent_with_fields, second_agent], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        run_magi.main()

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = _json.load(fh)

        # The consensus findings come from determine_consensus; verify by
        # checking that the consensus block exists and the finding's file/line
        # were stripped to None before determine_consensus ran.
        consensus_findings = saved.get("consensus", {}).get("findings", [])
        assert len(consensus_findings) == 1, "Expected 1 finding in consensus (from melchior)"
        fnd = consensus_findings[0]
        assert fnd.get("file") is None, (
            f"A5 strip must null file in design mode, got: {fnd.get('file')!r}"
        )
        assert fnd.get("line") is None, (
            f"A5 strip must null line in design mode, got: {fnd.get('line')!r}"
        )

    def _patch_main_for_cost_warn(self, tmp_path, monkeypatch, cost_total):
        """Shared setup for FIX 4 zero-cost warning tests.

        Returns a StringIO buffer capturing stderr from the main() call.
        """
        import io

        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {
                "per_agent": {"melchior": cost_total},
                "total_usd": cost_total,
            },
        )

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-costwarn"
            d.mkdir(exist_ok=True)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {
                "agents": [
                    {
                        "agent": "melchior",
                        "verdict": "approve",
                        "confidence": 0.9,
                        "summary": "s",
                        "reasoning": "r",
                        "recommendation": "rec",
                        "findings": [],
                    }
                ],
                "consensus": {},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        buf: io.StringIO = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()
        return buf

    def test_zero_cost_warning_emitted_when_cost_is_zero(self, tmp_path, monkeypatch):
        """FIX 4: when aggregate_cost returns 0.0 and there is >= 1 agent,
        main() must emit a [!] WARNING to stderr so silent $0.00 mis-reporting
        is visible (the CLI may have renamed total_cost_usd)."""
        buf = self._patch_main_for_cost_warn(tmp_path, monkeypatch, cost_total=0.0)
        err = buf.getvalue()
        assert "[!] WARNING" in err and "$0.00" in err, (
            f"Expected zero-cost [!] WARNING in stderr, got:\n{err!r}"
        )

    def test_zero_cost_warning_not_emitted_when_cost_positive(self, tmp_path, monkeypatch):
        """FIX 4: when aggregate_cost returns > 0, no zero-cost warning is emitted."""
        buf = self._patch_main_for_cost_warn(tmp_path, monkeypatch, cost_total=0.75)
        err = buf.getvalue()
        assert not ("$0.00" in err and "[!] WARNING" in err), (
            f"Zero-cost warning must NOT appear when cost > 0; got:\n{err!r}"
        )

    def test_e2e_fabricated_finding_dropped_score_unchanged(self, tmp_path, monkeypatch):
        """FIX 5 (coverage pin): end-to-end BDD-14 invariant through main().

        Drives main() in code-review mode with a real diff (touching x.py only)
        and a stubbed orchestrator that returns two agents: melchior with a
        fabricated finding on ghost.py (not in the diff) plus a real finding on
        x.py, and balthasar with no findings.

        Asserts:
        (a) The saved magi-report.json Key Findings do NOT contain the fabricated
            finding (guard dropped it).
        (b) The consensus score/verdict/label equals the baseline run without the
            fabricated finding (the guard filters findings, not votes).

        This is a coverage pin — the behaviour already works via _apply_finding_guard.
        It closes the unit-only gap documented in the FIX 5 spec: no single test
        previously drove a real fabricated finding through main()'s actual guard +
        consensus-recompute path.
        """
        import io
        import json as _json

        import run_magi
        from synthesize import determine_consensus

        # Stub the boilerplate that is orthogonal to this test.
        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.50},
        )

        # Real diff touching only x.py (line 2 added).
        real_diff = (
            "diff --git a/x.py b/x.py\n"
            "--- a/x.py\n"
            "+++ b/x.py\n"
            "@@ -1,2 +1,3 @@\n"
            " ctx\n"
            "+added\n"
            " ctx2\n"
        )
        # Thread the real diff through _diff_files_and_ranges (real implementation).
        monkeypatch.setattr(run_magi, "resolve_diff", lambda *a, **k: real_diff)

        created: dict[str, str] = {}

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-e2e"
            d.mkdir(exist_ok=True)
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        # Real finding on x.py (in diff) and fabricated finding on ghost.py (not in diff).
        fabricated_finding: dict[str, Any] = {
            "severity": "critical",
            "title": "Fabricated hallucination",
            "detail": "fabricated",
            "file": "ghost.py",
            "line": 99,
            "category": "other",
        }
        real_finding: dict[str, Any] = {
            "severity": "warning",
            "title": "Real finding on x.py",
            "detail": "real",
            "file": "x.py",
            "line": 2,
            "category": "other",
        }

        def _agent_dict(name, findings, verdict="approve"):
            return {
                "agent": name,
                "verdict": verdict,
                "confidence": 0.8,
                "summary": "s",
                "reasoning": "r",
                "recommendation": "rec",
                "findings": findings,
            }

        # Orchestrator returns two agents (melchior has both findings; balthasar none).
        async def fake_orch(*a, **k):
            return {
                "agents": [
                    _agent_dict("melchior", [fabricated_finding, real_finding]),
                    _agent_dict("balthasar", []),
                ],
                "consensus": {},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        buf: io.StringIO = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()

        report_path = created["dir"] + "/magi-report.json"
        with open(report_path, encoding="utf-8") as fh:
            saved = _json.load(fh)

        # (a) Fabricated finding must not appear in consensus findings.
        consensus_findings = saved.get("consensus", {}).get("findings", [])
        fabricated_titles = [f["title"] for f in consensus_findings if "ghost" in f.get("file", "")]
        assert fabricated_titles == [], (
            f"Fabricated finding on ghost.py must be dropped; still present: {fabricated_titles}"
        )
        all_titles = [f["title"] for f in consensus_findings]
        assert "Fabricated hallucination" not in all_titles, (
            f"Fabricated finding title must not appear in consensus findings: {all_titles}"
        )

        # (b) Score/verdict must match the baseline (same agents, same votes, no fabricated finding).
        baseline_agents = [
            _agent_dict("melchior", [real_finding]),
            _agent_dict("balthasar", []),
        ]
        baseline_consensus = determine_consensus(baseline_agents)
        saved_consensus = saved.get("consensus", {})
        assert saved_consensus["consensus"] == baseline_consensus["consensus"], (
            f"Guard must not change consensus label: "
            f"got {saved_consensus['consensus']!r}, expected {baseline_consensus['consensus']!r}"
        )
        assert saved_consensus["consensus_verdict"] == baseline_consensus["consensus_verdict"], (
            "Guard must not change consensus_verdict"
        )
        assert saved_consensus["confidence"] == baseline_consensus["confidence"], (
            "Guard must not change confidence"
        )


class TestSavedReportWiring:
    """Blocks that run_magi.main() writes into the saved magi-report.json.

    Input-size telemetry, model attribution, and the detect-and-warn wiring
    around them. They share one harness because every one of these assertions
    needs the same thing: a full pass through ``main()`` with everything else
    stubbed, then the report read back off disk.
    """

    def _patch_main(self, tmp_path, monkeypatch, *, input_body="BODY", extra_argv=None):
        """Stub everything around main() except the report wiring under test.

        Returns ``created`` dict (keyed ``"dir"``) so callers can inspect the
        saved magi-report.json, and a StringIO capturing stderr.
        """
        import io

        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(
            run_magi, "_load_input_content", lambda arg: (input_body, "Inline input")
        )
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: (input_body, None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.75},
        )

        created: dict[str, str] = {}

        def fake_create(output_dir: object, run_root: object = None) -> str:
            d = tmp_path / "magi-run-inputsize"
            d.mkdir(exist_ok=True)
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {
                "agents": [
                    {
                        "agent": "melchior",
                        "verdict": "approve",
                        "confidence": 0.9,
                        "summary": "s",
                        "reasoning": "r",
                        "recommendation": "rec",
                        "findings": [],
                    },
                    {
                        "agent": "balthasar",
                        "verdict": "approve",
                        "confidence": 0.8,
                        "summary": "s2",
                        "reasoning": "r2",
                        "recommendation": "rec2",
                        "findings": [],
                    },
                ],
                "consensus": {},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        argv = ["run_magi.py", "design", "hello"] + (extra_argv or [])
        monkeypatch.setattr(sys, "argv", argv)

        buf: io.StringIO = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()

        return created, buf

    def test_out_flag_redirects_the_report_to_a_file_and_suppresses_stdout(
        self, tmp_path, monkeypatch, capsys
    ):
        """-o/--out REDIRECTS the report to a file AND removes it from stdout -- a
        remote/phone client that cannot capture stdout gets the verdict in the file."""
        out = tmp_path / "verdict.txt"
        self._patch_main(tmp_path, monkeypatch, extra_argv=["-o", str(out)])
        assert "REPORT" in out.read_text(encoding="utf-8"), "the file must hold the report"
        assert "REPORT" not in capsys.readouterr().out, "with -o the report is off stdout"

    def test_out_flag_write_failure_warns_and_falls_back_to_stdout(
        self, tmp_path, monkeypatch, capsys
    ):
        """A write failure must NEVER lose the verdict: warn loudly and fall back to
        stdout. A directory as the -o target makes ``open(..., 'w')`` raise OSError."""
        _created, buf = self._patch_main(tmp_path, monkeypatch, extra_argv=["-o", str(tmp_path)])
        assert "REPORT" in capsys.readouterr().out, "on write failure, fall back to stdout"
        assert "could not write report" in buf.getvalue(), "and warn loudly on stderr"

    def test_out_flag_write_is_atomic_no_partial_file_on_failure(
        self, tmp_path, monkeypatch, capsys
    ):
        """Atomicity: a failure AFTER the temp file is fully written (here os.replace
        fails) must leave NO file at the target path -- a truncated verdict on disk is
        the output-side of the project's worst-case 'indistinguishable from legitimate'
        failure. The temp is cleaned up; the verdict still falls back to stdout."""
        import run_magi

        out = tmp_path / "verdict.txt"

        def boom_replace(src, dst):
            raise OSError("simulated rename failure after a full temp write")

        monkeypatch.setattr(run_magi.os, "replace", boom_replace)
        _created, buf = self._patch_main(tmp_path, monkeypatch, extra_argv=["-o", str(out)])

        assert not out.exists(), "no partial file may remain at the target on failure"
        assert not list(tmp_path.glob("verdict.txt*.tmp")), "the temp file must be cleaned up"
        assert "REPORT" in capsys.readouterr().out, "the verdict falls back to stdout"
        assert "could not write report" in buf.getvalue(), "and warns loudly"

    def test_no_out_flag_prints_to_stdout_and_writes_no_file(self, tmp_path, monkeypatch, capsys):
        """Without -o, the report goes to stdout (normal v4 behaviour) and no file is made."""
        self._patch_main(tmp_path, monkeypatch)
        assert "REPORT" in capsys.readouterr().out
        assert not (tmp_path / "verdict.txt").exists()

    def test_model_block_in_saved_report_attributes_the_verdict(self, tmp_path, monkeypatch):
        """Attribution: magi-report.json records WHICH model produced the verdict.

        5.4.0 moved every model ID to a floating alias. An alias is not a fixed
        point: ``claude-opus-5`` served today and ``claude-opus-5`` served after
        a provider-side revision are the same string and not the same model. A
        report that names only the short name (or nothing) stops being
        attributable the moment the alias moves -- which matters because these
        reports are kept as audit artifacts, and the corpus of past gates is
        read back to compare judge behaviour over time.

        Each half is recorded on purpose: ``short_name`` plus ``source`` say what
        was chosen and by whom, ``resolved`` is what the CLI was handed, and
        ``served`` is what answered.

        Lives in this class deliberately: it owns the ``_patch_main`` harness
        that exercises a full run and reads the saved report back off disk,
        which is what every saved-report-wiring assertion needs.
        """
        import json

        created, buf = self._patch_main(tmp_path, monkeypatch)

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = json.load(fh)

        assert "model" in saved, "magi-report.json must carry a model block"
        block = saved["model"]

        assert block["unattributed"], (
            "this harness writes no raw envelopes, so every agent is unattributed "
            "and the block must SAY so rather than leaving served empty in silence"
        )
        assert "could not attribute" in buf.getvalue(), (
            "a Claude-path run that attributes nothing must warn on stderr, the same "
            "way a $0.00 aggregated cost already does -- silence is what makes a "
            "field that quietly stopped working look like a field with nothing to say"
        )

        assert block["backend"] == "claude"
        assert block["short_name"] == "opus"
        assert block["source"] == "mode-default", "no --model was passed in this run"
        assert block["resolved"] == "claude-opus-5"
        assert isinstance(block["served"], dict), (
            "served maps agent -> the model IDs its envelope reports; empty when unknown"
        )

    def test_model_block_has_one_shape_on_both_backends(self):
        """The block is indexable without branching on backend.

        Two shapes under one key push a conditional into every consumer -- the
        report renderer, the corpus collector, and any future analysis over
        archived gates. Nulls say "not applicable" in the same shape.
        """
        import argparse

        from run_magi import _model_block

        claude = _model_block(
            argparse.Namespace(ollama=False, model="opus", model_source="flag"),
            {"caspar": ["x"]},
            ["melchior", "balthasar"],
        )
        ollama = _model_block(
            argparse.Namespace(ollama=True, model=None, model_source=None), {}, []
        )

        assert claude.keys() == ollama.keys(), f"shapes differ: {claude.keys()} vs {ollama.keys()}"
        assert ollama == {
            "backend": "ollama",
            "short_name": None,
            "source": None,
            "resolved": None,
            "served": None,
            "unattributed": None,
        }, (
            "on --ollama every Claude-shaped field is explicitly null. served is "
            "null rather than {} so it cannot be read as 'attribution was attempted "
            "and found nothing' -- on that path there is nothing to attribute here at "
            "all, because per-mage models (and any rotation) live in the rotation "
            "telemetry instead"
        )
        assert claude["resolved"] == "claude-opus-5"
        assert claude["served"] == {"caspar": ["x"]}
        assert claude["unattributed"] == ["balthasar", "melchior"], "sorted, for a stable artifact"

    def test_input_size_block_in_saved_report(self, tmp_path, monkeypatch):
        """Telemetry: magi-report.json on disk carries an input_size block with
        chars and est_tokens fields."""
        import json

        body = "x" * 400  # 400 chars -> 100 est tokens
        created, _ = self._patch_main(tmp_path, monkeypatch, input_body=body)

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = json.load(fh)

        assert "input_size" in saved, "magi-report.json must carry an input_size block"
        assert saved["input_size"]["chars"] == 400
        assert saved["input_size"]["est_tokens"] == 100

    def test_input_size_block_is_self_describing(self, tmp_path, monkeypatch):
        """Telemetry: input_size block records oversize flag and warn threshold so
        the block is self-describing without external context.

        Uses a body of 400 chars (100 est tokens) with a low threshold of 50
        so oversize is deterministically True.
        """
        import json

        body = "x" * 400  # 400 chars -> 100 est tokens; 100 > 50 => oversize=True
        created, _ = self._patch_main(
            tmp_path,
            monkeypatch,
            input_body=body,
            extra_argv=["--warn-input-tokens", "50"],
        )

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = json.load(fh)

        block = saved["input_size"]
        assert "oversize" in block, "input_size must carry an 'oversize' key"
        assert "warn_threshold_tokens" in block, (
            "input_size must carry a 'warn_threshold_tokens' key"
        )
        assert block["oversize"] is True, (
            f"oversize must be True (100 est_tokens > 50 threshold); got {block['oversize']!r}"
        )
        assert block["warn_threshold_tokens"] == 50, (
            f"warn_threshold_tokens must equal the --warn-input-tokens value (50); "
            f"got {block['warn_threshold_tokens']!r}"
        )

    def test_oversize_warning_emitted_when_threshold_exceeded(self, tmp_path, monkeypatch):
        """Detect-and-warn: when estimated tokens exceed --warn-input-tokens,
        a [!] WARNING line is printed to stderr."""
        body = "x" * 4000  # 4000 chars -> 1000 est tokens > 5 threshold
        _, buf = self._patch_main(
            tmp_path, monkeypatch, input_body=body, extra_argv=["--warn-input-tokens", "5"]
        )
        err = buf.getvalue()
        assert "[!] WARNING" in err, (
            f"Expected oversize [!] WARNING in stderr when threshold exceeded; got:\n{err!r}"
        )

    def test_no_warning_when_threshold_not_exceeded(self, tmp_path, monkeypatch):
        """Detect-and-warn: when estimated tokens do NOT exceed --warn-input-tokens,
        no oversize [!] WARNING is emitted to stderr.

        Scoped to the oversize warning specifically. It once asserted that
        stderr carried no ``[!] WARNING`` at all, which was equivalent while
        that was the only warning main() could emit -- it no longer is (a run
        that attributes no agent to a served model warns too, and this harness
        writes no envelopes). Asserting on the whole channel would make this
        test fail for reasons that have nothing to do with input size.
        """
        body = "x" * 400  # 400 chars -> 100 est tokens, not > 200 threshold
        _, buf = self._patch_main(
            tmp_path,
            monkeypatch,
            input_body=body,
            extra_argv=["--warn-input-tokens", "200"],
        )
        err = buf.getvalue()
        assert "exceeds" not in err and "tokens" not in err, (
            f"no oversize warning may appear when the threshold is not exceeded; got:\n{err!r}"
        )

    def test_input_size_chars_measures_raw_input_not_enriched(self, tmp_path, monkeypatch):
        """Regression: input_size.chars must reflect the RAW input length, not the
        post-enrichment string.  In code-review mode, _maybe_enrich reassigns
        input_content to a larger string; chars and est_tokens must both be
        derived from the original raw input so they are consistent
        (est_tokens == chars // 4).

        With the pre-fix code, chars == len(enriched_body) (wrong), while
        est_tokens is computed on raw_body (correct). This test fails on the
        buggy code and passes after the fix.
        """
        import json

        import run_magi

        RAW_BODY = "x" * 400  # 400 chars -> 100 est_tokens
        ENRICHED_SUFFIX = "y" * 5000
        ENRICHED_BODY = RAW_BODY + ENRICHED_SUFFIX  # 5400 chars, would give 1350 est tokens if raw

        # Monkeypatch _maybe_enrich to return the enriched body (simulating code-review enrichment).
        monkeypatch.setattr(
            run_magi, "_maybe_enrich", lambda *a, **k: (ENRICHED_BODY, "enriched context note")
        )
        # Use code-review mode so resolve_diff is called; stub it out.
        monkeypatch.setattr(run_magi, "resolve_diff", lambda content, cwd, base: "")

        # All stubs are set inline (not via _patch_main) so _maybe_enrich can be
        # set last to guarantee our enriched-body stub wins over any earlier setattr.
        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: (RAW_BODY, "Inline input"))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.75},
        )

        created: dict[str, str] = {}

        def fake_create(output_dir: object, run_root: object = None) -> str:

            d = tmp_path / "magi-run-raw-chars"
            d.mkdir(exist_ok=True)
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a: object, **k: object) -> dict[str, Any]:
            return {
                "agents": [
                    {
                        "agent": "melchior",
                        "verdict": "approve",
                        "confidence": 0.9,
                        "summary": "s",
                        "reasoning": "r",
                        "recommendation": "rec",
                        "findings": [],
                    },
                    {
                        "agent": "balthasar",
                        "verdict": "approve",
                        "confidence": 0.8,
                        "summary": "s2",
                        "reasoning": "r2",
                        "recommendation": "rec2",
                        "findings": [],
                    },
                ],
                "consensus": {},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        # Set _maybe_enrich AFTER all other stubs so this override wins.
        monkeypatch.setattr(
            run_magi, "_maybe_enrich", lambda *a, **k: (ENRICHED_BODY, "enriched context note")
        )
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        import io

        buf: io.StringIO = io.StringIO()
        with monkeypatch.context() as mp:
            mp.setattr(sys, "stderr", buf)
            run_magi.main()

        report_path = os.path.join(created["dir"], "magi-report.json")
        with open(report_path, encoding="utf-8") as fh:
            saved = json.load(fh)

        raw_len = len(RAW_BODY)  # 400
        assert saved["input_size"]["chars"] == raw_len, (
            f"input_size.chars must be the RAW input length ({raw_len}), "
            f"not the enriched length ({len(ENRICHED_BODY)}); "
            f"got {saved['input_size']['chars']!r}"
        )
        assert saved["input_size"]["est_tokens"] == raw_len // 4, (
            f"est_tokens must equal chars // 4 == {raw_len // 4}; "
            f"got {saved['input_size']['est_tokens']!r}"
        )


class TestF4GuardObservability:
    """F4: the finding guard drops/annotates findings but the consensus keeps the
    agent's vote. Without surfacing the drops, an agent can vote (e.g. reject)
    yet show no Key Findings, with no record of why. The guard must populate an
    optional ``summary`` out-param so ``main()`` can write a ``guard`` block to
    magi-report.json — the audit artifact then explains the empty findings."""

    def test_guard_summary_records_drops_and_annotations(self):
        """A populated summary carries per-agent dropped/annotated counts, the
        dropped titles (not the kept-but-annotated ones), and totals."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "Ghost",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 5,
                        "category": "null-deref",
                    },
                    {
                        "severity": "warning",
                        "title": "Outside",
                        "detail": "d2",
                        "file": "x.py",
                        "line": 999,
                        "category": "other",
                    },
                    {
                        "severity": "info",
                        "title": "Good",
                        "detail": "d3",
                        "file": "x.py",
                        "line": 2,
                        "category": "other",
                    },
                ]
            )
        ]
        summary: dict[str, Any] = {}
        run_magi._apply_finding_guard(
            agents, "code-review", {"x.py"}, {"x.py": {2}}, summary=summary
        )
        assert summary["active"] is True
        assert summary["files_in_diff"] == 1
        assert summary["total_dropped"] == 1
        assert summary["total_annotated"] == 1
        pa = summary["per_agent"]["melchior"]
        assert pa["dropped"] == 1 and pa["annotated"] == 1
        assert "Ghost" in pa["dropped_titles"]
        assert "Outside" not in pa["dropped_titles"], "annotated (kept) finding is not a drop"

    def test_guard_summary_inactive_in_non_code_review(self):
        """design/analysis -> guard is a no-op; summary records active=False only."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "warning",
                        "title": "t",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 1,
                    }
                ]
            )
        ]
        summary: dict[str, Any] = {}
        out = run_magi._apply_finding_guard(
            agents, "design", {"x.py"}, {"x.py": {2}}, summary=summary
        )
        assert summary == {"active": False}
        assert len(out[0]["findings"]) == 1

    def test_guard_summary_inactive_when_no_diff(self):
        """code-review with no resolvable diff (empty files) -> active=False."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "warning",
                        "title": "t",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 1,
                    }
                ]
            )
        ]
        summary: dict[str, Any] = {}
        run_magi._apply_finding_guard(agents, "code-review", set(), {}, summary=summary)
        assert summary == {"active": False}

    def test_guard_summary_omits_clean_agents(self):
        """An agent whose findings all survive contributes nothing to per_agent."""
        import run_magi

        agents = [
            _guard_agent(
                [{"severity": "info", "title": "ok", "detail": "d", "file": "x.py", "line": 2}]
            )
        ]
        summary: dict[str, Any] = {}
        run_magi._apply_finding_guard(
            agents, "code-review", {"x.py"}, {"x.py": {2}}, summary=summary
        )
        assert summary["active"] is True
        assert summary["total_dropped"] == 0 and summary["total_annotated"] == 0
        assert summary["per_agent"] == {}

    def test_guard_block_in_saved_report(self, tmp_path, monkeypatch):
        """F4 wiring: in code-review, magi-report.json carries a 'guard' block
        with the per-agent dropped titles, explaining an agent's empty findings."""
        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        # Control the diff so the guard runs with a known file-set/ranges.
        monkeypatch.setattr(run_magi, "resolve_diff", lambda content, cwd, base: "DIFF")
        monkeypatch.setattr(
            run_magi, "_diff_files_and_ranges", lambda diff: ({"x.py"}, {"x.py": {2}})
        )
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.0},
        )

        created = {}

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-guard"
            d.mkdir()
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a, **k):
            agent = _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "Ghost",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 5,
                        "category": "null-deref",
                    }
                ]
            )
            agent["verdict"] = "reject"
            return {
                "agents": [agent],
                "consensus": {"consensus": "x", "consensus_verdict": "reject"},
            }

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "code-review", "hello"])

        run_magi.main()

        import json

        with open(os.path.join(created["dir"], "magi-report.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        assert "guard" in saved
        assert saved["guard"]["active"] is True
        assert saved["guard"]["total_dropped"] == 1
        assert "Ghost" in saved["guard"]["per_agent"]["melchior"]["dropped_titles"]

    def test_dropped_titles_handles_duplicate_titles(self):
        """F4 (loop-1): two findings sharing a title — one dropped (file not in
        diff), one kept (file in diff) — must still list the dropped title. A
        title-set reconstruction silently omits it (the kept one masks it)."""
        import run_magi

        agents = [
            _guard_agent(
                [
                    {
                        "severity": "critical",
                        "title": "Same title",
                        "detail": "d",
                        "file": "ghost.py",
                        "line": 5,
                        "category": "null-deref",
                    },
                    {
                        "severity": "warning",
                        "title": "Same title",
                        "detail": "d2",
                        "file": "x.py",
                        "line": 2,
                        "category": "other",
                    },
                ]
            )
        ]
        summary: dict[str, Any] = {}
        run_magi._apply_finding_guard(
            agents, "code-review", {"x.py"}, {"x.py": {2}}, summary=summary
        )
        pa = summary["per_agent"]["melchior"]
        assert pa["dropped"] == 1
        assert "Same title" in pa["dropped_titles"], (
            "the dropped finding's title must appear even when a kept finding shares it"
        )

    def test_guard_block_present_in_non_code_review_report(self, tmp_path, monkeypatch):
        """F4 (loop-1): the 'guard' block is ALWAYS present in the saved report;
        for design/analysis it is {'active': False}. Pins the always-present
        contract so a future mode-guard cannot silently drop the field."""
        import run_magi

        monkeypatch.setattr(run_magi, "_enable_utf8_console_io", lambda: None)
        monkeypatch.setattr(run_magi.shutil, "which", lambda name: "claude")
        monkeypatch.setattr(run_magi, "build_user_prompt", lambda mode, content: "PROMPT")
        monkeypatch.setattr(run_magi, "_load_input_content", lambda arg: ("BODY", "Inline input"))
        monkeypatch.setattr(run_magi, "_maybe_enrich", lambda *a, **k: ("BODY", None))
        monkeypatch.setattr(run_magi, "format_report", lambda agents, consensus, **kw: "REPORT")
        monkeypatch.setattr(run_magi, "_resolve_project_root", lambda: str(tmp_path))
        monkeypatch.setattr(run_magi, "project_run_root", lambda root: str(tmp_path))
        monkeypatch.setattr(run_magi, "sweep_legacy_runs_once", lambda: None)
        monkeypatch.setattr(run_magi, "cleanup_old_runs", lambda keep, run_root=None: None)
        monkeypatch.setattr(run_magi, "write_lock", lambda d, max_age_seconds=None: None)
        monkeypatch.setattr(run_magi, "remove_lock", lambda d: None)
        monkeypatch.setattr(
            run_magi,
            "aggregate_cost",
            lambda output_dir, agents: {"per_agent": {}, "total_usd": 0.0},
        )

        created = {}

        def fake_create(output_dir, run_root=None):
            d = tmp_path / "magi-run-design-guard"
            d.mkdir()
            created["dir"] = str(d)
            return str(d)

        monkeypatch.setattr(run_magi, "create_output_dir", fake_create)

        async def fake_orch(*a, **k):
            return {"agents": [_guard_agent([])], "consensus": {}}

        monkeypatch.setattr(run_magi, "run_orchestrator", fake_orch)
        monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello"])

        run_magi.main()

        import json

        with open(os.path.join(created["dir"], "magi-report.json"), encoding="utf-8") as fh:
            saved = json.load(fh)
        assert saved["guard"] == {"active": False}


# ---------------------------------------------------------------------------
# Task 8: --ollama / --ollama-init flags + --model mutual exclusion (BDD-21)
# ---------------------------------------------------------------------------


def test_ollama_flag_defaults_false():
    from run_magi import parse_args

    args = parse_args(["code-review", "x"])
    assert args.ollama is False and args.ollama_init is False


def test_ollama_skips_claude_model_default():
    from run_magi import parse_args

    args = parse_args(["code-review", "x", "--ollama"])
    assert args.ollama is True
    assert args.model is None  # NOT filled with MODE_DEFAULT_MODELS
    assert args.model_source is None  # no Claude model was chosen at all


def test_model_source_distinguishes_operator_intent_from_mode_default():
    """``args.model`` alone cannot say WHO chose the model.

    ``parse_args`` fills an omitted ``--model`` from ``MODE_DEFAULT_MODELS``,
    so by the time anything downstream reads ``args.model`` the operator's
    choice and the mode's default are the same value. A saved report that
    claims to record what was *requested* while reading the post-mutation
    value is recording the default and calling it intent.
    """
    from run_magi import parse_args

    assert parse_args(["code-review", "x"]).model_source == "mode-default"
    assert parse_args(["code-review", "x", "--model", "sonnet"]).model_source == "flag"
    assert parse_args(["code-review", "x", "--model", "opus"]).model_source == "flag", (
        "passing the mode's default EXPLICITLY is still an operator choice"
    )


def test_ollama_with_explicit_model_errors():
    from run_magi import parse_args

    with pytest.raises(SystemExit):
        parse_args(["code-review", "x", "--ollama", "--model", "opus"])


def test_non_ollama_still_resolves_default_model():
    from run_magi import parse_args

    args = parse_args(["code-review", "x"])
    assert args.model == "opus"  # unchanged behavior


def test_orchestrator_passes_per_agent_model(monkeypatch, tmp_path):
    """run_orchestrator threads per-agent models through to the EXECUTOR.

    MS1 moved the Claude path off `backend`: `run_orchestrator` hands the models
    to `ClaudeTrio.run_trio` and, as the plan puts it, "`backend` still arrives
    and is still what the rotation branch uses; the Claude branch simply no
    longer consults it". So the seam moved -- but the guarantee under test did
    not: each mage must receive ITS OWN model, not a shared default.
    """
    import asyncio
    from run_magi import run_orchestrator

    seen: dict[str, str] = {}

    class _CapturingTrio:
        async def run_trio(
            self,
            prompt,
            agents_dir,
            output_dir,
            timeout,
            models,
            max_attempts,
            on_state=None,
        ):
            seen.update(models)
            return {
                name: {
                    "agent": name,
                    "verdict": "approve",
                    "confidence": 0.5,
                    "summary": "s",
                    "reasoning": "r",
                    "findings": [],
                    "recommendation": "ok",
                }
                for name in models
            }

    # The agents_dir is seeded by the ``seeded_agents_dir`` fixture with the REAL prompts.
    # This test used to write ``"S"`` as the system prompt: a one-character file passing
    # itself off as the contract, which the guard (now in the orchestrator) rejects -- rightly.
    # The Claude path calls the executor; the per-mage models reach it through run_trio.
    monkeypatch.setattr("run_magi.ClaudeTrio", lambda *a, **k: _CapturingTrio())

    asyncio.run(
        run_orchestrator(
            str(tmp_path),
            "P",
            str(tmp_path),
            900,
            agent_models={
                "melchior": ModelSpec("m", "la"),
                "balthasar": ModelSpec("b", "lb"),
                "caspar": ModelSpec("c", "lc"),
            },
            show_status=False,
        )
    )
    assert seen == {"melchior": "m", "balthasar": "b", "caspar": "c"}


# ---------------------------------------------------------------------------
# Task 10: main() wiring — --ollama-init short-circuit + skip claude gate
# ---------------------------------------------------------------------------


def test_ollama_init_short_circuits(monkeypatch, tmp_path, capsys):
    """--ollama-init calls run_ollama_init(cwd) and exits 0 before mode/input checks.

    MS3 Task 4: the two tests this replaces pinned the v5 behaviour (scaffolding
    ``.claude/magi-ollama.toml``), which R5a removes; the command is now one
    call to ``magi-rs init`` and the relay of its output.
    """
    import run_magi

    seen: dict[str, str] = {}

    def _fake_init(workdir: str) -> str:
        seen["workdir"] = workdir
        return "initialised\n"

    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-init"])
    monkeypatch.setattr(run_magi, "run_ollama_init", _fake_init)
    with pytest.raises(SystemExit) as ei:
        run_magi.main()
    assert ei.value.code == 0
    assert seen["workdir"] == os.getcwd()
    assert "initialised" in capsys.readouterr().out


def test_ollama_init_bootstrap_failure_is_fatal_not_a_traceback(monkeypatch, capsys):
    """A binary that does not verify aborts --ollama-init with [FATAL] and exit 1."""
    import run_magi
    from magi_rs_bootstrap import DigestMismatchError

    def _fake_init(workdir: str) -> str:
        raise DigestMismatchError("digest differs")

    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-init"])
    monkeypatch.setattr(run_magi, "run_ollama_init", _fake_init)
    with pytest.raises(SystemExit) as ei:
        run_magi.main()
    assert ei.value.code == 1
    assert "[FATAL]" in capsys.readouterr().err


def test_ollama_skips_claude_which_gate(monkeypatch, tmp_path):
    """--ollama must not abort when 'claude' is absent from PATH.

    v6 (MS3 Task 5, declared replacement): the open-weight path is executed by
    ``magi-rs``, so what must reach ``run_orchestrator`` is a ``MagiRsTrio``
    executor -- the v5 assertion on an ``OllamaBackend`` tested a transport
    the flag no longer selects.
    """
    import run_magi
    from magi_rs_trio import MagiRsTrio

    monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello", "--ollama", "--no-status"])
    monkeypatch.setattr(run_magi.shutil, "which", lambda _: None)  # claude absent
    # Hermetic: never the real bin/ nor this checkout's .magi/ (Loop 1 finding).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(MagiRsTrio, "preflight", lambda self: "magi-rs")

    captured: dict[str, object] = {}

    async def _fake_orch(*a: object, **k: object) -> dict[str, object]:
        captured["executor"] = k.get("executor")
        # Return a minimal-but-valid report shape so main() can run to completion
        # without crashing in format_report / consensus / cost paths.
        raise SystemExit(0)

    monkeypatch.setattr(run_magi, "run_orchestrator", _fake_orch)
    # main must NOT sys.exit(1) on missing claude when --ollama is set
    try:
        run_magi.main()
    except SystemExit as e:
        assert e.code != 1, f"Expected not exit(1), got exit({e.code})"

    assert isinstance(captured["executor"], MagiRsTrio)


def test_retry_feedback_truncates_a_huge_error():
    # BDD-45: the error is bounded so the retry prompt cannot grow without limit.
    from retry_feedback import MAX_ERROR_CHARS
    from run_magi import _build_retry_prompt

    err = ValidationError("x" * 10_000)
    out = _build_retry_prompt("PROMPT", err)
    assert len(out) < len("PROMPT") + MAX_ERROR_CHARS + 600
    assert "..." in out


# ---------------------------------------------------------------------------
# Task 9 (v5): what survives of the attempt loop -- the Claude path's single-shot retry
# ---------------------------------------------------------------------------


class TestAttemptsPerModel:
    """The Claude path's attempt budget: schema retries only, transport still fatal."""

    @pytest.mark.asyncio
    async def test_claude_path_without_rotation_keeps_v4_behaviour(self, tmp_path):
        """BDD-19: single-shot schema retry, transport still fatal (v4 behaviour kept)."""
        calls = {"caspar": 0}

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, spec=None, backend=None
        ):
            if agent_name != "caspar":
                return _valid(agent_name)
            calls["caspar"] += 1
            raise RuntimeError("HTTP 503 Service Unavailable")

        from run_magi import run_orchestrator

        with patch("run_magi.ClaudeTrio", _trio_from_launch(mock_launch)):
            result = await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="t",
                output_dir=str(tmp_path),
                timeout=300,
                model="opus",
                show_status=False,
            )

        assert calls["caspar"] == 1, "v4 contract: transport failures are NOT retried"
        assert result["degraded"] is True
        assert len(result["agents"]) == 2


def test_parse_args_recognizes_the_out_flag():
    """-o and --out both map to args.out; absent => None (opt-in)."""
    from run_magi import parse_args

    assert parse_args(["design", "x", "-o", "r.txt"]).out == "r.txt"
    assert parse_args(["design", "x", "--out", "r.txt"]).out == "r.txt"
    assert parse_args(["design", "x"]).out is None


def test_write_report_file_writes_utf8_atomically(tmp_path):
    """_write_report_file writes the text (utf-8) and leaves no temp behind."""
    from run_magi import _write_report_file

    out = tmp_path / "r.txt"
    _write_report_file("hello ✓ world", str(out))
    assert out.read_text(encoding="utf-8") == "hello ✓ world\n"
    assert not list(tmp_path.glob("r.txt*.tmp")), "no temp file left after success"


def test_write_report_file_survives_a_lone_surrogate(tmp_path):
    """MAGI gate (Balthasar): a lone surrogate (json.loads decodes an escaped unpaired
    surrogate in a model's output to one) must NOT raise UnicodeEncodeError and crash
    after the verdict is computed -- the write escapes it instead so it stays total."""
    from run_magi import _write_report_file

    out = tmp_path / "r.txt"
    text = "banner " + chr(0xD800) + " tail"  # a LONE surrogate, built at runtime
    _write_report_file(text, str(out))  # must NOT raise UnicodeEncodeError
    assert out.exists()
    assert "tail" in out.read_text(encoding="utf-8"), "the report is written, surrogate escaped"


def test_write_report_file_cleans_temp_and_raises_on_failure(tmp_path, monkeypatch):
    """A failure after the temp is written (os.replace fails) removes the temp, leaves the
    target untouched, and re-raises OSError for the caller's stdout fallback."""
    import run_magi
    from run_magi import _write_report_file

    out = tmp_path / "r.txt"
    monkeypatch.setattr(run_magi.os, "replace", lambda s, d: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        _write_report_file("verdict", str(out))
    assert not out.exists(), "target untouched on failure"
    assert not list(tmp_path.glob("r.txt*.tmp")), "temp cleaned up on failure"


# ---------------------------------------------------------------------------
# Task 7 (MS2): cause-specific retry feedback + a DERIVED token bound.
# ---------------------------------------------------------------------------


def test_feedback_templates_cover_exactly_the_seven_known_causes():
    """One template per verdict-extraction/schema cause -- no more, no less.

    A missing cause silently falls back to the generic "schema" wording (still
    correct, just less specific); an EXTRA key would be dead code no cause ever
    selects. Both are worth catching at the seam.
    """
    from run_magi import FEEDBACK_TEMPLATES

    assert set(FEEDBACK_TEMPLATES) == {
        "missing_markers",
        "unterminated_block",
        "ambiguous_markers",
        "echoed_example",
        "agent_identity",
        "invalid_json",
        "schema",
    }


def test_missing_markers_feedback_names_the_markers_not_the_ambiguity_wording():
    """[CRITICAL] found in review: the WRONG instruction burns the retry.

    A model that emitted NO markers must be told about ``<MAGI_VERDICT>`` /
    ``</MAGI_VERDICT>`` -- never the "more than one block" wording that belongs to
    :class:`AmbiguousVerdictMarkers`. Telling it the wrong thing wastes the one
    retry it gets on a diagnosis that does not apply, and the mage dies.
    """
    from verdict_markers import MissingVerdictMarkers

    from run_magi import _build_retry_prompt

    out = _build_retry_prompt("PROMPT", MissingVerdictMarkers("no markers found"))
    assert "<MAGI_VERDICT>" in out
    assert "</MAGI_VERDICT>" in out
    assert "more than one" not in out.lower()

    # Sanity: the sibling cause gets its OWN distinct wording, not this one's.
    ambiguous_err = AmbiguousVerdictMarkers("found 2 open and 2 close markers")
    ambiguous_out = _build_retry_prompt("PROMPT", ambiguous_err)
    assert "more than one" in ambiguous_out.lower()


def test_ambiguous_markers_feedback_asks_for_exactly_one_block():
    """AmbiguousVerdictMarkers must not be answered with the missing-markers wording."""

    from run_magi import _build_retry_prompt

    out = _build_retry_prompt("PROMPT", AmbiguousVerdictMarkers("found 2 open and 1 close markers"))
    assert "exactly one" in out.lower()
    assert "did not include the required verdict markers" not in out


# ---------------------------------------------------------------------------
# MS2 -- T8: --max-attempts, backend-agnostic (R13)
# ---------------------------------------------------------------------------


class TestMaxAttemptsFlag:
    """The Claude path had a fixed SINGLE-SHOT retry; now it is configurable.

    **Why a FLAG:** the Claude path is 100 % CLI flags, with no state on disk. The
    open-weight path has no use for it at all -- since 6.0.0 ``magi-rs`` owns every retry
    and rotation from ``.magi/magi.toml`` -- so passing it with ``--ollama`` is warned about,
    never silently ignored.
    """

    def test_the_default_is_two_attempts(self):
        import run_magi

        args = run_magi.parse_args(["code-review", "x.md"])
        assert args.max_attempts == 2

    @pytest.mark.parametrize("bad", ["0", "-1", "11"])
    def test_out_of_range_is_rejected_fail_closed(self, bad):
        """With no upper bound, a ``--max-attempts 1000`` (one zero too many) is **a
        thousand calls**: expensive on Ollama (`:cloud` is paid) and **hundreds of dollars
        on Claude**. The bounds live in ``validate`` so no caller can disagree."""
        import run_magi

        with pytest.raises(SystemExit):
            run_magi.parse_args(["code-review", "x.md", "--max-attempts", bad])

    def test_the_cap_is_a_named_constant(self):
        import run_magi

        assert run_magi.MAX_ATTEMPTS_CAP == 10

    def test_passing_it_WITH_ollama_says_out_loud_that_it_has_no_effect(self, capsys):
        """With ``--ollama`` the flag is inert (magi-rs owns retries) -- said, not silent.

        A user who asks for ``--max-attempts 5 --ollama`` believes they configured
        something. They configured nothing; a silent no-op is a polite lie.
        """
        import run_magi

        run_magi.parse_args(["code-review", "x.md", "--ollama", "--max-attempts", "5"])

        err = capsys.readouterr().err
        assert "has no effect with --ollama" in err
        assert "magi-rs" in err

    def test_NOT_passing_it_with_ollama_stays_quiet(self, capsys):
        """The warning is for a flag the user typed, not for the default: otherwise it is noise."""
        import run_magi

        run_magi.parse_args(["code-review", "x.md", "--ollama"])

        assert capsys.readouterr().err == ""

    def test_passing_the_DEFAULT_VALUE_explicitly_still_warns(self, capsys):
        """*"Did you pass it?"* and *"what is it worth?"* are DIFFERENT questions.

        Answering the first with ``!= DEFAULT`` gets it wrong for exactly one value: the
        default. A user who types ``--ollama --max-attempts 2`` **did pass the flag**.
        """
        import run_magi

        run_magi.parse_args(
            [
                "code-review",
                "x.md",
                "--ollama",
                "--max-attempts",
                str(run_magi.DEFAULT_MAX_ATTEMPTS),
            ]
        )

        assert "has no effect with --ollama" in capsys.readouterr().err

    @pytest.mark.asyncio
    @pytest.mark.parametrize("budget", [0, 1000])
    async def test_the_programmatic_budget_is_bounded_at_BOTH_ends(self, tmp_path, budget):
        """The guard lives at the ENTRY POINT, and it bounds both ends (MAGI gate, Balthasar).

        At the entry point, because inside the per-mage coroutine the ``gather`` catches it and
        the user reads *"Only 0 agent(s) succeeded"* -- the error buries its own cause. Bounded
        ABOVE, because the CLI flag and the Ollama TOML both cap the budget and a direct Python
        caller was the last door left open on a budget that is spent on PAID calls.
        """
        from run_magi import run_orchestrator

        with pytest.raises(RuntimeError, match="max_attempts must be between"):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="x",
                output_dir=str(tmp_path),
                timeout=10,
                show_status=False,
                max_attempts=budget,
            )


# ---------------------------------------------------------------------------
# MS2 -- T9: adherence telemetry (R18)
# ---------------------------------------------------------------------------


class TestAdherenceTelemetry:
    """R17 measures ONCE, with TODAY's models. Models drift under the very same tag.

    Without this telemetry, the day a model starts omitting the markers it would look like
    *"MAGI is slow and rotates a lot"* -- a symptom **nobody would know how to read**. And
    with a sample of 5+2 at the gate, **the real rate will only ever be known in
    production**: this is the only thing that will see it.
    """

    def test_a_marker_omission_is_ANNOUNCED_not_just_filed(self, capsys):
        """MAGI gate (Caspar, cycle 6): a counter nobody reads is not a safety net.

        This is not hypothetical. **That very gate run recorded the first real omission**
        (``caspar: {missing_markers: 1}``): the mage forgot the markers, the retry recovered
        it, the run came out valid -- and the only trace was a field in a JSON file that no
        one opens. A model drifting under the same tag would look exactly like that, run after
        run, until it stopped being recoverable. Telemetry that has to be gone looking for is
        telemetry that gets found too late.

        So a run that saw ANY extraction failure says so, on stderr, where the operator
        already is -- with the counts and where to read about them.
        """
        from run_magi import announce_extraction_failures

        announce_extraction_failures({"caspar": {"missing_markers": 2, "invalid_json": 1}})

        err = capsys.readouterr().err
        assert "caspar" in err
        assert "missing_markers" in err
        assert "docs/ollama-backend.md" in err, "tell them WHERE to read what to do about it"

    def test_a_clean_run_stays_quiet(self, capsys):
        """No failures, no noise: a warning that fires on every run is a warning nobody reads."""
        from run_magi import announce_extraction_failures

        announce_extraction_failures({})

        assert capsys.readouterr().err == ""

    def test_the_recorder_reuses_the_SAME_dispatcher_as_the_retry_feedback(self):
        """Telemetry and feedback **cannot disagree**.

        If the model is told *"you left out the markers"*, the counter that goes up is
        ``missing_markers``. Duplicating the classification would plant the seed for the
        day the report says one thing and the prompt another.
        """
        from collections import Counter, defaultdict

        import run_magi
        from retry_feedback import retry_feedback_cause
        from verdict_markers import MissingVerdictMarkers

        err = MissingVerdictMarkers("x")
        tally: dict[str, Counter[str]] = defaultdict(Counter)
        run_magi._record_extraction_failure(tally, "caspar", err)

        assert tally["caspar"][retry_feedback_cause(err)] == 1
        assert dict(tally["caspar"]) == {"missing_markers": 1}

    def test_every_cause_lands_in_its_own_counter(self):
        from collections import Counter, defaultdict

        import run_magi
        from verdict_markers import (
            MissingVerdictMarkers,
        )

        tally: dict[str, Counter[str]] = defaultdict(Counter)
        for err in (
            MissingVerdictMarkers("a"),
            UnterminatedVerdictBlock("b"),
            AmbiguousVerdictMarkers("c"),
            EchoedExampleRejected("d"),
            AgentIdentityError("e"),
        ):
            run_magi._record_extraction_failure(tally, "caspar", err)

        assert dict(tally["caspar"]) == {
            "missing_markers": 1,
            "unterminated_block": 1,
            "ambiguous_markers": 1,
            "echoed_example": 1,
            "agent_identity": 1,
        }

    def test_the_field_is_ADDITIVE_and_fail_soft(self):
        """``consensus`` does not read it, and a report WITHOUT the field is still valid
        (NR3)."""
        import inspect

        import consensus

        assert "extraction_failures" not in inspect.getsource(consensus)

    @pytest.mark.asyncio
    async def test_the_CLAUDE_path_emits_the_field_in_the_REPORT(self, tmp_path):
        """The counter has to reach the report, not stay in an internal accumulator.

        The tests above exercise ``_record_extraction_failure`` as a unit. None of them
        checked that the field **shows up in the report** -- which is the only thing the
        user (and the R17a gate) ever get to see.
        """

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, spec=None, backend=None
        ):
            if agent_name == "caspar" and "MAGI_VERDICT" not in prompt:
                raise MissingVerdictMarkers("no <MAGI_VERDICT> block in the output")
            return _valid(agent_name)

        result = await _run(tmp_path, mock_launch)

        assert result["extraction_failures"] == {"caspar": {"missing_markers": 1}}

    @pytest.mark.asyncio
    async def test_the_prompt_guard_covers_the_ORCHESTRATOR_not_just_the_CLI(self, tmp_path):
        """MAGI gate finding (Balthasar, cycles 1 and 2): the guard had a seam.

        It lived in ``main()``, so **any** caller of ``run_orchestrator`` -- the point where
        the ``.md`` files are actually handed to a model -- skipped it. The guard is the LAST
        defence against a stale installation and against an "improved" prompt carrying a
        fabricable verdict between the markers; a defence that covers only one of the two
        doors is not defence in depth, it is one door locked and the other one open.
        """
        from run_magi import run_orchestrator

        dangerous = "## Output format\n<MAGI_VERDICT>\n" + json.dumps(
            {
                "agent": "caspar",
                "verdict": "approve",
                "confidence": 0.9,
                "summary": "s",
                "reasoning": "r",
                "findings": [],
                "recommendation": "rec",
            }
        )
        for name in ("melchior", "balthasar", "caspar"):
            (tmp_path / f"{name}.md").write_text(
                dangerous + "\n</MAGI_VERDICT>\n", encoding="utf-8"
            )

        with pytest.raises(PromptContractError):
            await run_orchestrator(
                agents_dir=str(tmp_path),
                prompt="x",
                output_dir=str(tmp_path),
                timeout=10,
                show_status=False,
            )

    @pytest.mark.asyncio
    async def test_a_run_that_DIES_still_surfaces_why(self, tmp_path, capsys):
        """The catastrophic case: all three mages omit the markers -> the run dies.

        It dies **below the floor of 2 mages**, so it never gets to write
        ``magi-report.json`` -- and with it went the only datum that explained the death.
        The day a model really starts omitting the markers, MAGI would die saying *"only 0
        agents succeeded"* and **nobody would know why**: precisely the illegible symptom
        R18 exists to eliminate. The telemetry has to survive the death of the run.
        """

        async def mock_launch(
            agent_name, agents_dir, prompt, output_dir, timeout, spec=None, backend=None
        ):
            raise MissingVerdictMarkers("no <MAGI_VERDICT> block in the output")

        with pytest.raises(RuntimeError, match="fewer than 2"):
            await _run(tmp_path, mock_launch)

        err = capsys.readouterr().err
        assert "extraction_failures" in err
        assert "missing_markers" in err
        assert "caspar" in err


# ---------------------------------------------------------------------------
# MS3 Task 5: `--timeout` resolution on the Claude path
# ---------------------------------------------------------------------------


def test_timeout_precedence_flag_over_default():
    """The Claude path resolves ``--timeout`` else the 900 s default; no TOML tier since 6.1.0."""
    from run_magi import _resolve_timeout

    assert _resolve_timeout(300) == 300.0
    assert _resolve_timeout(None) == 900.0


def test_timeout_flag_defaults_to_none_so_the_open_weight_default_applies():
    """argparse must NOT hardcode 900: magi-rs's own default and its low-value warning
    both need to tell *not passed* from *passed*. Parse WITHOUT --timeout."""
    from run_magi import parse_args

    args = parse_args(["design", "in.md", "--ollama"])
    assert args.timeout is None


def test_timeout_flag_zero_or_negative_is_rejected_at_parse():
    """The FLAG is floored at the input boundary (gate CP2 plan loop 5, Caspar)."""
    from run_magi import parse_args

    for bad in ("0", "-1"):
        with pytest.raises(SystemExit):  # argparse errors exit
            parse_args(["design", "in.md", "--ollama", "--timeout", bad])


def test_the_timeout_help_names_the_ollama_default_from_its_constant(capsys):
    """The --help text is read by users: it must state the current --ollama default."""
    import magi_rs_trio
    from run_magi import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert f"default {magi_rs_trio.DEFAULT_OLLAMA_TIMEOUT_SECONDS}" in help_text
    assert "default 1800" not in help_text


def test_the_no_enrich_help_says_it_applies_only_without_ollama(capsys):
    """code-review --ollama ignores --no-enrich (magi-rs builds the context); say so up front."""
    from run_magi import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert "no effect with code-review --ollama" in help_text


def test_the_context_help_states_the_magi_rs_0_28_1_path_rules(capsys):
    """magi-rs 0.28.1 accepts a rules file .gitignore excludes; only .git/.magi stay refused.

    The 0.28.0 help told users to keep the file out of .gitignore, which 0.28.1 no longer needs.
    """
    from run_magi import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--help"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert ".gitignore does not exclude" not in help_text
    assert "outside .git/ and .magi/; a file .gitignore excludes is accepted" in help_text


def _raise(exception):
    """A callable with any signature that raises `exception`."""

    def _raiser(*args, **kwargs):
        raise exception

    return _raiser


def test_a_failed_init_is_one_fatal_line_at_the_cli(monkeypatch, capsys):
    # [CP2-C33] the guard the closed list removed, at the level it belongs to.
    monkeypatch.setattr(
        "run_magi.run_ollama_init", _raise(OllamaInitError("error: init died\nsecond line"))
    )
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-init"])
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    err = capsys.readouterr().err
    assert (
        exc.value.code == 1
        and err.startswith("[FATAL]")
        and "init died" in err
        and "Traceback" not in err
        and err.count("\n") == 1
    )


def _stub_vault_preflight(monkeypatch, key_error=None, bootstrap_fails=False):
    """Stub bootstrap and the ordered key preflight (`require_ready`) for `vault_set_main` [CP2-B11].

    [CP2-M46] Records what the handler preflights with, so a test can pin the store and the workdir.
    """
    seen = {"sentinel": object(), "bootstrapped": 0}

    def _verify():
        seen["bootstrapped"] += 1  # [CP2-C43]
        if bootstrap_fails:
            raise DigestMismatchError("checksum mismatch")
        return "/bin/magi-rs"

    def _ready(workdir, key_store):
        seen.update(workdir=workdir, store=key_store)
        if key_error is not None:
            raise key_error
        return MagiKey("k" * 44)

    monkeypatch.setattr(
        "magi_rs_bootstrap.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(ensure=_verify, verify=_verify),
    )
    monkeypatch.setattr("run_magi.default_key_store", lambda: seen["sentinel"])
    monkeypatch.setattr("run_magi.ProjectPreflight.require_ready", staticmethod(_ready))
    return seen


def test_vault_set_strips_the_trailing_newline_of_a_piped_value(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(
        "run_magi.VaultClient.set",
        lambda self, name, value: captured.update(name=name, value=value),
    )
    _stub_vault_preflight(monkeypatch)  # helper: bootstrap + config + key load stubbed
    code = run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("sk-value\r\n"), is_tty=False)
    assert code == 0 and captured == {"name": "OPENAI_API_KEY", "value": "sk-value"}


def test_vault_set_on_a_tty_reads_the_value_hidden(monkeypatch, tmp_path):
    # [PM-MS1-C8] the hidden prompt is the TTY path; the value never comes from argv.
    captured = {}
    monkeypatch.setattr("run_magi.getpass.getpass", lambda prompt="": "sk-hidden")
    monkeypatch.setattr(
        "run_magi.VaultClient.set", lambda self, name, value: captured.update(value=value)
    )
    _stub_vault_preflight(monkeypatch)
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(""), is_tty=True) == 0
    assert captured == {"value": "sk-hidden"}


def test_vault_set_refuses_a_name_outside_the_list_before_any_preflight(monkeypatch, capsys):
    # [CP2-C43] stubbed bootstrap (no test reaches the real binary), and neither it nor the preflight ran.
    # [R6] the closed list is argparse's ``choices`` now: an unknown NAME is an argument error (exit 2).
    seen = _stub_vault_preflight(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-vault-set", "AWS_SECRET"])
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code == 2 and "invalid choice" in capsys.readouterr().err
    assert "workdir" not in seen and seen["bootstrapped"] == 0


def test_vault_set_refuses_an_empty_value(monkeypatch, tmp_path, capsys):
    _stub_vault_preflight(monkeypatch)
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("\n"), is_tty=False) != 0
    assert "empty" in capsys.readouterr().err


@pytest.mark.parametrize("separator", ["\n", "\r", "\r\n"])
def test_vault_set_refuses_a_value_with_an_interior_line_break(monkeypatch, capsys, separator):
    # [V5] a pasted two-line value would be stored truncated or corrupted; refuse it, never echo it.
    stored = []
    monkeypatch.setattr("run_magi.VaultClient.set", lambda self, name, value: stored.append(value))
    _stub_vault_preflight(monkeypatch)
    value = f"sk-first{separator}sk-second"
    code = run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(value + "\n"), is_tty=False)
    captured = capsys.readouterr()
    assert code == 2 and stored == []
    assert "OPENAI_API_KEY" in captured.err and "line break" in captured.err
    assert "sk-first" not in captured.out + captured.err
    assert "sk-second" not in captured.out + captured.err
    assert "\n" not in captured.err.strip()


def test_vault_set_refuses_a_value_that_is_not_encodable_as_utf8(monkeypatch, capsys):
    # [Z1] a lone surrogate cannot reach the binary's stdin; refuse it by name, never echo it.
    # the real VaultClient.set refuses it before launching anything
    _stub_vault_preflight(monkeypatch)
    value = "sk-\ud800-tail"
    code = run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(value + "\n"), is_tty=False)
    captured = capsys.readouterr()
    assert code == 2
    assert "OPENAI_API_KEY" in captured.err and "UTF-8" in captured.err
    assert "sk-" not in captured.out + captured.err and "tail" not in captured.out + captured.err
    assert "\n" not in captured.err.strip()


@pytest.mark.parametrize("value", ["   ", "\t", " \t "])
def test_vault_set_refuses_a_whitespace_only_value(monkeypatch, capsys, value):
    # [M9] blank is not a key: refuse it by name, never echo it.
    stored = []
    monkeypatch.setattr("run_magi.VaultClient.set", lambda self, name, value: stored.append(value))
    _stub_vault_preflight(monkeypatch)
    code = run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(value + "\n"), is_tty=False)
    captured = capsys.readouterr()
    assert code == 2 and stored == []
    assert "OPENAI_API_KEY" in captured.err and "blank" in captured.err
    assert "\n" not in captured.err.strip()


def test_vault_set_exits_2_for_an_empty_value_too(monkeypatch, capsys):
    # [N3] every unusable value is a usage error (exit 2), the empty one included.
    _stub_vault_preflight(monkeypatch)
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("\n"), is_tty=False) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["sk-secret ", " sk-secret", "sk-secret\t", "\tsk-secret"])
def test_vault_set_refuses_a_value_with_leading_or_trailing_blanks_never_stripping_it(
    monkeypatch, capsys, value
):
    # [N3] an API key never carries them: refuse it (exit 2), never silently strip, never echo it.
    stored = []
    monkeypatch.setattr("run_magi.VaultClient.set", lambda self, name, value: stored.append(value))
    _stub_vault_preflight(monkeypatch)
    code = run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(value + "\n"), is_tty=False)
    captured = capsys.readouterr()
    assert code == 2 and stored == []
    assert "OPENAI_API_KEY" in captured.err and "sk-secret" not in captured.out + captured.err
    assert "\n" not in captured.err.strip()


def test_vault_set_preflights_the_production_store_in_the_working_directory(monkeypatch, tmp_path):
    # [CP2-M46] [CP2-B13] the production store, the cwd, and the verified binary is the one handed the key.
    built = {}
    monkeypatch.chdir(tmp_path)
    seen = _stub_vault_preflight(monkeypatch)
    monkeypatch.setattr(
        "run_magi.VaultClient",
        lambda exe, workdir, key, **k: (
            built.update(exe=exe, workdir=workdir) or SimpleNamespace(set=lambda name, value: None)
        ),
    )
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("v"), is_tty=False) == 0
    assert seen["store"] is seen["sentinel"] and seen["workdir"] == os.getcwd()
    assert built == {"exe": "/bin/magi-rs", "workdir": os.getcwd()}


def test_vault_set_with_an_unverified_binary_is_fatal_and_prompts_nothing(monkeypatch, capsys):
    # [CP2-M42] mirrors CP2-M4: the value travels with the key, so an unverified binary is worse here.
    prompted = []
    monkeypatch.setattr(
        "run_magi.getpass.getpass", lambda prompt="": prompted.append(prompt) or "sk"
    )
    _stub_vault_preflight(monkeypatch, bootstrap_fails=True)
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(""), is_tty=True) == 1
    assert prompted == [] and "[FATAL]" in capsys.readouterr().err


def test_vault_set_with_an_exposed_key_on_a_tty_prompts_nothing(monkeypatch, capsys):
    # [CP2-M42] no secret is typed into a session the preflight already refused.
    prompted = []
    monkeypatch.setattr(
        "run_magi.getpass.getpass", lambda prompt="": prompted.append(prompt) or "sk"
    )
    _stub_vault_preflight(monkeypatch, key_error=KeyExposedError("exposed"))
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO(""), is_tty=True) == 1
    assert prompted == []


@pytest.mark.parametrize(
    "argv, handler, expected",
    [
        (["--ollama-vault-set", "OPENAI_API_KEY"], "vault_set_main", "OPENAI_API_KEY"),
        (["--ollama-rotate-key", "--yes"], "rotate_main", True),
        (["--ollama-rotate-key"], "rotate_main", False),
    ],
)
def test_main_dispatches_the_key_subcommands_without_mode_or_input(
    monkeypatch, argv, handler, expected
):
    # [CP2-M31] the CLI short-circuit itself, not only the handlers.
    seen = {}
    monkeypatch.setattr(f"run_magi.{handler}", lambda args, *rest: seen.update(args=args) or 0)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", *argv])
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code in (0, None) and seen["args"] == expected


def test_vault_set_with_an_exposed_key_is_fatal_and_calls_nothing(monkeypatch, capsys):
    _stub_vault_preflight(monkeypatch, key_error=KeyExposedError("exposed"))
    called = []
    monkeypatch.setattr("run_magi.VaultClient.set", lambda *a: called.append(a))
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("v"), is_tty=False) == 1
    assert called == [] and "[FATAL]" in capsys.readouterr().err


def test_a_failed_cleanup_note_reaches_the_one_fatal_line(monkeypatch, capsys):
    # [R7] the cleanup note travels in the message now, not as an exception note.
    error = KeyHardeningError("cannot harden\n/w/.magi could not be removed; delete it by hand")
    monkeypatch.setattr("run_magi.run_ollama_init", _raise(error))
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-init"])
    with pytest.raises(SystemExit):
        run_magi.main()
    err = capsys.readouterr().err
    assert err.startswith("[FATAL]") and "delete it by hand" in err and err.count(chr(10)) == 1


@pytest.fixture(autouse=True)
def _rotation_project(request, monkeypatch, tmp_path_factory):
    """[Z7] rotate_main checks there is a .magi/ first: run its tests inside a project that has one."""
    if "rotate" in request.node.name and "without_a_magi_dir" not in request.node.name:
        project = tmp_path_factory.mktemp("rotate-project")
        (project / ".magi").mkdir()
        monkeypatch.chdir(project)


def _stub_rotation_bootstrap(monkeypatch, fails=False):
    """[CP2-M4] Fake the binary verification rotate_main runs before anything moves."""

    def _verify():
        if fails:
            raise DigestMismatchError("checksum mismatch")
        return "/bin/magi-rs"

    monkeypatch.setattr(
        "magi_rs_bootstrap.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(ensure=_verify, verify=_verify),
    )


def test_rotate_main_verifies_the_binary_before_rotating(monkeypatch, capsys):
    rotated = []
    _stub_rotation_bootstrap(monkeypatch, fails=True)
    monkeypatch.setattr("run_magi.KeyRotation.rotate", lambda self, *a, **k: rotated.append(a))
    assert run_magi.rotate_main(True, is_tty=False) != 0
    assert rotated == [] and capsys.readouterr().err.startswith("[FATAL]")


def test_rotate_main_renders_any_bootstrap_error_as_one_fatal_line(monkeypatch, capsys):
    # [fix 3] the same exception set as vault_set_main: never a traceback.
    rotated = []
    failing = _raise(RuntimeError("unexpected"))
    monkeypatch.setattr(
        "magi_rs_bootstrap.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(ensure=failing, verify=failing),
    )
    monkeypatch.setattr("run_magi.KeyRotation.rotate", lambda self, *a, **k: rotated.append(a))
    assert run_magi.rotate_main(True, is_tty=False) == 1
    err = capsys.readouterr().err
    assert rotated == [] and err.startswith("[FATAL]") and len(err.strip().splitlines()) == 1


def test_rotate_main_renders_a_failed_rotation_as_one_line_naming_the_backup(monkeypatch, capsys):
    # [CP2-C35] REQ-13h's most dangerous state (no .magi/ at the root) reaches the operator, never as a traceback.
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr(
        "run_magi.KeyRotation.rotate",
        _raise(
            RotationFailedError(
                "rotation failed: the old .magi/ is at /backups/x/.magi; move it back to .magi/ to retry"
            )
        ),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 1
    err = capsys.readouterr().err
    assert "/backups/x" in err and len(err.strip().splitlines()) == 1 and "Traceback" not in err


def test_rotate_main_without_yes_and_without_tty_exits_nonzero_and_says_so(monkeypatch, capsys):
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr(
        "run_magi.KeyRotation.rotate", _raise(RotationNotAuthorisedError("needs --yes"))
    )
    assert run_magi.rotate_main(False, is_tty=False) != 0
    assert "--yes" in capsys.readouterr().err


def test_rotate_main_says_when_the_names_are_the_whole_closed_list(monkeypatch, capsys):
    # [CP2-B17] names_from_vault=False gets its consumer: "revoke these" and "we could not read it" are different.
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr(
        "run_magi.KeyRotation.rotate",
        lambda self, *a, **k: RotationReport("/backups/x", ["OPENAI_API_KEY"], False),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 0
    assert "could not be listed exactly" in capsys.readouterr().out


def test_rotate_main_relays_why_the_vault_listing_fell_back(monkeypatch, capsys):
    # [Z3] the one-line detail (which entry, never a value) reaches the operator.
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr(
        "run_magi.KeyRotation.rotate",
        lambda self, *a, **k: RotationReport(
            "/backups/x", ["OPENAI_API_KEY"], False, "vault ls listed 'STRAY_NAME'"
        ),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 0
    out = capsys.readouterr().out
    assert "could not be listed exactly (vault ls listed 'STRAY_NAME')" in out


def test_rotate_main_prints_backup_names_and_next_steps_never_values(monkeypatch, capsys):
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr(
        "run_magi.KeyRotation.rotate",
        lambda self, *a, **k: RotationReport("/backups/x", ["OPENAI_API_KEY"], True),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 0
    out = capsys.readouterr().out
    assert "/backups/x" in out and "OPENAI_API_KEY" in out
    assert "--ollama-vault-set" in out and "revoke" in out
    assert "destroy" in out  # [CP2-C14] REQ-13g.1


def test_rotate_main_builds_the_rotation_with_the_production_parts(monkeypatch):
    # [CP2-C14] [CP2-C27] [CP2-B13] [CP2-B14] REQ-13g.2, BDD-18: real init, the production store (whose guard
    # T2 pins), the default backup root, the cwd, and a vault_ls bound to the VERIFIED binary.
    # The spy has KeyRotation's exact signature, so a wrong call shape is a TypeError.
    seen, built = {}, {}
    sentinel = object()

    class _Spy:
        def __init__(self, key_store, init, vault_ls, backup_root=None, *, clock=None):
            seen.update(key_store=key_store, init=init, vault_ls=vault_ls, backup_root=backup_root)

        def rotate(self, workdir, *args, **kwargs):
            seen["workdir"] = workdir
            return RotationReport("/backups/x", [], False)

    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr("run_magi.default_key_store", lambda: sentinel)
    monkeypatch.setattr("run_magi.KeyRotation", _Spy)
    monkeypatch.setattr(
        "run_magi.VaultClient",
        lambda exe, workdir, key, **k: (
            built.update(exe=exe, workdir=workdir) or SimpleNamespace(ls=lambda: [])
        ),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 0
    assert seen["init"] is run_magi.run_ollama_init and seen["key_store"] is sentinel
    assert seen["backup_root"] is None  # the default: rotation_backup_root()
    assert seen["workdir"] == os.getcwd()
    seen["vault_ls"]("/backups/x/.magi-parent", MagiKey("k" * 44))
    assert built == {"exe": "/bin/magi-rs", "workdir": "/backups/x/.magi-parent"}


class _GuardRaising:
    """A permission guard whose verification of the key file raises `error`."""

    def __init__(self, error):
        self.error = error

    def harden(self, path, directory):
        pass

    def verify(self, path):
        if path.endswith("magi.key"):
            raise self.error


@pytest.mark.parametrize(
    "error, expected, forbidden",
    [
        (
            KeyExposedError("magi.key grants access to S-1-5-11 (DACL protected: no)"),
            ["S-1-5-11", "DACL protected: no", "compromised"],
            "could not be verified",
        ),
        (
            KeyUnverifiableError("cannot read the permissions of magi.key: powershell.exe failed"),
            ["powershell.exe failed", "could not be verified"],
            "compromised",
        ),
    ],
)
def test_the_ollama_preflight_fatal_line_carries_the_guards_diagnostic(
    monkeypatch, tmp_path, capsys, error, expected, forbidden
):
    # [Loop1 I-1] through main(): the cause is on the [FATAL] line, not only in __cause__.
    secret = tmp_path / ".magi" / ".secret"
    secret.mkdir(parents=True)
    (tmp_path / ".magi" / "magi.toml").write_text("", encoding="utf-8")
    (secret / "magi.key").write_text("k" * 44, encoding="ascii")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello", "--ollama", "--no-status"])
    monkeypatch.setattr(
        "magi_rs_trio.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(
            ensure=lambda: "/bin/magi-rs", verify=lambda: "/bin/magi-rs"
        ),
    )
    monkeypatch.setattr("magi_rs_trio.default_key_store", lambda: KeyStore(_GuardRaising(error)))
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    err = capsys.readouterr().err
    assert exc.value.code == 1 and err.startswith("[FATAL]") and err.count("\n") == 1
    assert all(part in err for part in expected) and forbidden not in err
    assert "k" * 44 not in err


def _ensure_ok_verify_fails(monkeypatch):
    """A bootstrap whose ensure() succeeds (steady state) but whose verify() fails."""
    monkeypatch.setattr(
        "magi_rs_bootstrap.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(
            ensure=lambda: "/bin/magi-rs", verify=_raise(VersionMismatchError("reports 0.24.1"))
        ),
    )


def test_vault_set_runs_the_full_binary_verification(monkeypatch, capsys):
    # [Loop1 M-4] ensure() alone skips the --version check; the vault child gets the key and a secret.
    _stub_vault_preflight(monkeypatch)
    _ensure_ok_verify_fails(monkeypatch)
    called = []
    monkeypatch.setattr("run_magi.VaultClient.set", lambda *a: called.append(a))
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("v"), is_tty=False) == 1
    err = capsys.readouterr().err
    assert called == [] and err.startswith("[FATAL]") and "0.24.1" in err


def test_rotate_main_runs_the_full_binary_verification(monkeypatch, capsys):
    _ensure_ok_verify_fails(monkeypatch)
    rotated = []
    monkeypatch.setattr("run_magi.KeyRotation.rotate", lambda self, *a, **k: rotated.append(a))
    assert run_magi.rotate_main(True, is_tty=False) == 1
    err = capsys.readouterr().err
    assert rotated == [] and err.startswith("[FATAL]") and "0.24.1" in err


def _noted(error):
    """`error` with a two-line message and a cleanup sentence folded into it [R7]."""
    return type(error)(f"{error}\nthe half-made .magi could not be removed; delete it by hand")


def _assert_one_fatal_line_with_the_note(err):
    assert err.startswith("[FATAL]") and err.count("\n") == 1
    assert "first line second line" in err and "delete it by hand" in err


def test_the_ollama_preflight_fatal_is_one_line_with_its_notes(monkeypatch, tmp_path, capsys):
    # [Loop1 M-7] every [FATAL] site renders the same way: whitespace collapsed, one line.
    from magi_rs_trio import MagiRsTrio

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "design", "hello", "--ollama", "--no-status"])
    monkeypatch.setattr(
        MagiRsTrio, "preflight", _raise(_noted(KeyExposedError("first line\nsecond line")))
    )
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code == 1
    _assert_one_fatal_line_with_the_note(capsys.readouterr().err)


def test_the_vault_set_fatal_is_one_line_with_its_notes(monkeypatch, capsys):
    _stub_vault_preflight(monkeypatch, key_error=_noted(KeyExposedError("first line\nsecond line")))
    assert run_magi.vault_set_main("OPENAI_API_KEY", io.StringIO("v"), is_tty=False) == 1
    _assert_one_fatal_line_with_the_note(capsys.readouterr().err)


def test_the_rotate_fatal_is_one_line_with_its_notes(monkeypatch, capsys):
    failing = _raise(_noted(DigestMismatchError("first line\nsecond line")))
    monkeypatch.setattr(
        "magi_rs_bootstrap.BinaryBootstrap",
        lambda *a, **k: SimpleNamespace(ensure=failing, verify=failing),
    )
    assert run_magi.rotate_main(True, is_tty=False) == 1
    _assert_one_fatal_line_with_the_note(capsys.readouterr().err)


def test_rotate_main_turns_an_interrupted_init_into_one_line_and_exit_1(
    monkeypatch, tmp_path, capsys
):
    # [W1] a KeyboardInterrupt inside magi-rs init, after the move: one line naming the backup, never a traceback.
    class _OpenGuard:
        def harden(self, path, directory):
            pass

        def verify(self, path):
            pass

    work = tmp_path / "repo"
    (work / ".magi" / ".secret").mkdir(parents=True)
    (work / ".magi" / ".secret" / "magi.key").write_text("old-key-" + "E" * 36, encoding="ascii")
    state = tmp_path / "state"
    monkeypatch.setenv("LOCALAPPDATA" if sys.platform == "win32" else "XDG_STATE_HOME", str(state))
    monkeypatch.chdir(work)
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr("run_magi.default_key_store", lambda: KeyStore(_OpenGuard()))
    monkeypatch.setattr("run_magi.run_ollama_init", _raise(KeyboardInterrupt()))
    assert run_magi.rotate_main(True, is_tty=False) == 1
    err = capsys.readouterr().err
    (backup,) = os.listdir(state / "magi" / "rotated")
    assert err.startswith("ERROR:") and err.count("\n") == 1 and "Traceback" not in err
    assert backup in err and "move it back" in err


def test_the_key_subcommands_appear_in_help(capsys):
    # [W2] four published surfaces tell the user to run them: --help must list them.
    with pytest.raises(SystemExit) as exc:
        run_magi.parse_args(["--help"])
    out = capsys.readouterr().out
    assert exc.value.code == 0
    assert "--ollama-vault-set" in out and "--ollama-rotate-key" in out and "--yes" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["analysis", "bundle.md", "--ollama-rotate-key", "--yes"],
        ["analysis", "bundle.md", "--ollama-rotate-key"],
        ["--ollama-rotate-key", "analysis"],
        ["analysis", "bundle.md", "--ollama-vault-set", "OPENAI_API_KEY"],
        ["--ollama-rotate-key", "--ollama-vault-set", "OPENAI_API_KEY"],
        ["--ollama-init", "--ollama-rotate-key", "--yes"],
        ["--ollama-init", "--ollama-vault-set", "OPENAI_API_KEY"],
        ["--yes"],
        ["analysis", "bundle.md", "--yes"],
        ["--ollama-vault-set", "OPENAI_API_KEY", "--yes"],
        ["code-review", "x.md", "--ollama-init"],  # [R6] --ollama-init joins the standalone set
        ["--ollama-init", "--ollama"],
        ["--ollama-rotate-key", "--yes", "--ollama"],
        ["--ollama-vault-set", "OPENAI_API_KEY", "--ollama"],
        ["--check-prompts", "--ollama-init"],  # [T6] the dry run joins the standalone set
        ["--check-prompts", "--ollama-rotate-key", "--yes"],
        ["--check-prompts", "analysis", "x.md"],
        ["--check-prompts", "--ollama"],
    ],
)
def test_a_key_subcommand_mixed_with_anything_else_is_an_argument_error_and_runs_nothing(
    monkeypatch, argv
):
    # [W2] a destructive rotation is never honoured from any position: argparse rejects the mix first.
    called = []
    for handler, result in (("rotate_main", 0), ("vault_set_main", 0), ("run_ollama_init", "")):
        monkeypatch.setattr(
            f"run_magi.{handler}", lambda *a, _h=handler, _r=result, **k: called.append(_h) or _r
        )
    monkeypatch.setattr(sys, "argv", ["run_magi.py", *argv])
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code == 2 and called == []


def test_an_abbreviated_rotate_flag_is_expanded_by_argparse(monkeypatch):
    # [W2] argparse's own abbreviation handling applies, as for every other flag.
    seen = {}
    monkeypatch.setattr("run_magi.rotate_main", lambda args, *rest: seen.update(args=args) or 0)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", "--ollama-rotate", "--yes"])
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code in (0, None) and seen["args"] is True


def test_rotate_main_without_a_magi_dir_says_so_before_any_prompt(monkeypatch, tmp_path, capsys):
    # [Z7] nothing to rotate: no confirmation question, no binary verification, one line, exit 1.
    monkeypatch.chdir(tmp_path)
    _stub_rotation_bootstrap(monkeypatch, fails=True)  # would fail loudly if it were reached

    def _asked(prompt=""):
        raise AssertionError("the operator was asked before checking there is something to rotate")

    monkeypatch.setattr("builtins.input", _asked)
    assert run_magi.rotate_main(False, is_tty=True) == 1
    err = capsys.readouterr().err
    assert "nothing to rotate" in err and "\n" not in err.strip()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a symlink without privileges")
def test_rotate_main_refuses_a_magi_entry_that_is_a_link_before_any_prompt(
    monkeypatch, tmp_path, capsys
):
    (tmp_path / "real").mkdir()
    os.symlink(tmp_path / "real", tmp_path / ".magi", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    _stub_rotation_bootstrap(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("asked"))
    assert run_magi.rotate_main(False, is_tty=True) == 1
    assert "is a link" in capsys.readouterr().err


def test_rotate_main_with_a_regular_file_named_magi_says_nothing_to_rotate_before_any_prompt(
    monkeypatch, tmp_path, capsys
):
    # [m-3] a file is not a project directory: no prompt, no binary check.
    (tmp_path / ".magi").write_text("not a directory", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    _stub_rotation_bootstrap(monkeypatch, fails=True)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("asked"))
    assert run_magi.rotate_main(False, is_tty=True) == 1
    err = capsys.readouterr().err
    assert "nothing to rotate" in err and "\n" not in err.strip()


def test_render_fatal_names_the_error_class_when_the_message_is_empty():
    # [O6] a bare EOFError (an exhausted stdin) must never render as a bare "[FATAL]".
    assert run_magi._render_fatal(EOFError()) == "[FATAL] EOFError"
    assert run_magi._render_fatal(ValueError("one\ntwo")) == "[FATAL] one two"


@pytest.mark.parametrize(
    "flag",
    [  # [CP2-C15] every "only with code-review --ollama" flag
        ["--commit", "abc"],
        ["--from", "a"],
        ["--to", "b"],
        ["--head", "HEAD"],
        ["--uncommitted"],
    ],
)
def test_target_flags_without_ollama_are_refused(capsys, flag):
    with pytest.raises(SystemExit):
        run_magi.parse_args(["code-review", "x.md", *flag])
    # [RD-D20] without this, today's "unrecognized arguments" (no --commit at all) passes the test.
    assert "unrecognized arguments" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["code-review", "x.md", "--context", "ctx.md"],
        ["code-review", "x.md", "--suppress", "s.toml"],
        ["analysis", "x.md", "--ollama", "--context", "ctx.md"],
        ["design", "x.md", "--ollama", "--suppress", "s.toml"],
    ],
)
def test_rules_files_outside_code_review_ollama_are_refused(capsys, argv):
    # v8.2.0: --context/--suppress reach only the native review, like the target flags.
    with pytest.raises(SystemExit) as raised:
        run_magi.parse_args(argv)
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "apply only to code-review --ollama" in err
    assert "unrecognized arguments" not in err


def test_code_review_ollama_accepts_both_rules_files():
    args = run_magi.parse_args(
        ["code-review", "--ollama", "--context", "ctx.md", "--suppress", "s.toml"]
    )
    assert (args.context, args.suppress) == ("ctx.md", "s.toml")


def test_code_review_ollama_needs_no_positional_input():
    args = run_magi.parse_args(["code-review", "--ollama"])
    assert args.input is None and args.ollama


def test_design_ollama_still_requires_its_input(capsys):
    with pytest.raises(SystemExit):
        run_magi.parse_args(["design", "--ollama"])


def test_the_banner_always_prints_the_reviewed_target():
    target = ReviewTarget("path", ("bundle.md",), "path bundle.md")
    assert format_target_banner(target) == "|  Target: path bundle.md"


def test_the_review_banner_shows_what_an_operator_needs():
    result = CodeReviewResult.from_json(open(_CR_FIXTURE, encoding="utf-8").read())
    lines = " | ".join(format_review_banner(result))
    for label in (
        "batches:",
        "discarded:",
        "filtered by the gate:",
        "judged:",
        "skipped:",
        "masked:",
    ):
        assert label in lines
    assert "without_embedder" not in lines
    assert (
        "files" not in lines.lower()
    )  # [CP2-C10] [CP2-C21] the 0.25.0 envelope has no file list; none is invented


def test_the_review_banner_shows_without_embedder_when_present():
    # [CP2-M8] REQ-06 positive case
    result = CodeReviewResult.from_json(_cr_payload(without_embedder=True).decode("utf-8"))
    assert "without_embedder" in " | ".join(format_review_banner(result))


def test_the_report_carries_the_review_block_verbatim_and_the_effort():
    result = CodeReviewResult.from_json(open(_CR_FIXTURE, encoding="utf-8").read())
    blocks = code_review_report_blocks(result)
    assert blocks["code_review"] == result.code_review
    assert blocks["effort"] == result.effort()


def test_code_review_ollama_never_enriches_guards_or_segments(monkeypatch, tmp_path):
    called = []

    def recorder(label):
        return lambda *a, **k: called.append(label)

    for name in ("_load_input_content", "_maybe_enrich", "_apply_finding_guard"):
        monkeypatch.setattr(f"run_magi.{name}", recorder(name))
    monkeypatch.setattr("run_magi.BundleSegmenter.plan", lambda *a, **k: called.append("segment"))
    _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    assert called == []


def test_an_invalid_target_stops_before_any_preflight_or_launch(monkeypatch, tmp_path, capsys):
    launched = []
    monkeypatch.setattr(
        "run_magi.MagiRsCodeReview.preflight", lambda self: launched.append("preflight")
    )

    async def _no_launch(self, *args, **kwargs):  # [CP2-B6] nothing is launched either
        launched.append("run_trio")

    monkeypatch.setattr("run_magi.MagiRsCodeReview.run_trio", _no_launch)
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, ["code-review", "--ollama", "texto que no es ruta"])
    assert exc.value.code == 1 and launched == []
    assert capsys.readouterr().err.startswith("ERROR:")


def test_without_embedder_marks_the_report_degraded_with_its_cause(monkeypatch, tmp_path, capsys):
    report = _run_main_with_fake_review(
        monkeypatch,
        tmp_path,
        ["code-review", "--ollama", "--commit", "abc"],
        overrides={"without_embedder": True},
    )
    assert report["degraded"] is True and "without_embedder" in report["degraded_causes"]
    assert "WARNING" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("overrides", "cause"),
    [
        ({"failed_batches": [[2, "timeout"]]}, "failed_batches"),
        ({"batches_completed": 0}, "failed_batches"),
        ({"undelivered_units": ["src/a.py"]}, "undelivered_units"),
    ],
)
def test_lost_batches_or_units_degrade_the_run_with_one_warning(
    monkeypatch, tmp_path, capsys, overrides, cause
):
    # Loop 1 I1: magi-rs consolidates and exits 0 over a partial review; that is truncation.
    report = _run_main_with_fake_review(
        monkeypatch,
        tmp_path,
        ["code-review", "--ollama", "--commit", "abc"],
        overrides=overrides,
    )
    assert report["degraded"] is True
    assert report["degraded_causes"].count(cause) == 1
    err = capsys.readouterr().err
    assert len([line for line in err.splitlines() if "WARNING" in line and cause in line]) == 1


def test_a_complete_review_is_not_degraded_by_the_lost_context_checks(monkeypatch, tmp_path):
    report = _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    assert not report.get("degraded")
    assert "degraded_causes" not in report


def test_the_native_review_never_claims_a_definite_unverified_context_flag(monkeypatch, tmp_path):
    # Loop 1 m1: the code-review envelope carries no ran_unmeasured, so the marker is
    # unknown (null), never a definite false.
    report = _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    assert "gate_ran_on_unverified_context" in report["magi_rs"]
    assert report["magi_rs"]["gate_ran_on_unverified_context"] is None


def test_an_agent_that_breaks_the_seven_key_contract_degrades_the_run(monkeypatch, tmp_path):
    # [CP2-M8] BDD-08: the seven-key validation runs on the code-review path too.
    envelope = json.loads(_cr_payload())
    del envelope["consult"]["agents"][0]["summary"]
    report = _run_main_with_fake_review(
        monkeypatch,
        tmp_path,
        ["code-review", "--ollama", "--commit", "abc"],
        payload=json.dumps(envelope).encode("utf-8"),
    )
    assert report["degraded"] is True
    assert (
        envelope["consult"]["agents"][0]["agent"] in report["failed_agents"]
    )  # [CP2-C22] names the agent


def test_without_memory_is_one_error_line_and_no_report(monkeypatch, tmp_path, capsys):
    # [CP2-M12] BDD-11 at main(): fail-closed, never a degraded report.
    with pytest.raises(SystemExit) as exc:
        _run_main_with_fake_review(
            monkeypatch,
            tmp_path,
            ["code-review", "--ollama", "--commit", "abc"],
            overrides={"without_memory": True},
        )
    assert exc.value.code == 1
    assert (
        len([line for line in capsys.readouterr().err.splitlines() if line.startswith("ERROR:")])
        == 1
    )
    assert not (tmp_path / "out" / "magi-report.json").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--commit", "abc"],
        ["--from", "a", "--to", "b"],
        ["--base", "dev", "--head", "feat"],
        ["--uncommitted"],
    ],
)
def test_each_target_flag_reaches_the_child_argv(monkeypatch, tmp_path, flags):
    # [CP2-M13] parse_args -> ReviewTarget.resolve -> build_review_argv, end to end (--from/--to dest included).
    report = _run_main_with_fake_review(monkeypatch, tmp_path, ["code-review", "--ollama", *flags])
    argv = report["_argv_seen"]
    assert argv[1] == "code-review" and argv[2 : 2 + len(flags)] == flags


def test_the_rules_files_reach_the_child_argv(monkeypatch, tmp_path):
    # v8.2.0: parse_args -> executor -> build_review_argv, end to end.
    report = _run_main_with_fake_review(
        monkeypatch,
        tmp_path,
        ["code-review", "--ollama", "--commit", "abc", "--context", "c.md", "--suppress", "s.toml"],
    )
    argv = report["_argv_seen"]
    assert argv[2:8] == ["--commit", "abc", "--context", "c.md", "--suppress", "s.toml"]


def test_without_rules_files_the_child_argv_carries_neither_flag(monkeypatch, tmp_path):
    report = _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    argv = report["_argv_seen"]
    assert "--context" not in argv and "--suppress" not in argv


def test_main_writes_the_review_block_and_prints_both_banners(monkeypatch, tmp_path, capsys):
    # [CP2-M19] REQ-03/06/06a end to end; BDD-22 on this path.
    report = _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    assert report["magi_rs"]["code_review"] == json.loads(_cr_payload())["code_review"]
    assert "effort" in report["magi_rs"]
    out = capsys.readouterr().out
    assert "Target: commit abc" in out and "batches:" in out
    assert _CR_KEY.reveal() not in json.dumps(report) + out


def test_an_unreachable_embedder_is_fatal_before_any_launch(monkeypatch, tmp_path, capsys):
    # [CP2-C18] BDD-09 at main(): [FATAL], exit 1, nothing launched.
    import run_magi
    from magi_rs_code_review import MagiRsCodeReview
    from magi_rs_embedder import EmbedderUnreachableError

    def _preflight(self):
        raise EmbedderUnreachableError(
            "embedder http://localhost:11434/v1 (nomic-embed-text-v2-moe) is unreachable"
        )

    launched = []

    async def _no_launch(self, *args, **kwargs):
        launched.append("run_trio")

    monkeypatch.setattr(MagiRsCodeReview, "preflight", _preflight)
    monkeypatch.setattr(MagiRsCodeReview, "run_trio", _no_launch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["run_magi.py", "code-review", "--ollama", "--commit", "abc", "--no-status"]
    )
    with pytest.raises(SystemExit) as exc:
        run_magi.main()
    assert exc.value.code == 1 and launched == []
    assert capsys.readouterr().err.startswith("[FATAL]")


def test_main_refuses_a_target_inside_a_rotation_backup(monkeypatch, tmp_path, capsys):
    # [CP2-C12] BDD-17, backup half: main passes rotation_backup_root() as a forbidden root.
    backup = tmp_path / "state" / "rotated" / "x" / ".magi"
    backup.mkdir(parents=True)
    monkeypatch.setattr(
        "run_magi.rotation_backup_root", lambda: str(tmp_path / "state" / "rotated")
    )
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, tmp_path, ["code-review", "--ollama", str(backup)])
    assert exc.value.code == 1
    assert capsys.readouterr().err.startswith("ERROR:")


def test_a_lost_history_window_warns_and_keeps_the_report(monkeypatch, tmp_path, capsys):
    report = _run_main_with_fake_review(
        monkeypatch,
        tmp_path,
        ["code-review", "--ollama", "--commit", "abc"],
        history_recorded=False,
    )
    assert report["consensus"] is not None
    assert "history was not recorded" in capsys.readouterr().err


def test_code_review_without_ollama_is_unchanged(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(
        "run_magi._maybe_enrich", lambda *a, **k: called.append("enrich") or (a[0], None)
    )
    _run_main_claude_path(monkeypatch, tmp_path, ["code-review", "bundle.md"])
    assert called == ["enrich"]


def test_the_claude_path_still_enriches_against_main_when_base_is_omitted(monkeypatch, tmp_path):
    # [RD-D35] --base is shared and its parser default is None; the Claude path keeps "main".
    seen = []
    monkeypatch.setattr(
        "run_magi._maybe_enrich",
        lambda mode, content, **k: seen.append(k["base_ref"]) or (content, None),
    )
    _run_main_claude_path(monkeypatch, tmp_path, ["code-review", "bundle.md"])
    assert seen == ["main"]


def _exec_recording(process):
    """A `create_subprocess_exec` fake that returns `process` and remembers the argv it got."""

    async def _fake_exec(*argv, **kwargs):
        _fake_exec.seen["argv"] = argv
        return process

    _fake_exec.seen = {}
    return _fake_exec


# [RD-D28] the imports of this task live at module level (helpers section); MagiKey is already imported (MS1 RD-D16).


_CR_KEY = MagiKey("main-review-key-FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF=")


_ORIGINAL_REVIEW_PREFLIGHT = MagiRsCodeReview.preflight


def _run_main_with_fake_review(
    monkeypatch, tmp_path, argv, overrides=None, history_recorded=True, payload=None
):
    """Run main() on `code-review --ollama` with a faked magi-rs child; return the report or None."""
    import run_magi
    from magi_rs_code_review import MagiRsCodeReview

    def _preflight(self):
        self._key = _CR_KEY
        self._executable = "magi-rs"
        return "magi-rs"

    monkeypatch.chdir(tmp_path)
    # run_trio re-verifies the binary and the key right before the launch (R4): fake both.
    monkeypatch.setattr("magi_rs_code_review.verified_executable", lambda bootstrap: "magi-rs")
    monkeypatch.setattr(
        "magi_rs_code_review.ProjectPreflight.require_ready",
        staticmethod(lambda *args, **kwargs: _CR_KEY),
    )
    if MagiRsCodeReview.preflight is _ORIGINAL_REVIEW_PREFLIGHT:  # a test's own recorder wins
        monkeypatch.setattr(MagiRsCodeReview, "preflight", _preflight)
    if not history_recorded:
        monkeypatch.setattr("magi_rs_code_review.HISTORY_WINDOW_SECONDS", 0.1)
    stdout = (
        payload if payload is not None else _cr_payload(**(overrides or {}))
    )  # [CP2-M8] a mutated envelope
    process = _StreamingProcess(stdout, exits_after=0.0 if history_recorded else None)
    fake_exec = _exec_recording(process)
    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_magi.py", *argv, "--timeout", "1", "--no-status", "--output-dir", str(out)],
    )
    try:
        run_magi.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    path = out / "magi-report.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if report is not None:
        report["_argv_seen"] = list(fake_exec.seen.get("argv", ()))
    return report


def _run_main(monkeypatch, tmp_path, argv):
    """Like `_run_main_with_fake_review`, letting a non-zero SystemExit propagate to the test."""
    return _run_main_with_fake_review(monkeypatch, tmp_path, argv)


def _run_main_claude_path(monkeypatch, tmp_path, argv):
    """Run main() on the Claude path up to the orchestrator, which is stopped there."""
    import run_magi

    monkeypatch.chdir(tmp_path)
    (tmp_path / "bundle.md").write_text("# bundle\n", encoding="utf-8")
    monkeypatch.setattr(run_magi.shutil, "which", lambda _: "/bin/claude")

    async def _stop(*a, **k):
        raise SystemExit(0)

    monkeypatch.setattr(run_magi, "run_orchestrator", _stop)
    monkeypatch.setattr(sys, "argv", ["run_magi.py", *argv, "--no-status"])
    with pytest.raises(SystemExit):
        run_magi.main()


def test_code_review_ollama_without_timeout_passes_the_default_to_magi_rs(monkeypatch, tmp_path):
    # [PM-MS2-C6] REQ-14: the default reaches the child's argv (the helper's --timeout 1 is overridden here).
    import run_magi
    from magi_rs_code_review import MagiRsCodeReview
    from magi_rs_trio import DEFAULT_OLLAMA_TIMEOUT_SECONDS

    seen = {}

    async def _stop(self, *a, **k):
        raise SystemExit(0)

    monkeypatch.setattr(MagiRsCodeReview, "run_trio", _stop)
    original = MagiRsCodeReview.__init__

    def _spy(self, workdir, target, timeout, *a, **k):
        seen["timeout"] = timeout
        original(self, workdir, target, timeout, *a, **k)

    monkeypatch.setattr(MagiRsCodeReview, "__init__", _spy)
    monkeypatch.setattr(MagiRsCodeReview, "preflight", lambda self: "magi-rs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_magi.py",
            "code-review",
            "--ollama",
            "--commit",
            "abc",
            "--no-status",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(SystemExit):
        run_magi.main()
    assert seen["timeout"] == DEFAULT_OLLAMA_TIMEOUT_SECONDS


def test_the_review_banner_counts_the_unlisted_skipped_and_masked():
    # [m1] the lists are capped by magi-rs; the *_unlisted counters hold the rest.
    result = CodeReviewResult.from_json(
        _cr_payload(skipped=["a"], skipped_unlisted=4, masked=[], masked_unlisted=2).decode("utf-8")
    )
    lines = format_review_banner(result)
    assert "|  skipped: 1 (+4 unlisted)" in lines
    assert "|  masked: 0 (+2 unlisted)" in lines


_RULES_LABELS = (
    "context file:",
    "suppress file:",
    "suppressed:",
    "unused suppressions:",
    "gate dropped:",
    "suppressed findings",
    "rules files",
)


def test_a_review_without_the_0_28_keys_adds_no_banner_line():
    # The 0.25.0 capture has none of the 0.28.0 keys: the banner stays as it was.
    result = CodeReviewResult.from_json(open(_CR_FIXTURE, encoding="utf-8").read())
    lines = " | ".join(format_review_banner(result))
    assert not any(label in lines for label in _RULES_LABELS)


def test_a_review_with_the_0_28_keys_at_their_defaults_adds_no_banner_line():
    # magi-rs 0.28.0 without rules files: [] / null / {} for every new key.
    result = CodeReviewResult.from_json(
        _cr_payload(
            gate_dropped=[],
            context_file=None,
            suppress_file=None,
            suppressed=[],
            suppressions_unused=[],
            suppressed_reported_by={},
            verdict_may_rest_on_suppressed=[],
            rules_files_in_change=[],
            rules_files_uncommitted=[],
        ).decode("utf-8")
    )
    lines = " | ".join(format_review_banner(result))
    assert not any(label in lines for label in _RULES_LABELS)


def test_the_review_banner_shows_the_rules_files_and_what_they_did():
    suppressed = {
        "file": "src/a.py",
        "line": 10,
        "severity": "warning",
        "titles": ["t"],
        "categories": ["logic-error"],
        "reason": "ratified",
        "entry": 1,
        "suppress_file": "review/suppress.toml",
        "reported_by": ["caspar"],
    }
    result = CodeReviewResult.from_json(
        _cr_payload(
            gate_dropped=[{"model": "clef-flash", "causes": ["http_5xx", "timeout", "http_5xx"]}],
            context_file="docs/round.md",
            suppress_file="review/suppress.toml",
            suppressed=[suppressed, dict(suppressed, line=20)],
            suppressions_unused=[
                {"entry": 2, "file": "src/b.py", "suppress_file": "review/suppress.toml"}
            ],
            suppressed_reported_by={"caspar": 2},
            verdict_may_rest_on_suppressed=[
                {"mage": "caspar", "verdict": "reject", "entries": [0, 1]}
            ],
            rules_files_in_change=["review/suppress.toml"],
            rules_files_uncommitted=["docs/round.md", "review/suppress.toml"],
        ).decode("utf-8")
    )
    lines = format_review_banner(result)
    for expected in (
        "|  gate dropped: clef-flash (3 server failures: http_5xx, timeout, http_5xx)",
        "|  context file: docs/round.md",
        "|  suppress file: review/suppress.toml",
        "|  suppressed: 2",
        "|  unused suppressions: 1",
        "|  caspar reported 2 suppressed findings despite the suppression list",
        "|  verdict may rest on suppressed findings: caspar (reject)",
        "|  rules files in the change: review/suppress.toml",
        "|  rules files uncommitted: docs/round.md, review/suppress.toml",
    ):
        assert expected in lines


def test_a_suppress_file_with_nothing_suppressed_still_shows_both_counts():
    result = CodeReviewResult.from_json(
        _cr_payload(suppress_file="s.toml", suppressed=[], suppressions_unused=[]).decode("utf-8")
    )
    lines = format_review_banner(result)
    assert "|  suppressed: 0" in lines and "|  unused suppressions: 0" in lines


def test_malformed_or_zero_rules_entries_add_no_banner_line():
    # Loop 1: a mage counted 0 is not a warning; a non-dict entry is skipped, never rendered.
    result = CodeReviewResult.from_json(
        _cr_payload(
            gate_dropped=["clef-flash"],
            suppressed_reported_by={"melchior": 0, "caspar": "2"},
            verdict_may_rest_on_suppressed=["caspar"],
        ).decode("utf-8")
    )
    lines = " | ".join(format_review_banner(result))
    assert not any(label in lines for label in _RULES_LABELS)
    assert "verdict may rest" not in lines


def test_a_line_break_in_a_reported_name_cannot_open_a_banner_line():
    result = CodeReviewResult.from_json(
        _cr_payload(
            gate_dropped=[{"model": "evil\n|  forged: yes", "causes": ["timeout"]}],
            rules_files_uncommitted=["a\nb.md"],
        ).decode("utf-8")
    )
    lines = format_review_banner(result)
    assert all("\n" not in line for line in lines)
    assert "|  gate dropped: evil | forged: yes (1 server failures: timeout)" in lines
    assert "|  rules files uncommitted: a b.md" in lines


def test_the_native_review_report_carries_a_null_guard(monkeypatch, tmp_path):
    # [I] absent = null, never omitted.
    report = _run_main_with_fake_review(
        monkeypatch, tmp_path, ["code-review", "--ollama", "--commit", "abc"]
    )
    assert "guard" in report and report["guard"] is None


class TestInertFlagsOnTheNativeReview:
    """Loop 1 m9: the Claude-path enrichment flags do nothing under code-review --ollama."""

    _NATIVE = ["code-review", "--ollama", "--commit", "abc"]

    @pytest.mark.parametrize(
        "flag",
        [["--no-enrich"], ["--enrich-max-chars", "512000"], ["--warn-input-tokens", "150000"]],
        ids=["no-enrich", "enrich-max-chars-default-value", "warn-input-tokens-default-value"],
    )
    def test_a_passed_flag_says_it_has_no_effect(self, capsys, flag):
        import run_magi

        run_magi.parse_args([*self._NATIVE, *flag])

        err = capsys.readouterr().err
        assert flag[0] in err and "has no effect with code-review --ollama" in err
        assert len([line for line in err.splitlines() if "WARNING" in line]) == 1

    def test_not_passing_them_stays_quiet_and_keeps_the_defaults(self, capsys):
        import run_magi

        args = run_magi.parse_args(self._NATIVE)

        assert capsys.readouterr().err == ""
        assert args.enrich_max_chars == 512_000
        assert args.warn_input_tokens == run_magi.WARN_INPUT_TOKENS

    def test_the_claude_path_and_other_ollama_modes_stay_quiet(self, capsys):
        import run_magi

        run_magi.parse_args(["code-review", "x.md", "--no-enrich"])
        run_magi.parse_args(["design", "x.md", "--ollama", "--warn-input-tokens", "10"])

        assert capsys.readouterr().err == ""
