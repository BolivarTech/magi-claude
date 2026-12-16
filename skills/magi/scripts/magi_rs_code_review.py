# Author: Julian Bolivar
# Version: 8.2.2
# Date: 2026-12-16
"""Run ONE ``magi-rs code-review`` child and judge what it prints (REQ-14).

The third implementer of :class:`TrioExecutor`. magi-rs batches the change,
enriches each batch, runs the trio and prints one envelope; the plugin only
builds the argv, keeps the key in the child's environment, waits for the child
to finish recording the review history and validates the three verdicts.

One magi-rs instance per ``.magi/`` at a time: two processes on the same
database may collide on its lock (PM-S-4); this is documented, not enforced.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import Callable, Mapping
from typing import Any

from magi_key import KeyStore, MagiKey
from magi_key_permissions import default_key_store
from magi_rs_bootstrap import BinaryBootstrap, verified_executable
from magi_rs_common import (
    VAULT_HINT,
    allowlist_hint,
    emit_state,
    persist_raw,
    stderr_tail,
    validate_verdicts,
)
from magi_rs_embedder import EmbedderProbe
from magi_rs_env import EnvironmentPolicy
from magi_rs_pin import Pin
from magi_rs_preflight import ProjectPreflight
from magi_rs_result import CodeReviewResult
from magi_rs_targets import ReviewTarget
from magi_rs_trio import (
    MagiRsContractError,
    MagiRsProcessError,
    redact_captured,
)
from subprocess_utils import PROC_STDERR_DRAIN_TIMEOUT, reap_and_drain_stderr
from trio_executor import TrioExecutor

__all__ = [
    "HISTORY_WARNING_MARKER",
    "HISTORY_WINDOW_SECONDS",
    "CONTEXT_FLAG",
    "SUPPRESS_FLAG",
    "TIMEOUT_REJECTION_MARKER",
    "MagiRsCodeReview",
    "build_review_argv",
]

HISTORY_WINDOW_SECONDS = 45
"""Seconds the child gets past ``--timeout`` to record the review history.
magi-rs waits up to 30 s for it after printing the report; killing it earlier
could cut a SQLite write (PM-S-2). The rest is margin."""

TIMEOUT_REJECTION_MARKER = "pass --timeout"
"""Part of magi-rs's budget rejection (measured M5, 0.25.0): ``... pass
--timeout <114*N> or more ...``, exit 2, before any model is called. A later
pin may reword it (PM-MS2-3): a test pins this constant, a smoke the wording."""

HISTORY_WARNING_MARKER = "warning: the review history was not updated"
"""Prefix of the stderr warning magi-rs prints when it could not record the
review history (src/tools/code_review.rs:1500, followed by ``: <cause>``)."""

_REVIEW_ERROR_PATTERN = re.compile(r"review\.error=([a-z_]+)\s*$")
"""The field magi-rs's review error line ends with (src/main.rs ``emit_review_error``; its
renderer writes the message, then the fields): the error's class, from
``review_error_cause_name``. Only the end of the LAST line counts, because the message
before it can echo foreign text (a ref name, git's stderr) that contains the same words. Every class is a ``ReviewError`` variant --
none is an authentication, network or TLS failure, which never reach this line."""

_ENVIRONMENT_REVIEW_ERRORS = frozenset({"git", "io"})
"""Review error classes the child's environment can cause (a ``git`` without ``HOME`` or
``PATH``, a missing temp directory): they keep the allowlist hint. Every other class is about
the input or its size and carries no hint."""

_SUBCOMMAND = "code-review"
CONTEXT_FLAG = "--context"
"""magi-rs 0.28.0's round-context flag. Defined here, beside the argv it builds, because
``run_magi`` names its own flag with this constant: the plugin flag and the one it forwards
cannot drift apart."""
SUPPRESS_FLAG = "--suppress"
"""magi-rs 0.28.0's suppression-file flag; same single source as :data:`CONTEXT_FLAG`."""
_TRIO_NODE = "magi-rs code-review · 3 mages"
_STREAM_CHUNK_BYTES = 65536
_TIMEOUT_REJECTED_MESSAGE = (
    "magi-rs rejected --timeout {timeout}s: it is too short for the number of batches in "
    "this review; pass a larger --timeout (not retried). stderr: {stderr!r}"
)


def build_review_argv(
    executable: str,
    workdir: str,
    target: ReviewTarget,
    timeout: int,
    *,
    context_file: str | None = None,
    suppress_file: str | None = None,
) -> list[str]:
    """Build the ``magi-rs code-review`` command line.

    Args:
        executable: Path of the verified binary.
        workdir: Project root, passed as ``-w``.
        target: The validated review target; its argv fragment is appended as is.
        timeout: Wall-clock ceiling in seconds, passed to magi-rs as the review total.
        context_file: ``--context`` value, passed as is, or None to omit the flag.
        suppress_file: ``--suppress`` value, passed as is, or None to omit the flag.

    Returns:
        The argv. Never ``--no-memory`` and never the key (it travels in the
        environment, REQ-10). magi-rs checks the rules files itself (inside the
        workspace, outside .git/ and .magi/, within its size limits; since 0.28.1 a
        file .gitignore excludes is accepted) and refuses a bad one with exit 2
        before any model is called.
    """
    rules: list[str] = []
    if context_file is not None:
        rules += [CONTEXT_FLAG, context_file]
    if suppress_file is not None:
        rules += [SUPPRESS_FLAG, suppress_file]
    return [
        executable,
        _SUBCOMMAND,
        *target.argv,
        *rules,
        "--output-format",
        "json",
        "--structured-verdicts",
        "-w",
        workdir,
        "--timeout",
        str(timeout),
    ]


async def _drain_into(stream: asyncio.StreamReader, sink: bytearray) -> None:
    """Read what is left of ``stream`` into ``sink`` under ONE deadline.

    Chunk by chunk, so a deadline that cancels a pending read cannot discard chunks that
    were already consumed: everything read before the deadline stays in ``sink``.

    Args:
        stream: The killed child's stdout.
        sink: Receives the bytes read.

    Complexity: O(n) in the bytes left in the pipe; the wait is bounded by
    ``PROC_STDERR_DRAIN_TIMEOUT`` in total.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + PROC_STDERR_DRAIN_TIMEOUT
    while (remaining := deadline - loop.time()) > 0:
        try:
            chunk = await asyncio.wait_for(stream.read(_STREAM_CHUNK_BYTES), timeout=remaining)
        except (asyncio.TimeoutError, TimeoutError):
            return  # the pipe never closed: judge what was read
        if not chunk:
            return  # EOF
        sink.extend(chunk)


class MagiRsCodeReview(TrioExecutor):
    """Run one ``magi-rs code-review`` and return the three validated verdicts.

    Example:
        >>> executor = MagiRsCodeReview(workdir, target, 16820, bin_dir, pin)
        >>> executable = executor.preflight()
        >>> verdicts = await executor.run_trio("", "", out_dir, 16820, {}, 1)

    Side effects:
        Launches one process; writes ``magi-rs-raw.json`` and one ``{mage}.json``
        per verdict into ``output_dir``.
    """

    def __init__(
        self,
        workdir: str,
        target: ReviewTarget,
        timeout: int,
        bin_dir: str,
        pin: Pin,
        key_store: KeyStore | None = None,
        probe: EmbedderProbe | None = None,
        context_file: str | None = None,
        suppress_file: str | None = None,
    ) -> None:
        """Bind the executor to one project, one target and one invocation.

        Args:
            workdir: Project root (``-w`` and the preflight base).
            target: The validated review target.
            timeout: Wall-clock ceiling, already resolved by the caller.
            bin_dir: The plugin's ``bin/``.
            pin: The parsed pin, for the bootstrap.
            key_store: Where the key is loaded from; None selects
                :func:`default_key_store`.
            probe: The embedder probe; None selects the production
                :class:`EmbedderProbe`.
            context_file: ``--context`` for magi-rs, or None.
            suppress_file: ``--suppress`` for magi-rs, or None.
        """
        self._workdir = workdir
        self._target = target
        self._timeout = timeout
        self._bin_dir = bin_dir
        self._pin = pin
        self._key_store = key_store if key_store is not None else default_key_store()
        self._probe = probe if probe is not None else EmbedderProbe()
        self._context_file = context_file
        self._suppress_file = suppress_file
        #: The key the last preflight loaded; injected into the child, never logged.
        self._key: MagiKey | None = None
        self._executable: str | None = None
        #: The parsed envelope of the last run; None until one passes the contract.
        self.last_result: CodeReviewResult | None = None
        #: True only when the child exited inside the window with no history warning.
        self.history_recorded: bool | None = None

    def preflight(self) -> str:
        """Verify the binary, the project, the key and the embedder, spending nothing.

        Returns:
            The verified executable's path.

        Raises:
            The fail-closed errors of the bootstrap and of
            :meth:`ProjectPreflight.require_ready` (all in ``FAIL_CLOSED_ERRORS``).

        Side effects:
            May install the binary; stores the key and the executable for the launch.
        """
        self._executable = verified_executable(BinaryBootstrap(self._pin, self._bin_dir))
        self._key = ProjectPreflight.require_ready(self._workdir, self._key_store, self._probe)
        return self._executable

    async def run_trio(
        self,
        prompt: str,
        agents_dir: str,
        output_dir: str,
        timeout: int,
        models: Mapping[str, str],
        max_attempts: int,
        on_state: Callable[[str, str], None] | None = None,
    ) -> dict[str, dict[str, Any] | BaseException]:
        """Run the review and return one validated verdict per mage.

        ``prompt``, ``agents_dir``, ``timeout``, ``models`` and ``max_attempts``
        are accepted for the shared ABC and unused: the target is the input, the
        deadline is the constructor's (one source of truth) and magi-rs owns the
        trio and its retries. The caller runs :meth:`preflight` first.

        Args:
            prompt: Unused; the child's stdin is closed.
            agents_dir: Unused.
            output_dir: Where ``magi-rs-raw.json`` and the ``{mage}.json`` files go.
            timeout: Unused (see above).
            models: Unused.
            max_attempts: Unused.
            on_state: Optional progress callback, ``(node, state)``.

        Returns:
            The validated verdicts, as :func:`magi_rs_common.validate_verdicts` returns them.

        Raises:
            MagiRsContractError: :meth:`preflight` has not run, or the envelope
                breaks the contract (``MemoryContractError`` included).
            UnsafeBinDirectoryError, DigestMismatchError, VersionMismatchError,
            KeyMissingError, KeyUnverifiableError, KeyExposedError: The binary or the key
                no longer verifies (re-checked right before the launch, R4).
            MagiRsProcessError: The child could not start, exited non-zero
                (a ``--timeout`` rejection names the flag and is not retried), or
                was killed before printing a complete envelope.
        """
        del prompt, agents_dir, models, max_attempts, timeout  # accepted, unused: see above
        if self._executable is None:
            raise MagiRsContractError("preflight() must run before run_trio()")
        # R4, as MagiRsTrio does: every run verifies right before executing. The embedder
        # probe is NOT repeated -- it ran in preflight() and costs a network request.
        self._executable = verified_executable(BinaryBootstrap(self._pin, self._bin_dir))
        self._key = ProjectPreflight.require_ready(self._workdir, self._key_store)
        argv = build_review_argv(
            self._executable,
            self._workdir,
            self._target,
            self._timeout,
            context_file=self._context_file,
            suppress_file=self._suppress_file,
        )
        stdout, stderr, overran = await self._launch(argv, on_state, output_dir)
        text = stdout.decode("utf-8", errors="replace")
        if overran:
            self._require_complete_envelope(text)
        self.last_result = CodeReviewResult.from_json(text)
        warned = HISTORY_WARNING_MARKER in stderr.decode("utf-8", errors="replace")
        self.history_recorded = not overran and not warned
        return validate_verdicts(self.last_result.consult, output_dir)

    async def _launch(
        self, argv: list[str], on_state: Callable[[str, str], None] | None, output_dir: str
    ) -> tuple[bytes, bytes, bool]:
        """Run the child to completion or to its deadline.

        The deadline is ``timeout + HISTORY_WINDOW_SECONDS`` and bounds both the
        reading and the wait, so a child that never closes stdout is killed too.
        Output read up to that point is kept.

        Args:
            argv: The command line.
            on_state: Optional progress callback.
            output_dir: Where ``magi-rs-raw.json`` is written -- before a non-zero exit is
                raised, so the paid output of a failed run is kept (redacted).

        Returns:
            ``(stdout, stderr, overran)``, both streams redacted of the key;
            ``overran`` is True when the child had to be killed.

        Raises:
            MagiRsProcessError: The child could not start, or exited non-zero.
        """
        env = EnvironmentPolicy.build(os.environ, passphrase=self._key)
        emit_state(on_state, _TRIO_NODE, "running")
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            emit_state(on_state, _TRIO_NODE, "failed")
            raise MagiRsProcessError(f"could not start {argv[0]}: {exc}") from exc
        out, err = bytearray(), bytearray()

        async def _pump(stream: asyncio.StreamReader, sink: bytearray) -> None:
            while chunk := await stream.read(_STREAM_CHUNK_BYTES):
                sink.extend(chunk)

        async def _finish() -> None:
            assert process.stdout is not None and process.stderr is not None
            await asyncio.gather(
                _pump(process.stdout, out), _pump(process.stderr, err), process.wait()
            )

        overran = False
        try:
            await asyncio.wait_for(_finish(), timeout=self._timeout + HISTORY_WINDOW_SECONDS)
        except (asyncio.TimeoutError, TimeoutError):
            overran = True
            # Only past the history window (PM-S-2). The helper kills the whole
            # tree on Windows (git children of magi-rs can hold the pipes), reaps
            # with a bounded wait that warns instead of raising, and hands back
            # what stderr still held.
            err.extend(await reap_and_drain_stderr(process))
            # A complete envelope may sit written but unread in the pipe: take what is left
            # (bounded, like stderr) before judging the output complete or not.
            assert process.stdout is not None
            await _drain_into(process.stdout, out)
            emit_state(on_state, _TRIO_NODE, "timeout")
        stdout, stderr = (
            redact_captured(self._key, bytes(out)),
            redact_captured(self._key, bytes(err)),
        )
        persist_raw(output_dir, stdout)
        if not overran and process.returncode != 0:
            emit_state(on_state, _TRIO_NODE, "failed")
            raise MagiRsProcessError(self._failure_message(process.returncode, stderr))
        if not overran:
            emit_state(on_state, _TRIO_NODE, "success")
        return stdout, stderr, overran

    def _failure_message(self, returncode: int | None, stderr: bytes) -> str:
        """Render a non-zero exit as one line; a ``--timeout`` rejection names the flag.

        The vault and allowlist hints follow the cause: a line with no ``review.error=``
        class carries both (REQ-13d: an authentication failure looks like any other
        failure); a review error drops the vault hint, and keeps the allowlist hint only
        when its class is one the environment can cause.

        Args:
            returncode: The child's exit code.
            stderr: Its redacted stderr.

        Returns:
            The message, free of the key (stderr was redacted by the caller).
        """
        tail = stderr_tail(stderr)
        if TIMEOUT_REJECTION_MARKER in tail:
            return _TIMEOUT_REJECTED_MESSAGE.format(timeout=self._timeout, stderr=tail)
        prefix = f"magi-rs exited {returncode}; stderr: {tail!r}."
        lines = tail.strip().splitlines()
        found = _REVIEW_ERROR_PATTERN.search(lines[-1]) if lines else None
        if found is None:
            return f"{prefix} {VAULT_HINT} {allowlist_hint()}"
        if found.group(1) in _ENVIRONMENT_REVIEW_ERRORS:
            return f"{prefix} {allowlist_hint()}"
        return prefix

    def _require_complete_envelope(self, text: str) -> None:
        """Refuse the output of a killed child unless it is one whole JSON document.

        Args:
            text: What the child had printed when it was killed.

        Raises:
            MagiRsProcessError: The output is cut off: nothing is recovered from it.
        """
        try:
            json.loads(text)
        except ValueError as exc:
            raise MagiRsProcessError(
                f"magi-rs did not finish within --timeout {self._timeout}s plus the "
                f"{HISTORY_WINDOW_SECONDS}s history window and its output is incomplete; "
                f"nothing is recovered from it. {allowlist_hint()}"
            ) from exc
