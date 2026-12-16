# MAGI — Multi-Perspective Analysis Plugin for Claude Code

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-994%20passing-brightgreen.svg)](#running-tests)
[![Ruff](https://img.shields.io/badge/linter-ruff-orange.svg)](https://docs.astral.sh/ruff/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

A Claude Code plugin that implements a **multi-perspective analysis system** inspired by the [MAGI supercomputers](https://evangelion.fandom.com/wiki/Magi) from *Neon Genesis Evangelion*.

Three specialized AI agents independently analyze the same problem from complementary, and deliberately adversarial, perspectives, then synthesize their verdicts via weight-based majority vote.

---

## Why Three Adversarial Perspectives?

### The MAGI in Evangelion

In *Neon Genesis Evangelion* (1995, Hideaki Anno / Gainax), the MAGI are three supercomputers that govern Tokyo-3's critical decisions. Each embodies a different facet of their creator, Dr. Naoko Akagi: **Melchior** (the scientist), **Balthasar** (the mother), and **Caspar** (the woman). Decisions require consensus; no single perspective dominates.

This design reflects a profound insight: **complex decisions benefit from structured disagreement**. A single decision-maker, no matter how capable, carries blind spots. Three independent evaluators with different priorities surface risks, trade-offs, and opportunities that any one of them would miss.

### The Theory in Practice

The adversarial multi-perspective model addresses well-documented cognitive biases in software engineering:

| Bias | How MAGI Mitigates It |
|------|----------------------|
| **Confirmation bias** | Three agents with different evaluation criteria are unlikely to share the same blind spots |
| **Anchoring** | Agents analyze independently — no agent sees the others' output before forming its own verdict |
| **Groupthink** | Caspar (Critic) is designed to be adversarial; its role is to find fault, not agree |
| **Optimism bias** | The weight-based scoring penalizes reject (-1) more heavily than approve (+1), making negative signals harder to override |
| **Status quo bias** | Each agent evaluates from first principles against its own criteria, not against "how things are done" |

The key insight is that **disagreement between agents is a feature, not a failure**. When Melchior (Scientist) approves but Caspar (Critic) rejects, the dissent surfaces a genuine tension between technical correctness and risk tolerance. Unanimous agreement on non-trivial input may indicate insufficiently differentiated prompts, not actual consensus.

In practice, the system works best for decisions with:
- **Genuine uncertainty** — multiple valid approaches exist
- **Significant consequences** — the cost of a wrong decision is high
- **Hidden trade-offs** — benefits and risks are not immediately obvious

For trivial questions with one clear answer, the complexity gate skips the full system and responds directly.

---

## Documentation

For the full technical reference, see [`docs/MAGI-System-Documentation.md`](docs/MAGI-System-Documentation.md).

**New in v8.0.0: `code-review --ollama` reviews paths and git revisions, and every `--ollama`
run uses a project key (BREAKING).** `code-review --ollama` hands the review to `magi-rs`'s
own `code-review` command, so the input is now a path or a revision: a path, `--commit`,
`--from` with `--to`, `--base` with `--head`, or `--uncommitted`. With no target it reviews
`--base main --head HEAD`. A `.md` you pass is reviewed as a file, never read as a prompt, so
a 7.x bundle no longer frames the review. Every `--ollama` run now opens `magi-rs`'s state
with a key that `--ollama-init` generates in `.magi/.secret/magi.key`, stored as plain text
next to the database; API keys go into the vault with `--ollama-vault-set`, and an exposed
key is replaced with `--ollama-rotate-key`. A `.magi/` created by 7.x has no key and must be
regenerated. `code-review --ollama` also needs the embedder from `[embedding]` to answer, and
stops with `[FATAL]` if it does not. `--ollama-init` now exits 1 on failure; in 7.x it
exited 0. The procedure, the limits of the key's protection, what `design` and `analysis`
do with memory, and where your data goes are in
[`docs/ollama-backend.md`](docs/ollama-backend.md).

**New in v8.2.2: `magi-rs` 0.28.1.** A rules file that git ignores now loads, so round notes can
stay out of version control. It shows up under `rules files uncommitted` in the banner.

**New in v8.2.0: `magi-rs` 0.28.0, and reviews that remember what earlier rounds settled.**
`code-review --ollama` takes two new optional files. `--context <file>` is free Markdown with the
decisions you ratified and the false positives you dismissed; it goes to the mages with every
batch. `--suppress <file>` is a TOML list of findings to keep out of the main list. Suppressed
findings are still reported, apart, with their reason, and the banner says when a mage reports
one anyway or when a rules file belongs to the change under review. Both files must be inside the
project, outside `.git/` and `.magi/`; since v8.2.2 (`magi-rs` 0.28.1) a file git ignores is
accepted too. The false-positive gate also stops asking a model after three
server failures in a row. Details in [`docs/ollama-backend.md`](docs/ollama-backend.md), section 1a.

**New in v8.1.1: `magi-rs` 0.27.2.** This update closes two `serde_json` advisories
(RUSTSEC-2026-0649 and RUSTSEC-2026-0650) and lifts a cap: `code-review --ollama`
used to limit every batch to about 16 000 tokens whenever the pool declared fallbacks, because
none of them got measured at startup. `magi-rs` now measures every fallback before a review, so
batches follow the real windows. `magi-rs init`, and with it `--ollama-init`, now writes
`mistral-large-4:cloud` instead of the retired `mistral-large-3:675b-cloud`. An existing
`.magi/` keeps working unchanged.

**New in v8.1.0: `magi-rs` 0.27.0.** `code-review --ollama` now reviews each changed unit
together with the tests that exercise it, and sends unchanged tests at the usual test paths
to the mages as context, so tested code is no longer reported as untested. Those tests leave
your machine like any other context. The plugin now also passes your git configuration
variables to `magi-rs` (`XDG_CONFIG_HOME` and the `GIT_CONFIG_` variables it reads, up to 64
key/value pairs), so a review honours the excludes you set through them. Details in [`docs/ollama-backend.md`](docs/ollama-backend.md)
(sections 1a, 2c and 3).

**New in v8.0.2: `magi-rs` 0.26.0.** The pinned `magi-rs` moves from 0.25.0 to 0.26.0, which
stops refusing a branch whose edits fall several times inside one function
(`too_large_for_batch`) and names the units behind a batch that really does not fit. A `.magi/`
created with 8.0.x keeps working as it is; a new `--ollama-init` writes `clef:cloud` as the
decision model, which the plugin never calls. The embedder check of `code-review --ollama` now
waits 30 s instead of 10, so a model Ollama had unloaded can load, and says "did not answer"
rather than "unreachable" when it times out. A review that `magi-rs` refuses for its input or
size no longer suggests loading API keys. Details in
[`docs/ollama-backend.md`](docs/ollama-backend.md).

**New in v7.1.0: `magi-rs` 0.25.0.** The pinned `magi-rs` moves from 0.24.1 to 0.25.0. A
`.magi/` created with 7.0.x keeps working as it is (under 7.1.0; see v8.0.0 above), and flags, defaults and the report are
unchanged. The new binary brings `magi-rs`'s own `code-review` command, which the plugin
does not use yet, and fixes from 0.24.2 and 0.24.3, among them clearer transport errors and
patched TLS dependencies. Details in [`docs/ollama-backend.md`](docs/ollama-backend.md)
(section 2).

**New in v7.0.0: `magi-rs` 0.24.1, and `.magi/` has to be regenerated (BREAKING).** The
pinned `magi-rs` moves from 0.21.0 to 0.24.1. Since `magi-rs` 0.23.0 a `.magi/magi.toml`
without a `[decision]` section no longer loads, so every `--ollama` run against a project
initialised with 6.x stops with `magi-rs`'s own message (`... has no [decision] section`).
To fix it, move `.magi` aside, run `--ollama-init` again, and copy your trio and
fallbacks into the new file. Flags, defaults and the report are unchanged. The steps, and
why the old memory database is not restored, are in
[`docs/ollama-backend.md`](docs/ollama-backend.md) (section 2).

**New in v6.0.0: the open-weight trio is executed by `magi-rs` (BREAKING).** `--ollama`
keeps its name and its meaning, three open-weight models against an Ollama endpoint, one
per mage, with no Claude call anywhere. The plugin no longer runs them itself, though. It
builds the payload as before and hands it to `magi-rs`, a pinned, sha256-verified binary
that the plugin downloads into its own `bin/` on first use and re-verifies on every run,
which runs the trio in one call and returns three structured verdicts. Configuration moved
with the execution: `.claude/magi-ollama.toml` is gone (an old copy is simply ignored), and
the trio, its fallbacks and its context guard now live in `.magi/magi.toml`, created by
`--ollama-init` through `magi-rs init`. Two things to know before you run it. `--timeout`
now also sets each mage's per-attempt budget (default 16820 on this path). And a bundle that
does not fit `magi-rs`'s 256 KiB input ceiling is split at section boundaries and evaluated
one segment at a time, with the gate approved only when every segment passes; it is never
truncated. Migration, the report's `magi_rs` block, the stderr warnings and the
troubleshooting table are in [`docs/ollama-backend.md`](docs/ollama-backend.md).

> **`--ollama` runs the gate Claude-free, end-to-end.** The consensus verdict and the
> output banner are produced by **deterministic local Python** (`consensus.determine_consensus`
> + `reporting.format_report`), not by any LLM, so with `--ollama` the *entire* cycle
> (three mages, synthesis, and report) runs without any Claude/Anthropic API call. It is
> runnable standalone as a CI gate: `python skills/magi/scripts/run_magi.py <mode> <file_or_text> --ollama`.

**New in v5.1.0 — the verdict sentinel (BREAKING, agent prompt contract):** MAGI no
longer *searches* an agent's raw output for something that looks like a verdict — it
*extracts* the JSON between two literal marker lines, `<MAGI_VERDICT>` /
`</MAGI_VERDICT>`, each alone on its own line. A response missing either marker, or
carrying more than one block, is rejected outright and retried with corrective feedback
instead of being scanned for a lookalike. This closes a long-standing residual where a
truncated or ambiguous response could cause the old parser to silently accept the
**worked example already sitting in the agent's own system prompt** as its verdict — a
fabricated `approve`, in the adversarial seat, indistinguishable from a real one. A new
installation-time guard also refuses to start if any of the three shipped agent prompts
has malformed markers or a complete example sitting *between* them (see
[`docs/faq-prompt-guard.md`](docs/faq-prompt-guard.md) for every `[FATAL]` message and how
to fix it). Full rationale, evidence, and the alternatives considered and rejected:
[`docs/adr/0001-no-runtime-heuristic-fallback.md`](docs/adr/0001-no-runtime-heuristic-fallback.md).

> **There is no runtime fallback to the old heuristic — read this before you need it.**
> If a model in your trio cannot reliably emit the marker lines, MAGI retries it with a
> cause-specific correction and, absent a fix, drops that mage to a degraded run rather
> than silently guessing (watch `extraction_failures` in `magi-report.json` — it is the
> counter that tells you if this is happening). There is intentionally no config flag or
> environment variable to re-enable the pre-5.1.0 heuristic: a flag like that would be a
> switch that restores silent fabrication of an `approve`, not a safety valve (the ADR
> above has the full argument, made after the proposal was raised and rejected seven
> times during design review).
>
> **The downgrade path is the only production safety net for this change**, so it is
> documented here instead of buried in a changelog — a net nobody knows about is not a
> net. Every release is tagged (`vX.Y.Z`, annotated), so reverting to the last pre-sentinel
> release is a normal local checkout, not an emergency patch:
> ```bash
> git clone https://github.com/BolivarTech/magi-claude.git
> cd magi-claude
> git checkout v5.0.3
> claude --plugin-dir "$(pwd)"
> ```
> If you installed via the marketplace (`/plugin install magi@bolivartech-plugins`), the
> checkout above (dev-mode `--plugin-dir`) is the reliable way to pin an older version,
> since the marketplace itself tracks whatever ref its source points to. Uninstall the
> marketplace copy first (`/plugin uninstall magi@bolivartech-plugins`) to avoid running
> two copies of the plugin at once.

#### What the sentinel does *not* protect you from

Stated plainly, because a guarantee you misunderstand is worse than one you don't have:

- **A mage that copies the prompt's worked example and edits a word.** The anti-echo canary
  matches that example's exact fingerprint, so a *verbatim* copy is rejected — a *modified*
  copy is not. This is deliberate: widening the fingerprint would shrink a false-positive
  rate already measured at 0 in 170 real verdicts while enlarging the evasion, and every
  past attempt in this codebase to "tighten" a check by widening an exclusion shipped a
  fail-open. The real protection is upstream: **between the markers the prompt shows a
  placeholder, never a valid verdict**, so there is nothing there worth copying. A mage that
  emits an altered copy of the example is not a parser failure — it is a **degraded seat**,
  indistinguishable from a mage that simply reasons badly, and no parser can catch that.
  Rotate the model; don't argue with it.
- **A verdict that is well-formed and worthless.** The sentinel guarantees the verdict came
  from *that mage, between its own markers*. It cannot tell you the reasoning behind it was
  any good.
- **Silence.** Watch `extraction_failures` in `magi-report.json`. If a seat's marker-omission
  rate climbs past ~10% of attempts, iterate that prompt or rotate that model — the answer is
  never to restore a heuristic that guesses. If a run dies before it can write a report, the
  same counts are printed to stderr, so the cause survives the run.

---

## Agents

| Agent | Codename | Lens | Personality |
|-------|----------|------|-------------|
| **Melchior** | Scientist | Technical rigor and correctness | Precise, evidence-based, favors proven solutions |
| **Balthasar** | Pragmatist | Practicality and maintainability | Grounded, trade-off oriented, advocates for the team |
| **Caspar** | Critic | Risk, edge cases, and failure modes | Adversarial by design, finds what others miss |

---

## Installation

### From GitHub (for users)

```bash
# 1. Add this repo as a marketplace source
/plugin marketplace add BolivarTech/magi-claude

# 2. Install the plugin
/plugin install magi@bolivartech-plugins

# 3. Use it
/magi
```

To update after new versions are published:

```bash
/plugin marketplace update
```

### Local Development

```bash
# Option 1: Plugin flag
claude --plugin-dir /path/to/magi-claude

# Option 2: Symlink for auto-discovery (no flags needed)
mkdir -p .claude/skills
ln -s ../../skills/magi .claude/skills/magi
claude
```

Changes are picked up with `/reload-plugins` without restarting.

---

## Usage

Invoke with `/magi` or natural trigger phrases:

```
MAGI review this code
Give me three perspectives on this design
MAGI analysis of this problem
```

### Modes

| Mode | When to Use | Example |
|------|-------------|---------|
| `code-review` | Reviewing code or diffs | "MAGI review this PR" |
| `design` | Evaluating architecture decisions | "MAGI analyze this migration plan" |
| `analysis` | General problem analysis, trade-offs | "MAGI should we use Redis or Postgres for this?" |

### CLI (Direct Execution)

```bash
python skills/magi/scripts/run_magi.py <mode> <file_or_text> [--model opus] [--timeout 900] [--output-dir <dir>]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `opus` | LLM model for all agents (`opus`, `sonnet`, `haiku`) — Claude backend |
| `--ollama` | off | Run the open-weight trio through **`magi-rs`** (one model per mage, from `.magi/magi.toml`) instead of `claude -p`. Mutually exclusive with `--model`. See [`docs/ollama-backend.md`](docs/ollama-backend.md) |
| `--ollama-init` | — | Initialise the project for `magi-rs` (generates the key, runs `magi-rs init -w <cwd>`, creates `.magi/`) and exit; exits 1 with `[FATAL]` on failure |
| `--ollama-vault-set` | — | `--ollama-vault-set <NAME>`: store one API key in the vault (`OPENAI_API_KEY`, `MAGI_API_KEY`, `CODE_REVIEW_API_KEY`, `EMBEDDING_API_KEY` or `DECISION_API_KEY`); the value comes from stdin or a hidden prompt |
| `--ollama-rotate-key` | — | Replace an exposed key, the database and the vault; asks `y/N` in a terminal, needs `--yes` without one |
| `--yes` | off | Authorises `--ollama-rotate-key` without a terminal prompt |
| `--commit`, `--from`/`--to`, `--base`/`--head`, `--uncommitted` | `--base main --head HEAD` | Targets of `code-review --ollama`; pick one, or pass a path as the input |
| `--context`, `--suppress` | — | `code-review --ollama` only: a Markdown file of round context and a TOML file of findings to suppress, passed to `magi-rs` (overrides `[code_review]` in `.magi/magi.toml`) |
| `--timeout` | `900` / `16820` | Per-agent timeout in seconds (`900` on the Claude path; `16820` with `--ollama`, where it also sets each mage's per-attempt budget; for `code-review --ollama` it is the total for the review, see `docs/ollama-backend.md` section 1a) |
| `--output-dir` | auto | Directory for agent outputs (default: temp dir) |
| `-o`, `--out` | — | Redirect the human-readable verdict report to a file (suppressing it on stdout); on a write failure it warns and falls back to stdout so the verdict is never lost |

---

## How It Works

```
User input
  |
  v
SKILL.md (complexity gate + mode detection)
  |
  v
run_magi.py launches 3x claude -p (parallel, async)
  |               |               |
  v               v               v
Melchior        Balthasar       Caspar
(Scientist)     (Pragmatist)    (Critic)
  |               |               |
  v               v               v
parse_agent_output.py (extract the verdict: Claude envelope, or bare/fenced content)
  |               |               |
  v               v               v
validate.load_agent_output() (schema validation)
  |
  v
consensus.determine_consensus() (weight-based scoring)
  |
  v
reporting.format_report() (banner + markdown report)
```

### Step by Step

1. **Complexity gate** — Simple questions are answered directly without invoking three agents.
2. **Parallel dispatch** — Three sub-agents run concurrently via `asyncio` + `claude -p`, each with a distinct system prompt written to a temp file.
3. **Independent analysis** — Each agent evaluates the same input through its unique lens and produces a structured JSON verdict.
4. **Validation** — Each agent's output is parsed and validated against the [agent JSON schema](#agent-json-schema).
5. **Weight-based vote** — The consensus engine computes a weighted score, deduplicates findings, and generates a consensus report.

### Consensus Rules

Verdicts are weighted: `approve = 1`, `conditional = 0.5`, `reject = -1`.

```
score = sum(weight[verdict] for each agent) / num_agents
```

| Score | Consensus |
|-------|-----------|
| 1.0 (unanimous approve) | **STRONG GO** |
| -1.0 (unanimous reject) | **STRONG NO-GO** |
| > 0 with conditionals | **GO WITH CAVEATS** |
| > 0 without conditionals | **GO (N-M)** |
| <= 0 | **HOLD (N-M)** |

Labels are dynamic: `(N-M)` reflects the actual majority/minority split (e.g., `GO (2-1)` or `HOLD (1-1)` in degraded mode).

### Confidence Formula

```
weight_factor = (abs(score) + 1) / 2    # symmetric for approve and reject
base_confidence = sum(majority_confidence) / num_agents
confidence = base_confidence * weight_factor
```

Using `abs(score)` ensures that both unanimous approve and unanimous reject produce high confidence. At `score = 0` (exact tie), confidence is halved — appropriate for an undecided split.

### Output Example

```
+==================================================+
|          MAGI SYSTEM -- VERDICT                  |
+==================================================+
|  Melchior (Scientist):   APPROVE (90%)           |
|  Balthasar (Pragmatist): CONDITIONAL (85%)       |
|  Caspar (Critic):        REJECT (78%)            |
+==================================================+
|  CONSENSUS: GO WITH CAVEATS                      |
+==================================================+

## Key Findings
[!!!] **[CRITICAL]** SQL injection in query builder _(from melchior, caspar)_
[!!]  **[WARNING]**  Missing retry logic for API calls _(from balthasar)_
[i]   **[INFO]**     Consider adding request timeout _(from caspar)_

## Dissenting Opinion
**Caspar (Critic)**: Risk of data loss outweighs shipping speed...

## Conditions for Approval
- **Balthasar**: Add integration tests before merge

## Recommended Actions
- **Melchior** (Scientist): Fix SQL injection, add parameterized queries
- **Balthasar** (Pragmatist): Ship after adding integration tests
- **Caspar** (Critic): Rework query layer before proceeding
```

### Degraded Mode

When an agent fails (timeout, parse error, validation error):
- Warning printed to stderr identifying the failed agent and reason
- Synthesis proceeds if >= 2 agents succeeded
- Report flagged with `"degraded": true` and `"failed_agents": [...]`

### Fallback Mode

When `claude -p` is unavailable, the skill simulates all three perspectives sequentially within a single response, with **Caspar first** to reduce anchoring bias.

---

## Agent JSON Schema

All agents must produce output matching this schema:

```json
{
  "agent": "melchior | balthasar | caspar",
  "verdict": "approve | reject | conditional",
  "confidence": 0.0-1.0,
  "summary": "One-line verdict summary",
  "reasoning": "Detailed analysis (2-5 paragraphs)",
  "findings": [
    {
      "severity": "critical | warning | info",
      "title": "Short title (non-empty)",
      "detail": "Explanation"
    }
  ],
  "recommendation": "What this agent recommends"
}
```

---

## Project Structure

```
.claude-plugin/
  plugin.json                 -- Plugin manifest (name, version, author, repository)
  marketplace.json            -- Local marketplace config for development
skills/magi/
  SKILL.md                    -- Orchestrator (mode detection, model selection, workflow, fallback)
  agents/
    melchior.md               -- Scientist system prompt
    balthasar.md              -- Pragmatist system prompt
    caspar.md                 -- Critic system prompt (adversarial by design)
  scripts/
    __init__.py               -- Python package marker
    run_magi.py               -- Async orchestrator with --model flag
    synthesize.py             -- Facade: re-exports from validate, consensus, reporting
    validate.py               -- ValidationError + load_agent_output schema validation
    consensus.py              -- VERDICT_WEIGHT + determine_consensus (weight-based scoring)
    reporting.py              -- AGENT_TITLES + format_banner + format_report (ASCII)
    parse_agent_output.py     -- transport unwrap + verdict extraction between the markers
tests/
  test_synthesize.py          -- validation, consensus, confidence, dedup, labels
  test_verdict_markers.py     -- the sentinel: extraction, both marker predicates, hypothesis
  test_parse_agent_output.py  -- transport envelopes, the delimited block, fail-closed paths
  test_prompt_guard.py        -- the installation-time guard and its dry run
  test_run_magi.py            -- args, orchestration, retry feedback, telemetry
docs/
  MAGI-System-Documentation.md  -- Full technical reference (Spanish)
pyproject.toml                -- Python >= 3.12, dual license, dev deps, tool config
conftest.py                   -- tdd-guard pytest plugin + sys.path setup
Makefile                      -- verify, test, lint, format, typecheck targets
```

### Module Architecture

The synthesis engine is split into focused, single-responsibility modules:

| Module | Responsibility | Key Exports |
|--------|---------------|-------------|
| `validate.py` | Schema validation | `ValidationError`, `load_agent_output` |
| `consensus.py` | Weight-based scoring | `VERDICT_WEIGHT`, `determine_consensus` |
| `reporting.py` | ASCII banner + markdown report | `format_banner`, `format_report` |
| `synthesize.py` | Facade (re-exports all above) | All public symbols |

**Import convention:** Always import from `synthesize` (the facade), not directly from sub-modules:

```python
from synthesize import load_agent_output, determine_consensus, format_report
```

---

## Running Tests

```bash
# All tests (994)
python -m pytest tests/ -v

# Full verification (tests + lint + format + types)
make verify

# Individual checks
make test        # pytest
make lint        # ruff check
make format      # ruff format --check
make typecheck   # mypy
```

---

## Requirements

| Component | Required | Notes |
|-----------|----------|-------|
| Claude Code CLI (`claude -p`) | For parallel mode | Fallback available without it |
| Python 3.12+ | Yes | Uses `asyncio`, `dict[str, Any]` syntax |
| [`uv`](https://docs.astral.sh/uv/) | **To develop** (not to use) | Every `make` target runs through `uv run`, so the toolchain comes from `uv.lock` instead of from whichever venv is active. Using the plugin needs none of this. |

### Dev Dependencies

```bash
uv sync          # installs the toolchain pinned in uv.lock
make verify      # lockcheck + tests + ruff check + ruff format --check + mypy
```

**`uv` is required for every `make` target** (each one runs through `uv run`). That is
deliberate: with a bare `pip install`, the toolchain you get depends on which venv is
active, and two unpinned toolchains gave *opposite verdicts on the same code* — `mypy`
1.x reports a `no-any-return` that 2.x does not. A gate that answers differently
depending on which shell you are in is not a gate. `uv sync` also brings in `hypothesis`,
which the property-based tests need.

---

## License

Dual licensed under [MIT](LICENSE) OR [Apache-2.0](LICENSE-APACHE), at your option.

---

## Credits

The MAGI concept originates from [*Neon Genesis Evangelion*](https://en.wikipedia.org/wiki/Neon_Genesis_Evangelion) (1995) by Hideaki Anno / Gainax. The three supercomputers — Melchior, Balthasar, and Caspar — govern critical decisions through structured consensus, each embodying a different facet of their creator Dr. Naoko Akagi.

This plugin is a creative adaptation of that multi-perspective decision-making philosophy for software engineering, where the three "facets" become three analytical lenses: technical rigor, pragmatism, and adversarial risk assessment.
